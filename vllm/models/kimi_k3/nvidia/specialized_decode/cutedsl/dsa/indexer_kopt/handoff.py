"""Flag hand-offs between the chain's kernels (in place of the PDL grid-completion wait).

A producer kernel's CTA, after its last global write the consumer reads: a CTA barrier, then one thread's
`fence.acq_rel.gpu` and a relaxed store of the call's tag into its own flag word. A consumer warp polls the
producer's flag words until every one holds the tag, then `fence.acq_rel.gpu` (and `fence.proxy.async.global`
before TMA reads of the producer's data), then a CTA barrier releases the other threads.

The tag is the call's exchange epoch, `epoch[0] + 1` (the merge bumps every row's epoch once per call, after
its own grid wait: the tag of a later call of the same rank is always larger, so a flag word left by an earlier
call never matches). Flag words live in a per-layer buffer (`FLAGS` int32, zeros at prepare):
  [FRONT, FRONT + 128)   IndexFront's CTAs (head * 4 + part)
  [SCORE, SCORE + ctas)  IndexerScore's CTAs"""
import os

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm

# IndexFront -> scorer (DSA_HANDOFF_FRONT) and scorer -> select (DSA_HANDOFF_SCORE) by flags; "0": the PDL wait.
FRONT_ON = os.environ.get("DSA_HANDOFF_FRONT", "0") == "1"
SCORE_ON = os.environ.get("DSA_HANDOFF_SCORE", "0") == "1"
ON = FRONT_ON or SCORE_ON
STRIDE = 32  # words between flags: one 128-byte line each (pollers of packed flags hammer a few L2 lines)
FRONT = 0  # flag index bases (in flags; word = index * STRIDE)
SCORE = 128
FLAGS = (SCORE + 256) * STRIDE


@asm()
def fence_gpu():
    return "fence.acq_rel.gpu;", "~{memory}", ()


@asm()
def fence_proxy_async_global():
    return "fence.proxy.async.global;", "~{memory}", ()


@asm()
def store_flag(pointer, value):
    return "st.relaxed.gpu.global.b32 [$0], $1;", "l,r,~{memory}", (pointer, Int32(value))


@asm(Int32)
def load_flag(pointer):
    return "ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l,~{memory}", (pointer,)


def flag_address(flags: cute.Tensor, index) -> Int64:
    return flags.iterator.toint() + Int64(index) * Int64(4 * STRIDE)


@cute.jit
def publish(flags: cute.Tensor, index, tag):
    """One thread, after a CTA barrier that follows the CTA's writes: release them under `tag`."""
    fence_gpu()
    store_flag(flag_address(flags, index), tag)


@cute.jit
def poll(flags: cute.Tensor, first: cutlass.Constexpr[int], count: cutlass.Constexpr[int], tag, lane,
         traced: cutlass.Constexpr[bool] = False, trace=0):
    """One warp: until flag words [first, first + count) all hold `tag`; then acquire. `trace` >= 0: per-CTA trace
    events 1 (poll start), 2 (poll end), 3 (iterations) of that trace index (DSA_STAMP)."""
    from . import stamp
    base = flag_address(flags, first)
    done = Int32(0)
    iters = Int32(0)
    if cutlass.const_expr(traced):
        if lane == 0:
            stamp.cta(1, trace)
    while done == Int32(0):
        iters += Int32(1)
        ok = Int32(1)
        for i in cutlass.range_constexpr((count + 31) // 32):
            idx = lane + Int32(32 * i)
            if cutlass.const_expr(32 * (i + 1) <= count):
                if load_flag(base + Int64(idx) * Int64(4 * STRIDE)) != tag:
                    ok = Int32(0)
            else:
                if idx < Int32(count):
                    if load_flag(base + Int64(idx) * Int64(4 * STRIDE)) != tag:
                        ok = Int32(0)
        bad = recast_val(cute.arch.vote_ballot_sync(ok == Int32(0)), Uint32)
        if bad == Uint32(0):
            done = Int32(1)
    if cutlass.const_expr(traced):
        if lane == 0:
            stamp.cta(2, trace)
            stamp.cta(3, trace, iters)
    fence_gpu()
