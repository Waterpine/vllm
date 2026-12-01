# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cluster-split KDA recurrence, keeping Base's launch geometry (48 CTAs in 8-CTA clusters, 192 threads, two CTAs
per SM, release at entry) and every reduction tree and rounding point of Base's KdaSplitB.

Turn 2: packed FP32 state decay / update, padded output-norm scratch.
Turn 3 (each value still comes from the reference's exact instruction sequence):
  - Token-split q / k: CTA p of a head's cluster convolves, SiLUs, records and normalizes token p's q and k for
    the head's 128 channels (one channel per main thread; warp trees xor 16..1, then (r0 + r2) + (r1 + r3)) and
    pushes the normalized values to every CTA's [token][128] q / k (was: every CTA computed all 8 tokens).
  - Owner-side query reduction: each recurrence lane pushes its query-dot lane partial (p0 + p2) + (p1 + p3) to
    token t's owner CTA, which sums the 8 partials as the xor 4/2/1 butterfly does,
    ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): no query shuffles in the token loop.
  - v: one (value row, token) per main thread; beta: one sigmoid per lane, shuffled to every token.
  - Gate warp: physical warp 0 (warp-uniform role test, no convergence wrappers); F_B from prepare's packed copy
    as plain 16-byte loads before the PDL wait (ptxas sank ld.global.nc below it); decays transposed through
    shared memory and pushed as one 16-byte DSMEM store per rank; exp(A_log) before the wait.
Turn 4: after publishing its decays/records, the gate warp prefetches the next layer's weights and selected
state/conv block into L2. The next layer's slot values are read on every call, after this core's PDL wait.
No arithmetic, launch geometry or release/fence ordering changes. The gain relies on these lines surviving
the intervening evict-first weight traffic; survival in the deployment remains unverified.
Turn 7: the token loop is shared-memory bound (two CTAs per SM, broadcast LDS.128 = 4 wavefronts each), so
  - two state rows per recurrence lane (rows 4 w + 2 p, + 1; key chunks h and h + 2; `update_r2`): half the
    q / k / decay operand loads, the same FMA chains and trees (an xor-8 exchange of both rows' half partials
    forms the row_dot tree's last level on both partners, then the xor 4 / 2 / 1 butterfly on both rows, and
    each lane forms u for both rows: four dependent shuffle rounds per token);
  - 192 threads: at more than 102 registers, at most two CTAs fit per SM. Physical warp 5 originally
    only arrived on the cluster barrier; turn 10 gives it output work while retaining this occupancy.
Turn 9 (scratch/t9; turn 8's exact row-paired candidate, scratch/t8/row_sh84_exact.py, plus a split q / k barrier):
  - the two state rows of a lane are paired through decay, both dots and the update (FP32x2 ops = two independent
    per-element mul.rn / fma.rn in the same order; each dot still starts with a multiply), and the key dot's xor-8
    and xor-4 partners are gathered in one shuffle round: (L + L^8) + (L^4 + L^12) is exactly the butterfly's second
    level. 1584 SASS instructions (1648), 111 registers, no convergence wrappers;
  - the q / k barrier is split: tokens 0..3 (from CTAs 0..3) complete the first, tokens 4..7 the second, which is
    waited on only before token 4's operands. The loop starts once the first four senders' tokens have landed.
    Every CTA has passed both before its conv-window writes (the taps other CTAs read are read before their pushes).
Turn 10 (scratch/t10): physical warp 5 computes its owned token's output as soon as all query partials arrive,
  overlapping the other warps' later recurrence tokens. Four rows per lane preserve the query tree, BF16 rounding,
  and output norm's xor16/8 then xor4/2/1 tree. Broadcasting the lane%8 norm retains Base's operand ordering for
  every row. The output warp acquires cluster initialization and the output barrier, and reads projected gates
  only after its PDL wait. Main warps keep the conv-window ordering and preload the next token's value pair with
  q/k/decays. These useful operands retain 109 registers and two CTAs/SM; there is no artificial register guard.
Turn 13 (scratch/t13, `update_r2c4`): the token loop runs on two of the four main warps (physical 1 and 2, one per
  sub-partition across the two co-resident CTAs); a lane holds two state rows (8 w + rp, 8 w + 4 + rp) over all
  four key chunks of its key group, so each row dot's chunk tree (c0 + c2) + (c1 + c3) stays in the lane and only
  the xor 4 / 2 / 1 butterfly crosses lanes: two shuffles per round, 24 per SM per token instead of 88, with the
  same 48 LDS.128 per SM per token. Every FMA chain, tree and rounding point is unchanged. Main warps 2, 3 wait on
  both q / k barriers and write their conv windows. 151 registers (still two CTAs/SM), no spills, no BRA.DIV.
Turn 14 (scratch/t14): keep keys, decays and values one token ahead, but load each query chunk only at its
  query dot, after the state update. The shared-memory layout, accesses and synchronization are unchanged.
  Each query dot retains its initial multiply, three FMAs and canonical chunk tree. Registers fall to 146,
  retaining two CTAs/SM; the measured chain improvement is about 3 us/step (roughly 0.2%).
Turn 15 (scratch/t15): transposed recurrence lanes. Lane l of recurrence warp w holds rows 8 w + (l & 3) and
  8 w + 4 + (l & 3) over key group gl = l >> 2 (was rp = l >> 3, gl = l & 7): the four lanes that read the same
  16-byte q / k / decay operand are now consecutive, which halves each operand LDS.128 from 4 to 2 shared
  wavefronts (scratch/t15/lds_bench.cu, NCU). The key dot's butterfly pairs the same key groups in the same order
  (gl ^ 4, ^ 2, ^ 1 = lane xor 16, 8, 4); its first two levels are gathered in one shuffle round,
  (x + x^gl4) + (x^gl2 + x^gl6), exactly the butterfly's second level, then gl ^ 1 (turn 13's r2c4_b2, which lost
  while the loop was shared-memory bound). Query pushes cover the same contiguous 128-byte spans. 152 registers.
"""

from functools import partial

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import store_async_dsmem

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    dot,
    float_bits,
    fma,
    fma2,
    mul2,
    launch,
    load_f32x4,
    load_words,
    mma_into,
    push_float,
    scatter_reduce,
    smem_words,
    store_f32x4,
    unpack_bf16,
    wait,
    warp_sum,
    zeros,
)

load_bf16x4 = partial(load_words, count=2, cache_policy="nc", word_type="u32")
load_weight_bf16x8 = partial(load_words, count=4, cache_policy="nc", word_type="u32")
load_activation_bf16x4 = partial(load_words, count=2, word_type="u32", mutable=True)
load_activation_bf16x8 = partial(load_words, count=4, word_type="u32", mutable=True)
load_staged = partial(
    load_words, count=4, shared=True, mutable=True, result_type=Float32, word_type="f32"
)


# The stock composed decode's Triton math (causal_conv1d_update, fused_recurrent_kda,
# rms_norm_gated): tl.exp is ex2.approx of x * log2(e), tl.sqrt is sqrt.approx.ftz and
# an FP32 ``/`` is div.full.f32. For a positive divisor b that is a * rcp.approx(b)
# bit for bit, with a and b first scaled by 1/4 when b > 2^126
# (test_div_full_is_reciprocal_product); so it is computed as that, without
# div.full's slow-path branch, and the reciprocal of a shared divisor once. The
# flush-to-zero forms of ex2 and rcp (no subnormal fixups) give the same bits here:
# every exp below is either added to 1 or at least e^-5 (or A = exp(A_log), which
# only scales a sigmoid's argument), and every reciprocal is of a value in [1e-3,
# 2^126].
@asm(Float32, pure=True)
def triton_exp(value):
    code = "{ .reg .f32 t; mul.f32 t,$1,0f3FB8AA3B; ex2.approx.ftz.f32 $0,t; }"
    return code, "=f,f", (value,)


@asm(Float32, pure=True)
def div_full(numerator, denominator):
    """The quotient by a positive denominator as div.full.f32 computes it."""
    code = "{ .reg .f32 a,b,r; .reg .pred big; mov.f32 a,$1; mov.f32 b,$2; "
    code += "setp.gt.f32 big,b,0f7E800000; @big mul.f32 a,a,0f3E800000; "
    code += "@big mul.f32 b,b,0f3E800000; rcp.approx.ftz.f32 r,b; mul.f32 $0,a,r; }"
    return code, "=f,f,f", (numerator, denominator)


@asm(Float32, pure=True)
def reciprocal(value):
    """1 / x as div.full.f32 computes it for 2^-126 <= x <= 2^126."""
    return "rcp.approx.ftz.f32 $0,$1;", "=f,f", (value,)


@asm(Float32, pure=True)
def mul_rn(a, b):
    return "mul.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def sqrt_approx(value):
    return "sqrt.approx.ftz.f32 $0,$1;", "=f,f", (value,)


@cute.jit
def triton_sigmoid(value):
    """tl.sigmoid: 1 / (1 + exp(-x))."""
    return div_full(Float32(1), Float32(1) + triton_exp(-value))


def record_row(args, request):
    """A request's RecoverSSM record slot: its row of the step, or under deferred
    RecoverSSM (operands record_rows [B] and pending after the records) its
    request-state slot record_rows[row]."""
    return args[20][request] if len(args) > 20 else request


def advance(base, n):
    """`base + n`, or `base` itself for a static zero `n` (keeps q = 1 code)."""
    return base + n if n else base


@asm()
def sync_warp():
    return "bar.warp.sync 0xffffffff;", "~{memory}", ()


@asm()
def store_evict_f32x4(pointer, values):
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "st.global.L2::cache_hint.v4.f32 [$0],{$1,$2,$3,$4},pol; }"
    return code, "l,f,f,f,f", (pointer, *values)


@asm()
def prefetch_l2(pointer, size):
    """Asynchronous cache hint with no writes to model tensors."""
    return f"cp.async.bulk.prefetch.L2.global [$0], {size};", "l,~{memory}", (pointer,)


@asm(Float32, pure=True)
def select_f32(condition, a, b):
    """a if condition != 0 else b (one SEL, no branch)."""
    code = "{ .reg .pred p; setp.ne.s32 p,$3,0; selp.f32 $0,$1,$2,p; }"
    return code, "=f,f,f,r", (a, b, Int32(condition))


@asm(Int32)
def load_slot(pointer):
    return "ld.global.s32 $0,[$1];", "=r,l,~{memory}", (pointer,)


class KdaSplit:
    """128 main threads and C value partitions. Conv state [slot, 3 * heads * 128, 3]
    (BF16 or FP32) and recurrent state [slot, head, value, key] keep their strides;
    slots <= 0 are padding (never written) and active rows own distinct slots. Weights
    must be ready at launch; each run waits for prior cache restoration and slot
    publication.

    `schedule` = (early, lanes per state row, minimum CTAs per SM, CTAs per head,
    evict, lean); zeros keep the batch defaults. Lean (q > 1) computes each token's
    inverse q and k norms on one lane and broadcasts them, and the output gate's
    sigmoid only for the tokens the CTA normalizes (the same instructions per value,
    so the same bits). Two CTAs per head give each CTA 64 state rows and
    each gate lane two decays. Early issues every load the predecessor does not
    produce (slot, state and conv rows, conv / F_B / norm weights) before the PDL
    wait, converts operands at first use, and syncs the cluster only before each
    role's first DSMEM send. Safe because those loads read only weights and data a
    graph or non-PDL boundary orders before this launch (states and conv rows of this
    layer's previous call or a fresh prompt's non-PDL fill, the host's slot table),
    never same-step producer output, which is read after the wait; PDL-chained calls
    without such a boundary must not share state slots. Early 2 also bulk-copies
    the CTA's (contiguous) state rows to shared memory and updates four passes at a
    time, which frees the registers that held them across the input phase; early 3
    (two CTAs per head) also stages the gate warp's F_B rows.

    `tokens` q > 1 (speculative verify; `batch` counts requests, rows b * q + t)
    runs each request's q tokens in order with vLLM's spec cache semantics: slots
    [B, >= q] and accepted [B] (an extra last tensor, read early like the slots); the
    state comes from slot[b, accepted - 1] and token t's state goes to slot[b, t] if
    > 0; conv slot[b, 0] holds [dim, q + 2] with taps at accepted - 1 ..., rewritten to
    [c_accepted, c_accepted + 1, x_0, ..., x_q-1]. Token t's F_B row is MMA column t;
    CTA t % C normalizes token t.

    `record` (verify only, RecoverSSM): the state slot is a checkpoint the verify
    leaves unchanged, and two more last tensors take the records the commit after
    sampling folds the accepted tokens in with: the correction [R, H, q, V] (FP32)
    and the key and raw gate [R, H, q, 2K] (BF16), row R = request.

    Every step has the precision of the composed decode production runs (next to its
    speculative config, at q = 1 too), Triton `causal_conv1d_update` ->
    `fused_recurrent_kda` -> `rms_norm_gated`: the convolution's Q/K/V and the
    recurrence's output round to BF16, and every step uses the Triton formula
    (x / (1 + exp(-x)), q / sqrt(|q|^2 + eps) * scale, 1 / sqrt(var + eps)) and
    instructions."""

    def __init__(
        self,
        heads,
        batch,
        gate_mode,
        has_bias,
        schedule=(0, 0, 0),
        tokens=1,
        record=False,
        chunked=False,
        tuned=False,
    ):
        # The gate stage sends decays for tokens 2 * quarter + column (at most 8), while
        # the decay barrier expects 512 bytes per token: more tokens would never arrive.
        if not 1 <= tokens <= 8:
            raise ValueError(f"KdaSplit supports 1-8 tokens per request; got {tokens}")
        self.heads, self.gate_mode, self.has_bias = heads, gate_mode, has_bias
        assert tokens > 1 or not record
        self.record = record
        early, lanes, self.occupancy, cluster, evict, lean = (*schedule, 0, 0, 0)[:6]
        self.lean = bool(lean) and tokens > 1
        assert not self.lean or 2 * tokens <= 32  # one lane per token's q and k norm
        self.early, self.staged = bool(early), early >= 2
        self.gate_staged, self.tokens = early == 3, tokens
        assert gate_mode != 2 or not (early or cluster)
        assert tokens == 1 or not (self.staged or gate_mode == 2 or cluster == 16)
        # B1 releases dependents at entry.
        self.trigger_at_entry = batch == 1
        self.cluster = cluster or (8 if batch == 1 else 4)
        self.lanes_per_row = lanes or (8 if batch <= (4 if heads == 6 else 2) else 16)
        self.rows, self.groups = 128 // self.cluster, 128 // self.lanes_per_row
        # Eight groups of sixteen output values, padded to twenty floats per group.
        # An eight-lane LDS.128 gather then hits all 32 banks once instead of four
        # distinct addresses per bank. Padding changes addresses, never the tree.
        self.output_stride = 160
        assert tokens == 8 and cluster in (0, 8) and (lanes or 8) == 8  # q partials: one owned token per CTA
        self.passes = (self.rows + self.groups - 1) // self.groups
        self.wave = min(4, self.passes) if self.staged else self.passes
        self.chunks = 32 // self.lanes_per_row
        assert not self.gate_staged or self.rows >= 64
        self.evict = bool(evict)  # staged state traffic marked L2 evict-first
        assert self.staged or not self.evict
        # Chunked (record verify only): the q tokens' delta rule in its chunkwise form
        # (see `KdaSplitChunk`); one pass of state rows per CTA thread group.
        self.chunked = bool(chunked)
        # Tuned (record verify): the record slot read once per launch, and the
        # query/key convolution windows written by every output owner (a slice each)
        # instead of token 0's owner alone; the same values and addresses.
        self.tuned = bool(tuned)
        assert not self.tuned or (record and tokens > 1)
        assert not self.chunked or (record and tokens > 1 and not self.staged)
        assert not self.chunked or (self.passes == 1 and gate_mode != 2)

    @cute.jit
    def __call__(self, *args):
        grid = (self.cluster, self.heads, args[0].shape[0] // self.tokens)
        bound = dict(min_blocks_per_mp=self.occupancy) if self.occupancy else {}
        launch(self.kernel, args, grid, 192, self.cluster, **bound)

    @cute.kernel
    def kernel(self, args):
        x, weights, bias, conv_state, raw_gate, beta, a_log, dt_bias, slots = args[:9]
        state, output, gate, norm_weight, lower_bound, scale, eps, f_b_weight = args[
            9:17
        ]
        T: cutlass.Constexpr = self.tokens
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_wait()
        physical, _, _ = cute.arch.thread_idx()
        thread = (physical + 128) % 160  # the gate warp (logical 128..159) is physical warp 0
        gate_role = cute.arch.make_warp_uniform(physical // 32) == 0  # warp-uniform role test
        output_role = cute.arch.make_warp_uniform(physical // 32) == 5  # owned-token RMSNorm/output
        partition, head, token = cute.arch.block_idx()
        if cutlass.const_expr(T == 1):
            slot = slots[token]
            conv_slot, offset, writes = slot, 0, [slot]
        else:
            request, token = token, token * T
            offset = args[17][request] - 1
            slot, conv_slot = slots[request, offset], slots[request, 0]
            if cutlass.const_expr(not self.record):
                writes = [slots[request, t] for t in range(T)]
        if slot <= 0:
            cute.arch.griddepcontrol_wait()
            if (partition == 0) & (thread < 128):
                for t in cutlass.range_constexpr(T):
                    output[advance(token, t), head * 128 + thread] = BFloat16(0)
            cute.arch.griddepcontrol_launch_dependents()
        else:
            lane, warp = thread % 32, thread // 32
            group = thread // self.lanes_per_row
            group_lane = thread % self.lanes_per_row
            dim: cutlass.Constexpr = self.heads * 128
            value_base, qk_channel = partition * self.rows, head * 128 + thread
            # v: one (value row, token) per main thread
            v_row, v_tok = thread % self.rows, thread // self.rows
            value_channel = head * 128 + value_base + v_row

            smem = cutlass.utils.SmemAllocator()
            shared_q, shared_k, shared_decay, shared_v, reductions = (
                alloc(smem, Float32, size * T)
                for size in (128, 128, 128, self.rows, 8)
            )
            # The owned token's padded output row, and its query partials [head row][8 lanes] (lane slots of
            # rows with bit 2 set swap halves: conflict-free LDS.128 gathers).
            shared_o = alloc(smem, Float32, self.output_stride)  # retain the measured shared-memory layout
            shared_qp = alloc(smem, Float32, 128 * self.lanes_per_row)
            gate_transpose = alloc(smem, Float32, T * self.rows)  # [token][16 features]
            barrier, gate_barrier = (smem.allocate(cutlass.Uint64, 8) for _ in range(2))
            qk_barrier = cute.recast_ptr(smem.allocate(16, 8), dtype=cutlass.Uint64)  # [tokens 0..3, 4..7]
            qk_barrier_b = qk_barrier + 1
            owned: cutlass.Constexpr = -(-T // self.cluster)  # tokens a CTA normalizes
            if cutlass.const_expr(owned > 1):  # one output barrier per owned token
                barrier = smem.allocate(8 * owned, 8)
                barrier = cute.recast_ptr(barrier, dtype=cutlass.Uint64)
            if cutlass.const_expr(self.staged):
                staged = alloc(smem, Float32, (self.rows, 128), align=128)
                state_barrier = smem.allocate(cutlass.Uint64, 8)
            if cutlass.const_expr(self.chunked):  # [pair slot, warp] partial sums
                pair_partials = alloc(smem, Float32, (self.pair_slots(), 4), align=16)
            gate_rows = None
            if cutlass.const_expr(self.gate_staged):  # [copy, lane] 16-byte slots
                gate_rows = alloc(smem, Uint32, (self.rows // 2, 32, 4), align=128)
            if cutlass.const_expr(self.trigger_at_entry):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(not self.early):
                self.setup(barrier, gate_barrier, partition, thread, (qk_barrier, qk_barrier_b))
                cute.arch.cluster_wait()
            if gate_role:
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_arrive_relaxed()
                coords = (head, token, value_base, lane)
                self.gate_warp(args, (shared_decay, gate_transpose), gate_barrier, coords, gate_rows)
                # Gate work has passed the PDL wait and published every decay. Its
                # remaining latency overlaps the recurrence. A zero F_B sentinel
                # marks the end of the handle's layer list, never a future step.
                if lane == 0:
                    nxt = args[22]
                    fb_next = nxt[0]
                    if fb_next != 0:
                        prefetch_l2(fb_next + Int64(head * 8 + partition) * 4096, 4096)
                        cw_next = nxt[1]
                        for i in cutlass.range_constexpr(2):
                            tile = partition + 8 * i
                            if tile < 12:
                                prefetch_l2(cw_next + Int64(tile * 768 + head * 128) * 4, 512)
                        if partition == 0:
                            prefetch_l2(nxt[2] + Int64(head) * 512, 512)
                            prefetch_l2(nxt[3], 512)
                        next_slots = nxt[6]
                        next_state_slot = load_slot(next_slots + Int64(offset) * nxt[9] * 4)
                        next_conv_slot = load_slot(next_slots)
                        if next_state_slot > 0:
                            prefetch_l2(nxt[4] + Int64(next_state_slot) * nxt[7]
                                        + Int64(head * 8 + partition) * 8192, 8192)
                        if next_conv_slot > 0:
                            for section in cutlass.range_constexpr(3):
                                prefetch_l2(nxt[5] + Int64(next_conv_slot) * nxt[8]
                                            + Int64(section * 768 + head * 128 + partition * 16) * 40, 640)

            if output_role:
                cute.arch.cluster_arrive_relaxed()
                ow_norm = [norm_weight[lane + 32 * g] for g in range(4)]
                cute.arch.griddepcontrol_wait()
                ow_gate = [gate[token + partition, head * 128 + lane + 32 * g] for g in range(4)]
                cute.arch.cluster_wait()  # output barrier is initialized before its first acquire
                wait(barrier)
                ow_raw, ow_sums = [], []
                for g in cutlass.range_constexpr(4):
                    row = lane + 32 * g
                    part_row = shared_qp.iterator + row * self.lanes_per_row
                    lo = load_f32x4(part_row + (row & 4), shared=True)
                    hi = load_f32x4(part_row + ((row & 4) ^ 4), shared=True)
                    raw = ((lo[0] + hi[0]) + (lo[2] + hi[2])) + ((lo[1] + hi[1]) + (lo[3] + hi[3]))
                    raw = Float32(BFloat16(raw))
                    ow_raw.append(raw)
                    ow_sums.append(warp_sum(raw * raw))
                sumsq = (ow_sums[0] + ow_sums[2]) + (ow_sums[1] + ow_sums[3])
                sumsq = cute.arch.shuffle_sync(sumsq, lane & 7)  # Base uses this lane%8 tree for every row
                variance = sumsq * (1.0 / 128) + eps
                rstd = reciprocal(sqrt_approx(variance))
                for g in cutlass.range_constexpr(4):
                    result = ow_raw[g] * rstd * ow_norm[g] * self.sigmoid(Float32(ow_gate[g]))
                    output[token + partition, head * 128 + lane + 32 * g] = BFloat16(result)

            if (not gate_role) and (not output_role):
                if cutlass.const_expr(self.early):  # thread 0 arms; barrier 1 orders it
                    self.setup(barrier, gate_barrier, partition, thread, (qk_barrier, qk_barrier_b))
                # 64-bit page bases (slot x page stride passes Int32), 32-bit offsets.
                page = lambda s: state[Int64(s), None, None, None]
                state_page = page(slot)
                conv_page = conv_state[Int64(conv_slot), None, None]
                state_row = lambda r, c, s=state_page: at(s, head, value_base + r, c)
                history = zeros((self.passes, self.chunks, 4), Float32)
                if cutlass.const_expr(self.staged):  # noqa: SIM102
                    if thread == 0:
                        cute.arch.mbarrier_init(state_barrier, 1)
                        cute.arch.mbarrier_init_fence()
                        size = self.rows * 512
                        cute.arch.mbarrier_arrive_and_expect_tx(state_barrier, size)
                        src, policy = state_row(0, 0), dict(evict_first=self.evict)
                        copy_g2s(staged.iterator, src, size, state_barrier, **policy)
                # r2c4 lane roles (turn 13): the recurrence runs on logical main warps 0, 1 (physical 1, 2: one
                # per sub-partition across the two co-resident CTAs). Lane l of recurrence warp w holds rows
                # 8 w + rp and 8 w + 4 + rp (rp = l & 3) over all four key chunks of key group gl = l >> 2
                # (columns 4 (gl + 8 c) + e; turn 15: consecutive lanes share each operand, 2 wavefronts per
                # LDS.128): the reference's per-lane state of both rows, so each row dot's chunk tree
                # (c0 + c2) + (c1 + c3) stays in the lane and only the butterfly over gl (lane xor 16 / 8 / 4)
                # crosses lanes. Main warps 2, 3 skip the loop.
                rec_role = cute.arch.make_warp_uniform(physical // 32) <= 2
                c4_gl = (thread % 32) >> 2
                c4_row0 = 8 * ((thread // 32) & 1) + (thread & 3)
                hist4 = cute.make_rmem_tensor((2, 4, 4), Float32)
                if rec_role:
                    for r in cutlass.range_constexpr(2):
                        for c in cutlass.range_constexpr(4):
                            values = load_f32x4(state_row(c4_row0 + 4 * r, 4 * (c4_gl + 8 * c)))
                            for e in cutlass.range_constexpr(4):
                                hist4[r, c, e] = values[e]
                # BF16 or FP32 conv state (every tap a BF16 input, exact in both).
                conv_type: cutlass.Constexpr = conv_state.element_type
                taps = zeros((3, 3), conv_type)
                coeff = zeros((3, 4), weights.element_type if self.early else Float32)
                for s in cutlass.range_constexpr(3):
                    channel = value_channel if s == 2 else qk_channel
                    if cutlass.const_expr(s == 2):
                        for t in cutlass.range_constexpr(3):
                            taps[s, t] = conv_page[s * dim + channel, offset + t]
                    else:  # q / k taps: only tokens 0..2's windows read them
                        if partition < 3:
                            for t in cutlass.range_constexpr(3):
                                taps[s, t] = conv_page[s * dim + channel, offset + t]
                    for t in cutlass.range_constexpr(4):
                        coeff[s, t] = weights[s, t, channel]

                cute.arch.griddepcontrol_wait()
                hoisted_row = record_row(args, request)  # tuned: the record slot, read once
                # This CTA's token (partition): q / k window inputs x[partition - 3 + i] (clamped rows unused)
                qk_inputs = cute.make_rmem_tensor((2, 4), BFloat16)
                for i in cutlass.range_constexpr(4):
                    qk_at = partition - 3 + i
                    if cutlass.const_expr(i < 3):
                        if qk_at < 0:
                            qk_at = Int32(0)
                    qk_inputs[0, i] = x[token + qk_at, qk_channel]
                    qk_inputs[1, i] = x[token + qk_at, dim + qk_channel]
                # v window inputs x[v_tok - 3 + i] (i = 3: x[v_tok]; clamped rows are never used)
                v_inputs = cute.make_rmem_tensor(4, BFloat16)
                for i in cutlass.range_constexpr(4):
                    v_at = v_tok - 3 + i
                    if cutlass.const_expr(i < 3):
                        if v_at < 0:
                            v_at = Int32(0)
                    v_inputs[i] = x[token + v_at, 2 * dim + value_channel]
                lane_beta = beta[token + (lane & 7), head]
                cute.arch.griddepcontrol_launch_dependents()

                # q, k of (channel thread, token partition): the reference's window and fma chain from +0
                qk_values = []
                for s in cutlass.range_constexpr(2):
                    qk_acc = Float32(0)
                    for i in cutlass.range_constexpr(4):
                        qk_term = Float32(qk_inputs[s, i])
                        if cutlass.const_expr(i < 3):
                            for w in cutlass.range_constexpr(i, 3):
                                if partition + i == w:
                                    qk_term = Float32(taps[s, w])
                        qk_acc = fma(qk_term, Float32(coeff[s, i]), qk_acc)
                    qk_values.append(self.silu(qk_acc))
                q, k = qk_values
                args[19][hoisted_row, head, partition, thread] = BFloat16(k)
                q_sq = warp_sum(q * q)
                k_sq = warp_sum(k * k)
                if lane == 0:
                    reductions[warp] = q_sq
                    reductions[warp + 4] = k_sq
                # v: this thread's (row, token): the reference's window and fma chain from +0
                v_acc = Float32(0)
                for i in cutlass.range_constexpr(4):
                    v_term = Float32(v_inputs[i])
                    if cutlass.const_expr(i < 3):
                        for w in cutlass.range_constexpr(i, 3):
                            if v_tok + i == w:
                                v_term = Float32(taps[2, w])
                    v_acc = fma(v_term, Float32(coeff[2, i]), v_acc)
                shared_v[v_row + self.rows * v_tok] = self.silu(v_acc)
                lane_beta = self.sigmoid(Float32(lane_beta))
                betas = []
                for t in cutlass.range_constexpr(T):
                    betas.append(cute.arch.shuffle_sync(lane_beta, t))
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                q_norm = (reductions[0] + reductions[2]) + (reductions[1] + reductions[3])
                k_norm = (reductions[4] + reductions[6]) + (reductions[5] + reductions[7])
                q_n = mul_rn(mul_rn(q, reciprocal(sqrt_approx(q_norm + 1.0e-6))), scale)
                k_n = mul_rn(k, reciprocal(sqrt_approx(k_norm + 1.0e-6)))
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_wait()  # peers armed before the first send
                qk_at = 128 * partition + thread
                qk_own = qk_barrier + partition // (T // 2)
                for rank in cutlass.range_constexpr(self.cluster):
                    push_float(shared_q.iterator + qk_at, q_n, qk_own, rank)
                    push_float(shared_k.iterator + qk_at, k_n, qk_own, rank)
                wait(qk_barrier)  # tokens 0..3; tokens 4..7 before token 4's operands

                if rec_role:
                    def operands(t):
                        if cutlass.const_expr(t == T // 2):
                            wait(qk_barrier_b)
                        kr = cute.make_rmem_tensor((4, 4), Float32)
                        for c in cutlass.range_constexpr(4):
                            column = 4 * (c4_gl + 8 * c)
                            k4 = load_f32x4(advance(shared_k.iterator, 128 * t) + column, shared=True)
                            for e in cutlass.range_constexpr(4):
                                kr[c, e] = k4[e]
                        if cutlass.const_expr(t == 0):
                            wait(gate_barrier)
                        decays = []
                        for c in cutlass.range_constexpr(4):
                            column = 4 * (c4_gl + 8 * c)
                            decays.append(load_f32x4(advance(shared_decay.iterator, 128 * t) + column, shared=True))
                        v_at = shared_v.iterator + self.rows * t + c4_row0
                        one = partial(load_words, count=1, shared=True, mutable=True, result_type=Float32,
                                      word_type="f32")
                        values = (one(v_at)[0], one(v_at + 4)[0])
                        # Query chunks are loaded inside update_r2c4, after the state update.
                        return kr, shared_q.iterator + 128 * t, decays, values, betas[t]

                    ready = operands(0)
                    for t in cutlass.range_constexpr(T):
                        current, ready = ready, operands(t + 1) if t + 1 < T else None
                        owner, bar = t % self.cluster, advance(barrier, t // self.cluster)
                        corrections = args[18][hoisted_row, head, t, None]
                        q_partials = self.update_r2c4(hist4, current, (c4_gl, c4_row0), (corrections, value_base))
                        for r in cutlass.range_constexpr(2):
                            # rows 4 r + (0..3) of the warp: each push one contiguous 128-byte span
                            head_row = value_base + c4_row0 + 4 * r
                            lane_slot = c4_gl ^ (head_row & 4)
                            push_float(shared_qp.iterator + (head_row * self.lanes_per_row + lane_slot),
                                       q_partials[r], bar, owner)
                else:  # conv-window writes below follow every CTA's tap reads (both q / k barriers)
                    wait(qk_barrier_b)
                v_window = 2 * dim + value_channel
                conv_page[v_window, 2 + v_tok] = conv_type(v_inputs[3])
                if v_tok == 0:
                    conv_page[v_window, 0] = conv_type(taps[2, 1])
                    conv_page[v_window, 1] = conv_type(taps[2, 2])

                # q / k conv windows: slot 2 + p from CTA p, the carried taps from CTA 0 (all CTAs have
                # read their taps: their q / k arrived before this CTA's q / k barrier completed)
                for s in cutlass.range_constexpr(2):
                    qk_window = s * dim + qk_channel
                    conv_page[qk_window, 2 + partition] = conv_type(qk_inputs[s, 3])
                    if partition == 0:
                        conv_page[qk_window, 0] = conv_type(taps[s, 1])
                        conv_page[qk_window, 1] = conv_type(taps[s, 2])


    @cute.jit
    def store_rows(self, history, state_row, span, lanes, when=None):
        """Store the passes in `span` of the CTA's state rows (`when`: predicated
        on it, without branches)."""
        (start, stop), (group, group_lane) = span, lanes
        for p in cutlass.range_constexpr(start, stop):
            row = p * self.groups + group
            if cutlass.const_expr(when is not None):
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    values = [history[p, j, e] for e in range(4)]
                    pointer = state_row(row % self.rows, column)
                    store_f32x4(pointer, values, when=when & (row < self.rows))
            elif row < self.rows:
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    pointer = state_row(row, column)
                    row_values = [history[p, j, e] for e in range(4)]
                    if cutlass.const_expr(self.evict):
                        store_evict_f32x4(pointer, row_values)
                    else:
                        store_f32x4(pointer, row_values)

    @cute.jit
    def update(self, history, dots, operands, lanes, span, staged, record=(None, 0)):
        """Decay, delta-rule update and query dot of the passes in `span`, whose rows
        `staged` (if given) first supplies from shared memory. `record`: the
        token's corrections [V] (if given) and the CTA's first value row."""
        kr, qr, decays, shared_v, beta = operands
        (group, lane), (start, stop) = lanes, span
        corrections, value_base = record
        if cutlass.const_expr(staged is not None):
            for p in cutlass.range_constexpr(start, stop):
                row = (p * self.groups + group) % self.rows
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (lane + self.lanes_per_row * j)
                    values = load_staged(staged.iterator + (row * 128 + column))
                    for e in cutlass.range_constexpr(4):
                        history[p, j, e] = values[e]
        for p in cutlass.range_constexpr(start, stop):
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(0, 4, 2):
                    lo, hi = mul2((history[p, j, e], history[p, j, e + 1]),
                                  (decays[j][e], decays[j][e + 1]))
                    history[p, j, e], history[p, j, e + 1] = lo, hi
            dots[p] = self.row_dot(history, kr, p)
        for shift in reversed(range(self.lanes_per_row.bit_length() - 1)):
            for p in cutlass.range_constexpr(start, stop):
                dots[p] += cute.arch.shuffle_sync_bfly(dots[p], 1 << shift)
        for p in cutlass.range_constexpr(start, stop):
            safe_row = (p * self.groups + group) % self.rows
            v_new = (shared_v[safe_row] - dots[p]) * beta
            if cutlass.const_expr(corrections is not None):  # noqa: SIM102
                if (lane == 0) & (p * self.groups + group < self.rows):
                    corrections[value_base + safe_row] = v_new
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(0, 4, 2):
                    lo, hi = fma2((kr[j, e], kr[j, e + 1]), (v_new, v_new),
                                  (history[p, j, e], history[p, j, e + 1]))
                    history[p, j, e], history[p, j, e + 1] = lo, hi
            dots[p] = self.row_dot(history, qr, p)  # lane partial: the owner finishes the tree

    @cute.jit
    def update_r2c4(self, hist, operands, lanes, record):
        """One token of the r2c4 recurrence (turn 13): rows row0 and row0 + 4, all four key chunks of key group
        gl. Per row: decay (mul), the key dot's four chunk chains (mul, then three fma), the chunk tree
        (c0 + c2) + (c1 + c3), the butterfly over gl (turn 15: lane xor 16 / 8 / 4, first two levels gathered),
        u = (v - dot) * beta, the update fma(k, u, S) and the query dot's lane partial (c0 + c2) + (c1 + c3):
        Base's per-row instruction sequence, two rows paired in FP32x2 operations (independent per-element
        mul.rn / fma.rn). Returns the two query lane partials."""
        kr, qr, decays, v_pair, beta = operands
        gl, row0 = lanes
        corrections, value_base = record
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                lo, hi = mul2((hist[0, c, e], hist[1, c, e]), (decays[c][e], decays[c][e]))
                hist[0, c, e], hist[1, c, e] = lo, hi
        key_parts = []
        for c in cutlass.range_constexpr(4):
            acc = mul2((hist[0, c, 0], hist[1, c, 0]), (kr[c, 0], kr[c, 0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2((hist[0, c, e], hist[1, c, e]), (kr[c, e], kr[c, e]), acc)
            key_parts.append(acc)
        dots = [(key_parts[0][r] + key_parts[2][r]) + (key_parts[1][r] + key_parts[3][r]) for r in range(2)]
        # Butterfly levels gl ^ 4 and gl ^ 2 from one gather round: (x_g + x_g^4) + (x_g^2 + x_g^6), exactly the
        # butterfly's second level; then gl ^ 1. Key group bit k is lane bit k + 2.
        g4 = [cute.arch.shuffle_sync_bfly(dots[r], 16) for r in range(2)]
        g2 = [cute.arch.shuffle_sync_bfly(dots[r], 8) for r in range(2)]
        g6 = [cute.arch.shuffle_sync_bfly(dots[r], 24) for r in range(2)]
        dots = [(dots[r] + g4[r]) + (g2[r] + g6[r]) for r in range(2)]
        dots = [dots[r] + cute.arch.shuffle_sync_bfly(dots[r], 4) for r in range(2)]
        u_rows = tuple((v_pair[r] - dots[r]) * beta for r in range(2))
        if gl == 0:
            corrections[value_base + row0] = u_rows[0]
            corrections[value_base + row0 + 4] = u_rows[1]
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                lo, hi = fma2((kr[c, e], kr[c, e]), u_rows, (hist[0, c, e], hist[1, c, e]))
                hist[0, c, e], hist[1, c, e] = lo, hi
        query_parts = []
        for c in cutlass.range_constexpr(4):
            q4 = load_f32x4(qr + 4 * (gl + 8 * c), shared=True)
            acc = mul2((hist[0, c, 0], hist[1, c, 0]), (q4[0], q4[0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2((hist[0, c, e], hist[1, c, e]), (q4[e], q4[e]), acc)
            query_parts.append(acc)
        return [(query_parts[0][r] + query_parts[2][r]) + (query_parts[1][r] + query_parts[3][r]) for r in range(2)]

    @cute.jit
    def gate_warp(self, args, shared_decay, barrier, coords, staged_rows):
        """Project one value partition and multicast its decays to every CTA. Modes fix
        the F_B reduction order: 0 = one chain of eight MMAs, 1 = four chains of two,
        2 = sixteen 8-FMA partials summed in a butterfly. Projection math stays IEEE.
        `staged_rows`: shared [copy, lane, 4] words; each lane cp.asyncs its own
        16-byte F_B operands there before the PDL wait and reads them back after it."""
        f_a, a_log, dt_bias, lower_bound, weight = (args[i] for i in (4, 6, 7, 13, 16))
        shared_decay, gate_transpose = shared_decay
        head, token, value_base, lane = coords
        rows, mode = self.rows, self.gate_mode
        request = token // self.tokens
        per: cutlass.Constexpr = max(1, rows // 32)  # decays per lane
        a = triton_exp(a_log[head])  # exp(A_log), a weight: before the wait
        if cutlass.const_expr(mode == 2):
            feature = lane % rows
            row = head * 128 + value_base + feature
            # uint4 weights before the wait, two uint2 activation loads per 8-FMA
            # partial after it; keep that granularity and the low-then-high FMA order.
            wr = [load_weight_bf16x8(at(weight, row, 8 * i)) for i in range(16)]
            dt = dt_bias[row]
            cute.arch.griddepcontrol_wait()
            partial = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                a0 = load_activation_bf16x4(at(f_a, token, 8 * i))
                a1 = load_activation_bf16x4(at(f_a, token, 8 * i + 4))
                av = (*a0, *a1)
                acc = Float32(0)
                for e in cutlass.range_constexpr(4):
                    x0, x1 = unpack_bf16(av[e])
                    w0, w1 = unpack_bf16(wr[i][e])
                    acc = fma(x0, w0, acc)
                    acc = fma(x1, w1, acc)
                partial[i] = acc
            for shift in cutlass.range_constexpr(3, -1, -1):
                for i in cutlass.range_constexpr(1 << shift):
                    partial[i] += partial[i | (1 << shift)]
            raw_g = [Float32(BFloat16(partial[0]))]
            dt = [dt]
        else:
            tiles: cutlass.Constexpr = rows // 16
            chains: cutlass.Constexpr = 4 if mode == 1 else 1
            group, quarter = lane >> 2, lane & 3
            feature = 16 * (quarter >> 1) + group + 8 * (quarter & 1)
            dt = [Float32(0) for _ in range(per)]
            if cutlass.const_expr(self.tokens > 1):  # token column, its features
                token += group % self.tokens
                features = [
                    16 * (i // 2) + group + 8 * (i % 2) for i in range(rows // 8)
                ]
                dt = [dt_bias[head * 128 + value_base + f] for f in features]
            for r in cutlass.range_constexpr(per if self.tokens == 1 else 0):
                if feature + 32 * r < rows:
                    dt[r] = dt_bias[head * 128 + value_base + 32 * r + feature]
            # Two decays per lane load 16 bytes per row: chunk c then covers columns
            # 32 (c // 2) + 8 quarter + 4 (c % 2) + [0, 4) instead of 16 c + 4 quarter.
            wide: cutlass.Constexpr = per >= 2
            wr = cute.make_rmem_tensor((tiles, 8, 4), Uint32)
            if cutlass.const_expr(staged_rows is not None):
                for tile in cutlass.range_constexpr(tiles):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4):
                        col = 32 * chunk + 8 * quarter
                        for half in cutlass.range_constexpr(2):
                            slot = staged_rows[
                                (tile * 4 + chunk) * 2 + half, lane, None
                            ]
                            source = at(weight, row + 8 * half, col)
                            copy_g2s(slot.iterator, source)
                cute.arch.cp_async_commit_group()
            else:
                assert tiles == 1 and not wide
                for chunk in cutlass.range_constexpr(8):  # packed: [head, part, chunk, lane, 4 words]
                    packed_at = (((head * 8 + value_base // 16) * 8 + chunk) * 32 + lane) * 8
                    words = load_words(weight.iterator + packed_at, count=4, cache_policy="",
                                       word_type="u32", mutable=True)
                    for e in cutlass.range_constexpr(4):
                        wr[0, chunk, e] = words[e]
                for tile in cutlass.range_constexpr(0):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4 if wide else 8):
                        if cutlass.const_expr(wide):
                            col = 32 * chunk + 8 * quarter
                            low = load_weight_bf16x8(at(weight, row, col))
                            high = load_weight_bf16x8(at(weight, row + 8, col))
                            self.split_pairs(wr, tile, chunk, low, high)
                        else:
                            col = 16 * chunk + 4 * quarter
                            low = load_bf16x4(at(weight, row, col))
                            high = load_bf16x4(at(weight, row + 8, col))
                            wr[tile, chunk, 0], wr[tile, chunk, 2] = low
                            wr[tile, chunk, 1], wr[tile, chunk, 3] = high
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(wide):
                pairs = [
                    load_activation_bf16x8(at(f_a, token, 32 * c + 8 * quarter))
                    for c in range(4)
                ]
                ar = [pairs[c // 2][2 * (c % 2) : 2 * (c % 2) + 2] for c in range(8)]
            else:
                ar = [
                    load_activation_bf16x4(at(f_a, token, 16 * c + 4 * quarter))
                    for c in range(8)
                ]
            if cutlass.const_expr(staged_rows is not None):
                cute.arch.cp_async_wait_group(0)
                for tile in cutlass.range_constexpr(tiles):
                    for chunk in cutlass.range_constexpr(4):
                        copy = (tile * 4 + chunk) * 2
                        low = smem_words(staged_rows[copy, lane, None].iterator)
                        high = smem_words(staged_rows[copy + 1, lane, None].iterator)
                        self.split_pairs(wr, tile, chunk, low, high)
            acc = zeros((chains, tiles, 4), Float32)
            for chunk in cutlass.range_constexpr(8):
                chain: cutlass.Constexpr = chunk // 2 if mode == 1 else 0
                for tile in cutlass.range_constexpr(tiles):
                    wa = tuple(wr[tile, chunk, e] for e in range(4))
                    mma_into(acc[chain, tile, None], wa, ar[chunk], bf16=True)
            if cutlass.const_expr(self.tokens > 1):
                gates = (a, lower_bound, dt, features)
                targets = (shared_decay, barrier, value_base, gate_transpose)
                key_gate = None
                if cutlass.const_expr(self.record):  # this request's raw gates
                    key_gate = args[19][record_row(args, request), head, None, None]
                return self.multicast(acc, gates, targets, lane, key_gate)
            raw_g = []
            for r in cutlass.range_constexpr(per):
                partial = cute.make_rmem_tensor(chains, Float32)
                for chain in cutlass.range_constexpr(chains):
                    selected = acc[chain, 2 * r, 0]
                    if quarter & 1:
                        selected = acc[chain, 2 * r, 2]
                    if cutlass.const_expr(tiles > 2 * r + 1):  # noqa: SIM102
                        if quarter >> 1:
                            selected = acc[chain, 2 * r + 1, 0]
                            if quarter & 1:
                                selected = acc[chain, 2 * r + 1, 2]
                    partial[chain] = selected
                value = partial[0]
                if cutlass.const_expr(mode == 1):
                    value = Float32(0) + (
                        ((value + partial[1]) + partial[2]) + partial[3]
                    )
                raw_g.append(Float32(BFloat16(value)))

        decay = [self.decay(a, raw_g[r], dt[r], lower_bound) for r in range(per)]
        packets: cutlass.Constexpr = rows // 4
        packet, destination = lane % packets, lane // packets
        values = cute.make_rmem_tensor(4, Float32)
        for e in cutlass.range_constexpr(4):
            source = 4 * packet + e
            if cutlass.const_expr(per == 2):
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                low = cute.arch.shuffle_sync(decay[0], source)
                high = cute.arch.shuffle_sync(decay[1], source)
                values[e] = low
                if packet >= 8:
                    values[e] = high
            elif cutlass.const_expr(per > 2):  # one CTA per head: 128 features
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                shuffled = [cute.arch.shuffle_sync(d, source) for d in decay]
                values[e] = shuffled[0]
                for r in cutlass.range_constexpr(1, per):
                    if packet >> 3 == r:
                        values[e] = shuffled[r]
            else:
                if cutlass.const_expr(mode != 2):
                    source = (source & 7) << 2 | (source >> 4) << 1 | source >> 3 & 1
                values[e] = cute.arch.shuffle_sync(decay[0], source)
        offset = shared_decay.iterator + value_base + 4 * packet
        pointer = cute.make_ptr(
            Float32, offset.llvm_ptr, cute.AddressSpace.smem, assumed_align=16
        )
        words = tuple(float_bits(values[e]) for e in range(4))
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        store_async_dsmem(pointer, words, barrier, destination)

    @cute.jit
    def multicast(self, acc, gates, targets, lane, key_gate=None):
        """Decays (q > 1) of the lane's D fragments (feature rows, token columns 2 quarter + {0, 1}),
        transposed through shared memory [token][16 features], then lane l pushes token l >> 2's features
        4 (l & 3) .. + 3 to every CTA's shared [token, 128] decays as one 16-byte store per rank; with
        `key_gate` [q, 2K] (RecoverSSM), also the raw gates. `gates[0]` is exp(A_log)."""
        (a_exp, lower_bound, dt, features), (shared_decay, barrier, value_base, transpose) = (
            gates,
            targets,
        )
        quarter = lane & 3
        raws = []
        for i in cutlass.range_constexpr(len(features)):
            tile, e = i // 2, (i % 2) * 2
            for column in cutlass.range_constexpr(2):
                value = acc[0, tile, e + column]
                raw_g = Float32(BFloat16(value))
                raws.append(raw_g)
                gate = lower_bound * triton_sigmoid(a_exp * (raw_g + dt[i]))
                token = 2 * quarter + column
                transpose[token * self.rows + features[i]] = triton_exp(gate)
        sync_warp()
        packet = load_f32x4(transpose.iterator + 4 * lane, shared=True)
        pointer = shared_decay.iterator + ((lane >> 2) * 128 + value_base + 4 * (lane & 3))
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        for rank in cutlass.range_constexpr(self.cluster):
            push_float(pointer, tuple(packet[e] for e in range(4)), barrier, rank)
        if cutlass.const_expr(key_gate is not None):
            for i in cutlass.range_constexpr(len(features)):
                for column in cutlass.range_constexpr(2):
                    token = 2 * quarter + column
                    key_gate[token, 128 + value_base + features[i]] = BFloat16(raws[2 * i + column])

    @cute.jit
    def silu(self, value):
        """The convolution's SiLU: x / (1 + exp(-x)), stored BF16."""
        silu = div_full(value, Float32(1) + triton_exp(-value))
        return Float32(BFloat16(silu))

    @cute.jit
    def sigmoid(self, value):
        return triton_sigmoid(value)

    @cute.jit
    def decay(self, a_log, raw_g, dt, lower_bound):
        """exp(lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias)))."""
        gate = lower_bound * triton_sigmoid(triton_exp(a_log) * (raw_g + dt))
        return triton_exp(gate)

    @staticmethod
    def split_pairs(wr, tile, chunk, low, high):
        """16 bytes of rows r and r + 8 hold the A fragments of chunks 2c and 2c + 1."""
        for h in range(2):
            c = 2 * chunk + h
            wr[tile, c, 0], wr[tile, c, 2] = low[2 * h : 2 * h + 2]
            wr[tile, c, 1], wr[tile, c, 3] = high[2 * h : 2 * h + 2]

    @cute.jit
    def setup(self, barrier, gate_barrier, partition, thread, qk_barrier=None):
        """Thread 0 arms the output (leader) and decay barriers; the CTA arrives on the
        cluster barrier peers wait on before their sends."""
        tokens, cluster = self.tokens, self.cluster
        owned = [(barrier, partition == 0, 512)]  # token t's outputs: CTA t % cluster
        if cutlass.const_expr(tokens > 1):
            owned = [
                (barrier + k, partition + k * cluster < tokens, 512 * self.lanes_per_row)
                for k in range(-(-tokens // cluster))
            ]
        qk_a, qk_b = qk_barrier  # mk_qksplit.py: tokens 0..3 / 4..7
        owned.append((qk_a, True, 2 * 512 * (tokens // 2)))
        owned.append((qk_b, True, 2 * 512 * (tokens // 2)))
        for bar, cta, size in (*owned, (gate_barrier, True, 512 * tokens)):
            if cta & (thread == 0):
                cute.arch.mbarrier_init(bar, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bar, size)
                cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

    def pair_slots(self):
        """Slots of the chunk's A and B key products (q^2), in blocks of 32."""
        return -(-(self.tokens**2) // 32) * 32

    def pair(self, t, i, query):
        """Slot of A[t, i] (i < t) or, with `query`, B[t, i] (i <= t)."""
        if query:
            return self.tokens * (self.tokens - 1) // 2 + t * (t + 1) // 2 + i
        return t * (t - 1) // 2 + i

    @cute.jit
    def row_dot(self, history, vector, p):
        partial = cute.make_rmem_tensor(self.chunks, Float32)
        for j in cutlass.range_constexpr(self.chunks):
            row = (history[p, j, e] for e in range(4))
            partial[j] = dot(row, (vector[j, e] for e in range(4)))
        for shift in cutlass.range_constexpr(self.chunks.bit_length() - 2, -1, -1):
            for j in cutlass.range_constexpr(1 << shift):
                partial[j] += partial[j + (1 << shift)]
        return partial[0]

    @cute.jit
    def output_position(self, row: Int32):
        return (row & 7) * 20 + ((row >> 5) << 2) + ((row & 31) >> 3)


class KdaSplitB(KdaSplit):
    PACKED_FB = True  # operand F_B is prepare's packed gate_weights layout
    """KdaSplit's RecoverSSM verify with the record slot read once per launch and the
    query/key convolution windows written by every output owner instead of token 0's
    owner alone: the same values, records and outputs, bit for bit; measured faster
    in A/B (benchmarks: kda8 chain, in_proj -> core -> o_proj)."""

    def __init__(self, heads, batch, gate_mode, has_bias, schedule=(0, 0, 0), tokens=1):
        super().__init__(
            heads, batch, gate_mode, has_bias, schedule, tokens, True, tuned=True
        )


class KdaSplitChunk(KdaSplit):
    """KdaSplit's RecoverSSM verify with the q tokens' delta rule in chunkwise form:
    every token's decayed key and query meet the incoming state rows in one pass, and
    a q x q lower-triangular system per head gives the corrections, so the state
    rows are walked once instead of q times. Same operands, records and outputs
    (rounding differs from the token-by-token order); measured faster in A/B
    (benchmarks: kda8 chain, in_proj -> core -> o_proj)."""

    def __init__(self, heads, batch, gate_mode, has_bias, schedule=(0, 0, 0), tokens=1):
        super().__init__(
            heads,
            batch,
            gate_mode,
            has_bias,
            schedule,
            tokens,
            True,
            chunked=True,
            tuned=True,
        )
