"""SPLITFIN: the TP16 B8 finalize as its own small PDL kernel (`ExpertsFinal`).

Why: the MoE tail (FastTail7) is 7 clusters x 16 CTAs with 116 KB SMEM each. It has no dependency wait (it Lamport-
polls the latent mailbox), and the experts release their dependents early, so it lands as soon as 16 SMs of a GPC are
free. With the finalize inside the experts kernel, the finalize CTAs (213 KB SMEM each, spread over every GPC) hold
their SMs until the last line is published, so the tail lands only after it (bench: tail start - experts end ~0.03 us)
and then still spends ~1 us loading its 3.5 MB weight tiles and re-arming. Here the experts kernel only stages its FC2
rows and exits; this kernel's CTAs are small (no SMEM, 256 threads) and co-reside with anything, so the tail's
clusters can land as soon as the experts' CTAs exit.

Same arithmetic as the experts kernel's `final_line` (16 staged BF16 words per lane, the slot-ordered FP32 FMAs with
the routing weights, `pack_pair(..., "latent")`, one 16-byte multicast per 8 columns, re-arm): bit-identical."""
import os

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import STEP_CAP
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    bf16,
    bits_float,
    fma,
    launch,
    load_words,
    multicast_words,
    pack_pair,
    store_words,
    thread,
    view,
)

shuffle = cute.arch.shuffle_sync

# FIN_WAIT: 1 = griddepcontrol.wait (the experts kernel has completed; the staged rows are all there) before polling.
# 0 = no wait: poll the staged rows' sentinel right away (the experts kernel's release follows its own dependency
# wait, so the routing weights are already final), with FIN_SLEEP ns between rounds.
FIN_WAIT = os.environ.get("KDA_FIN_WAIT", "0") == "1"
FIN_SLEEP = int(os.environ.get("KDA_FIN_SLEEP", "0"))
# FIN_REL: 1 = release the tail at entry; 0 = after the line is published (the tail then lands after this kernel).
FIN_REL = os.environ.get("KDA_FIN_REL", "1") == "1"
FIN_WARPS = int(os.environ.get("KDA_FIN_WARPS", "8"))
# STAMP (debug, shared with moe_experts.KDA_STAMP): globaltimer at entry (slot 100), %smid (101), each warp's end
# (102 + warp) in row `cta` of the experts' stamp region (ws_stamp, [160, 128] u64).
STAMP = os.environ.get("KDA_STAMP", "0") == "1"


@asm(Uint32)
def _poll_word(pointer, keep, old):
    """`old` if `keep` != 0, else a volatile load of the word at `pointer` (predicated, no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; mov.b32 $0,$3; @!p ld.volatile.global.u32 $0,[$1]; }"
    return code, "=r,l,r,r,~{memory}", (pointer, Uint32(keep), Uint32(old))


@asm(Uint32)
def _redux_and(value):
    return "redux.sync.and.b32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _smid():
    return "mov.u32 $0,%smid;", "=r", ()


@asm()
def _stamp_at(pointer):
    code = "{ .reg .u64 t; mov.u64 t,%globaltimer; st.global.u64 [$0],t; }"
    return code, "l,~{memory}", (pointer,)


@asm()
def _store64(pointer, value):
    return "st.global.u64 [$0],$1;", "l,l,~{memory}", (pointer, value)


@asm()
def _sleep(ns: int):
    return f"nanosleep.u32 {ns};", "~{memory}", ()


class ExpertsFinal:
    def __init__(self, tp, capacity, batch, ws_stage, warps=FIN_WARPS, wait=FIN_WAIT, sleep=FIN_SLEEP,
                 release=FIN_REL, ws_stamp=0):
        self.tp, self.capacity, self.batch, self.ws_stage, self.ws_stamp = tp, capacity, batch, ws_stage, ws_stamp
        self.warps, self.wait, self.sleep, self.release = warps, wait, sleep, release
        self.lines = batch * 56
        self.grid = (self.lines + warps - 1) // warps

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 32 * self.warps)

    @cute.kernel
    def kernel(self, args):
        workspace, weights, mc, parity, rank = args
        _, warp, lane, cta = thread()
        stamps = workspace.iterator + self.ws_stamp + Int64(cta) * 1024
        if cutlass.const_expr(STAMP):
            if (warp == 0) & (lane == 0):
                _stamp_at(stamps + 800)
                _store64(stamps + 808, Int64(_smid()))
        if cutlass.const_expr(self.release):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.wait):
            cute.arch.griddepcontrol_wait()
        line = cta * self.warps + warp
        if line < self.lines:
            token, column = line // 56, line % 56 * 64
            base = workspace.iterator + self.ws_stage + (Int64(token) * 16 * 1792 + column // 2) * 4
            source = base + lane * 4
            gain_words = view(weights.iterator, 0, Uint32, self.capacity * 8)
            g_lo = load_words(gain_words.iterator + token * 8, count=4, mutable=True)
            g_hi = load_words(gain_words.iterator + token * 8 + 4, count=4, mutable=True)
            gains = cute.make_rmem_tensor(16, Float32)
            for slot in cutlass.range_constexpr(16):
                g_word = (g_lo if slot < 8 else g_hi)[slot // 2 % 4]
                gains[slot] = bits_float(g_word << 16 if slot % 2 == 0 else g_word & Uint32(4294901760))
            words = cute.make_rmem_tensor(16, Uint32)
            words.fill(Uint32(0))
            done = Uint32(0)
            while done != Uint32(65535):
                for slot in cutlass.range_constexpr(16):
                    words[slot] = _poll_word(source + slot * 7168, (done >> slot) & Uint32(1), words[slot])
                mask = Uint32(0)
                for slot in cutlass.range_constexpr(16):
                    mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
                done = _redux_and(mask)
                if cutlass.const_expr(self.sleep > 0):
                    if done != Uint32(65535):
                        _sleep(self.sleep)
            low, high = Float32(0), Float32(0)
            for slot in cutlass.range_constexpr(16):
                low = fma(bf16(words[slot]), gains[slot], low)
                high = fma(bf16(words[slot], True), gains[slot], high)
            word = pack_pair(low, high, policy="latent")
            packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
            if lane < 8:
                offset = (parity * self.tp + rank) * STEP_CAP + token
                offset = offset * 3584 + column + 8 * lane
                multicast_words(mc + Int64(offset) * 2, packed)
            for i in cutlass.range_constexpr(4):
                rearm = base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16  # slot rows 7168 B apart
                store_words(rearm, (Uint32(4294967295),) * 4)
        if cutlass.const_expr(STAMP):
            if lane == 0:
                _stamp_at(stamps + 816 + warp * 8)
        if cutlass.const_expr(not self.release):
            cute.arch.griddepcontrol_launch_dependents()
