"""IndexerLocalTopk with the exchange (DCP), one 512-thread CTA per row guided by the scorer's group maxima, with
warp-cooperative candidates (select5): the same B' rows (the same keys in the same slots, bit for bit) pushed to
every rank's TopkExchange slot as IndexerLocalTopk.push does (see select4.py for the bound and the contract).

select4 hands each qualifying group to one thread (a 64-byte load, a 32-bit mask, a stash), then lists every
candidate (block scan + a per-thread bit loop with shared atomics) before the threshold and the slots. Here a warp
takes a contiguous run of the qualifying groups (in group order) and a lane takes one key of each:

  1  as select4: thread t holds the maxima of groups 4 t .. 4 t + 3; the largest; their distance histogram; every
     warp finds `low` (the n-th largest maximum; the coarse 11-bit bound past the window; fewer than n groups: 1);
     the groups whose maximum reaches `low`, compacted in order (block scan) into `gl`;
  2  warp w: qualifying groups [w per, (w + 1) per) (per = ceil(qn / 16) <= 32); lane l loads key l of each (one
     2-byte load per group, all issued first) and counts the keys >= low in a 256-value window [low, low + 255]
     (the top bin open-ended);
  3  every warp: the threshold v where the window's counts from the top reach n (else the 11-bit + 5-bit digits of
     the keys >= low); per group, ballots of the keys above v and at v: per-warp totals, one exclusive scan over
     the 16 warps, then each key's slot from the ballots (popc below the lane).

Key order is (warp, group, lane) order, so the slots are select4's. More than 512 qualifying groups (massive ties):
select4's whole-row path. Every path is exact: the keys and slots do not depend on the bound or the window."""
import os

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm

from . import stamp
from . import reserve as RS
from .indexer import load_u16, low_digit, order16, shared_add
from .select2 import shared_max, window_bin
from .select4 import (
    BINS, GMAX, GPT, GROUP, F1, LOW, SC_G, SC_T1, SC_T2, SCANS, STAGED, T, W, WINDOW,
    LocalSelect4, block_excl, ldg_u32_if, topdown, warp_window,
)
from .topk_exchange import ll_push, redux_u32

QCAP = 512  # qualifying groups on the fast path
PERW = QCAP // W  # groups per warp (at most)
MARK = os.environ.get("DSA_MARK", "") == "select5"  # diagnostic clock marks (CTA 0, thread 0)
TRIGGER = os.environ.get("DSA_SELECT_TRIGGER", "wait")  # the merge's launch: "wait" (after the PDL wait) / "late"


@asm(Uint32)
def ldg_u16_if(pointer, when):
    """2 bytes at `pointer` when `when` != 0, else 0 (L2: written by the previous kernel)."""
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.u16 $0, [$1]; }"
    return code, "=r,l,r", (pointer, Int32(when))


@asm(Uint32, pure=True)
def lanemask_lt_u32():
    return "mov.u32 $0, %lanemask_lt;", "=r", ()


@cute.jit
def ballot(pred) -> Uint32:
    return recast_val(cute.arch.vote_ballot_sync(pred), Uint32)


@cute.jit
def popc(x) -> Uint32:
    return Uint32(cute.arch.popc(x))


class LocalSelect5(LocalSelect4):
    """`rows` rows of `pitch` BF16 logits and their group maxima (`gmax`, uint16 [rows, pitch / 32]), their local
    top-`n` -> every rank's exchange slot (`exchange` ranks)."""

    @cute.jit
    def __call__(self, logits, gmax, row_ends, peers, epoch, xrank, xrows, s):
        self.kernel(logits, gmax, row_ends, peers, epoch, xrank, xrows).launch(
            grid=(self.rows, 1, 1), block=(T, 1, 1), stream=s, use_pdl=True, min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, logits, gmax, row_ends, peers, epoch, xrank, xrows):
        N = self.n
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = cutlass.utils.SmemAllocator()
        gl = smem.allocate_tensor(Uint32, cute.make_layout(QCAP), 16)  # the qualifying groups, in order
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        tmh = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        win = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        low32 = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SCANS * W), 16)
        wt = smem.allocate_tensor(Uint32, cute.make_layout(W), 16)  # per-warp (above << 16 | ties) totals
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        staged = smem.allocate_tensor(Uint32, cute.make_layout(STAGED), 16)
        if tid == 0:
            stamp.lo(16)
        for b in cutlass.range_constexpr(BINS // T):
            hist[b * T + tid] = Uint32(0)
        if tid < WINDOW:
            tmh[tid] = Uint32(0)
            win[tid] = Uint32(0)
        if tid < 32:
            low32[tid] = Uint32(0)
        if tid < 16:
            info[tid] = Int32(0)
        if tid < STAGED:
            staged[tid] = Uint32(0)
        length = row_ends[row]
        address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        gaddress = gmax.iterator.toint() + Int64(row) * Int64(self.pitch // GROUP * 2)
        # The push's destinations and the call's epoch (static during the step): loaded before the PDL wait.
        pairs = self.pairs
        pushes = (self.exchange * pairs + T - 1) // T
        dsts = []
        for it in cutlass.range_constexpr(pushes):
            i = tid + Int32(it * T)
            dst_p = Int64(0)
            if i < Int32(self.exchange * pairs):
                dst_p = peers[i // pairs]
            dsts.append(dst_p)
        ep = epoch[row] + Int32(1)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.reset_counter):
            RS.reset(logits, tid, row)
        mk = (tid == 0) & (row == Int32(0))
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(0)
        if tid == 0:
            stamp.lo(17)
            stamp.hi(18)
        if cutlass.const_expr(TRIGGER == "wait"):
            cute.arch.griddepcontrol_launch_dependents()
        if length <= N:
            # Every key, in key order (zero words past the count).
            if tid < length:
                key = order16(load_u16(address + Int64(tid) * 2))
                staged[tid] = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(tid & 0xFFFF))
        else:
            # (select4's whole-row path reads hist, low32, scan, info, staged of this tuple)
            sm = gl, gl, gl, hist, tmh, win, low32, scan, info, staged
            self.select5(address, gaddress, length, tid, warp, lane, mk, sm, wt)
        cute.arch.sync_threads()
        if cutlass.const_expr(TRIGGER == "late"):
            cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            stamp.hi(21)
        # The push (IndexerLocalTopk.push): pair c of destination p, i = p * pairs + c.
        tag = Uint32(ep)
        part = Int64(ep & Int32(1))
        slot_x = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows)
        for it in cutlass.range_constexpr(pushes):
            i = tid + Int32(it * T)
            if i < Int32(self.exchange * pairs):
                p = i // pairs
                c = i - p * pairs
                w0 = staged[2 * c]
                w1 = staged[2 * c + 1]
                dst = dsts[it] + ((slot_x + Int64(row)) * Int64(pairs) + Int64(c)) * 16
                ll_push(dst, w0, w1, tag)
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(1)
        if tid == 0:
            stamp.hi(23)

    @cute.jit
    def select5(self, address, gaddress, length, tid, warp, lane, mk, sm, wt):
        N = self.n
        _a, _b, gl, hist, tmh, win, low32, scan, info, staged = sm
        groups = (length + Int32(GROUP - 1)) // Int32(GROUP)
        # 1: thread t's group maxima (groups 4 t .. 4 t + 3), the largest, the distance histogram, the bound.
        g0 = tid * Int32(GPT)
        wa = ldg_u32_if(gaddress + Int64(g0) * 2, Int32(g0 < groups))
        wb = ldg_u32_if(gaddress + Int64(g0 + 2) * 2, Int32(g0 + 2 < groups))
        gv = []
        for j in cutlass.range_constexpr(GPT):
            w = wa if j < 2 else wb
            g = (w >> Uint32(16 * (j % 2))) & Uint32(0xFFFF)
            gk = Uint32(0)
            if g0 + Int32(j) < groups:
                gk = g
            gv.append(gk)
        tmax = cutlass.max(cutlass.max(gv[0], gv[1]), cutlass.max(gv[2], gv[3]))
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(2, tmax)
        wmax = redux_u32(tmax, "max")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
        cute.arch.sync_threads()
        gm = Uint32(info[GMAX])
        for j in cutlass.range_constexpr(GPT):
            if gv[j] != Uint32(0) and gm - gv[j] < Uint32(WINDOW - 1):
                shared_add(tmh.iterator + (gm - gv[j]), 1)
        cute.arch.sync_threads()
        found, b, _a2 = warp_window(tmh, Uint32(N), lane)  # every warp (no barrier)
        low = Uint32(1)  # fewer than n groups: every key
        if groups >= Int32(N):
            low = Uint32(0)
            if found != Int32(0) and b < Int32(WINDOW - 1):
                low = gm - Uint32(b)
        if low == Uint32(0):
            # The n-th group maximum lies past the window: the 11-bit digits of the maxima (a coarser bound).
            for j in cutlass.range_constexpr(GPT):
                if gv[j] != Uint32(0):
                    shared_add(hist.iterator + (gv[j] >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, LOW, scan, SC_T1, tid, warp, lane)
            low = cutlass.max(Uint32(info[LOW]) << Uint32(5), Uint32(1))
            for bb in cutlass.range_constexpr(BINS // T):
                hist[bb * T + tid] = Uint32(0)
            cute.arch.sync_threads()
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(3, low)
        if tid == 0:
            stamp.hi(19)
        # The qualifying groups (maxima >= low), compacted in order.
        qc = Uint32(0)
        for j in cutlass.range_constexpr(GPT):
            if gv[j] >= low:
                qc += Uint32(1)
        gfirst, qn = block_excl(qc, scan, SC_G, warp, lane)
        if qn > Uint32(QCAP):
            self.slow(address, length, tid, warp, lane, sm)
        else:
            gs = gfirst
            for j in cutlass.range_constexpr(GPT):
                if gv[j] >= low:
                    gl[Int32(gs)] = Uint32(g0 + Int32(j))
                    gs += Uint32(1)
            cute.arch.sync_threads()
            # 2: warp w: qualifying groups [i0, i0 + cnt), lane l: key l of each (all loads issued first).
            per = (Int32(qn) + Int32(W - 1)) // Int32(W)
            i0 = warp * per
            cnt = cutlass.max(cutlass.min(per, Int32(qn) - i0), Int32(0))
            raw = []
            okm = []
            for j in cutlass.range_constexpr(PERW):
                gj = Int32(0)
                if Int32(j) < cnt:
                    gj = Int32(gl[i0 + Int32(j)])
                index = gj * Int32(GROUP) + lane
                ok = (Int32(j) < cnt) & (index < length)
                raw.append(ldg_u16_if(address + Int64(index) * 2, Int32(ok)))
                m = Uint32(0)
                if ok:
                    m = Uint32(0xFFFF)
                okm.append(m)
            # (a key past the row's end or of no group: 0, not order16(0) = 0x8000)
            keys = [order16(raw[j]) & okm[j] for j in range(PERW)]
            if cutlass.const_expr(MARK):
                if mk:
                    stamp.mark_after(4, keys[0])
            for j in cutlass.range_constexpr(PERW):
                if Int32(j) < cnt:
                    if keys[j] >= low:
                        shared_add(win.iterator + window_bin(keys[j], low), 1)
            cute.arch.sync_threads()
            if cutlass.const_expr(MARK):
                if mk:
                    stamp.mark(5)
            if tid == 0:
                stamp.hi(20)
            self.final5(keys, cnt, i0, low, length, tid, warp, lane, mk, sm, wt)

    @cute.jit
    def final5(self, keys, cnt, i0, low, length, tid, warp, lane, mk, sm, wt):
        """The threshold and the slots from each warp's keys (`keys[j]`: key `lane` of qualifying group i0 + j)."""
        N = self.n
        _a, _b, gl, hist, tmh, win, low32, scan, info, staged = sm
        found, b, fa = warp_window(win, Uint32(N), lane)  # every warp
        v = Uint32(0)
        above = Uint32(0)
        if found != Int32(0) and b > Int32(0):
            v = low + Uint32(WINDOW - 1 - b)
            above = fa
        else:
            # The threshold among the open bin's candidates: the 11-bit + 5-bit digits of every key >= low.
            for j in cutlass.range_constexpr(PERW):
                if Int32(j) < cnt:
                    if keys[j] >= low:
                        shared_add(hist.iterator + (keys[j] >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, F1, scan, SC_T2, tid, warp, lane)
            b1 = Uint32(info[F1])
            above1 = Uint32(info[F1 + 1])
            for j in cutlass.range_constexpr(PERW):
                if Int32(j) < cnt:
                    if keys[j] >= low and (keys[j] >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (keys[j] & Uint32(31)), 1)
            cute.arch.sync_threads()
            digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)  # every warp
            v = (b1 << Uint32(5)) | digit
            above = above1 + above2
        need_t = Uint32(N) - above
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(6, v)
        # Per-warp counts of the keys above v and at v (v >= low >= 1: unloaded keys, 0, never count).
        a = Uint32(0)
        t = Uint32(0)
        for j in cutlass.range_constexpr(PERW):
            if Int32(j) < cnt:
                a += popc(ballot(keys[j] > v))
                t += popc(ballot(keys[j] == v))
        if lane == 0:
            wt[warp] = (a << Uint32(16)) | t
        cute.arch.sync_threads()
        x = Uint32(0)
        if lane < Int32(W):
            x = wt[lane]
        before = Uint32(0)
        if lane < warp:
            before = x
        prior = cute.arch.warp_redux_sync(before, "add")
        pa = prior >> Uint32(16)
        pt = prior & Uint32(0xFFFF)
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(7, prior)
        lt = lanemask_lt_u32()
        for j in cutlass.range_constexpr(PERW):
            if Int32(j) < cnt:
                k = keys[j]
                am = ballot(k > v)
                tm = ballot(k == v)
                index = Int32(gl[i0 + Int32(j)]) * Int32(GROUP) + lane
                word = (k << Uint32(16)) | (Uint32(0xFFFF) - Uint32(index & Int32(0xFFFF)))
                if k > v:
                    staged[Int32(pa + popc(am & lt))] = word
                if k == v:
                    r = pt + popc(tm & lt)
                    if r < need_t:
                        staged[Int32(above + r)] = word
                pa += popc(am)
                pt += popc(tm)
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(12)
