"""IndexerLocalTopk with the exchange (DCP), as a cluster of C = 8 small CTAs per row (select3): the same B' rows
(the same keys in the same slots, bit for bit) pushed to every rank's TopkExchange slot as IndexerLocalTopk.push
does. The row's keys are the order-preserving 16-bit keys of its BF16 logits (indexer.vector_keys); its local top-n
are the n largest under (key desc, index asc), in slot order: the keys above the threshold v in index order, then
the ties at v (the lowest indices first). A row of at most n keys takes all of them.

The scorer (IndexerScore, group_max) also writes, per row, the largest key of every 32 keys (0 past the row's end):
the "group maxima". The n-th largest group maximum is a lower bound `low` of the row's n-th key (n groups each hold
a key at least that large), and only keys >= low can be selected. Every CTA of the row's cluster:

  1  loads the row's group maxima and its chunk (1/C of the row, 8-key vectors, thread order = key order);
  2  computes `low` (the same in every CTA): the group maxima by their distance below the largest (256 exact bins,
     the last open-ended, not counted); the bin where the counts from the top reach n gives low; past the window:
     the 11-bit digits of the maxima (a coarser bound); fewer than n groups: low = 1 (every key);
  3  counts its keys >= low (block scan, in key order), lists them (index << 16 | key) and sends the list and its
     length into CTA 0's region for it (st.async into DSMEM, on CTA 0's mbarrier: each CTA's thread 0 adds its
     bytes with a remote arrive.expect_tx).

CTA 0 then has every candidate, chunk by chunk in key order (warp w: chunk w): their values counted in a 256-value
window [low, low + 255] (the top bin open-ended), the threshold v where the counts summed from the top reach n
(else the 11-bit + 5-bit digits of the candidates), per candidate above v / a tie: one block scan -> its slot. It
sends the staged B' words to the other CTAs (st.async), and every CTA pushes them to two of the 16 ranks.

A chunk with more than CAP candidates: CTA 0 selects the whole row from the logits (three passes, the 11-bit +
5-bit digits, then the slots in key order). Every path is exact: the selected keys and slots do not depend on the
bound, the window or the chunking."""
import os

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm, smem_words

from . import stamp
from .indexer import ldg_v4_if, load_u16, low_digit, max_u16x2, order16, shared_add, warp_inclusive
from .select2 import pair_keys, shared_max, window_bin
from .topk_exchange import ll_push, redux_u32

C = 8  # CTAs per row (the cluster)
T = 256  # threads per CTA
W = T // 32  # warps (one per chunk in CTA 0's final select)
WINDOW = 256
BINS = 2048
CAP = 1024  # candidates of a chunk CTA 0 holds
GROUP = 32  # keys per group maximum (the scorer's)
VMAX = 4  # 8-key vectors per thread: chunks up to T * VMAX * 8 = 8192 keys, rows up to C times that
GV = 8  # group maxima per thread (one 16-byte vector): up to T * 8 = 2048 groups (65536 keys)
STAGED = 200  # staged words: n = 192 keys, n / 32 = 6 bit planes, padded to 16 bytes
MARK = os.environ.get("DSA_MARK", "") == "select3"  # diagnostic clock marks (row 0's CTA 0, thread 0)
MINB = int(os.environ.get("DSA_SELECT3_MINB", "4"))  # 4: 64 registers (a scorer CTA fits beside it)
# info words
GMAX, F1, LOW = 0, 2, 6  # (topdown writes slot and slot + 1)
# scan buffers (one per block scan: no second barrier to protect a reused one)
SC_FILTER, SC_FINAL, SC_SLOW, SC_TOP1, SC_TOP2, SC_TOP3 = range(6)
SCANS = 6


@asm()
def remote_expect_tx(bar, rank, nbytes):
    """Arrive on cluster CTA `rank`'s mbarrier at `bar` (this CTA's offset), adding `nbytes` to its tx-count."""
    code = ("{ .reg .b32 a; mapa.shared::cluster.u32 a, $0, $1; "
            "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [a], $2; }")
    return code, "r,r,r,~{memory}", (bar, Int32(rank), Int32(nbytes))


@asm()
def st_async_u32(dst, bar, rank, value):
    """st.async of one word into cluster CTA `rank`'s shared memory (complete_tx on its mbarrier `bar`)."""
    code = ("{ .reg .b32 a, b; mapa.shared::cluster.u32 a, $0, $2; mapa.shared::cluster.u32 b, $1, $2; "
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [a], $3, [b]; }")
    return code, "r,r,r,r,~{memory}", (dst, bar, Int32(rank), Uint32(value))


@asm()
def st_async_v4(dst, bar, rank, w0, w1, w2, w3):
    """st.async of 16 bytes into cluster CTA `rank`'s shared memory (complete_tx on its mbarrier `bar`)."""
    code = ("{ .reg .b32 a, b; mapa.shared::cluster.u32 a, $0, $2; mapa.shared::cluster.u32 b, $1, $2; "
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [a], {$3, $4, $5, $6}, [b]; }")
    words = tuple(Uint32(w) for w in (w0, w1, w2, w3))
    return code, "r,r,r,r,r,r,r,~{memory}", (dst, bar, Int32(rank), *words)


@asm(Uint32)
def mbar_done_cluster(pointer, phase):
    """1 once this CTA's mbarrier at `pointer` completed phase `phase` (acquire at cluster scope: the st.async
    data of the other CTAs is visible)."""
    code = ("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2; "
            "selp.u32 $0, 1, 0, p; }")
    return code, "=r,r,r,~{memory}", (pointer, Int32(phase))


@cute.jit
def wait_cluster(pointer, phase):
    done = mbar_done_cluster(pointer, phase)
    while done == Uint32(0):
        done = mbar_done_cluster(pointer, phase)


@cute.jit
def warp_window(counts, need, lane):
    """One warp over 256 top-down bins (bin 0 the highest): lane l sums bins 8 l .. 8 l + 7; (found, the bin
    where the counts summed from bin 0 reach `need`, the count before it). (select2.LocalSelect.warp_window)"""
    first = Int32(8) * lane
    ca = smem_words(counts.iterator + first)
    cb = smem_words(counts.iterator + (first + Int32(4)))
    c8 = (ca[0], ca[1], ca[2], ca[3], cb[0], cb[1], cb[2], cb[3])
    s8 = (ca[0] + ca[1]) + (ca[2] + ca[3]) + ((cb[0] + cb[1]) + (cb[2] + cb[3]))
    incl = warp_inclusive(s8, lane)
    run = incl - s8
    hits = recast_val(cute.arch.vote_ballot_sync(run < need and run + s8 >= need), Uint32)
    found = Int32(0)
    fb = Int32(0)
    fa = Uint32(0)
    if hits != Uint32(0):
        hl = recast_val(cute.arch.popc((hits & (Uint32(0) - hits)) - Uint32(1)), Int32)
        got = Int32(0)
        for qq in cutlass.range_constexpr(8):
            if got == Int32(0) and run + c8[qq] >= need:
                fb = first + Int32(qq)
                fa = run
                got = Int32(1)
            run += c8[qq]
        fb = cute.arch.shuffle_sync(fb, hl)
        fa = cute.arch.shuffle_sync(fa, hl)
        found = Int32(1)
    return found, fb, fa


@cute.jit
def block_excl(value: Uint32, scan, which: cutlass.Constexpr[int], warp, lane):
    """(exclusive prefix over the CTA's threads in order, total); one barrier (scan words `which` * W .. are used
    once per launch)."""
    inclusive = warp_inclusive(value, lane)
    if lane == 31:
        scan[which * W + warp] = inclusive
    cute.arch.sync_threads()
    x = Uint32(0)
    if lane < W:
        x = scan[which * W + lane]
    before = Uint32(0)
    if lane < warp:
        before = x
    return (cute.arch.warp_redux_sync(before, "add") + inclusive - value,
            cute.arch.warp_redux_sync(x, "add"))


@cute.jit
def topdown(counts, need, info, slot: cutlass.Constexpr[int], scan, which: cutlass.Constexpr[int], tid, warp,
            lane):
    """Over BINS bins: info[slot] = the bin where the counts summed from the top bin down reach `need`,
    info[slot + 1] = the count above it (unchanged when they never do); synchronized after."""
    per = BINS // T
    top = Int32(BINS - 1) - Int32(per) * tid
    mine = Uint32(0)
    for i in cutlass.range_constexpr(per):
        mine += counts[top - i]
    prior, _total = block_excl(mine, scan, which, warp, lane)
    if prior < need and prior + mine >= need:
        running = prior
        found = Int32(0)
        for i in cutlass.range_constexpr(per):
            count = counts[top - i]
            if found == 0 and running + count >= need:
                info[slot] = top - i
                info[slot + 1] = Int32(running)
                found = Int32(1)
            running += count
    cute.arch.sync_threads()


class LocalSelect3:
    """`rows` rows of `pitch` BF16 logits (the scorer's DeepGEMM layout) and their group maxima (`gmax`, uint16
    [rows, pitch / 32]), their local top-`n` -> every rank's exchange slot (`exchange` ranks)."""

    def __init__(self, rows: int, n: int, pitch: int, exchange: int):
        assert pitch <= C * T * VMAX * 8 and pitch <= GV * T * GROUP and pitch % GROUP == 0
        assert n % 32 == 0 and n <= T and n + n // 32 <= STAGED and exchange == 2 * C
        self.rows, self.n, self.pitch, self.exchange = rows, n, pitch, exchange
        self.words = n + n // 32
        self.pairs = (self.words + 1) // 2
        assert 2 * self.pairs <= T

    @cute.jit
    def __call__(self, logits, gmax, row_ends, peers, epoch, xrank, xrows, s):
        self.kernel(logits, gmax, row_ends, peers, epoch, xrank, xrows).launch(
            grid=(self.rows * C, 1, 1), block=(T, 1, 1), cluster=(C, 1, 1), stream=s, use_pdl=True,
            min_blocks_per_mp=MINB,
        )

    @cute.kernel
    def kernel(self, logits, gmax, row_ends, peers, epoch, xrank, xrows):
        N = self.n
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid // C
        crank = bid % C  # this CTA's rank in the row's cluster (CTA 0 selects)
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        # Shared memory (the same layout in every CTA: the DSMEM offsets).
        smem = cutlass.utils.SmemAllocator()
        bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2), 16)
        hdr = smem.allocate_tensor(Uint32, cute.make_layout(C), 16)
        staged = smem.allocate_tensor(Uint32, cute.make_layout(STAGED), 16)
        cand = smem.allocate_tensor(Uint32, cute.make_layout(C * CAP), 16)
        lst = smem.allocate_tensor(Uint32, cute.make_layout(CAP), 16)
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        tmh = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        win = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        low32 = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SCANS * W), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        bar_cand = bars.iterator  # CTA 0: every chunk's list (C arrivals + their bytes)
        bar_staged = bars.iterator + 1  # CTA > 0: CTA 0's staged words
        if tid == 0:
            stamp.lo(16)
            cute.arch.mbarrier_init(bar_cand, C)
            cute.arch.mbarrier_init(bar_staged, 1)
            cute.arch.mbarrier_init_fence()
            if crank != 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_staged, STAGED * 4)
        for b in cutlass.range_constexpr(BINS // T):
            hist[b * T + tid] = Uint32(0)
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
        # The push's destinations (this CTA: ranks 2 crank, 2 crank + 1) and the call's epoch, before the PDL wait.
        pairs = self.pairs
        dst_p = Int64(0)
        if tid < 2 * pairs:
            dst_p = peers[Int32(2) * crank + tid // pairs]
        ep = epoch[row] + Int32(1)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()  # this CTA's barriers are initialized
        cute.arch.griddepcontrol_wait()
        mk = (tid == 0) & (bid == Int32(0))
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(0)
        if tid == 0:
            stamp.lo(17)
            stamp.hi(18)
        cute.arch.griddepcontrol_launch_dependents()
        if length <= N:
            if crank == 0:
                # Every key, in key order (zero words past the count).
                if tid < length:
                    key = order16(load_u16(address + Int64(tid) * 2))
                    staged[tid] = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(tid & 0xFFFF))
                cute.arch.sync_threads()
            cute.arch.cluster_wait()  # (every CTA's barriers are initialized; once per thread on every path)
        else:
            self.select(address, gaddress, length, crank, tid, warp, lane,
                        (bar_cand, hdr, staged, cand, lst, hist, tmh, win, low32, scan, info))
        if crank == 0:
            if tid == 0:
                stamp.hi(21)
            # The staged words to the other CTAs (16-byte st.async; each expects STAGED * 4 bytes).
            chunks = STAGED // 4
            for it in cutlass.range_constexpr(((C - 1) * chunks + T - 1) // T):
                i = tid + Int32(it * T)
                if i < Int32((C - 1) * chunks):
                    peer = Int32(1) + i // Int32(chunks)
                    q = i % Int32(chunks)
                    w = smem_words(staged.iterator + q * Int32(4))
                    st_async_v4(staged.iterator + q * Int32(4), bar_staged, peer, w[0], w[1], w[2], w[3])
            if cutlass.const_expr(MARK):
                if mk:
                    stamp.mark(15)
        else:
            wait_cluster(bar_staged, 0)
        # The push (IndexerLocalTopk.push): pair c of destination 2 crank + p.
        if tid < 2 * pairs:
            tag = Uint32(ep)
            part = Int64(ep & Int32(1))
            slot_x = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows)
            c = tid % pairs
            w0 = staged[2 * c]
            w1 = staged[2 * c + 1]
            dst = dst_p + ((slot_x + Int64(row)) * Int64(pairs) + Int64(c)) * 16
            ll_push(dst, w0, w1, tag)
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(1)
        if tid == 0:
            stamp.hi(23)

    @cute.jit
    def select(self, address, gaddress, length, crank, tid, warp, lane, sm):
        N = self.n
        bar_cand, hdr, staged, cand, lst, hist, tmh, win, low32, scan, info = sm
        groups = (length + Int32(GROUP - 1)) // Int32(GROUP)
        vectors = (length + 7) // 8
        cv = (vectors + Int32(C - 1)) // Int32(C)  # vectors per chunk
        c0 = cutlass.min(crank * cv, vectors)
        c1 = cutlass.min(c0 + cv, vectors)
        per = (cv + Int32(T - 1)) // Int32(T)
        v0 = cutlass.min(c0 + tid * per, c1)
        v1 = cutlass.min(v0 + per, c1)
        limit = cutlass.min(length, v1 * Int32(8))  # this thread's keys: [8 v0, limit)
        # 1: the row's group maxima (thread t: groups 8 t .. 8 t + 7) and this thread's vectors, all issued first.
        gw = ldg_v4_if(gaddress + Int64(tid) * 16, Int32(tid * Int32(GV) < groups))
        loaded = [ldg_v4_if(address + Int64(v0 + i) * 16, Int32(v0 + i < v1)) for i in range(VMAX)]
        gk = []
        for q in cutlass.range_constexpr(GV // 2):
            keep = Uint32(0)
            if tid * Int32(GV) + Int32(2 * q) < groups:
                keep = Uint32(0xFFFF)
            if tid * Int32(GV) + Int32(2 * q + 1) < groups:
                keep = keep | Uint32(0xFFFF0000)
            gk.append(gw[q] & keep)
        m2 = max_u16x2(max_u16x2(gk[0], gk[1]), max_u16x2(gk[2], gk[3]))
        tmax = cutlass.max(m2 & Uint32(0xFFFF), m2 >> Uint32(16))
        mk = (tid == 0) & (cute.arch.block_idx()[0] == Int32(0))
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(2, tmax + loaded[0][0] + loaded[VMAX - 1][3])
        wmax = redux_u32(tmax, "max")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
        cute.arch.sync_threads()
        gm = Uint32(info[GMAX])
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(3, gm)
        # 2: the group maxima by their distance below the largest (the open bin not counted).
        for q in cutlass.range_constexpr(GV // 2):
            for h in cutlass.range_constexpr(2):
                g = (gk[q] >> Uint32(16 * h)) & Uint32(0xFFFF)
                if g != Uint32(0) and gm - g < Uint32(WINDOW - 1):
                    shared_add(tmh.iterator + (gm - g), 1)
        cute.arch.sync_threads()
        found, b, _a = warp_window(tmh, Uint32(N), lane)  # every warp (no barrier)
        low = Uint32(1)  # fewer than n groups: every key
        if groups >= Int32(N):
            low = Uint32(0)
            if found != Int32(0) and b < Int32(WINDOW - 1):
                low = gm - Uint32(b)
        if low == Uint32(0):
            # The n-th group maximum lies past the window: the 11-bit digits of the maxima (a coarser bound).
            for q in cutlass.range_constexpr(GV // 2):
                for h in cutlass.range_constexpr(2):
                    g = (gk[q] >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if g != Uint32(0):
                        shared_add(hist.iterator + (g >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, LOW, scan, SC_TOP1, tid, warp, lane)
            low = cutlass.max(Uint32(info[LOW]) << Uint32(5), Uint32(1))
            for bb in cutlass.range_constexpr(BINS // T):
                hist[bb * T + tid] = Uint32(0)
            cute.arch.sync_threads()
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(4, low)
        if tid == 0:
            stamp.hi(19)
        # 3: this chunk's candidates (keys >= low): counted, scanned, listed in key order, sent to CTA 0.
        c = Uint32(0)
        for i in cutlass.range_constexpr(VMAX):
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(loaded[i][q], (v0 + Int32(i)) * Int32(8) + Int32(2 * q), limit)
                if (kw & Uint32(0xFFFF)) >= low:
                    c += Uint32(1)
                if (kw >> Uint32(16)) >= low:
                    c += Uint32(1)
        first, total = block_excl(c, scan, SC_FILTER, warp, lane)
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark_after(5, total)
        listed = cutlass.min(total, Uint32(CAP))
        nq = (listed + Uint32(3)) // Uint32(4)  # 16-byte chunks sent
        # (CTA 0's barrier was initialized before its cluster arrive; every thread waits here, converged: the wait
        # may be .aligned. It returns at once: every CTA arrived before its PDL wait.)
        cute.arch.cluster_wait()
        if tid == 0:
            remote_expect_tx(bar_cand, 0, Int32(4 + 16 * nq))  # before the chunks (the tx-count covers them)
        if c != Uint32(0):
            slot = first
            for i in cutlass.range_constexpr(VMAX):
                for q in cutlass.range_constexpr(4):
                    kw = pair_keys(loaded[i][q], (v0 + Int32(i)) * Int32(8) + Int32(2 * q), limit)
                    for h in cutlass.range_constexpr(2):
                        k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                        if k >= low:
                            if slot < Uint32(CAP):
                                index = (v0 + Int32(i)) * Int32(8) + Int32(2 * q + h)
                                lst[Int32(slot)] = (Uint32(index) << Uint32(16)) | k
                            slot += Uint32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(6)
        if tid == 0:
            st_async_u32(hdr.iterator + crank, bar_cand, 0, total)
        for qi in cutlass.range_constexpr(CAP // 4 // T):
            q = tid + Int32(qi * T)
            if Uint32(q) < nq:
                w = smem_words(lst.iterator + q * Int32(4))
                st_async_v4(cand.iterator + (crank * Int32(CAP) + q * Int32(4)), bar_cand, 0, w[0], w[1], w[2], w[3])
        if cutlass.const_expr(MARK):
            if mk:
                stamp.mark(7)
        if tid == 0:
            stamp.hi(20)
        if crank == 0:
            wait_cluster(bar_cand, 0)
            if cutlass.const_expr(MARK):
                if mk:
                    stamp.mark_after(12, hdr[0])
            self.final(address, length, low, tid, warp, lane, sm)

    @cute.jit
    def final(self, address, length, low, tid, warp, lane, sm):
        """CTA 0: the threshold and the slots of the row from every chunk's candidates (warp w: chunk w)."""
        N = self.n
        bar_cand, hdr, staged, cand, lst, hist, tmh, win, low32, scan, info = sm
        over = Int32(0)
        for k in cutlass.range_constexpr(C):
            if hdr[k] > Uint32(CAP):
                over = Int32(1)
        if over != Int32(0):
            self.slow(address, length, tid, warp, lane, sm)
        else:
            m = hdr[warp]  # (<= CAP)
            e = (m + Uint32(31)) // Uint32(32)  # this lane's entries: [lane e, min(lane e + e, m))
            e0 = cutlass.min(Uint32(lane) * e, m)
            e1 = cutlass.min(e0 + e, m)
            base = warp * Int32(CAP)
            for j in cutlass.range(Int32(e0), Int32(e1), unroll=1):
                k = cand[base + j] & Uint32(0xFFFF)
                shared_add(win.iterator + window_bin(k, low), 1)
            cute.arch.sync_threads()
            found, b, fa = warp_window(win, Uint32(N), lane)  # every warp
            v = Uint32(0)
            above = Uint32(0)
            if found != Int32(0) and b > Int32(0):
                v = low + Uint32(WINDOW - 1 - b)
                above = fa
            else:
                # The threshold among the open bin's candidates: the 11-bit + 5-bit digits of every candidate.
                for j in cutlass.range(Int32(e0), Int32(e1), unroll=1):
                    k = cand[base + j] & Uint32(0xFFFF)
                    shared_add(hist.iterator + (k >> Uint32(5)), 1)
                cute.arch.sync_threads()
                topdown(hist, Uint32(N), info, F1, scan, SC_TOP2, tid, warp, lane)
                b1 = Uint32(info[F1])
                above1 = Uint32(info[F1 + 1])
                for j in cutlass.range(Int32(e0), Int32(e1), unroll=1):
                    k = cand[base + j] & Uint32(0xFFFF)
                    if (k >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (k & Uint32(31)), 1)
                cute.arch.sync_threads()
                digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)  # every warp
                v = (b1 << Uint32(5)) | digit
                above = above1 + above2
            need_t = Uint32(N) - above
            if cutlass.const_expr(MARK):
                if (tid == 0) & (cute.arch.block_idx()[0] == Int32(0)):
                    stamp.mark_after(13, v)
            # The slots: the candidates above v in key order, then the ties at v (the lowest indices first).
            a = Uint32(0)
            t = Uint32(0)
            for j in cutlass.range(Int32(e0), Int32(e1), unroll=1):
                k = cand[base + j] & Uint32(0xFFFF)
                if k > v:
                    a += Uint32(1)
                if k == v:
                    t += Uint32(1)
            prior, _total = block_excl((a << Uint32(16)) | t, scan, SC_FINAL, warp, lane)
            pa = prior >> Uint32(16)
            pt = prior & Uint32(0xFFFF)
            for j in cutlass.range(Int32(e0), Int32(e1), unroll=1):
                entry = cand[base + j]
                k = entry & Uint32(0xFFFF)
                word = (k << Uint32(16)) | (Uint32(0xFFFF) - (entry >> Uint32(16)))
                if k > v:
                    staged[Int32(pa)] = word
                    pa += Uint32(1)
                if k == v:
                    if pt < need_t:
                        staged[Int32(above + pt)] = word
                    pt += Uint32(1)
            cute.arch.sync_threads()
            if cutlass.const_expr(MARK):
                if (tid == 0) & (cute.arch.block_idx()[0] == Int32(0)):
                    stamp.mark(14)

    @cute.jit
    def slow(self, address, length, tid, warp, lane, sm):
        """CTA 0 alone, the whole row from the logits: the 11-bit + 5-bit digits of the n-th key, then the slots
        in key order (thread t: a contiguous range of vectors)."""
        N = self.n
        bar_cand, hdr, staged, cand, lst, hist, tmh, win, low32, scan, info = sm
        vectors = (length + 7) // 8
        for bb in cutlass.range_constexpr(BINS // T):
            hist[bb * T + tid] = Uint32(0)
        if tid < 32:
            low32[tid] = Uint32(0)
        cute.arch.sync_threads()
        for vi in cutlass.range(tid, vectors, T, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k != Uint32(0):
                        shared_add(hist.iterator + (k >> Uint32(5)), 1)
        cute.arch.sync_threads()
        topdown(hist, Uint32(N), info, F1, scan, SC_TOP3, tid, warp, lane)
        b1 = Uint32(info[F1])
        above1 = Uint32(info[F1 + 1])
        for vi in cutlass.range(tid, vectors, T, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k != Uint32(0) and (k >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (k & Uint32(31)), 1)
        cute.arch.sync_threads()
        digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)  # every warp
        v = (b1 << Uint32(5)) | digit
        above = above1 + above2
        need_t = Uint32(N) - above
        per = (vectors + Int32(T - 1)) // Int32(T)
        u0 = cutlass.min(tid * per, vectors)
        u1 = cutlass.min(u0 + per, vectors)
        a = Uint32(0)
        t = Uint32(0)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k > v:
                        a += Uint32(1)
                    if k == v:
                        t += Uint32(1)
        prior, _total = block_excl((a << Uint32(20)) | t, scan, SC_SLOW, warp, lane)
        pa = prior >> Uint32(20)
        pt = prior & Uint32(0xFFFFF)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    index = vi * Int32(8) + Int32(2 * q + h)
                    word = (k << Uint32(16)) | (Uint32(0xFFFF) - Uint32(index))
                    if k > v:
                        staged[Int32(pa)] = word
                        pa += Uint32(1)
                    if k == v:
                        if pt < need_t:
                            staged[Int32(above + pt)] = word
                        pt += Uint32(1)
        cute.arch.sync_threads()
