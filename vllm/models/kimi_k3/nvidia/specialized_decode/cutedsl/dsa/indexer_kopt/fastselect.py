"""DCP local top-N select with the push: IndexerLocalTopk's B' rows and LL push, bit for bit, laid out for latency.

Measured lesson (ncu, GB300, the harness's L2 wipe between calls): these kernels run once per call with cold
instruction caches, so unrolled code spends most of its time fetching itself (no_instructions stalls). Everything
here is small rolled loops over shared memory, and the cross-CTA traffic is bulk copies (no per-lane DSMEM stores).

One cluster of C CTAs x T threads per row. A row of at least `split_from` 8-key vectors splits into C contiguous
shares; each CTA:

  -  bulk-copies its share of the logits into shared memory (one TMA copy);
  0  each vector's largest key -> an 11-bit histogram -> the share's bound (the bin floor of its N-th largest
     vector maximum: N distinct keys of the share are at or above it). It bounds the share's N-th largest key from
     below, hence the row's: no exchange of bounds is needed;
  1  its keys at or above the bound, block-scanned in key order, as B' words into a local list headed by its count
     and bound; one bulk copy puts the list into region `crank` of CTA 0 (complete_tx on CTA 0's mbarrier).
  2  CTA 0 (after its mbarrier): the candidates under the largest share bound are dropped (each share bound is a
     lower bound of the row's N-th largest key); an exact radix select (11-bit bins, then the low 5 bits) over the
     rest gives the threshold and the ties to take; one block scan in key order gives each selected key its slot
     (the keys above the threshold in key order, then the ties at it, lowest key indices first), staged in shared
     memory;
  3  CTA 0 pushes the row's words to every rank as LL pairs (IndexerLocalTopk.push).

Rows under `split_from` vectors run the same on CTA 0 alone. A share with more than `cap` candidates (flat logits,
many ties) makes CTA 0 run an exact four-pass radix select over the whole row instead. A row of at most N keys takes
all of them. Every path stages the same words in the same slots as IndexerLocalTopk. Key indices are below the
logits pitch (<= 65536), so the bit-plane words are zero. The `out` / `valid` outputs of IndexerLocalTopk (unread
under the exchange) are not written."""
import os

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, fake
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    load_words,
    smem_words,
    wait,
)

from . import stamp
from .indexer import BINS, LOW, load_u16, low_digit, order16, vector_max, warp_inclusive
from .topk_exchange import ll_push

CAP = 512  # candidates per share region in CTA 0
WARM_TLB = os.environ.get("DSA_WARM_TLB", "0") == "1"
REPS = int(os.environ.get("DSA_SEL_REPS", "1"))


@asm()
def prefetch_l2(address):
    return "prefetch.global.L2 [$0];", "l,~{memory}", (Int64(address),)
HEAD = 4  # region header words: count, bound, -, -


@asm(Uint32, pure=True)
def ge1(a, b):
    """1 if a >= b (unsigned) else 0."""
    return "{ .reg .pred p; setp.ge.u32 p, $1, $2; selp.u32 $0, 1, 0, p; }", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def gt1(a, b):
    return "{ .reg .pred p; setp.gt.u32 p, $1, $2; selp.u32 $0, 1, 0, p; }", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def lt1(a, b):
    return "{ .reg .pred p; setp.lt.u32 p, $1, $2; selp.u32 $0, 1, 0, p; }", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def eq1(a, b):
    return "{ .reg .pred p; setp.eq.u32 p, $1, $2; selp.u32 $0, 1, 0, p; }", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def lt_mask(a, b):
    """0xFFFFFFFF if a < b (signed) else 0."""
    return "{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.b32 $0, -1, 0, p; }", "=r,r,r", (Int32(a), Int32(b))


@asm()
def red_if(pointer, flag):
    """red.shared.add [pointer], 1 when `flag` != 0."""
    code = "{ .reg .pred p; setp.ne.u32 p, $1, 0; @p red.shared.add.u32 [$0], 1; }"
    return code, "r,r,~{memory}", (pointer, Uint32(flag))


@asm()
def st_if(address, value, flag):
    """st.shared [address] (a 32-bit shared address) when `flag` != 0."""
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.shared.u32 [$0], $1; }"
    return code, "r,r,r,~{memory}", (Uint32(address), Uint32(value), Uint32(flag))


@asm()
def copy_to_cta0(dst, src, barrier, size):
    """Bulk copy of `size` bytes of this CTA's shared memory at `src` to `dst` of cluster CTA 0, complete_tx on its
    mbarrier `barrier` (dst, barrier: this CTA's addresses of the same allocations), then wait for the source read."""
    code = (
        "{ .reg .b32 d, b; mapa.shared::cluster.u32 d, $0, 0; mapa.shared::cluster.u32 b, $2, 0; "
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [d], [$1], $3, [b]; "
        "cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0; }"
    )
    return code, "r,r,r,r,~{memory}", (dst, src, barrier, Int32(size))


@cute.jit
def keys_masked(words, rem):
    """The order-preserving keys of a vector's eight BF16 logits (two per word); key e is 0 unless e < `rem`."""
    keys = []
    for i in cutlass.range_constexpr(4):
        w = words[i]
        flip = Uint32(0x80008000) | (((w >> Uint32(15)) & Uint32(0x00010001)) * Uint32(0x7FFF))
        mask = (lt_mask(2 * i, rem) & Uint32(0xFFFF)) | (lt_mask(2 * i + 1, rem) & Uint32(0xFFFF0000))
        keys.append((w ^ flip) & mask)
    return keys


@cute.jit
def order_words(words):
    """The order-preserving keys of eight BF16 logits packed two per word."""
    keys = []
    for i in cutlass.range_constexpr(4):
        w = words[i]
        keys.append(w ^ (Uint32(0x80008000) | (((w >> Uint32(15)) & Uint32(0x00010001)) * Uint32(0x7FFF))))
    return keys


@cute.jit
def mask_keys(keys, rem):
    """Keys e >= `rem` of a vector set to 0."""
    out = []
    for i in cutlass.range_constexpr(4):
        mask = (lt_mask(2 * i, rem) & Uint32(0xFFFF)) | (lt_mask(2 * i + 1, rem) & Uint32(0xFFFF0000))
        out.append(keys[i] & mask)
    return out


@cute.jit
def key_at(keys, e: cutlass.Constexpr[int]):
    return (keys[e // 2] >> Uint32(16 * (e % 2))) & Uint32(0xFFFF)


@cute.jit
def vmax(keys):
    m = Uint32(0)
    for e in cutlass.range_constexpr(8):
        m = cutlass.max(m, key_at(keys, e))
    return m


class FastLocalTopk:
    """The local top-`n` select of `rows` rows with the push to `exchange` ranks (the module docstring)."""

    def __init__(self, rows, n, pitch, exchange, clusters=4, threads=256, split_from=1024, cap=CAP):
        assert n % 64 == 0 and pitch <= 65536 and pitch % 512 == 0 and exchange > 0
        assert 1 < clusters <= 8 and threads % 128 == 0 and BINS % threads == 0
        self.rows, self.n, self.pitch, self.exchange = rows, n, pitch, exchange
        self.C, self.T, self.cap = clusters, threads, cap
        self.warps = threads // 32
        self.split_from = max(split_from, clusters * (n + clusters))
        # Shared memory: the largest share (split rows) or row (CTA-0 rows), in 8-key vectors.
        self.sbuf = 4
        self.region = cap + HEAD
        self.pmax = -(-(pitch // 8) // (clusters * threads))  # vectors per thread, split rows
        self.pmax1 = -(-self.split_from // threads)  # vectors per thread, CTA-0 rows
        self.words = n + n // 32

    # ------------------------------------------------------------------ block helpers (T threads)
    @cute.jit
    def totals(self, scan, warp):
        """(sum of the per-warp words before `warp`, sum of all)."""
        prior = Uint32(0)
        total = Uint32(0)
        for q in cutlass.range_constexpr(self.warps // 4):
            w = smem_words(scan.iterator + 4 * q)
            for i in cutlass.range_constexpr(4):
                total += w[i]
                prior += w[i] & (Uint32(0) - lt1(Uint32(4 * q + i), Uint32(warp)))
        return prior, total

    @cute.jit
    def scan_block(self, value: Uint32, scan, warp, lane):
        """(exclusive prefix over the CTA's threads in order, total)."""
        inclusive = warp_inclusive(value, lane)
        if lane == 31:
            scan[warp] = inclusive
        cute.arch.sync_threads()
        prior, total = self.totals(scan, warp)
        cute.arch.sync_threads()
        return prior + inclusive - value, total

    @cute.jit
    def find_top(self, counts, need: Uint32, info, slot: cutlass.Constexpr[int], scan, tid, warp, lane):
        """info[slot] = the bin of the BINS `counts` where the counts summed from the top bin down reach `need`,
        info[slot + 1] = the count above it (unchanged when they never do). Thread t owns the BINS / T bins below
        BINS - t * BINS / T."""
        per = BINS // self.T
        top = BINS - per * (tid + 1)  # the lowest bin of this thread's run
        c = []
        for q in cutlass.range_constexpr(per // 4):
            c += list(smem_words(counts.iterator + top + 4 * q))
        mine = Uint32(0)
        for i in cutlass.range_constexpr(per):
            mine += c[i]
        inclusive = warp_inclusive(mine, lane)
        if lane == 31:
            scan[warp] = inclusive
        cute.arch.sync_threads()
        prior, _ = self.totals(scan, warp)
        above = prior + inclusive - mine
        if above < need and above + mine >= need:
            run = above
            found = Int32(-1)
            for k in cutlass.range(per, unroll=1):
                i = per - 1 - k
                cnt = counts[top + i]
                if found < 0 and run + cnt >= need:
                    found = top + i
                    info[slot] = found
                    info[slot + 1] = Int32(run)
                run += cnt
        cute.arch.sync_threads()

    # ------------------------------------------------------------------ kernel
    @cute.jit
    def __call__(self, logits, row_ends, out, valid, peers, epoch, xrank, xrows, s):
        self.kernel(logits, row_ends, peers, epoch, xrank, xrows).launch(
            grid=(self.rows * self.C, 1, 1),
            block=(self.T, 1, 1),
            cluster=(self.C, 1, 1),
            stream=s,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, logits, row_ends, peers, epoch, xrank, xrows):
        C, T, N = self.C, self.T, self.n
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid // C
        crank = bid % C
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = utils.SmemAllocator()
        sbuf = smem.allocate_tensor(Uint32, cute.make_layout(4 * self.sbuf), 128)
        region = smem.allocate_tensor(Uint32, cute.make_layout(C * self.region), 128)
        hist0 = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        hist1 = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        low_h = smem.allocate_tensor(Uint32, cute.make_layout(LOW), 16)
        staged = smem.allocate_tensor(Uint32, cute.make_layout(self.words + 2), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(self.warps), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        bars = smem.allocate_tensor(Int64, cute.make_layout(2), 8)
        bar_load = bars.iterator
        bar_gather = bars.iterator + 1
        for b in cutlass.range(tid, BINS, T, unroll=1):
            hist0[b] = Uint32(0)
            hist1[b] = Uint32(0)
        if tid < LOW:
            low_h[tid] = Uint32(0)
        for j in cutlass.range(tid, self.words + 2, T, unroll=1):
            staged[j] = Uint32(0)
        if tid < 8:
            info[tid] = Int32(0)
        if tid == 0:
            cute.arch.mbarrier_init(bar_load, 1)
            cute.arch.mbarrier_init(bar_gather, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()  # CTA 0's barrier initialized: peers copy after the matching wait
        sm = sbuf, region, hist0, hist1, low_h, staged, scan, info
        if tid == 0:
            stamp.lo(16)
        length = row_ends[row]
        address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        vectors = (length + 7) // 8
        split = vectors >= Int32(self.split_from)
        if tid == 0 and crank == 0 and split:
            # The C - 1 peers' lists.
            cute.arch.mbarrier_arrive_and_expect_tx(bar_gather, (C - 1) * self.region * 4)
        if cutlass.const_expr(WARM_TLB):
            # Before the scorer completes: translate this CTA's part of the row (L2 prefetches: no stale L1).
            for k in cutlass.range(tid, self.pitch * 2 // (C * 4096), T, unroll=1):
                prefetch_l2(address + Int64(crank * (self.pitch * 2 // C) + k * 4096))
        cute.arch.griddepcontrol_wait()
        if tid == 0:
            stamp.lo(17)
            stamp.hi(18)
            if bid == 0:
                stamp.mark(0)
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(stamp.ON):
            if tid == 0 and bid == 0:
                stamp.mark(7)
                x = load_words(address, count=1, cache_policy="cg")[0]
                stamp.mark_after(8, x)
                x2 = load_words(address + Int64(x & Uint32(0x40000000)), count=1, cache_policy="cg")[0]
                stamp.mark_after(9, x2)
                x3 = load_words(address + Int64(4096 + (x2 & Uint32(0x40000000))), count=1, cache_policy="cg")[0]
                stamp.mark_after(10, x3)
                x4 = load_words(address + Int64(65536 + (x3 & Uint32(0x40000000))), count=1, cache_policy="cg")[0]
                stamp.mark_after(11, x4)
                x5 = load_words(peers.iterator.toint() + Int64(x4 & Uint32(0x40000000)), count=1, cache_policy="cg")[0]
                stamp.mark_after(12, x5)
        if length <= Int32(N):
            if crank == 0:
                self.take_all(tid, length, address, staged)
                self.push(row, tid, peers, epoch, xrank, xrows, staged)
        elif not split:
            if crank == 0:
                for rep in cutlass.range(REPS, unroll=1):  # diagnostic (DSA_SEL_REPS): the same code again, warm
                    if tid == 0 and row == 0:
                        stamp.mark_after(13 + rep, Uint32(rep))
                    if rep > 0:
                        for b in cutlass.range(tid, BINS, T, unroll=1):
                            hist0[b] = Uint32(0)
                            hist1[b] = Uint32(0)
                        if tid < LOW:
                            low_h[tid] = Uint32(0)
                        if tid < 8:
                            info[tid] = Int32(0)
                        cute.arch.sync_threads()
                    self.share(Int32(0), 1, self.pmax1, tid, warp, lane, length, address, bar_gather, sm)
                    self.final(1, tid, warp, lane, length, address, bar_gather, sm)
                    self.push(row, tid, peers, epoch, xrank, xrows, staged)
                    cute.arch.sync_threads()
                if tid == 0 and row == 0:
                    stamp.mark_after(15, Uint32(T))
        else:
            self.share(crank, C, self.pmax, tid, warp, lane, length, address, bar_gather, sm)
            if crank == 0:
                self.final(C, tid, warp, lane, length, address, bar_gather, sm)
                self.push(row, tid, peers, epoch, xrank, xrows, staged)
                if tid == 0:
                    stamp.hi(23)
                    if bid == 0:
                        stamp.mark(1)
        if not (split and crank != 0):
            cute.arch.cluster_wait()  # (the arrive above: every thread waits once; split peers before their copy)

    @cute.jit
    def take_all(self, tid, length, address, staged):
        """A row of at most N keys: every key, in key order (zero words past the count)."""
        for j in cutlass.range(tid, self.n, self.T, unroll=1):
            word = Uint32(0)
            if j < length:
                key = order16(load_u16(address + Int64(j) * 2))
                word = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(j))
            staged[j] = word

    @cute.jit
    def push(self, row, tid, peers, epoch, xrank, xrows, staged):
        """The row's staged B' words (bit planes zero) -> every rank's exchange slot [epoch parity, rank, row] as
        LL pairs (topk_exchange.ll_push), as IndexerLocalTopk.push."""
        pairs = self.words // 2
        cute.arch.sync_threads()
        if tid == 0:
            stamp.hi(22)
        ep = epoch[row] + Int32(1)
        tag = Uint32(ep)
        part = Int64(ep & Int32(1))
        slot = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows)
        for i in cutlass.range(tid, self.exchange * pairs, self.T, unroll=1):
            p = i // pairs
            c = i - p * pairs
            w0 = staged[2 * c]
            w1 = staged[2 * c + 1]
            dst = peers[p] + ((slot + Int64(row)) * Int64(pairs) + Int64(c)) * 16
            ll_push(dst, w0, w1, tag)

    @cute.jit
    def share(
        self, crank, shares: cutlass.Constexpr[int], pmax: cutlass.Constexpr[int], tid, warp, lane, length,
        address, bar_gather, sm,
    ):  # fmt: skip
        """Passes 0-1 of share `crank` of `shares`: its candidate list in region `crank` of CTA 0 (headed by its
        count and bound; no words past `cap`). Each thread holds its run of (at most `pmax`) vectors in
        registers; the per-vector work is unrolled (independent chains) behind CTA-uniform guards."""
        N, T = self.n, self.T
        sbuf, region, hist0, hist1, low_h, staged, scan, info = sm
        zero = Uint32(0)
        vectors = (length + 7) // 8
        s0 = Int32(0)
        s1 = vectors
        if cutlass.const_expr(shares > 1):
            seg = (vectors + shares - 1) // shares
            s0 = cutlass.min(crank * seg, vectors)
            s1 = cutlass.min(s0 + seg, vectors)
        nvec = s1 - s0
        per = (nvec + T - 1) // T
        v0 = s0 + cutlass.min(tid * per, nvec)  # this thread's run [v0, v1) of row vectors
        v1 = cutlass.min(v0 + per, s1)
        probe = (tid == 0) & (crank == 0) & (bar_gather != sbuf.iterator)
        if probe:
            stamp.mark_after(13, Uint32(v1 + per))
        loaded = []
        for i in cutlass.range_constexpr(pmax):
            w = [zero, zero, zero, zero]
            if Int32(i) < per:
                w = list(load_words(address + Int64(cutlass.min(v0 + i, s1 - 1)) * 16, count=4, cache_policy=None))
            loaded.append(w)
        if probe:
            stamp.mark_after(14, loaded[0][0] ^ loaded[1][1] ^ loaded[2][2])
        held = []
        maxima = []
        for i in cutlass.range_constexpr(pmax):
            keys = [zero, zero, zero, zero]
            m = zero
            if Int32(i) < per:
                keys = order_words(loaded[i])
                rem = length - (v0 + i) * 8
                if v0 + i >= v1:
                    rem = Int32(0)
                if rem < 8:
                    keys = mask_keys(keys, rem)
                m = vector_max(keys)
            held.append(keys)
            maxima.append(m)
        if probe and maxima[0] != Uint32(0xFFFFFFFF):
            stamp.mark(2)
        # 0: the share's bound from its vector maxima.
        for i in cutlass.range_constexpr(pmax):
            if Int32(i) < per:
                red_if(hist0.iterator + (maxima[i] >> Uint32(5)), maxima[i])
        cute.arch.sync_threads()
        if probe:
            stamp.mark(3)
        self.find_top(hist0, Uint32(N), info, 0, scan, tid, warp, lane)
        low = cutlass.max(Uint32(info[0]) << Uint32(5), Uint32(1))
        if probe:
            stamp.mark(4)
        if tid == 0:
            stamp.hi(19)
        # 1: the candidates of this thread's run, in key order.
        mine = zero
        for i in cutlass.range_constexpr(pmax):
            if Int32(i) < per:
                for e in cutlass.range_constexpr(8):
                    mine += ge1(key_at(held[i], e), low)
        first, total = self.scan_block(mine, scan, warp, lane)
        if probe:
            stamp.mark(5)
        # Every CTA lists into its own region 0 (CTA 0's is the final one; the peers copy theirs over).
        if tid == 0:
            region[0] = total
            region[1] = low
        if total <= Uint32(self.cap):
            target = region.iterator.toint() + Uint32(4) * (Uint32(HEAD) + first)
            for i in cutlass.range_constexpr(pmax):
                if Int32(i) < per:
                    for e in cutlass.range_constexpr(8):
                        key = key_at(held[i], e)
                        flag = ge1(key, low)
                        index = Uint32((v0 + i) * 8 + e)
                        st_if(target, (key << Uint32(16)) | (Uint32(0xFFFF) - index), flag)
                        target += flag * Uint32(4)
        cute.arch.sync_threads()
        if probe:
            stamp.mark(6)
        if tid == 0:
            stamp.hi(20)
        if cutlass.const_expr(shares > 1):
            if crank != 0:
                # The list, staged in this CTA's region 0, into CTA 0's region `crank`.
                cute.arch.cluster_wait()  # (the kernel's one wait) CTA 0's barrier is initialized
                if tid == 0:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    copy_to_cta0(region.iterator + crank * self.region, region.iterator, bar_gather,
                                 self.region * 4)

    @cute.jit
    def final(self, shares: cutlass.Constexpr[int], tid, warp, lane, length, address, bar_gather, sm):
        """Pass 2 on CTA 0 over the regions' candidates: the threshold, the ties, the staged words."""
        N, T, R = self.n, self.T, self.region
        sbuf, region, hist0, hist1, low_h, staged, scan, info = sm
        zero = Uint32(0)
        if cutlass.const_expr(shares > 1):
            wait(bar_gather)
        if tid == 0:
            stamp.hi(24)
        starts = [Uint32(0)]
        bound = Uint32(0)
        over = zero
        for c in cutlass.range_constexpr(shares):
            count = region[c * R]
            over = over | gt1(count, Uint32(self.cap))
            starts.append(starts[c] + count)
            bound = cutlass.max(bound, region[c * R + 1])
        if over != zero:
            self.full_radix(tid, warp, lane, length, address, sm)
        else:
            total = starts[shares]
            per = (total + Uint32(T - 1)) // Uint32(T)
            g0 = cutlass.min(Uint32(tid) * per, total)
            g1 = cutlass.min(g0 + per, total)
            # A: the 11-bit histogram of the candidates at or above the largest share bound.
            for g in cutlass.range(g0, g1, unroll=1):
                w = self.candidate(region, starts, shares, g)
                red_if(hist1.iterator + (w >> Uint32(21)), ge1(w >> Uint32(16), bound))
            cute.arch.sync_threads()
            self.find_top(hist1, Uint32(N), info, 2, scan, tid, warp, lane)
            bin_ = Uint32(info[2])
            need = Uint32(N) - Uint32(info[3])
            if tid == 0:
                stamp.hi(25)
            # B: its low 5 bits.
            for g in cutlass.range(g0, g1, unroll=1):
                w = self.candidate(region, starts, shares, g)
                red_if(low_h.iterator + ((w >> Uint32(16)) & Uint32(31)), eq1(w >> Uint32(21), bin_))
            cute.arch.sync_threads()
            if warp == 0:
                digit, above = low_digit(low_h[lane], need, lane)
                if lane == 0:
                    info[4] = Int32((bin_ << Uint32(5)) | digit)
                    info[5] = Int32(need - above)
            cute.arch.sync_threads()
            threshold = Uint32(info[4])
            take = Uint32(info[5])
            if tid == 0:
                stamp.hi(26)
            # C: the slots (keys above the threshold, then the ties taken), in key order.
            count = zero
            for g in cutlass.range(g0, g1, unroll=1):
                key = self.candidate(region, starts, shares, g) >> Uint32(16)
                count += gt1(key, threshold) + (eq1(key, threshold) << Uint32(16))
            prior, _ = self.scan_block(count, scan, warp, lane)
            if tid == 0:
                stamp.hi(27)
            slot = prior & Uint32(0xFFFF)
            rank = prior >> Uint32(16)
            out = staged.iterator.toint()
            tie0 = Uint32(N) - take
            for g in cutlass.range(g0, g1, unroll=1):
                w = self.candidate(region, starts, shares, g)
                key = w >> Uint32(16)
                above = gt1(key, threshold)
                tie = eq1(key, threshold)
                st_if(out + Uint32(4) * slot, w, above)
                st_if(out + Uint32(4) * (tie0 + rank), w, tie & lt1(rank, take))
                slot += above
                rank += tie
        if tid == 0:
            stamp.hi(21)

    @cute.jit
    def candidate(self, region, starts, shares: cutlass.Constexpr[int], g):
        """Candidate `g` of the regions' lists in order (region c holds starts[c + 1] - starts[c] words)."""
        slot = g + Uint32(HEAD)
        for c in cutlass.range_constexpr(1, shares):
            slot += ge1(g, starts[c]) * (Uint32(self.region) - (starts[c] - starts[c - 1]))
        return region[Int32(slot)]

    @cute.jit
    def full_radix(self, tid, warp, lane, length, address, sm):
        """CTA 0 alone, exact for any row: four passes over the whole row (the 11-bit bin, the low 5 bits, the
        counts, the words), each re-reading the logits."""
        N, T = self.n, self.T
        sbuf, region, hist0, hist1, low_h, staged, scan, info = sm
        zero = Uint32(0)
        for b in cutlass.range(tid, BINS, T, unroll=1):
            hist1[b] = zero
        if tid < LOW:
            low_h[tid] = zero
        if tid < 8:
            info[tid] = Int32(0)
        cute.arch.sync_threads()
        vectors = (length + 7) // 8
        per = (vectors + T - 1) // T
        v0 = cutlass.min(tid * per, vectors)
        v1 = cutlass.min(v0 + per, vectors)
        for v in cutlass.range(v0, v1, unroll=1):
            keys = keys_masked(load_words(address + Int64(v) * 16, count=4), length - v * 8)
            for e in cutlass.range_constexpr(8):
                key = key_at(keys, e)
                red_if(hist1.iterator + (key >> Uint32(5)), key)
        cute.arch.sync_threads()
        self.find_top(hist1, Uint32(N), info, 2, scan, tid, warp, lane)
        bin_ = Uint32(info[2])
        need = Uint32(N) - Uint32(info[3])
        for v in cutlass.range(v0, v1, unroll=1):
            keys = keys_masked(load_words(address + Int64(v) * 16, count=4), length - v * 8)
            for e in cutlass.range_constexpr(8):
                key = key_at(keys, e)
                red_if(low_h.iterator + (key & Uint32(31)), eq1(key >> Uint32(5), bin_) & gt1(key, zero))
        cute.arch.sync_threads()
        if warp == 0:
            digit, above = low_digit(low_h[lane], need, lane)
            if lane == 0:
                info[4] = Int32((bin_ << Uint32(5)) | digit)
                info[5] = Int32(need - above)
        cute.arch.sync_threads()
        threshold = Uint32(info[4])
        take = Uint32(info[5])
        count = zero
        for v in cutlass.range(v0, v1, unroll=1):
            keys = keys_masked(load_words(address + Int64(v) * 16, count=4), length - v * 8)
            for e in cutlass.range_constexpr(8):
                key = key_at(keys, e)
                count += gt1(key, threshold) + ((eq1(key, threshold) & gt1(key, zero)) << Uint32(16))
        prior, _ = self.scan_block(count, scan, warp, lane)
        slot = prior & Uint32(0xFFFF)
        rank = prior >> Uint32(16)
        out = staged.iterator.toint()
        tie0 = Uint32(N) - take
        for v in cutlass.range(v0, v1, unroll=1):
            keys = keys_masked(load_words(address + Int64(v) * 16, count=4), length - v * 8)
            for e in cutlass.range_constexpr(8):
                key = key_at(keys, e)
                w = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(v * 8 + e))
                above = gt1(key, threshold)
                tie = eq1(key, threshold) & gt1(key, zero)
                st_if(out + Uint32(4) * slot, w, above)
                st_if(out + Uint32(4) * (tie0 + rank), w, tie & lt1(rank, take))
                slot += above
                rank += tie


def compile_local(rows, n, pitch, world, device, logits_shape, **kw):
    """The compiled FastLocalTopk, called as compile_indexer's local select: (logits, row ends, out, valid, peers,
    epoch, this rank, exchange rows, stream)."""
    from cutlass import Int32 as I32

    with torch.accelerator.device_index(device):
        width = n + n // 32
        out = fake((rows, width), (width, 1), torch.int32, 4)
        valid = fake((rows,), (1,), torch.int32, 4)
        ends = fake((rows,), (1,), torch.int32, 4)
        scratch = fake(logits_shape, (1,), cutlass.Int16)
        local = FastLocalTopk(rows, n, pitch, world, **kw)
        peers = dynamic_fake(1, torch.int64)
        epoch = dynamic_fake(1, torch.int32)
        return cute.compile(local, scratch, ends, out, valid, peers, epoch, I32(0), I32(1), make_fake_stream())
