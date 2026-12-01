"""IndexFront, normalized-x exchange form (DSA_FRONT_X=1): a cluster of 4 CTAs per head, CTA cg normalizes K quarter
cg of the batch rows exactly as the cluster form (front.IndexFront) does (its x quarter, the sums of squares
exchanged, the RMSNorm in place) and copies the normalized quarter into its 3 peers; then each CTA computes its 32
columns (cg * 32 ..) over the whole K, bit for bit as the cluster form:

- the q_a RMSNorm of every batch row in shared memory: each row's sum of squares as four K-quarter partial sums,
  each the cluster form's warp sum of its quarter (same lanes, same order), added ((s0 + s1) + s2) + s3; the
  same per-element normalization;
- per K quarter p, the cluster form's chain of 24 m16n8k16 MMAs (wq_b as A from a fragment-order relayout, the
  batch rows as B, the same K permutation): warps 2 p, 2 p + 1 hold columns 0-15 / 16-31;
- the four quarter partials added in the cluster form's order, rounded to BF16, and the row's 32 columns (one
  MXFP4 block) quantized as quantize_fp4_query does (8 lanes x 4 values; the block's UE8M0 byte);
- CTA head * 4 + cg < B inserts that row's indexer key (DsaIndex's code), cg 0 writes the head weights.

The exchange happens before the MMAs (while wq_b still lands); after them a CTA has one barrier and the
quantization (no cross-CTA reduction of the partial sums)."""
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    copy_evict,
    copy_g2s,
    copy_s2cluster,
    fma,
    float_bits,
    launch,
    load_words,
    load_bf16x8,
    mma_into,
    pack_e2m1,
    query_norm_rsqrt,
    smem_words,
    store_shared_words,
    unpack_bf16,
    view,
    wait,
    warp_sum,
    zeros,
)
from . import handoff as HO
from . import stamp
from .index import DIM, FP4_SCALES, FP4_WEIGHT, HEADS, group_max, insert_key, mxfp4_scale, store_b8, store_b16

CG = 4  # column groups (CTAs) per head
COLS = 128 // CG  # 32 columns: one MXFP4 block
K = 1536
QUARTERS = 4
KQ = K // QUARTERS  # 384: the cluster form's K quarter
KSTEPS = KQ // 32  # 12 kc steps per quarter
KX = K + 32  # padded x row (elements): 3136 B, conflict-free 16-byte fragments
FCH = int(os.environ.get("DSA_FRONT_FCH", "4"))  # wq_b chunks (by kc, all quarters)
assert KSTEPS % FCH == 0
KCC = KSTEPS // FCH
ELEMS = COLS * K  # one CTA's wq_b slice (BF16)
MINB = int(os.environ.get("DSA_FRONT_MINB", "4"))


def relayout_wq(wq):
    """wq_b [4096, 1536] -> [128 CTAs (head * 4 + cg), 49152] in the order [kc 12][p 4][t 2][s 2][g 8][q 4][j 2]
    [h 2][e 2] of the element (row head * 128 + cg * 32 + 16 t + 8 h + g, column p * 384 + kc * 32 + 8 q + 4 s +
    2 j + e): lane 4 g + q's 16 bytes at (kc, p, t, s) are its A fragment (a0 a1 a2 a3 = (h, j) (0, 0) (1, 0)
    (0, 1) (1, 1))."""
    v = wq.view(HEADS, CG, 2, 2, 8, QUARTERS, KSTEPS, 4, 2, 2, 2)  # head, cg, t, h, g, p, kc, q, s, j, e
    return v.permute(0, 1, 6, 5, 2, 8, 4, 7, 9, 3, 10).contiguous().view(HEADS * CG, ELEMS)


@asm()
def ldg_v4_if(pointer, when):
    """16 bytes at `pointer` (L2) when `when` != 0, else zeros (predicated)."""
    code = ("{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
            "@p ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4]; }")
    return code, "=r,=r,=r,=r,l,r", (pointer, Int32(when)), (Uint32,) * 4


NORM_ITERS = 2  # the cluster form's RMSNorm chunks per thread (8 rows x 48 chunks / 256)
CHQ = KQ // 8  # 48 chunks per row quarter


class IndexFrontX:
    """`batch` (8) rows; `key`/`weight`: the wk and wv column offsets in the packed projection row; MXFP4 only."""

    def __init__(self, batch: int, key: int, weight: int, mx: bool = False):
        assert batch == 8
        self.batch, self.key, self.weight, self.mx = batch, key, weight, mx

    @cute.jit
    def __call__(self, *args):
        options = dict(preferred_smem_carveout=100)
        if cutlass.const_expr(MINB > 0):
            options["min_blocks_per_mp"] = MINB
        launch(self.kernel, args, (CG, HEADS, 1), 256, cluster=CG, **options)

    @cute.kernel
    def kernel(self, args):
        projected, w_qa, wq, norm_w, norm_b, cache, slots = args[0:7]
        q_out, w_out, eps, key_eps = args[7:11]
        flags, epoch = args[13:15]
        tid, _, _ = cute.arch.thread_idx()
        cg, head, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        B = self.batch
        smem = cutlass.utils.SmemAllocator()
        w = alloc(smem, BFloat16, (ELEMS,), 128)
        x = alloc(smem, BFloat16, (B, KX), 128)
        part = alloc(smem, Float32, (QUARTERS, B, COLS), 128)  # the quarters' partial sums
        ss = alloc(smem, Float32, (CG, B))
        rrs = alloc(smem, Float32, B)
        bars = [smem.allocate(cutlass.Uint64, 8) for _ in range(3 + FCH)]
        bar_x, bar_ss, bar_xq = bars[:3]
        bars_w = bars[3:]
        tci = head * CG + cg
        if tid == 0:
            for bar in bars:
                cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init_fence()
            for bw in bars_w:
                cute.arch.mbarrier_arrive_and_expect_tx(bw, ELEMS * 2 // FCH)
            cute.arch.mbarrier_arrive_and_expect_tx(bar_x, B * KQ * 2)
            cute.arch.mbarrier_arrive_and_expect_tx(bar_ss, CG * B * 4)
            cute.arch.mbarrier_arrive_and_expect_tx(bar_xq, (CG - 1) * B * KQ * 2)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        if tid == 0:
            stamp.lo(0)
            stamp.cta(0, tci)
            stamp.cta(15, tci, stamp.smid())
            for ch in cutlass.range_constexpr(FCH):  # this CTA's relaid-out slice, in kc order
                source = at(wq, tci, ch * (ELEMS // FCH))
                copy_evict(w.iterator + ch * (ELEMS // FCH), source, ELEMS * 2 // FCH, bars_w[ch])

        k0 = cg * KQ
        # The RMSNorm weights of this thread's chunks of quarter cg (static): raw words before the PDL wait.
        gammas = [
            load_words(w_qa.iterator + k0 + ((tid + 256 * h) % CHQ) * 8, count=4, mutable=True)
            for h in range(NORM_ITERS)
        ]
        tag = Int32(0)
        if cutlass.const_expr(HO.FRONT_ON):
            if tid == 0:
                tag = epoch[0] + Int32(1)
        cute.arch.griddepcontrol_wait()
        if tid == 0:
            stamp.lo(1)
            stamp.hi(2)
            stamp.cta(1, tci)
        cute.arch.griddepcontrol_launch_dependents()
        if tid < B:  # x quarter cg of every row
            copy_g2s(x.iterator + tid * KX + k0, at(projected, tid, k0), KQ * 2, bar_x)
        wv = Float32(0)
        if (cg == 0) & (warp == 2) & (lane < B):
            wv = Float32(projected[lane, self.weight + head])
        wait(bar_x)
        if tid == 0:
            stamp.cta(3, tci)
        cute.arch.cluster_wait()  # the peers' barriers are initialized
        # Each row's sum of squares of quarter cg (the cluster form's warp sum), to every CTA.
        b = warp
        total = Float32(0)
        for h in cutlass.range_constexpr(2):
            j = lane + 32 * h
            if j < CHQ:
                for word in smem_words(x.iterator + b * KX + k0 + j * 8):
                    lo, hi = unpack_bf16(word)
                    total = fma(hi, hi, fma(lo, lo, total))
        total = warp_sum(total)
        if lane < CG:
            cute.arch.store_async_dsmem(ss.iterator + cg * B + b, float_bits(total), bar_ss, lane)
        wait(bar_ss)
        if tid < B:
            rrs[tid] = query_norm_rsqrt(((ss[0, tid] + ss[1, tid]) + ss[2, tid]) + ss[3, tid], eps)
        cute.arch.sync_threads()
        for h in cutlass.range_constexpr(NORM_ITERS):  # the RMSNorm of quarter cg in place
            c = tid + 256 * h
            if c < B * CHQ:
                rb, j = c // CHQ, c % CHQ
                rr = rrs[rb]
                gamma: list = []
                for word in gammas[h]:
                    gamma += list(unpack_bf16(word))
                source = x.iterator + rb * KX + k0 + j * 8
                values: list = []
                for word in smem_words(source):
                    values += list(unpack_bf16(word))
                words = [
                    bf16x2(values[k] * rr * gamma[k], values[k + 1] * rr * gamma[k + 1])
                    for k in range(0, 8, 2)
                ]
                store_shared_words(source, tuple(words))
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if tid < (CG - 1) * B:  # the normalized quarter into the peers (row by row)
            rb = tid % B
            peer = (cg + 1 + tid // B) % CG
            at_row = x.iterator + rb * KX + k0
            copy_s2cluster(at_row, at_row, bar_xq, peer, size=KQ * 2)
        wait(bar_xq)  # the peers' quarters
        cute.arch.cluster_arrive_relaxed()  # (the copies into this CTA have landed)
        if tid == 0:
            stamp.hi(12)
            stamp.cta(5, tci)
        # Warp (p, t): quarter p's chain for columns 16 t .. 16 t + 15.
        p, t = warp // 2, warp % 2
        facc = zeros((1, 4), Float32)
        wl = w.iterator + ((p * 2 + t) * 2 * 32 + lane) * 8
        for kc in cutlass.range_constexpr(KSTEPS):
            if cutlass.const_expr(kc % KCC == 0):
                wait(bars_w[kc // KCC])
                if cutlass.const_expr(kc == 0):
                    if tid == 0:
                        stamp.cta(6, tci)
            xa = load_words(x.iterator + group * KX + p * KQ + kc * 32 + 8 * quarter, count=4, shared=True)
            for s in cutlass.range_constexpr(2):
                a = load_words(wl + (kc * QUARTERS * 2 * 2 + s) * 32 * 8, count=4, shared=True)
                mma_into(facc[0, None], a, (xa[2 * s], xa[2 * s + 1]), bf16=True)
        # facc: (column 16 t + g, rows 2 q, 2 q + 1), (column + 8, the same).
        for i in cutlass.range_constexpr(4):
            col = 16 * t + group + 8 * (i // 2)
            store_shared_words(at(part, p, 2 * quarter + (i % 2), col), (float_bits(facc[0, i]),))
        cute.arch.sync_threads()
        if tid == 0:
            stamp.hi(4)
            stamp.cta(7, tci)
        token = tci
        if warp < 2:
            # Row 4 warp + lane / 8, columns 4 (lane % 8) ..: the quarters in order, BF16, one MXFP4 block.
            r = 4 * warp + lane // 8
            c0 = 4 * (lane % 8)
            vq = []
            for i in cutlass.range_constexpr(4):
                s4 = [part[k, r, c0 + i] for k in range(QUARTERS)]
                vq.append(Float32(BFloat16(((s4[0] + s4[1]) + s4[2]) + s4[3])))
            amax = Float32(0)
            for i in cutlass.range_constexpr(4):
                amax = cute.arch.fmax(amax, abs(vq[i]))
            amax = group_max(amax, 8)
            inverse, byte = mxfp4_scale(amax)
            scaled = [vq[i] * inverse for i in range(4)] + [Float32(0)] * 4
            word = pack_e2m1(tuple(scaled))
            row = at(q_out, r, 0, 0)
            store_b16(row + head * (DIM // 2) + cg * (COLS // 2) + (lane % 8) * 2, word)
            if lane % 8 == 0:
                store_b8(row + FP4_SCALES + head * 4 + cg, byte)
        elif warp == 2:
            if (cg == 0) & (lane < B):
                w_out[lane, head] = BFloat16(wv * Float32(FP4_WEIGHT))
        elif (warp == 7) & (token < B):  # the key insert
            key = projected, self.key, norm_w, norm_b, cache, slots, token, key_eps
            insert_key(*key, self.mx, lane)
        if cutlass.const_expr(HO.FRONT_ON):
            cute.arch.sync_threads()
            if tid == 0:
                HO.publish(flags, HO.FRONT + tci, tag)
        if tid == 0:
            stamp.hi(6)
            stamp.cta(9, tci)
        cute.arch.cluster_wait()  # no CTA exits while a peer may still read its quarter
        if tid == 0:
            stamp.cta(10, tci)
