// KDA verify core + deferred RecoverSSM flush (Kimi-K3.1 Base, TP16: 6 heads of 128, q = 8), CUDA C++ for sm_103a.
// kda_core_ctx_tp16: the flush is kda_verify_core_tp16 @ 8f6d684's (prior/); the core is one CTA per head (see the
// core section and NOTES.md for why its SM footprint matters more than its own speed).
//
// Every floating-point value is produced by the same instruction sequence as Base's CuTe kernels
// (solution/kda_kernel.py KdaSplitB, solution/kda_commit.py KdaFlushF32): explicit .rn adds / muls / fmas in the
// reference's association (ptxas never contracts .rn ops; the reference's own mul.f32 / add.f32 are not contracted
// either: its SASS has exactly one FFMA per PTX fma.rn), and the reference's inline-PTX approximations verbatim.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// Ordering (flush -> first core): the first KDA layer's core reads its state / conv rows only after its
// griddepcontrol.wait (the whole flush grid complete), so no flush CTA fences before releasing: every CTA releases its
// dependents at entry, and that core is launched and placed while the flush runs. It releases its own dependents only
// after its wait, so the later cores (which read their rows early) start after the flush. KDA_NEG_CORE0_EARLY
// (ordering test only, with KDA_TEST_DELAY_LAYER0) restores the first core's early reads and must fail check section 3.
#define KDA_CORE0_LATE_STATE

namespace kda {

constexpr int H = 6, K = 128, Q = 8, D = H * K, MAX_LAYERS = 72;

// ------------------------------------------------------------------------------------------------------------------
// The reference's math (kda_kernel.py: triton_exp, div_full, reciprocal, sqrt_approx; cute.math.rsqrt)
// ------------------------------------------------------------------------------------------------------------------
DEVI float triton_exp(float x) {
  float y;
  asm("{ .reg .f32 t; mul.f32 t,%1,0f3FB8AA3B; ex2.approx.ftz.f32 %0,t; }" : "=f"(y) : "f"(x));
  return y;
}
DEVI float div_full(float a, float b) {
  float y;
  asm("{ .reg .f32 a,b,r; .reg .pred big; mov.f32 a,%1; mov.f32 b,%2; "
      "setp.gt.f32 big,b,0f7E800000; @big mul.f32 a,a,0f3E800000; "
      "@big mul.f32 b,b,0f3E800000; rcp.approx.ftz.f32 r,b; mul.f32 %0,a,r; }"
      : "=f"(y) : "f"(a), "f"(b));
  return y;
}
DEVI float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x)); return y; }
DEVI float sqrt_approx(float x) { float y; asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rsqrt_approx(float x) { float y; asm("rsqrt.approx.f32 %0,%1;" : "=f"(y) : "f"(x)); return y; }
DEVI float neg(float x) { float y; asm("neg.f32 %0,%1;" : "=f"(y) : "f"(x)); return y; }
// tl.sigmoid: 1 / (1 + exp(-x)).
DEVI float triton_sigmoid(float x) { return div_full(1.0f, __fadd_rn(1.0f, triton_exp(neg(x)))); }
DEVI float bf16_bits_to_f32(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }

// ------------------------------------------------------------------------------------------------------------------
// PDL, mbarrier, bulk copy, loads
// ------------------------------------------------------------------------------------------------------------------
DEVI void grid_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void grid_release() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }" ::"r"(
          smem_u32(bar)),
      "r"(phase)
      : "memory");
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
DEVI void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem_u32(src)), "r"(bytes)
               : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVI void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVI void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVI int ld_cg_s32(const int* p) { int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI float ld_cg_f32(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEVI uint16_t ld_cg_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
DEVI void st_f32x4(void* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// Diagnostics (-DKDA_PROBE): globaltimer stamps of thread 0 per CTA; `dep` makes the stamp wait for a value.
#ifdef KDA_PROBE
DEVI unsigned long long clk() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEVI unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}
// Slot k of 16 per CTA: SM clock64 of thread 0 once `dep` is available (a branch on it forces the wait); slot 15:
// globaltimer at the first stamp.
#define PROBE(k, dep)                                                                     \
  do {                                                                                    \
    if (p.probe && threadIdx.x == 0) {                                                    \
      if ((unsigned)(dep) * 2654435761u + 12345u == 0x7f3a5c1du) asm volatile("trap;");                          \
      p.probe[blockIdx.x * 16 + (k)] = clk();                                             \
      if ((k) == 1) p.probe[blockIdx.x * 16 + 15] = gtimer();                             \
    }                                                                                     \
  } while (0)
#define CPROBE(k, dep, who)                                                               \
  do {                                                                                    \
    if (p.probe && threadIdx.x == (who)) {                                                \
      if ((unsigned)(dep) * 2654435761u + 12345u == 0x7f3a5c1du) asm volatile("trap;");                          \
      p.probe[(blockIdx.y * 8 + blockIdx.x) * 32 + (k)] = clk();                          \
      if ((k) == 0) p.probe[(blockIdx.y * 8 + blockIdx.x) * 32 + 15] = gtimer();          \
    }                                                                                     \
  } while (0)
// Slot 13: the latest warp exit (globaltimer, atomicMax over warps); slot 12: globaltimer once `dep` has arrived.
#define GEXIT()                                                                           \
  do {                                                                                    \
    if (p.probe) {                                                                        \
      __syncwarp();                                                                       \
      if ((threadIdx.x & 31) == 0)                                                        \
        atomicMax(&p.probe[(blockIdx.y * 8 + blockIdx.x) * 32 + 13], gtimer());           \
    }                                                                                     \
  } while (0)
#define GSTAMP(dep, who)                                                                  \
  do {                                                                                    \
    if (p.probe && threadIdx.x == (who)) {                                                \
      if ((unsigned)(dep) * 2654435761u + 12345u == 0x7f3a5c1du) asm volatile("trap;");                          \
      p.probe[(blockIdx.y * 8 + blockIdx.x) * 32 + 12] = gtimer();                        \
    }                                                                                     \
  } while (0)
#else
#define PROBE(k, dep) do { } while (0)
#define CPROBE(k, dep, who) do { } while (0)
#define GEXIT() do { } while (0)
#define GSTAMP(dep, who) do { } while (0)
#endif

// ------------------------------------------------------------------------------------------------------------------
// Flush: KdaFlushF32(grouped=True), one CTA per (head, layer)
// ------------------------------------------------------------------------------------------------------------------
struct FlushLayer {
  unsigned long long state;  // state[j] data pointer (block 0, head 0)
  unsigned long long conv;   // conv[j] data pointer (block 0)
  unsigned long long corr;   // corr[j] data pointer (record row 0)
  unsigned long long kg;     // kg[j] data pointer (record row 0)
  unsigned long long slot;   // the layer's group slot tensor (int32, request 0)
  long long state_block;     // bytes per cache block (state view)
  long long conv_block;      // bytes per cache block (conv view)
  long long corr_row;        // bytes per record row
  long long kg_row;          // bytes per record row
};

struct FlushParams {
  FlushLayer L[MAX_LAYERS];
  const float* a_log;     // [layers][6]
  const float* dt_bias;   // [layers][768]
  const int* record_rows; // [1]
  const int* pending;     // [R]
  long long conv_dim;     // bytes between conv channels
  long long conv_token;   // bytes between conv taps
  float lower_bound;
  int null_slot;
  int layers;
  unsigned long long* probe;  // diagnostics only (KDA_PROBE builds), else unused
  // Layer 0's core weights (L2 prefetch: that core runs right behind this kernel; weights may be read before the wait)
  const uint16_t* core0_f_b;
  const float* core0_conv_w;
  const float* core0_dt_bias;
  const float* core0_norm;
  // 1: layer 0's CTAs fence their stores and release only at the end, for a first core that reads its state / conv
  // rows before its griddepcontrol.wait (Base's KdaSplitB); 0: every CTA releases at entry (a first core that reads
  // them after its wait, kda_head_kernel<true>).
  int fence_layer0;
};

constexpr int FLUSH_THREADS = 256;
constexpr int PAGE_FLOATS = K * K;
// page [128][128] | kn [8][128] (first: squared keys) | sf [9][128] (first: decays) | rinv [8] | bars [5] | meta [4]
// The page's last quarter first holds the head's conv rows (3 x 128 rows x 10 taps, 15 KB) for the compaction.
constexpr int FLUSH_SMEM = (PAGE_FLOATS + Q * K + (Q + 1) * K + Q) * 4 + 5 * 8 + 16;
constexpr int CONV_TAPS = Q + 2;  // floats per conv row (asserted on the host: rows of 10 contiguous taps)

typedef unsigned long long u64;
DEVI u64 pack2(float a, float b) { u64 r; asm("mov.b64 %0, {%1,%2};" : "=l"(r) : "f"(a), "f"(b)); return r; }
DEVI float2 unpack2(u64 r) { float2 v; asm("mov.b64 {%0,%1}, %2;" : "=f"(v.x), "=f"(v.y) : "l"(r)); return v; }
DEVI u64 mul2(u64 a, u64 b) { u64 d; asm("mul.rn.f32x2 %0,%1,%2;" : "=l"(d) : "l"(a), "l"(b)); return d; }
DEVI u64 fma2(u64 a, u64 b, u64 c) {
  u64 d;
  asm("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}

// The reference's warp_sum (butterfly over 32 lanes: xor 16, 8, 4, 2, 1) of 32 values held by one thread: every
// lane of the butterfly ends with the same tree, ((v_i + v_i+16) ...) pairwise down to e_0 = d_0 + d_1.
DEVI float butterfly_tree(const float* v) {
  float a[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) a[i] = __fadd_rn(v[i], v[i + 16]);
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = __fadd_rn(a[i], a[i + 8]);
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = __fadd_rn(a[i], a[i + 4]);
#pragma unroll
  for (int i = 0; i < 2; ++i) a[i] = __fadd_rn(a[i], a[i + 2]);
  return __fadd_rn(a[0], a[1]);
}

// Warp (rb, ch): rows 32 rb + i, columns 64 ch + 2 lane + {0, 1}. Each row's first N corrections come from shared
// memory (one broadcast load per 4 tokens); the reverse-t chain fma(u_t * kn_t, P_t, .) runs from +0 (tokens t >= n
// add exactly +0 in the reference: u = 0, P = 1, a chain still at +0), then fma(S0, D_n, chain). f32x2 = two
// independent IEEE lanes, the same bits as two scalar instructions.
template <int N>
DEVI void flush_fold(const float* st, const float* u_s, const u64 (&kn)[Q], const u64 (&pp)[Q], u64 dn, char* page_g,
                     int rb, int col) {
#pragma unroll 2
  for (int i = 0; i < 32; ++i) {
    const int row = 32 * rb + i;
    const float2 s0 = *reinterpret_cast<const float2*>(st + row * K + col);
    float uu[8];
    {
      const float4 a = *reinterpret_cast<const float4*>(u_s + row * Q);
      uu[0] = a.x, uu[1] = a.y, uu[2] = a.z, uu[3] = a.w;
      if (N > 4) {
        const float4 b = *reinterpret_cast<const float4*>(u_s + row * Q + 4);
        uu[4] = b.x, uu[5] = b.y, uu[6] = b.z, uu[7] = b.w;
      }
    }
    u64 fin = 0ull;  // (+0, +0)
#pragma unroll
    for (int r = 0; r < N; ++r) {
      const int t = N - 1 - r;
      fin = fma2(mul2(pack2(uu[t], uu[t]), kn[t]), pp[t], fin);
    }
    const float2 v = unpack2(fma2(pack2(s0.x, s0.y), dn, fin));
    asm volatile("st.global.v2.f32 [%0], {%1,%2};" ::"l"(page_g + (row * K + col) * 4), "f"(v.x), "f"(v.y)
                 : "memory");
  }
}

__global__ void __launch_bounds__(FLUSH_THREADS, 3) kda_flush_kernel(const __grid_constant__ FlushParams p) {
  extern __shared__ __align__(128) float fsm[];
  float* st = fsm;                         // [128][128] the state page
  float* kn_s = st + PAGE_FLOATS;          // [8][128] kn_t (first the squared raw keys)
  float* sf_s = kn_s + Q * K;              // [9][128] P_t, row 8: D_n (first the decays)
  float* rinv = sf_s + (Q + 1) * K;        // [8] 1 / |k_t| as rsqrt(|k_t|^2 + 1e-6)
  uint64_t* bars = reinterpret_cast<uint64_t*>(rinv + Q);  // [4] one per 32-row quarter, [4] the conv rows
  int* meta = reinterpret_cast<int*>(bars + 5);             // slot, record, pending
  float* conv_s = st + 3 * 4096;                            // [3][128][10] in page quarter 3 until its copy
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = warp >> 1, ch = warp & 1;  // fold: row block, column half
  const int c = tid & (K - 1), par = tid >> 7;  // prologue: key channel, token parity; conv: channel
  const int head = blockIdx.x % H, layer = blockIdx.x / H;
  const FlushLayer& L = p.L[layer];
  PROBE(0, 0);
#ifndef KDA_NO_FLUSH_OVERLAP
  // No core reads this grid's output before its own griddepcontrol.wait while this grid may still be running: the
  // first core (behind this grid) reads its state / conv rows after its wait and releases its own dependents only
  // then, so the later cores (which read their rows early) are launched after this grid completed. Every CTA
  // therefore releases at entry without a fence (KDA_CORE0_LATE_STATE); the old scheme (layer 0's CTAs fence, then
  // release; the first core reads early) remains for the ordering tests.
  // fence_layer0 = 0: core 0 reads its state / conv rows only after its griddepcontrol.wait (this grid complete), so
  // no CTA needs to fence its stores before releasing; every CTA releases at entry and core 0 is placed early.
  // fence_layer0 = 1: core 0 reads them before its wait: layer 0's CTAs fence, then release at the end.
  const bool release_at_entry = !(p.fence_layer0 && layer == 0);
  if (release_at_entry) grid_release();
#else
  const bool release_at_entry = false;
#endif
#ifdef KDA_PROBE
  if (p.probe && tid == 0) { unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); p.probe[blockIdx.x * 16 + 14] = sm; }
#endif

  // Before the wait: weights and address tables only.
#ifndef KDA_NO_PREFETCH
  // Layer 0's core weights of this head into L2 (the core behind this flush otherwise fetches them cold): F_B rows
  // (32 KB), its 12 conv-weight rows (512 B each), dt_bias and the norm. Fire and forget.
  if (layer == 0 && warp == 7 && lane < 15 && p.core0_f_b) {
    if (lane < 2)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(p.core0_f_b + (long long)(head * K + 64 * lane) * K)
                   : "memory");
    else if (lane < 14)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.core0_conv_w + (long long)(lane - 2) * D + head * K)
                   : "memory");
    else {
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.core0_dt_bias + head * K) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.core0_norm) : "memory");
    }
  }
#endif
  const float bias = p.dt_bias[layer * D + head * K + c];
  const float a = triton_exp(p.a_log[layer * H + head]);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 5; ++i) mbar_init(&bars[i], 1);
    mbar_init_fence();
    // The slot and record-row tables are address tables (allowed before the wait); pending is read after it.
    meta[0] = ld_cg_s32(reinterpret_cast<const int*>(L.slot)), meta[1] = ld_cg_s32(p.record_rows);
  }
  __syncthreads();
  grid_wait();
  PROBE(1, 0);
#ifdef KDA_TEST_DELAY_LAYER0  // ordering test only: layer 0's CTAs start their work ~30 us late
  if (layer == 0) {
    const long long s0 = clock64();
    while (clock64() - s0 < 60000) { }
  }
#endif
#ifdef KDA_TEST_DELAY_LAYER1  // ordering test only: layer 1's CTAs start their work ~30 us late
  if (layer == 1) {
    const long long s0 = clock64();
    while (clock64() - s0 < 60000) { }
  }
#endif

  // The step metadata: one load per CTA, broadcast through shared memory.
  if (tid == 0) {
    const int sl = meta[0], rc = meta[1];
    if (rc >= 0 && sl > p.null_slot) {
      // The head's q / k / v conv rows, three contiguous runs of 128 rows, as bulk copies (coalesced) into page
      // quarter 3: per-tap scattered loads (32 rows per warp load) held up the prologue's memory pipe by ~2 us.
      // Speculative for n = 0 (waited for before exit).
      const char* conv = reinterpret_cast<const char*>(L.conv) + (long long)sl * L.conv_block +
                         (long long)head * K * p.conv_dim;
      mbar_expect_tx(&bars[4], 3 * K * (uint32_t)p.conv_dim);
#pragma unroll
      for (int s = 0; s < 3; ++s)
        bulk_g2s(conv_s + s * K * CONV_TAPS, conv + (long long)s * D * p.conv_dim, K * (uint32_t)p.conv_dim, &bars[4]);
    }
    // The pending count after the conv copy is issued: every CTA then reads only the n folded tokens' records.
    meta[2] = rc >= 0 && sl > p.null_slot ? ld_cg_s32(p.pending + rc) : 0;
  }
  __syncthreads();
  const int slot = meta[0], record = meta[1];
  const bool slot_live = slot > p.null_slot;
  const bool has_record = record >= 0 && slot_live;
  PROBE(2, (unsigned)slot ^ (unsigned)record);
  char* page_g = reinterpret_cast<char*>(L.state) + (long long)slot * L.state_block + (long long)head * PAGE_FLOATS * 4;
  // Records first: corrections of this warp's rows, and keys / gates of channel c, tokens par + 2 k.
  // The state page is issued after the record-dependent prologue below.
  float u[Q];
  uint16_t kb[4], gb[4];
#pragma unroll
  for (int t = 0; t < Q; ++t) u[t] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) kb[k] = 0, gb[k] = 0;
  // n is known: only the n folded tokens' records are read (the rest are never used).
  int nf = has_record ? meta[2] : 0;
  nf = nf > Q ? Q : nf;
  nf = nf < 0 ? 0 : nf;
  if (nf > 0) {
    const float* corr = reinterpret_cast<const float*>(L.corr + (long long)record * L.corr_row) + head * Q * K;
#pragma unroll
    for (int t = 0; t < Q; ++t)
      if (t < nf) u[t] = ld_cg_f32(corr + t * K + 32 * rb + lane);
    const char* kg = reinterpret_cast<const char*>(L.kg + (long long)record * L.kg_row) + head * Q * 2 * K * 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int t = par + 2 * k;
      if (t < nf) {
        kb[k] = ld_cg_u16(kg + (t * 2 * K + c) * 2);
        gb[k] = ld_cg_u16(kg + (t * 2 * K + K + c) * 2);
      }
    }
    // Page quarters 0 .. 2 right behind this CTA's record loads (quarter 3 holds the conv rows until compacted).
    if (tid == 32) {
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        mbar_expect_tx(&bars[i], 16384);
        bulk_g2s(st + i * 4096, page_g + i * 16384, 16384, &bars[i]);
      }
    }
  }
  int n = has_record ? meta[2] : 0;
  n = n > Q ? Q : n;
  n = n < 0 ? 0 : n;
  const bool live = n > 0;  // implies has_record
  PROBE(8, n);
  PROBE(9, (unsigned)__float_as_uint(u[Q - 1]) ^ kb[3] ^ gb[3]);
  PROBE(3, 0);
  if (live) {
    // Conv compaction of the head's q, k and v channels (threads 128..255): taps n - 1 .. n + 1 -> 0 .. 2.
    char* conv = reinterpret_cast<char*>(L.conv) + (long long)slot * L.conv_block;
    if (par) {
      // Channel c's q, k and v rows compacted in the staged copy (taps n - 1 .. n + 1 -> 0 .. 2; taps 3 .. 9 keep
      // their values), then written back as three bulk stores: coalesced, where per-tap scattered 4-byte loads and
      // stores (32 rows per warp access) held up the memory pipe for ~2 us. Nothing else writes these rows during
      // the flush. Page quarter 3 then overwrites the staged rows once the stores have read them.
      mbar_wait(&bars[4], 0);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        float* row = conv_s + (s * K + c) * CONV_TAPS;
        const float t0 = row[n - 1], t1 = row[n], t2 = row[n + 1];
        row[0] = t0, row[1] = t1, row[2] = t2;
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (tid == K) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
        for (int s = 0; s < 3; ++s)
          bulk_s2g(conv + (long long)(s * D + head * K) * p.conv_dim, conv_s + s * K * CONV_TAPS,
                   K * (uint32_t)p.conv_dim);
        bulk_commit();
        bulk_wait_read();
        mbar_expect_tx(&bars[3], 16384);
        bulk_g2s(st + 3 * 4096, page_g + 3 * 16384, 16384, &bars[3]);
      }
    }
    // Key channel c, tokens par + 2 k < n: raw key, its square and the decay (the reference's per-channel work).
    float kv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int t = par + 2 * k;
      kv[k] = bf16_bits_to_f32(kb[k]);
      if (t < n) {
        const float raw_g = bf16_bits_to_f32(gb[k]);
        const float gate = __fmul_rn(p.lower_bound, triton_sigmoid(__fmul_rn(a, __fadd_rn(raw_g, bias))));
        sf_s[t * K + c] = triton_exp(gate);
        kn_s[t * K + c] = __fmul_rn(kv[k], kv[k]);
      }
    }
    PROBE(10, __float_as_uint(sf_s[c]));
    __syncthreads();
    PROBE(11, 0);
    // Warp 0, lane 4 t + g (t < n): the warp_sum of key group g (channels 32 g ..) of token t, then the reference's
    // (g0 + g1) + (g2 + g3) and its inverse norm.
    if (warp == 0) {
      const int t = lane >> 2, g = lane & 3;
      float v = 0.f;
      if (t < n) {
        float x[32];
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
          const float4 q = *reinterpret_cast<const float4*>(kn_s + t * K + 32 * g + i);
          x[i] = q.x, x[i + 1] = q.y, x[i + 2] = q.z, x[i + 3] = q.w;
        }
        v = butterfly_tree(x);
      }
      const float pair = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 1));     // g0 + g1 at g = 0, g2 + g3 at g = 2
      const float total = __fadd_rn(pair, __shfl_down_sync(0xffffffffu, pair, 2));  // at g = 0
      if (g == 0 && t < n) rinv[t] = rsqrt_approx(__fadd_rn(total, 1e-6f));
    }
    PROBE(12, 0);
    __syncthreads();
    PROBE(13, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int t = par + 2 * k;
      if (t < n) kn_s[t * K + c] = __fmul_rn(kv[k], rinv[t]);
    }
    if (!par) {  // P_t = prod_{t < s < n} d_s in the reference's reverse order; row 8: D_n
      float fd = 1.f;
#pragma unroll
      for (int r = 0; r < Q; ++r) {
        const int t = Q - 1 - r;
        if (t < n) {
          const float d = sf_s[t * K + c];
          sf_s[t * K + c] = fd;
          fd = __fmul_rn(fd, d);
        }
      }
      sf_s[Q * K + c] = fd;
    }
    __syncthreads();
    PROBE(4, 0);
    const int col = 64 * ch + 2 * lane;
    u64 kn[Q], pp[Q], dn;
#pragma unroll
    for (int t = 0; t < Q; ++t) {
      kn[t] = 0ull, pp[t] = 0ull;
      if (t < n) {
        const float2 x = *reinterpret_cast<const float2*>(kn_s + t * K + col);
        const float2 y = *reinterpret_cast<const float2*>(sf_s + t * K + col);
        kn[t] = pack2(x.x, x.y), pp[t] = pack2(y.x, y.y);
      }
    }
    {
      const float2 y = *reinterpret_cast<const float2*>(sf_s + Q * K + col);
      dn = pack2(y.x, y.y);
    }
    __syncthreads();
    // kn / P are in registers: their shared memory takes the corrections, [row][8] (both column-half warps of a row
    // block write the same values).
    float* u_s = kn_s;
    {
      float4* dst = reinterpret_cast<float4*>(u_s + (32 * rb + lane) * Q);
      dst[0] = make_float4(u[0], u[1], u[2], u[3]);
      dst[1] = make_float4(u[4], u[5], u[6], u[7]);
    }
    __syncthreads();
    mbar_wait(&bars[rb], 0);
    PROBE(5, 0);
    switch (n) {
      case 1: flush_fold<1>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 2: flush_fold<2>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 3: flush_fold<3>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 4: flush_fold<4>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 5: flush_fold<5>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 6: flush_fold<6>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      case 7: flush_fold<7>(st, u_s, kn, pp, dn, page_g, rb, col); break;
      default: flush_fold<8>(st, u_s, kn, pp, dn, page_g, rb, col); break;
    }
    PROBE(6, 0);
    if (tid == K) {  // the conv bulk stores are complete and visible to generic loads before the release fence
      bulk_wait_all();
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
  }
  else if (has_record) {
    mbar_wait(&bars[4], 0);  // n = 0: the speculative conv-row copy lands before the CTA exits
  }
  // Layer 0: every thread's stores are visible GPU-wide, and the whole CTA has stored, before the PDL release: core 0
  // reads its state and conv rows before its griddepcontrol.wait.
  if (!release_at_entry) {
    fence_acq_rel_gpu();
    __syncthreads();
    PROBE(7, 0);
    grid_release();
  }
}


// Helpers shared with the core (verbatim from 8f6d684).
DEVI void st_f32_if(bool when, float* ptr, float v) {
#ifdef KDA_L2_KEEP
  // The correction stores retain the optional next-flush cache hint.
  asm volatile("{ .reg .pred w; .reg .b64 pol; setp.ne.b32 w, %2, 0; "
               "createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
               "@w st.global.L2::cache_hint.f32 [%0], %1, pol; }" ::"l"(ptr), "f"(v), "r"((int)when)
               : "memory");
#else
  asm volatile("{ .reg .pred w; setp.ne.b32 w, %2, 0; @w st.global.f32 [%0], %1; }" ::"l"(ptr), "f"(v), "r"((int)when)
               : "memory");
#endif
}
DEVI void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// L2 evict_last hints (KDA_L2_KEEP): the state rows the core reads early and the records it writes are the next
// step's flush inputs; marked evict_last they stay in L2 through the step's evict_first weight streams.
#ifdef KDA_L2_KEEP
DEVI float4 ld_keep_f32x4(const float* p) {
  float4 v;
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
               "ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], pol; }"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEVI void st_keep_f32(float* p, float v) {
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
               "st.global.L2::cache_hint.f32 [%0], %1, pol; }" ::"l"(p), "f"(v) : "memory");
}
DEVI void st_keep_u16(uint16_t* p, uint16_t v) {
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
               "st.global.L2::cache_hint.u16 [%0], %1, pol; }" ::"l"(p), "h"(v) : "memory");
}
#else
DEVI float4 ld_keep_f32x4(const float* p) { return *reinterpret_cast<const float4*>(p); }
DEVI void st_keep_f32(float* p, float v) { *p = v; }
DEVI void st_keep_u16(uint16_t* p, uint16_t v) { *p = v; }
#endif
DEVI float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint16_t bf16_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
DEVI float silu_f32(float x) { return div_full(x, __fadd_rn(1.0f, triton_exp(neg(x)))); }
DEVI float silu_bf16(float x) { return bf16_round(silu_f32(x)); }
// Two round-to-nearest-even f32 -> bf16 conversions in one F2FP (ALU pipe; the scalar cvt is an F2F on the
// quarter-rate conversion pipe): `hi` in bits 31..16, `lo` in bits 15..0. Same bits as two cvt.rn.bf16.f32.
DEVI uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float gate_decay(float a_log, float raw_g, float dt, float lb) {
  return triton_exp(__fmul_rn(lb, triton_sigmoid(__fmul_rn(triton_exp(a_log), __fadd_rn(raw_g, dt)))));
}
DEVI int out_pos(int row) { return ((row & 7) << 4) | ((row >> 5) << 2) | ((row & 31) >> 3); }
DEVI uint2 ld_nc_v2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DEVI uint2 ld_cg_v2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

// mma_bf16 without `volatile` (a pure op: the compiler may interleave independent chains; same instruction).
DEVI void mma_bf16_pure(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The gate decay with exp(A_log) precomputed (`a` = triton_exp(A_log)): the same instructions as gate_decay.
DEVI float gate_decay_a(float a, float raw_g, float dt, float lb) {
  return triton_exp(__fmul_rn(lb, triton_sigmoid(__fmul_rn(a, __fadd_rn(raw_g, dt)))));
}


// ------------------------------------------------------------------------------------------------------------------
// Core: KdaSplitB(6 heads, 1 request, gate mode 0, no conv bias, q = 8) RecoverSSM verify with records, as ONE CTA
// PER HEAD (grid 6, 512 threads, no cluster). Why one CTA per head: the core's SM footprint decides where OprojFused's
// clusters land and whether the MoE front GEMM (16-CTA clusters) runs in one wave (NOTES.md, turn 1): six whole-SM
// CTAs let all 14 OprojFused clusters be placed at once, one consumer cluster per GPC, and never co-reside with the
// in-projection (the dynamic shared memory request blocks it).
//
// Thread roles (384 threads). Prologue (after the PDL wait): warps 0..3 the q stream (channel = tid), 4..7 the k
// stream, 8..11 the v stream, beta and the gate (two 16-feature F_B tiles each, the reference's 8-MMA chain per
// tile). The state rows arrive by bulk copy into shared memory (off the LSU queue, which the prologue's loads and
// stores need). Recurrence: warps 0..7, 8 value rows x 8 keys per lane (see the layout comment below). Warps 8..11
// normalize each token's output row as soon as the recurrence has produced it (one named barrier per token).
// ------------------------------------------------------------------------------------------------------------------
struct CoreParams {
  const uint16_t* x;       // projected rows bf16 [8][x_pitch]: q k v | g | f_a | beta
  uint16_t* out;           // [8][768] bf16
  const float* conv_w;     // [3][4][768]
  const float* dt_bias;    // [768]
  const float* a_log;      // [6]
  const uint16_t* f_b;     // packed BF16 MMA fragments [head][tile][k chunk][lane][8] (prepare)
  const float* norm;       // [128]
  float* conv;             // conv[j] (block 0): [block][2304][10]
  float* state;            // state[j] (block 0): [block][6][128][128]
  float* corr;             // corr[j] (record row 0): [row][6][8][128]
  uint16_t* kg;            // kg[j] (record row 0): [row][6][8][256] bf16
  const int* slots;        // the layer's group slot table [1][>= 1]
  const int* accepted;     // [1]
  const int* record_rows;  // [1]
  long long conv_block, state_block, corr_row, kg_row;  // elements
  int x_pitch, conv_dim, conv_token, slot_stride;       // elements
  float lower_bound, scale, eps;
  unsigned long long* probe;  // diagnostics only (KDA_PROBE builds)
  const uint16_t* f_b_next;   // the next layer's packed F_B (L2 prefetch target; a weight)
  const float* conv_w_next;   // the next layer's conv weights
  const float* conv_next;     // the next layer's conv view (block 0)
  const float* state_next;    // the next layer's state view (block 0)
  const int* slots_next;      // the next layer's group slot table
  const float* dt_bias_next;  // the next layer's dt_bias / norm weights
  const float* norm_next;
  int release_after_wait;     // the first KDA layer's core (behind the flush): its state / conv rows after the wait
};

#ifndef KDA_RELEASE_AT
#define KDA_RELEASE_AT 0   // PDL release: 0 right after the wait, 1 after the prologue barrier
#endif
constexpr int HT = 512;            // threads per head CTA: warps 0..7 recurrence, 8..15 helpers
constexpr int SQ_PITCH = K + 4;
// Dynamic shared memory (in floats). The request (at least 124 KB) keeps a core CTA off any SM that holds an
// in-projection CTA (112.9 KB): co-resident cores measured far worse for the MoE front (NOTES.md, turn 1).
constexpr int SM_ST = 0;                          // [128][128] the head's state rows (bulk copy)
constexpr int SM_FB = SM_ST + K * K;              // packed F_B fragments of the head: 8 x 4 KB (bf16)
constexpr int SM_OPK = SM_FB + 8192;              // [Q][128] normalized k, pair-interleaved (pidx)
constexpr int SM_OPD = SM_OPK + Q * K;            // [Q][128] decays, pair-interleaved
constexpr int SM_OPQ = SM_OPD + Q * K;            // [Q][128] normalized q (x scale), pair-interleaved
constexpr int SM_V = SM_OPQ + Q * K;              // [Q][128] v (BF16 values as FP32)
constexpr int SM_O = SM_V + Q * K;                // [Q][128] o (BF16 values) at out_pos(row)
constexpr int SM_SQ = SM_O + Q * K;               // [2][Q][SQ_PITCH] squared q / k
constexpr int SM_RED = SM_SQ + 2 * Q * SQ_PITCH;  // [2][Q][4] per-warp norm partials
constexpr int SM_BETA = SM_RED + 2 * Q * 4;       // [Q]
constexpr int SM_WIN = SM_BETA + Q;               // [3][128][10] the new conv windows (bulk-stored)
constexpr int SM_KG = SM_WIN + 3 * K * (Q + 2);   // [Q][256] bf16 key / raw-gate records (bulk-stored)
constexpr int SM_CS = SM_KG + Q * K;              // [Q][128] corrections (bulk-stored)
constexpr int SM_QP = SM_CS + Q * K;              // [Q][8 warps][4 row groups][8 lanes][4 slots] query-dot lane partials
constexpr int SM_KX = SM_QP + Q * K * 8;          // [2 parities][8 warps][4 row groups][4 rows][8 lanes] key-dot lane partials
constexpr int SM_BAR = SM_KX + 2 * 8 * 128;       // two mbarriers: F_B, state (8-byte aligned: SM_BAR is even)
constexpr int SM_END = SM_BAR + 4;
#ifndef KDA_CORE_SMEM
#define KDA_CORE_SMEM ((SM_END * 4 + 1023) / 1024 * 1024 > 124 * 1024 ? (SM_END * 4 + 1023) / 1024 * 1024 : 124 * 1024)
#endif
constexpr int CORE_SMEM = KDA_CORE_SMEM;
static_assert(SM_END * 4 <= CORE_SMEM, "core shared memory");
static_assert(SM_BAR % 2 == 0, "mbarrier alignment");
static_assert(SM_WIN % 4 == 0 && SM_KG % 4 == 0 && SM_CS % 4 == 0, "bulk copy alignment");
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Recurrence layout (the reference's 8 lanes per state row). Warp w (0..7), row group rg = lane >> 3, gl = lane & 7:
// the 8-lane group owns value rows rb = 16 w + 4 rg .. rb + 3 and lane gl their key chunks gl + 8 j (j = 0..3,
// columns 4 (gl + 8 j) ..), exactly as the reference's lane gl of each row. Its row_dot tree: per chunk the 4-term
// chain, (p0 + p2) + (p1 + p3) lane-locally, then xor 4, 2, 1 over the 8 lanes. Here xor 4 and xor 2 run as a
// reduce-scatter (each level halves the rows a lane carries) and xor 1 as an all-reduce: lane gl finishes row
// rb + o, o = gl >> 1. A lane stores its rows XOR-relative to o (slot i holds row rb + (o ^ i)), so every exchange
// is the same code on every lane (no selects); the v_new all-gather mirrors it. Shuffles are the recurrence's
// scarce resource (one SHFL per cycle per SM, not overlapping the FMA pipe): 11 per warp and token here.
// State pairs (chunk j = 2 pj, chunk 2 pj + 1) at the same element e are f32x2 registers: decay, dots and update
// are packed f32x2 instructions, each component exactly the reference's scalar .rn op in its order.
// Operand rows (k, decays, q) are stored pair-interleaved: lane gl reads 16 bytes at ((pj * 2 + eh) * 8 + gl) * 4:
// (x[j = 2 pj][e], x[2 pj + 1][e], x[2 pj][e + 1], x[2 pj + 1][e + 1]) for e = 2 eh, i.e. two f32x2 pairs.
DEVI int pidx(int key) {
  const int c = key >> 2, e = key & 3, gl = c & 7, j = c >> 3;
  return (((j >> 1) * 2 + (e >> 1)) * 8 + gl) * 4 + (e & 1) * 2 + (j & 1);
}
#ifdef KDA_X_NOSHFL  // timing-only ablation (wrong results)
#define XSHFL(v, m) (v)
#else
#define XSHFL(v, m) __shfl_xor_sync(0xffffffffu, v, m)
#endif
DEVI u64 add2(u64 a, u64 b) { u64 d; asm("add.rn.f32x2 %0,%1,%2;" : "=l"(d) : "l"(a), "l"(b)); return d; }
DEVI void lds_u64x2(const float* p, u64& a, u64& b) {
  asm volatile("ld.shared.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "r"(smem_u32(p)) : "memory");
}
DEVI float4 lds_f32x4(const float* p) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(smem_u32(p)) : "memory");
  return v;
}

#ifdef KDA_PROBE
#define HPROBE(k)                                                                         \
  do {                                                                                    \
    if (p.probe && (threadIdx.x & 31) == 0) {                                             \
      unsigned long long _t;                                                              \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)::"memory");                     \
      atomicMax(&p.probe[blockIdx.x * 16 + (k)], _t);                                      \
    }                                                                                     \
  } while (0)
// HPROBE_DEP: the stamp waits for `dep` (a branch on it), latest warp per CTA.
#define HPROBE_DEP(k, dep)                                                                \
  do {                                                                                    \
    if (p.probe && (threadIdx.x & 31) == 0) {                                             \
      if ((unsigned)(dep) * 2654435761u + 12345u == 0x7f3a5c1du) asm volatile("trap;");   \
      unsigned long long _t;                                                              \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)::"memory");                     \
      atomicMax(&p.probe[blockIdx.x * 16 + (k)], _t);                                      \
    }                                                                                     \
  } while (0)
#else
#define HPROBE(k) do { } while (0)
#define HPROBE_DEP(k, dep) do { } while (0)
#endif

// The output row of token t (the reference's owner code, one warp): lane (oa, ox) owns rows 32 ox + 8 cc + oa.
DEVI void output_row(const CoreParams& p, const float* qp, int t, int head, int lane, const float (&onw)[4],
                     const uint16_t (&ogb)[4]) {
  const int oa = lane & 7, ox = lane >> 3;
  float ogate[4];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) ogate[cc] = triton_sigmoid(bf16_bits_to_f32(ogb[cc]));
  // o of rows 32 ox + 8 cc + oa: the reference's query-dot butterfly (xor 4, 2, 1) over the row's 8 lane
  // partials, ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)), rounded to BF16.
  float o[4];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int r = 32 * ox + 8 * cc + oa, j = r & 3;
    const float* base = qp + (((t * 8 + (r >> 4)) * 4 + ((r >> 2) & 3)) * 8) * 4;
    float pg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) pg[g] = base[g * 4 + (j ^ (g >> 1))];
    o[cc] = bf16_round(__fadd_rn(__fadd_rn(__fadd_rn(pg[0], pg[4]), __fadd_rn(pg[2], pg[6])),
                                 __fadd_rn(__fadd_rn(pg[1], pg[5]), __fadd_rn(pg[3], pg[7]))));
  }
  float v = __fadd_rn(__fadd_rn(__fmul_rn(o[0], o[0]), __fmul_rn(o[2], o[2])),
                      __fadd_rn(__fmul_rn(o[1], o[1]), __fmul_rn(o[3], o[3])));
  {
    const float a4 = __shfl_xor_sync(0xffffffffu, v, 4), a2 = __shfl_xor_sync(0xffffffffu, v, 2),
                a6 = __shfl_xor_sync(0xffffffffu, v, 6);
    v = __fadd_rn(__fadd_rn(v, a4), __fadd_rn(a2, a6));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  }
  const float g2 = __shfl_xor_sync(0xffffffffu, v, 16), g1 = __shfl_xor_sync(0xffffffffu, v, 8),
              g3 = __shfl_xor_sync(0xffffffffu, v, 24);
  const float sumsq = __fadd_rn(__fadd_rn(v, g2), __fadd_rn(g1, g3));
  const float variance = __fadd_rn(__fmul_rn(sumsq, 1.0f / 128), p.eps);
  const float rstd = rcp_approx(sqrt_approx(variance));
#pragma unroll
  for (int cc = 0; cc < 4; cc += 2) {
    const uint32_t r2 = bf16x2_rn(__fmul_rn(__fmul_rn(__fmul_rn(o[cc + 1], rstd), onw[cc + 1]), ogate[cc + 1]),
                                  __fmul_rn(__fmul_rn(__fmul_rn(o[cc], rstd), onw[cc]), ogate[cc]));
    p.out[t * D + head * K + 32 * ox + 8 * cc + oa] = (uint16_t)r2;
    p.out[t * D + head * K + 32 * ox + 8 * (cc + 1) + oa] = (uint16_t)(r2 >> 16);
  }
}

// Stream S (0: q, 1: k) of channel c for all 8 tokens (warp wh of the stream's four warps): the convolution, SiLU,
// BF16, the squared norms (each warp_sum tree as one lane's tree over the warp's 32 channels through shared memory,
// then (w0 + w2) + (w1 + w3)) and the normalization (q: then x scale), into the pair-interleaved `dst`.
template <int S>
DEVI void qk_stream(const float (&v)[Q], int c, int wh, int lane, float scale, float* squares, float* reductions,
                    float* dst) {
#pragma unroll
  for (int t = 0; t < Q; ++t) squares[(S * Q + t) * SQ_PITCH + c] = __fmul_rn(v[t], v[t]);
  __syncwarp();
  if (lane < 8) {  // token t = lane: the warp_sum tree of the warp's 32 channels
    float y[32];
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 v4 = lds_f32x4(squares + (S * Q + lane) * SQ_PITCH + 32 * wh + i);
      y[i] = v4.x, y[i + 1] = v4.y, y[i + 2] = v4.z, y[i + 3] = v4.w;
    }
    reductions[4 * lane + 4 * Q * S + wh] = butterfly_tree(y);
  }
  if (S == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
  const int na = 4 * (lane & 7) + 4 * Q * S;
  const float nsq = __fadd_rn(__fadd_rn(reductions[na], reductions[na + 2]),
                              __fadd_rn(reductions[na + 1], reductions[na + 3]));
  const float lane_norm = rcp_approx(sqrt_approx(__fadd_rn(nsq, 1.0e-6f)));
  const int pc = pidx(c);
#pragma unroll
  for (int t = 0; t < Q; ++t) {
    const float f = __shfl_sync(0xffffffffu, lane_norm, t);
    dst[K * t + pc] = S == 0 ? __fmul_rn(__fmul_rn(v[t], f), scale) : __fmul_rn(v[t], f);
  }
}

// Convolution over the 3 taps and 8 inputs (window entry w of token t is t + i, i = 0..3: taps for w < 3, else input
// w - 3; an fma chain from +0), SiLU, BF16 (as FP32 values).
DEVI void conv_silu(const uint16_t (&xv)[Q], const float (&tap)[3], const float (&w)[4], float (&v)[Q]) {
  float acc[Q];
#pragma unroll
  for (int t = 0; t < Q; ++t) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = t + i;
      const float term = e < 3 ? tap[e < 3 ? e : 0] : bf16_bits_to_f32(xv[e < 3 ? 0 : e - 3]);
      a = __fmaf_rn(term, w[i], a);
    }
    acc[t] = a;
  }
#pragma unroll
  for (int t = 0; t < Q; t += 2) {
    const uint32_t r2 = bf16x2_rn(silu_f32(acc[t + 1]), silu_f32(acc[t]));
    v[t] = __uint_as_float(r2 << 16);
    v[t + 1] = __uint_as_float(r2 & 0xffff0000u);
  }
}

template <bool late>
__global__ void __launch_bounds__(HT, 1) kda_head_kernel(const __grid_constant__ CoreParams p) {
  extern __shared__ __align__(128) float hsm[];
  float* st_s = hsm + SM_ST;
  uint16_t* fb_s = reinterpret_cast<uint16_t*>(hsm + SM_FB);
  float* opk = hsm + SM_OPK;
  float* opd = hsm + SM_OPD;
  float* opq = hsm + SM_OPQ;
  float* sv = hsm + SM_V;
  float* squares = hsm + SM_SQ;
  float* reductions = hsm + SM_RED;
  float* sbeta = hsm + SM_BETA;
  float* win = hsm + SM_WIN;
  uint16_t* kgs = reinterpret_cast<uint16_t*>(hsm + SM_KG);
  float* cs = hsm + SM_CS;
  float* qp = hsm + SM_QP;
  float* kx = hsm + SM_KX;
  uint64_t* fb_bar = reinterpret_cast<uint64_t*>(hsm + SM_BAR);
  uint64_t* st_bar = fb_bar + 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, head = blockIdx.x;
  HPROBE(0);
#ifdef KDA_PROBE
  if (p.probe && tid == 0) { unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); p.probe[blockIdx.x * 16 + 14] = sm; }
#endif

  // Before the wait: address tables (slots, accepted, record rows) and weights; for every core but the first, its
  // own state / conv rows too (ordered before this launch: the first core releases its dependents only after its
  // wait, i.e. after the flush grid completed).
  const int offset = p.accepted[0] - 1;
  const int conv_slot = p.slots[0];
  const int rec = p.record_rows[0];
  const int slot = p.slots[offset * p.slot_stride];
  if (slot <= 0) {  // vLLM's null block: zero output rows, nothing else
    grid_wait();
    grid_release();
    for (int i = tid; i < Q * K; i += HT) p.out[(i >> 7) * D + head * K + (i & (K - 1))] = 0;
    return;
  }
  float* conv_page = p.conv + (long long)conv_slot * p.conv_block;
  const float* state_g = p.state + (long long)slot * p.state_block + (long long)head * K * K;
  if (tid == 0) {  // bulk copies: the head's packed F_B fragments (a weight); the state rows (not core 0's: below)
    mbar_init(fb_bar, 1);
    mbar_init(st_bar, 1);
    mbar_init_fence();
    mbar_expect_tx(fb_bar, 8 * 4096);
    bulk_g2s(fb_s, p.f_b + (long long)head * 8 * 2048, 8 * 4096, fb_bar);
    if (!late) {
      mbar_expect_tx(st_bar, K * K * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) bulk_g2s(st_s + i * 4096, state_g + i * 4096, 16384, st_bar);
    }
  }
  // Prologue roles: warps 0..3 q channel c, 4..7 k channel c, 8..11 the gate only (tiles 2 gw, 2 gw + 1: it is the
  // prologue's longest chain), 12..15 v channel c and beta. Then warps 0..7 run the recurrence and warp 8 + t
  // finishes token t's output row.
  const bool conv_role = warp < 8 || warp >= 12;
  const int sec = warp < 4 ? 0 : warp < 8 ? 1 : 2;  // conv section (q / k / v)
  const int c = tid & (K - 1);
  float tap[3] = {0.f, 0.f, 0.f}, cw[4] = {0.f, 0.f, 0.f, 0.f};
  float* crow = conv_page + (long long)(sec * D + head * K + c) * p.conv_dim;
  if (conv_role) {
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = p.conv_w[(sec * 4 + i) * D + head * K + c];
    if (!late) {
#pragma unroll
      for (int i = 0; i < 3; ++i) tap[i] = crow[(offset + i) * p.conv_token];
    }
  }
  const int group = lane >> 2, quarter = lane & 3, gw = warp - 8, ot = warp - 8;
  float gdt[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
  float a_exp = 0.f;
  const int oa = lane & 7, ox = lane >> 3;  // output role: lane (oa, ox) owns rows 32 ox + 8 cc + oa
  float onw[4] = {0.f, 0.f, 0.f, 0.f};
  if (warp >= 8) {
    if (warp < 12) {
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int T = 2 * gw + tt;
        gdt[tt][0] = p.dt_bias[head * K + 16 * T + group];
        gdt[tt][1] = p.dt_bias[head * K + 16 * T + group + 8];
      }
      a_exp = triton_exp(p.a_log[head]);
    }
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) onw[cc] = p.norm[32 * ox + 8 * cc + oa];
  }
  __syncthreads();  // the mbarriers are initialized before any thread waits on them
  // The recurrence warps' state rows (rb + (o ^ i), see below). Not core 0: its state copy is issued only after its
  // wait. KDA_H_PRE: into registers before the wait (the SM idles until the in-projection completes).
  const int rg = lane >> 3, gl = lane & 7, o = gl >> 1;
  const int rb = 16 * warp + 4 * rg;
  u64 H[4][2][4];  // slot i: row rb + (o ^ i); [pj][e]: (S[row][4 (gl + 16 pj) + e], S[row][4 (gl + 16 pj + 8) + e])
  auto load_h = [&]() {
    mbar_wait(st_bar, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float* row = st_s + (rb + (o ^ i)) * K;
#pragma unroll
      for (int pj = 0; pj < 2; ++pj) {
        const float4 x = lds_f32x4(row + 4 * (gl + 16 * pj)), y = lds_f32x4(row + 4 * (gl + 16 * pj + 8));
        H[i][pj][0] = pack2(x.x, y.x), H[i][pj][1] = pack2(x.y, y.y);
        H[i][pj][2] = pack2(x.z, y.z), H[i][pj][3] = pack2(x.w, y.w);
      }
    }
  };
#if !defined(KDA_H_LATE) && !defined(KDA_H_MID)
#define KDA_H_PRE
#endif
#ifdef KDA_H_PRE
  if (!late && warp < 8) load_h();
#endif
  HPROBE(1);
  grid_wait();
#if KDA_RELEASE_AT == 0
  grid_release();
#endif
  HPROBE(2);
  if (late) {
    if (tid == 0) {
      mbar_expect_tx(st_bar, K * K * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) bulk_g2s(st_s + i * 4096, state_g + i * 4096, 16384, st_bar);
    }
    if (conv_role) {
#pragma unroll
      for (int i = 0; i < 3; ++i) tap[i] = crow[(offset + i) * p.conv_token];
    }
  }
  uint16_t* kg_rec = p.kg + (long long)rec * p.kg_row + head * Q * 2 * K;
  float* corr_rec = p.corr + (long long)rec * p.corr_row + head * Q * K;

  // ---------------- prologue ----------------
  // All inputs first (projected rows: read only after the wait).
  uint16_t xv[Q];
  uint2 ar[8];
  uint16_t ogb[4] = {0, 0, 0, 0}, bbits = 0;
  if (conv_role) {
#pragma unroll
    for (int t = 0; t < Q; ++t) xv[t] = p.x[(long long)t * p.x_pitch + sec * D + head * K + c];
    if (warp == 12 && lane < Q) bbits = p.x[(long long)lane * p.x_pitch + 4 * D + K + head];
  } else {
    const uint16_t* fa = p.x + (long long)group * p.x_pitch + 4 * D;  // f_a of token `group`
#pragma unroll
    for (int cc = 0; cc < 8; ++cc) ar[cc] = *reinterpret_cast<const uint2*>(fa + 16 * cc + 4 * quarter);
  }
  if (warp >= 8) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) ogb[cc] = p.x[(long long)ot * p.x_pitch + 3 * D + head * K + 32 * ox + 8 * cc + oa];
  }
#if !defined(KDA_H_LATE) && !defined(KDA_H_MID) && !defined(KDA_H_PRE)
  if (!late && warp < 8) load_h();
#endif
  if (conv_role) {
    HPROBE_DEP(6 + sec, xv[0] ^ xv[7]);
    float v[Q];
    conv_silu(xv, tap, cw, v);
    HPROBE_DEP(15, __float_as_uint(v[7]));
#ifdef KDA_H_MID
    if (warp < 8) load_h();  // the inputs are consumed: the state's LDS no longer delays them
#endif
    if (sec == 0) {
      qk_stream<0>(v, c, warp & 3, lane, p.scale, squares, reductions, opq);
    } else if (sec == 1) {
      qk_stream<1>(v, c, warp & 3, lane, p.scale, squares, reductions, opk);
#pragma unroll
      for (int t = 0; t < Q; ++t) kgs[t * 2 * K + c] = (uint16_t)(__float_as_uint(v[t]) >> 16);
    } else {
#pragma unroll
      for (int t = 0; t < Q; ++t) sv[t * K + c] = v[t];
      if (warp == 12 && lane < Q) sbeta[lane] = triton_sigmoid(bf16_bits_to_f32(bbits));
    }
    // The conv window [tap 1, tap 2, x_0 .. x_7] of this channel, staged for one bulk store per section (the
    // scattered 4-byte stores held up the prologue by ~1.8 us); after the stream, off its critical path. Its taps
    // are read; nothing else reads them.
    {
      float* wr = win + (sec * K + c) * (Q + 2);
      wr[0] = tap[1], wr[1] = tap[2];
#pragma unroll
      for (int u = 0; u < Q; ++u) wr[2 + u] = bf16_bits_to_f32(xv[u]);
    }
  } else {
    // Gate: per tile one chain of 8 MMAs (A: packed F_B fragments, B: f_a of the 8 tokens).
    mbar_wait(fb_bar, 0);
    HPROBE_DEP(12, ar[7].x ^ ar[0].y);
    // The two tiles' chains interleaved (each its own accumulator, 8 MMAs in K order: the reference's chain).
    float accs[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int cc = 0; cc < 8; ++cc)
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(fb_s + (2 * gw + tt) * 2048 + (cc * 32 + lane) * 8);
        const uint32_t wr[4] = {w4.x, w4.y, w4.z, w4.w};
        mma_bf16_pure(accs[tt], wr, ar[cc].x, ar[cc].y);
      }
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int T = 2 * gw + tt;
      const float (&acc)[4] = accs[tt];
      uint32_t graw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) graw[i] = bf16x2_rn(acc[2 * i + 1], acc[2 * i]);
      if (tt == 1) HPROBE_DEP(7, graw[0] ^ graw[1]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int feature = 16 * T + group + 8 * i;
        const int pf = pidx(feature);
#pragma unroll
        for (int col = 0; col < 2; ++col) {
          const uint16_t gbits = (uint16_t)(col ? graw[i] >> 16 : graw[i]);
          const int token = 2 * quarter + col;
          opd[token * K + pf] = gate_decay_a(a_exp, bf16_bits_to_f32(gbits), gdt[tt][i], p.lower_bound);
          kgs[token * 2 * K + K + feature] = gbits;
        }
      }
    }
    HPROBE(13);
  }
#if defined(KDA_H_LATE)
  if (warp < 8) load_h();
#elif defined(KDA_H_MID)
#elif defined(KDA_H_PRE)
  if (late && warp < 8) load_h();
#else
  if (late && warp < 8) load_h();
#endif

  fence_async_smem();  // this thread's window / record staging, visible to the bulk stores issued below
  if (warp < 8) {
    // ---------------- recurrence (warps 0..7) ----------------
    HPROBE(9);
    __syncthreads();  // the prologue's operands (q, k, decays, v, beta) are complete
#if KDA_RELEASE_AT == 1
    grid_release();
#endif
    HPROBE(3);
#ifdef KDA_PROBE
    if (p.probe && tid == 0) {
      unsigned long long c0, g0;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0)::"memory");
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)::"memory");
      p.probe[blockIdx.x * 16 + 10] = c0, p.probe[blockIdx.x * 16 + 11] = g0;
    }
#endif
#ifndef KDA_NO_PREFETCH
    // Cross-layer L2 prefetch (allowed by the task; NOTES.md says what it relies on): the next layer's early loads
    // (its state block of this head, packed F_B, conv rows / weights, dt_bias, norm), issued while this core's
    // recurrence keeps HBM idle. Fire and forget; none after the last layer (nothing across steps).
    if (warp == 7 && p.f_b_next) {
      const int nslot = p.slots_next[0];
      if (lane < 4) {
        if (nslot > 0)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(
                           p.state_next + (long long)nslot * p.state_block + (long long)head * K * K + lane * 4096)
                       : "memory");
      } else if (lane < 6) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(p.f_b_next + (long long)head * 16384 +
                                                                           (lane - 4) * 8192)
                     : "memory");
      } else if (lane < 9) {
        if (nslot > 0)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], 5120;" ::"l"(
                           reinterpret_cast<const char*>(p.conv_next) + (long long)nslot * p.conv_block * 4 +
                           (long long)((lane - 6) * D + head * K) * p.conv_dim * 4)
                       : "memory");
      } else if (lane < 21) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.conv_w_next + (long long)(lane - 9) * D +
                                                                         head * K)
                     : "memory");
      } else if (lane == 21) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.dt_bias_next + head * K) : "memory");
      } else if (lane == 22) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(p.norm_next) : "memory");
      }
    }
#endif
    const float* opk_l = opk + 4 * gl;
    const float* opd_l = opd + 4 * gl;
    const float* opq_l = opq + 4 * gl;
    auto ld_ops = [&](const float* base, u64 (&x)[2][4]) {  // the lane's pairs of one operand row
#pragma unroll
      for (int pj = 0; pj < 2; ++pj)
#pragma unroll
        for (int eh = 0; eh < 2; ++eh) lds_u64x2(base + (pj * 2 + eh) * 32, x[pj][2 * eh], x[pj][2 * eh + 1]);
    };
    // Software-pipelined: token t's update and query dot and token t + 1's decay and key dot share one pass over the
    // state (per element: update, its query term, decay, its key term: the reference's order), and the two dots'
    // shuffle trees run interleaved. Token 0's decay and key dot run first.
    u64 Kc[2][4], Kn[2][4], Dn[2][4], Qc[2][4];
    float Lk[4], Lq[4], vn[4];
    auto lane_sum = [&](const u64 (&acc)[2]) -> float {  // (p0 + p2) + (p1 + p3) of the lane's four chunks
      const float2 s2 = unpack2(add2(acc[0], acc[1]));
      return __fadd_rn(s2.x, s2.y);
    };
    ld_ops(opd_l, Dn);
    ld_ops(opk_l, Kn);
    {
      u64 a[4][2];
#pragma unroll
      for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int pj = 0; pj < 2; ++pj) {
            H[i][pj][e] = mul2(H[i][pj][e], Dn[pj][e]);
            a[i][pj] = e == 0 ? mul2(H[i][pj][0], Kn[pj][0]) : fma2(H[i][pj][e], Kn[pj][e], a[i][pj]);
          }
#pragma unroll
      for (int i = 0; i < 4; ++i) Lk[i] = lane_sum(a[i]);
    }
#ifndef KDA_SMEM_REDUCE
    // xor 4 / 2: reduce-scatter; xor 1: all-reduce. Lane gl ends with row rb + o.
    auto reduce = [&](float (&L)[4]) -> float {
#pragma unroll
      for (int i = 0; i < 2; ++i) L[i] = __fadd_rn(L[i], XSHFL(L[2 + i], 4));
      const float d = __fadd_rn(L[0], XSHFL(L[1], 2));
      return __fadd_rn(d, XSHFL(d, 1));
    };
    auto new_values = [&](int t, float dk) {  // v_new of row rb + o, its correction, then the all-gather
      vn[0] = __fmul_rn(__fsub_rn(sv[t * K + rb + o], dk), sbeta[t]);
      if ((gl & 1) == 0) cs[t * K + rb + o] = vn[0];
      vn[1] = XSHFL(vn[0], 2);
      vn[2] = XSHFL(vn[0], 4);
      vn[3] = XSHFL(vn[1], 4);
    };
    auto key_step = [&](int t) { new_values(t, reduce(Lk)); };
#else
    // The key dot's 8-lane tree through shared memory (no shuffles; about half the latency of the shuffle
    // reduce-scatter + all-gather): every lane writes its 4 row partials, then evaluates the reference's butterfly
    // ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)) for each of its 4 rows and their v_new.
    auto key_step = [&](int t) {
      float* kb = kx + (((t & 1) * 8 + warp) * 4 + rg) * 32;  // [row j][lane g]
#pragma unroll
      for (int i = 0; i < 4; ++i) kb[(o ^ i) * 8 + gl] = Lk[i];
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 x = lds_f32x4(kb + (o ^ i) * 8), y = lds_f32x4(kb + (o ^ i) * 8 + 4);
        const float dk = __fadd_rn(__fadd_rn(__fadd_rn(x.x, y.x), __fadd_rn(x.z, y.z)),
                                   __fadd_rn(__fadd_rn(x.y, y.y), __fadd_rn(x.w, y.w)));
        vn[i] = __fmul_rn(__fsub_rn(sv[t * K + rb + (o ^ i)], dk), sbeta[t]);
      }
      if ((gl & 1) == 0) cs[t * K + rb + o] = vn[0];
    };
#endif
#ifdef KDA_X_HALF  // timing-only ablation (wrong results): warps 4..7 skip the recurrence
    if (warp >= 4) {
#pragma unroll
      for (int t = 0; t < Q; ++t) asm volatile("bar.arrive %0, 288;" ::"r"(3 + t) : "memory");
    } else
#endif
    {
    key_step(0);
#pragma unroll
    for (int t = 0; t < Q; ++t) {
#pragma unroll
      for (int pj = 0; pj < 2; ++pj)
#pragma unroll
        for (int e = 0; e < 4; ++e) Kc[pj][e] = Kn[pj][e];
#ifdef KDA_X_NOLDS  // timing-only ablation: token 0's operands for every token
      if (t == 0) ld_ops(opq_l, Qc);
#else
      ld_ops(opq_l + t * K, Qc);
      if (t + 1 < Q) {
        ld_ops(opd_l + (t + 1) * K, Dn);
        ld_ops(opk_l + (t + 1) * K, Kn);
      }
#endif
      {
        u64 vv[4], a[4][2], b[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) vv[i] = pack2(vn[i], vn[i]);
        // Per element: update, its query term, decay, its key term (the reference's order), breadth first.
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int pj = 0; pj < 2; ++pj) {
              H[i][pj][e] = fma2(Kc[pj][e], vv[i], H[i][pj][e]);
              a[i][pj] = e == 0 ? mul2(H[i][pj][0], Qc[pj][0]) : fma2(H[i][pj][e], Qc[pj][e], a[i][pj]);
              if (t + 1 < Q) {
                H[i][pj][e] = mul2(H[i][pj][e], Dn[pj][e]);
                b[i][pj] = e == 0 ? mul2(H[i][pj][0], Kn[pj][0]) : fma2(H[i][pj][e], Kn[pj][e], b[i][pj]);
              }
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          Lq[i] = lane_sum(a[i]);
          if (t + 1 < Q) Lk[i] = lane_sum(b[i]);
        }
      }
      // The query dot's lane partials go to shared memory: its 8-lane tree is the output warps' work (off the
      // recurrence's critical path; shuffles are its scarcest resource). Slot i of lane gl is row rb + (o ^ i).
      *reinterpret_cast<float4*>(qp + (((t * 8 + warp) * 4 + rg) * 8 + gl) * 4) = make_float4(Lq[0], Lq[1], Lq[2], Lq[3]);
      if (t + 1 < Q) {
        key_step(t + 1);
      } else {
        fence_async_smem();  // the corrections, visible to the bulk store after token 7's barrier
      }
      // Token t's output row is complete in shared memory: its owner warp (8 + t % 4) may normalize it.
#ifndef KDA_X_NOARRIVE
      asm volatile("bar.arrive %0, 288;" ::"r"(3 + t) : "memory");
#endif
    }
    }
#ifdef KDA_PROBE
    if (p.probe && tid == 0) {
      unsigned long long c1, g1;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1)::"memory");
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)::"memory");
      p.probe[blockIdx.x * 16 + 10] = c1 - p.probe[blockIdx.x * 16 + 10];
      p.probe[blockIdx.x * 16 + 11] = g1 - p.probe[blockIdx.x * 16 + 11];
    }
#endif
    HPROBE(4);
  } else {
    __syncthreads();  // operands complete (pairs with the recurrence warps' barrier)
#if KDA_RELEASE_AT == 1
    grid_release();
#endif
    if (tid == 8 * 32) {  // the conv windows (3 x 128 contiguous rows) and the key / raw-gate records
#pragma unroll
      for (int sc = 0; sc < 3; ++sc)
        bulk_s2g(conv_page + (long long)(sc * D + head * K) * p.conv_dim, win + sc * K * (Q + 2), K * (Q + 2) * 4);
      bulk_s2g(kg_rec, kgs, Q * 2 * K * 2);
      bulk_commit();
    }
    // ---------------- output row of token ot = warp - 8, as soon as the recurrence has produced it ----------------
#ifndef KDA_X_NOARRIVE
    asm volatile("bar.sync %0, 288;" ::"r"(3 + ot) : "memory");
#endif
    if (ot == Q - 1 && lane == 0) {  // every token's corrections are in shared memory
      bulk_s2g(corr_rec, cs, Q * K * 4);
      bulk_commit();
    }
    output_row(p, qp, ot, head, lane, onw, ogb);
    if (lane == 0) bulk_wait_all();  // the bulk stores complete before the CTA exits
    HPROBE(5);
  }
}

}  // namespace kda

// ------------------------------------------------------------------------------------------------------------------
// Host launchers (PDL: programmatic stream serialization behind the previous kernel on the stream)
// ------------------------------------------------------------------------------------------------------------------
extern "C" int kda_flush_params_size() { return (int)sizeof(kda::FlushParams); }

extern "C" int kda_flush_launch(const void* params, void* stream) {
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute((const void*)kda::kda_flush_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kda::FLUSH_SMEM);
    if (e != cudaSuccess) return (int)e;
    attr = true;
  }
  const kda::FlushParams& p = *reinterpret_cast<const kda::FlushParams*>(params);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.layers * kda::H);
  cfg.blockDim = dim3(kda::FLUSH_THREADS);
  cfg.dynamicSmemBytes = kda::FLUSH_SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kda::kda_flush_kernel, p);
}


extern "C" int kda_core_params_size() { return (int)sizeof(kda::CoreParams); }

template <bool late>
static int core_launch(const kda::CoreParams& p, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute((const void*)kda::kda_head_kernel<late>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kda::CORE_SMEM);
    if (e != cudaSuccess) return (int)e;
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kda::H);
  cfg.blockDim = dim3(kda::HT);
  cfg.dynamicSmemBytes = kda::CORE_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kda::kda_head_kernel<late>, p);
}

extern "C" int kda_core_launch(const void* params, const void* x, void* out, void* stream) {
  kda::CoreParams p = *reinterpret_cast<const kda::CoreParams*>(params);
  p.x = reinterpret_cast<const uint16_t*>(x);
  p.out = reinterpret_cast<uint16_t*>(out);
  return p.release_after_wait ? core_launch<true>(p, (cudaStream_t)stream) : core_launch<false>(p, (cudaStream_t)stream);
}
