"""FastTail7: FastTail6 with token-pair GEMV operands (turn 9). Bit-identical to Base's WaveMoeTailExact.

Turn 14: FT_TSPLIT=1, FT_RAW_LATE=0, FT_NORM_PACKED=1, FT_OWNER_BF16=1 are now the defaults. Adjacent lanes compute
the two token inverses once each and exchange them; raw-sum loads precede the T wait; the seven full normalize warps
visit output quad/vlane slots in storage order. The owner uses native BF16 addition after rounding its GEMV total
(all 2^32 BF16 input pairs match Base's FP32 add + BF16 rounding, including nonfinite values and signed zero).
The sums, products, rounding and synchronization remain exact. Set these switches to 0,1,0,0 respectively for turn 13.
Matched B8 latency improves ~65-80 ns with no-late latency ~50-60 ns lower; see NOTES.md and runs/prof_turn14_allpacked/.

Turn 13 (FT_POLL_TAIL=5, default): the polling and source summation are one inline-PTX block (poll_seg_shared). After
the late source lands, the old grouped spin regions cost ~27 cycles per source still to add (stamps), mostly taken
branches (NCU: no_instructions 40% of the add region). Now: per segment (FT_POLL_SEG, default 0-8) the warp votes on its
first-pass fragments; if nothing is pending it adds the segment in place (no taken branch, overlapping the adds with
later first-pass loads); otherwise one shared out-of-line block (bra.uni, so the warp stays converged) computes the
full pending mask, polls every pending fragment until one source is left (FT_POLL_PREWAIT), waits for the rest in order
(per-lane predicated ld.volatile, vote.any exit) and jumps from the last pending source's wait into a straight-line
suffix sum. Every column still adds sources 0..15 in order from +0. Rejected variants (FT_POLL_TAIL=1..4,
FT_POLL_MASK, FT_POLL_DUFF, FT_WALK) are described in NOTES.md, turn 13.

FT_TPAIR=1 (default): the normalized input is stored as xs2[token pair][slice][quad][vlane][4 words], one word =
(token 2 tp, token 2 tp + 1) of one column. With the row-pair weight words (FT_ROWPAIR), one (weight, x) register
pair feeds 4 FMAs (row bit 0 x token bit 0 as static half selectors), so ptxas keeps both operands in the reuse
cache: FHFMA register-bank conflicts 238 -> ~180 of 512, GEMV phase ~1422 -> ~1290 cycles (stamps). Each chain still
runs over (slice, column) in Base's front_gemv order; the butterfly keeps Base's lane tree. Row-pair / token-pair
slots are XOR-swizzled by lane bits 3 / 2 (address-only), so stages 8 and 4 need no selects; stages 2 and 1 resolve
the half-selector bits with selects (FT_BFLY_SEL_FIRST=1, the reverse, is ~14 ns slower in the loop tool).
FT_XSWAP=1 stores column c in slot c ^ 1 so x registers have the opposite bank parity of the weight registers.
Turn 11: FT_TSPLIT=1 makes each normalize lane sum one token's T values and swap inverses with lane ^ 1 (half
the T LDS.128 and FADDs, one shuffle): exact, neutral in the loop tool (NOTES.md, turn 11).

The token-pair words need both tokens in one thread, but each poller holds one token. Pollers store their raw BF16
sums (raw: [4 tokens][448]) right after their T push and arrive on a CTA-local mbarrier (bar + 3, count 256); 224
normalize threads (token pair n // 112, columns 4 (n % 112) .. + 3) wait on it after the T wait (FT_RAW_LATE=1, the
loads overlap the T sums), compute both tokens' inverses with straight-line compensated paths and one shared rare
guard (exact_inverse_pair), and write one STS.128. A CTA barrier instead of the mbarrier serialized all warps'
weight loads behind it (+60 ns); garbage T totals of tokens past the batch are replaced by 1 so B5..7 never take the
div.rn path. FT_SQHADD=1: the leaf square sums use add.rn.f32.bf16 (exact; timing-neutral).

Measured (NOTES.md, turn 9): loop tool -28 ns vs FastTail6; matched --no-baseline bench B8 D1.5 2.176 vs 2.208 us,
pre -4%; the official alternating bench ties FastTail6 (2.24 / 2.24 us). FT_TPAIR=0 restores FastTail6's GEMV.
Rejected switches kept for reference: FT_WSEM (mbarrier wait semantics: relaxed + sync_restrict fence lets ptxas
sink the half-0 weight loads past the T wait, +99 ns; acquire.cta -7 ns, formally weaker), FT_CLWAIT_ENTRY (cluster
wait at entry: +830 ns in the late-row cases; see the convergence note in NOTES.md), FT_ABLATE=5/7 (timing only).

Turn 8: FT_POLL_GROUP=4 guards each four-source group with one ready check. Fully ready groups skip all their
per-source spin regions; pending groups retain the original single-fragment polls. The arithmetic still adds
sources 0..15 from zero in order. FT_POLL_GROUP=1 selects the previous path (NOTES.md, turn 8).

Turn 7 defaults (each bit-exact; set the switch to 0 for turn 6's code, NOTES.md turn 7 for measurements):
  FT_HADD=1        per-source latent/RS sums with add.rn.f32.bf16 (FHADD.BF16: BF16 half + FP32, exact) instead of
                   unpack + FADD: halves the summation work that follows the late source (B8 -48..64 ns).
  FT_FAST_FIRST=1  the compensated inverse straight-line, its range guard beside it, div.rn only in the rare branch
                   (the guard and its branch used to precede the MUFU on the norm path).
  FT_PRE_ADDR=1    T and K-partial DSMEM targets (mapa), the output multicast address and the RS-lane stores leave
                   the post-detection path (computed before the spin / after the T push).
  FT_ROWPAIR=1     prepare packs a column of two rows per weight word ([row pair][slice][quad][vlane][4][2]), so a
                   run on one weight word spans 8 independent chains; rows are no longer XOR-swizzled (static half
                   selectors), butterfly stages 8 and 4 select, 2 and 1 stay XOR.

FT_TMA_ENTRY=1 issues the weight TMA in the barrier-initialization branch. FT_BALANCED_REARM=1 flattens
[source, eight rows, fragment], so each thread re-arms two latent fragments instead of testing 16 source ranges.
Both default on: 158 -> 138 registers, no-late latency improves ~7-14% across sessions; scored B8 stays tied.
Set both to 0 for turn 5. Arithmetic, polling, output multicast, PDL release and exit ordering are unchanged.

FT_XOR: lane L keeps, in register slot (i, t), the chain of row i ^ (p >> 2) and token t ^ (p & 3) (p = L % 16), i.e.
destination slot ^ p. Every butterfly stage then keeps slots [0, D) and sends slots [D, 2D) to lane L ^ D with no
selects; each destination's tree (lanes L, L ^ 8, then ^ 4, ^ 2, ^ 1) and the final lane -> destination map are
FastTail5's, so the sums are bit-identical. Only the smem gather addresses of weights and x change (30 FSELs fewer).

FT_EARLY_W (where the 64 KiB weight tile goes from shared memory into registers; 512 LDS wavefronts per CTA):
  0  FastTail5: all of it during the RMS hop (the hop is ~330 cycles, so the LDS spill into the norm phase).
  5  default: slice hh = 0 during the RMS hop, slice hh = 1 after the GEMV's x loads (used by the second half of
     the FMAs). B8 -0..32 ns, pre -64..96 ns versus FastTail5 (NOTES.md, turn 5).
  1  all of it before the poll spin, waiting for the TMA tile: B8 -32..64 ns, but pre +0.3 us, and it would delay
     detection whenever a late rank lands before the (cold) tile. Not the default.
  2, 4  rejected (in-spin / before-a-remote-spin variants: their code in the polling region slows polling);
  3  rejected (LDG straight into registers at entry: D1.5 +0.4 us, pre +1.1 us).

(FastTail5's description follows.)
FastTail5: FastTail3's exact schedule with contiguous, zero-padded weight tiles.

prepare packs [7 row groups, 8 K chunks, 64 rows, 2 slices, 32 virtual lanes, 8 BF16 values].
Each 64 KiB tile uses one bulk TMA copy instead of 64 strided 896-byte copies. The retained copy is 3.5 MiB/layer.
Weights still enter registers during the RMS exchange. Normalized rows use two 256-column slices instead of 224.

Virtual lanes 28..31 have literal +0 in BOTH operands, so their FMA chains stay +0 even if real inputs contain
nonfinite values. The GEMV reduction therefore needs no 16 padding selects. All active FMA chains and every
addition/rounding keep Base's order. The zero fill also defines inactive token rows at B5..7.

Polling, re-arm, RMS, DSMEM exchanges, output multicast and PDL ordering are FastTail3's. Spin-without-sleep
(POLL0 behavior) remains inherited and needs end-to-end integration validation. FT_IMPL=3 selects the previous
kernel; performance evidence and rejected alternatives are recorded in NOTES.md, turn 4.
"""
import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives as prim
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc, asm, bf16, bits_float, copy_g2s, fma_bf16, init_barriers, inv_rms, launch, load_words, pack_pair,
    push_float, round_pair_square, smem_words, store_shared_words, store_words, thread, view, wait)

CAP, H, SHARD, TP = 64, 3584, 448, 16
SENT = 0x80000000
RED_H = 336     # words between the two half-warps' transposed blocks (16 x 20 + 16: the halves use opposite banks)
RED_D = 20      # words per destination row (16 sources + 4 pad: 8 consecutive rows cover all 32 banks)
RED_W = 704     # words per warp


@asm(Uint64)
def globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@asm(Uint32)
def smid():
    return "mov.u32 $0, %smid;", "=r", ()


@asm(Uint64)
def clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm()
def store_u64(pointer, value):
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (pointer, Uint64(value))


@asm(Uint64)
def load_u64(pointer):
    return "ld.volatile.global.u64 $0, [$1];", "=l,l,~{memory}", (pointer,)


@asm()
def store_shared_f32(pointer, value):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (pointer, Float32(value))


@asm()
def store_shared_u16(pointer, value):
    return "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }", "r,r,~{memory}", (pointer, Uint32(value))


@asm(Float32, pure=True)
def add_bf16(word, c, *, high=False):
    """One BF16 half of `word` + FP32 `c` (add.rn.f32.bf16 = FHADD.BF16): the BF16 value is exact in FP32, so this is
    the FP32 add c + x with one rounding, without unpacking."""
    half = "h" if high else "l"
    code = f"{{ .reg .b16 l,h; mov.b32 {{l,h}},$1; add.rn.f32.bf16 $0,{half},$2; }}"
    return code, "=f,r,f", (Uint32(word), Float32(c))


@asm(Uint32, pure=True)
def owner_bf16(total, rs_word):
    """Round the GEMV total, add the already-rounded RS value in BF16, return its bits."""
    code = ("{ .reg .b16 y, l, r; cvt.rn.bf16.f32 y, $1; mov.b32 {l,r}, $2; "
            "add.rn.bf16 y, y, r; cvt.u32.u16 $0, y; }")
    return code, "=r,f,r", (Float32(total), Uint32(rs_word))


@asm(Float32, pure=True)
def fma_bf16_sel(a, b, c, *, a_high=False, b_high=False):
    """fma.rn.f32.bf16 with independent half selectors for the two BF16 operands."""
    code = "{ .reg .b16 al,ah,bl,bh; mov.b32 {al,ah},$1; mov.b32 {bl,bh},$2; "
    code += f"fma.rn.f32.bf16 $0,a{'h' if a_high else 'l'},b{'h' if b_high else 'l'},$3; }}"
    return code, "=f,r,r,f", (Uint32(a), Uint32(b), Float32(c))


@asm(Uint32)
def mapa_shared(pointer, peer):
    """Peer CTA's shared::cluster address of a local shared pointer (side effects: computed where it stands)."""
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (pointer, Int32(peer))


@asm()
def st_async_mapped(dst, value, barrier):
    """push_float with pre-mapped destination and barrier addresses: one 4-byte st.async completing on `barrier`."""
    code = "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];"
    return code, "r,f,r,~{memory}", (Uint32(dst), Float32(value), Uint32(barrier))


@asm(Int32)
def pin_i32(value):
    """Identity with side effects on a 32-bit value: materialized where it stands."""
    return "mov.b32 $0, $1;", "=r,r", (Int32(value),)


@asm(Int64)
def pin_i64(value):
    """Identity with side effects on a 64-bit value: materialized here."""
    return "mov.b64 $0, $1;", "=l,l", (Int64(value),)


@asm(Int32)
def try_wait_hint(barrier, hint):
    """Phase-0 parity probe with a suspend-time hint (ns): the warp sleeps until the phase completes instead of
    re-probing shared memory, and wakes ~50 cycles sooner than without a hint (scratch/t3/ping.cu: DSMEM round trip
    597 vs 701 cycles)."""
    code = "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[$1],0,$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (barrier, Uint32(hint))


@asm(Int32)
def test_wait0_relaxed(barrier):
    code = "{ .reg .pred p; mbarrier.test_wait.parity.relaxed.cta.shared::cta.b64 p,[$1],0; selp.u32 $0,1,0,p; }"
    return code, "=r,r,~{memory}", (barrier,)


@asm(Int32)
def test_wait0(barrier):
    code = "{ .reg .pred p; mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p,[$1],0; selp.u32 $0,1,0,p; }"
    return code, "=r,r,~{memory}", (barrier,)


@asm(Int32)
def try_wait_hint_relaxed(barrier, hint):
    """try_wait_hint with .relaxed.cluster semantics: pair with fence_acquire_shared_cluster (no L1 invalidation)."""
    code = "{ .reg .pred p; mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p,[$1],0,$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (barrier, Uint32(hint))


@asm(Int32)
def try_wait_hint_cta(barrier, hint):
    code = "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[$1],0,$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (barrier, Uint32(hint))


@asm()
def fence_acquire_shared_cluster():
    """Acquire restricted to shared::cluster memory: orders the st.async data read after a relaxed mbarrier wait."""
    return "fence.acquire.sync_restrict::shared::cluster.cluster;", "~{memory}", ()


WAIT_MODE = int(os.environ.get("FT_WAIT_MODE", "0"))  # 0: try_wait with hint; 1: test_wait + nanosleep 32
# Turn 9: mbarrier wait semantics. 0: acquire.cluster (CCTL.IVALL after every wait); 1: relaxed.cluster try_wait +
# fence.acquire.sync_restrict::shared::cluster (DSMEM waits), acquire.cta for the CTA-local TMA wait; 2: acquire.cta.
WSEM = int(os.environ.get("FT_WSEM", "0"))
CLWAIT_ENTRY = os.environ.get("FT_CLWAIT_ENTRY", "0") == "1"  # cluster barrier wait at entry instead of before T push
# TPAIR butterfly: 1 = stages 8, 4 resolve the half-selector bits (row bit 0, token bit 0) with selects and stages
# 2, 1 the XOR-swizzled row-pair / token-pair bits; 0 = the reverse (selects on the last two stages).
BFLY_SEL_FIRST = os.environ.get("FT_BFLY_SEL_FIRST", "0") == "1"
SQHADD = os.environ.get("FT_SQHADD", "1") == "1"  # T leaf square sums with add.rn.f32.bf16 (no unpack)
RAW_LATE = os.environ.get("FT_RAW_LATE", "0") == "1"  # turn 14 default: raw-sum wait + loads before the T wait


@cute.jit
def wait_hint(barrier):
    if cutlass.const_expr(WAIT_MODE == 1):
        done = test_wait0(barrier)
        while done == 0:
            prim.sleep_ns(32)
            done = test_wait0(barrier)
    elif cutlass.const_expr(WSEM == 1):
        done = try_wait_hint_relaxed(barrier, 1000000)
        while done == 0:
            done = try_wait_hint_relaxed(barrier, 1000000)
        fence_acquire_shared_cluster()
    elif cutlass.const_expr(WSEM == 2):
        done = try_wait_hint_cta(barrier, 1000000)
        while done == 0:
            done = try_wait_hint_cta(barrier, 1000000)
    else:
        done = try_wait_hint(barrier, 1000000)
        while done == 0:
            done = try_wait_hint(barrier, 1000000)


POLL_SCOPE = os.environ.get("FT_POLL_SCOPE", "volatile")


def poll_load(pointer):
    """One 16-byte volatile load of a mailbox fragment (as Base); FT_POLL_SCOPE=gpu|sys: a relaxed load instead."""
    if POLL_SCOPE == "volatile":
        return load_words(pointer, count=4, volatile=True, word_type="u32")
    return load_words(pointer, count=4, scope=POLL_SCOPE, word_type="u32")


def dirty(words):
    bad = words[0] == Uint32(SENT)
    for k in range(1, 4):
        bad = bad | (words[k] == Uint32(SENT))
    return bad


def fsum_tree(v, widths):
    """Pairwise tree: v[j] + v[j + w] for each width in turn (the butterfly's pairing)."""
    for w in widths:
        v = [v[j] + v[j + w] for j in range(w)]
    return v[0]


@cute.jit
def exact_inverse(total, eps):
    # The compensated reciprocal equals div.rn(total, 3584) for normal finite totals (solution/verify_rms.cu, all
    # 2^31 positive inputs); div.rn stays for tiny and nonfinite totals.
    result = Float32(0)
    if (total >= Float32(2.0 ** -114)) & (total < Float32(float("inf"))):
        result = inv_rms(total, eps, m8=True)
    else:
        result = inv_rms(total, eps)
    return result


@cute.jit
def exact_inverse_fast_first(total, eps):
    # Same values as exact_inverse: the compensated path straight-line (its range test runs beside it), div.rn
    # only in the rare branch.
    result = inv_rms(total, eps, m8=True)
    if (total < Float32(2.0 ** -114)) | (total >= Float32(float("inf"))) | (total != total):
        result = inv_rms(total, eps)
    return result


@cute.jit
def exact_inverse_pair(t0, t1, eps):
    # exact_inverse_fast_first for two totals: both compensated paths straight-line, one guard for both.
    r0 = inv_rms(t0, eps, m8=True)
    r1 = inv_rms(t1, eps, m8=True)
    bad0 = (t0 < Float32(2.0 ** -114)) | (t0 >= Float32(float("inf"))) | (t0 != t0)
    bad1 = (t1 < Float32(2.0 ** -114)) | (t1 >= Float32(float("inf"))) | (t1 != t1)
    if bad0 | bad1:
        if bad0:
            r0 = inv_rms(t0, eps)
        if bad1:
            r1 = inv_rms(t1, eps)
    return r0, r1


FAST_FIRST = os.environ.get("FT_FAST_FIRST", "1") == "1"
XOR = os.environ.get("FT_XOR", "1") == "1"
EARLY_W = int(os.environ.get("FT_EARLY_W", "5"))  # 1: before the spin; 2: in the spin once the TMA landed;
# 3: LDG straight into registers at entry (no TMA, no LDS); 4: before spinning on a pending remote source;
# 5: slice hh = 0 during the RMS hop, slice hh = 1 at GEMV start (after the x loads)

TMA_ENTRY = os.environ.get("FT_TMA_ENTRY", "1") == "1"
HADD = os.environ.get("FT_HADD", "1") == "1"
ROWPAIR = os.environ.get("FT_ROWPAIR", "1") == "1"  # must match solution/kernel.py's packing
PRE_ADDR = os.environ.get("FT_PRE_ADDR", "1") == "1"
POLL_GROUP = int(os.environ.get("FT_POLL_GROUP", "4"))  # 1: previous per-source control flow
assert POLL_GROUP in (1, 2, 4, 8, 16)
# Timing tools only (scratch/t7/loop.py; wrong outputs or no waiting, never for check/bench):
DEBUG_SPIN = int(os.environ.get("FT_DEBUG_SPIN", "0"))  # cycles to hold every warp after its first poll pass
# Turn 13: count DEBUG_SPIN from the warp's kernel entry instead (entry, re-arm and first pass hidden in the window, so
# the loop tool times only the post-detection chain; with the default, entry-code changes leak into the measurement).
DEBUG_FROM_ENTRY = os.environ.get("FT_DEBUG_FROM_ENTRY", "0") == "1"
ABLATE = int(os.environ.get("FT_ABLATE", "0"))  # 3: the FMA body twice; 4: no spin (inputs assumed landed)
BALANCED_REARM = os.environ.get("FT_BALANCED_REARM", "1") == "1"
# Turn 9: token-pair x words. xs2[token pair][slice][vlane][8 column slots] holds (token 2 tp, token 2 tp + 1) of one
# column, so one (weight, x) register pair feeds 4 FMAs (row bit 0 x token bit 0 as half selectors).
TPAIR = os.environ.get("FT_TPAIR", "1") == "1"
XSWAP = int(os.environ.get("FT_XSWAP", "1"))  # column c sits in slot c ^ XSWAP: x registers opposite weight parity
# Turn 11: each normalize lane sums one token's 16 T values (token 2 tp + (lane & 1)) and computes one inverse; the
# other token's inverse comes from lane ^ 1 by one shuffle. Halves the T LDS.128 (an LDS.128 costs ~4 smem-pipe cycles
# per warp instruction whatever the address pattern, broadcast included: scratch/t11/ldsbc.cu).
TSPLIT = os.environ.get("FT_TSPLIT", "1") == "1"
NORM_PACKED = os.environ.get("FT_NORM_PACKED", "1") == "1"  # seven full warps in output quad/vlane order
OWNER_BF16 = os.environ.get("FT_OWNER_BF16", "1") == "1"  # native BF16 add after GEMV rounding, exhaustively exact
# Turn 13: first-pass readiness mask for the grouped poll (fewer instructions after the late source lands).
POLL_MASK = os.environ.get("FT_POLL_MASK", "0") == "1"
# Turn 13: pending sources in one dynamic loop; the final ready suffix as a straight-line add sequence entered by one
# indirect jump (brx.idx).
POLL_DUFF = os.environ.get("FT_POLL_DUFF", "0") == "1"
DUFF_PLAIN = os.environ.get("FT_DUFF_PLAIN", "0") == "1"
DUFF_DEBUG = os.environ.get("FT_DUFF_DEBUG", "0") == "1"
DUFF_UNI = os.environ.get("FT_DUFF_UNI", "0") == "1"  # brx.idx.uni (warp-uniform index assumed: experiment only)


@asm(Int32, pure=True)
def ctz32(x):
    """Index of the lowest set bit of a nonzero word."""
    return "{ .reg .b32 t; brev.b32 t, $1; bfind.shiftamt.u32 $0, t; }", "=r,r", (Int32(x),)


POLL_OOL = os.environ.get("FT_POLL_OOL", "0") == "1"


@asm((Float32,) * 8)
def poll_sum_ool(pmask, base, stride_bytes, words):
    """Turn 13 (FT_POLL_OOL): sources 0..15 summed in order (add.rn.f32.bf16 per BF16 half, from +0) on one
    straight-line main path; source k pending at the first pass (bit k of pmask) branches to its out-of-line spin
    (16-byte ld.volatile reloads of base + k * stride_bytes until no word is the sentinel) and jumps back. After the
    late source lands, only not-taken branches remain on the path (taken branches cost ~100-200 cycles of fetch
    there; NOTES.md turn 13). words: the 16 first-pass fragments, 4 words each."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    code = "{ .reg .pred q, d; .reg .b16 l, h; .reg .b32 t; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${11 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for s in range(n):
        code += f"and.b32 t, $8, {1 << s}; setp.ne.b32 q, t, 0; @q bra FTP_S{s}; FTP_R{s}: "
        for j in range(4):
            code += (f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                     f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; ")
    code += "bra FTP_END; "
    for s in range(n):
        code += f"FTP_S{s}: mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; FTP_L{s}: "
        code += f"ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
        code += f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
        code += "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
        code += f"@d bra FTP_L{s}; bra FTP_R{s}; "
    code += "FTP_END: }"
    cons = ",".join(["=f"] * 8 + ["r", "l", "l"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (Int32(pmask), base, Int64(stride_bytes)) + tuple(Uint32(x) for x in words)


POLL_UNI = os.environ.get("FT_POLL_UNI", "0") == "1"


@asm(Int32)
def warp_or(x):
    """OR of `x` over the (converged, full) warp."""
    return "redux.sync.or.b32 $0, $1, 0xffffffff;", "=r,r", (Int32(x),)


@asm((Float32,) * 8)
def poll_sum_uni(pmask, wmask, base, stride_bytes, words):
    """Turn 13 (FT_POLL_UNI): sources 0..15 summed in order (add.rn.f32.bf16 per BF16 half, from +0) on one
    straight-line main path. Source k enters its out-of-line wait block only if some lane of the warp had it
    unpublished at the first pass (bit k of the warp-uniform wmask: bra.uni). There each lane whose own bit k is set
    reloads its fragment (16-byte ld.volatile) until no word is the sentinel; the warp leaves when vote.any says no lane
    is still pending, then jumps back. After the late source lands only not-taken branches remain on the path (a taken
    branch costs ~20 cycles warm, more cold; NOTES.md turn 13). Requires a converged full warp; words: 16 first-pass
    fragments x 4 words (lanes without a fragment: pmask 0, any words, result unused)."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    code = "{ .reg .pred q, d, m; .reg .b16 l, h; .reg .b32 t; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${12 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for s in range(n):
        code += f"and.b32 t, $9, {1 << s}; setp.ne.b32 q, t, 0; @q bra.uni FTU_S{s}; FTU_R{s}: "
        for j in range(4):
            code += (f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                     f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; ")
    code += "bra.uni FTU_END; "
    for s in range(n):
        code += (f"FTU_S{s}: and.b32 t, $8, {1 << s}; setp.ne.b32 m, t, 0; "
                 f"mul.lo.u64 a, $11, {s}; add.u64 a, a, $10; FTU_L{s}: ")
        code += f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
        code += f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
        code += "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
        code += f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTU_L{s}; bra.uni FTU_R{s}; "
    code += "FTU_END: }"
    cons = ",".join(["=f"] * 8 + ["r", "r", "l", "l"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (Int32(pmask), Int32(wmask), base, Int64(stride_bytes)) + tuple(Uint32(x) for x in words)


# Turn 13 poll/sum structure. 5 (default): segmented in-order sum, one shared out-of-line wait block, straight-line
# suffix after the last pending source (poll_seg_shared); 0: turn 12's grouped per-source spin regions. Experiments:
# 1 phase-B copy entered per source (ptxas scatters it), 2 wait all then one sum, 3 mask-first segments, 4 per-segment
# wait blocks (poll_seg_lazy: scored -15 ns vs 5 but pre +115 ns). NOTES.md, turn 13.
POLL_TAIL = int(os.environ.get("FT_POLL_TAIL", "5"))


@asm((Float32,) * 8)
def poll_sum_tail(pmask, wmask, base, stride_bytes, words):
    """Turn 13 (FT_POLL_TAIL): poll_sum_uni's phase A (main path: wait for source k if any lane of the warp had it
    unpublished at the first pass, else add it), plus a phase B copy of the adds as one straight-line sequence. When
    the wait for source k ends and no later source is pending in the warp (wmask >> (k + 1) == 0, static k), the warp
    jumps directly into phase B at source k and runs straight to the end. Every column still adds sources 0..15 in order
    from +0; after the late source lands, only the direct jump and the straight-line adds remain."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731

    def adds(s):
        return "".join(f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                       f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; " for j in range(4))
    code = "{ .reg .pred q, d, m; .reg .b16 l, h; .reg .b32 t; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${12 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for s in range(n):
        code += f"and.b32 t, $9, {1 << s}; setp.ne.b32 q, t, 0; @q bra.uni FTT_S{s}; FTT_R{s}: " + adds(s)
    code += "bra.uni FTT_END; "
    for s in range(n):
        code += (f"FTT_S{s}: and.b32 t, $8, {1 << s}; setp.ne.b32 m, t, 0; "
                 f"mul.lo.u64 a, $11, {s}; add.u64 a, a, $10; FTT_L{s}: ")
        code += f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
        code += f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
        code += "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
        code += f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTT_L{s}; "
        if s + 1 < n:
            code += f"shr.b32 t, $9, {s + 1}; setp.ne.b32 q, t, 0; @q bra.uni FTT_R{s}; "
        code += f"bra.uni FTT_B{s}; "
    for s in range(n):  # phase B: entered at the last pending source, straight-line to the end
        code += f"FTT_B{s}: " + adds(s)
    code += "FTT_END: }"
    cons = ",".join(["=f"] * 8 + ["r", "r", "l", "l"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (Int32(pmask), Int32(wmask), base, Int64(stride_bytes)) + tuple(Uint32(x) for x in words)


@asm((Float32,) * 8 + (Uint64,))
def poll_wait_sum(pmask, wmask, base, stride_bytes, words):
    """Turn 13 (FT_POLL_TAIL=2): wait for every source any lane of the warp had unpublished at the first pass (wmask,
    warp-uniform; out-of-line waits with per-lane reloads and vote.any), then sum sources 0..15 in order on ONE
    straight-line block with a single entry (ptxas scatters multi-entry sequences into branch chains). A wait whose
    source is the last pending one jumps straight to the sum. Returns the 8 sums and clock64 at the last wait's exit
    (0 if none; debug stamps)."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    W0 = 13  # first word operand: $0..$7 sums, $8 clock, $9 pmask, $10 wmask, $11 base, $12 stride
    code = "{ .reg .pred q, d, m; .reg .b16 l, h; .reg .b32 t; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${W0 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "mov.u64 $8, 0; "
    for s in range(n):
        code += f"and.b32 t, $10, {1 << s}; setp.ne.b32 q, t, 0; @q bra.uni FTW_S{s}; FTW_R{s}: "
    code += "bra.uni FTW_SUM; "
    for s in range(n):
        code += (f"FTW_S{s}: and.b32 t, $9, {1 << s}; setp.ne.b32 m, t, 0; "
                 f"mul.lo.u64 a, $12, {s}; add.u64 a, a, $11; FTW_L{s}: ")
        code += f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
        code += f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
        code += "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
        code += f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTW_L{s}; mov.u64 $8, %clock64; "
        if s + 1 < n:
            code += f"shr.b32 t, $10, {s + 1}; setp.ne.b32 q, t, 0; @q bra.uni FTW_R{s}; "
        code += "bra.uni FTW_SUM; "
    code += "FTW_SUM: " + "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for s in range(n):
        code += "".join(f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                        f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; " for j in range(4))
    code += "}"
    cons = ",".join(["=f"] * 8 + ["=l", "r", "r", "l", "l"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (Int32(pmask), Int32(wmask), base, Int64(stride_bytes)) + tuple(Uint32(x) for x in words)


POLL_FAST = os.environ.get("FT_POLL_FAST", "0") == "1"  # FT_POLL_TAIL=3: nothing pending -> straight to the sum
POLL_PREWAIT = os.environ.get("FT_POLL_PREWAIT", "1") == "1"  # FT_POLL_TAIL=3: poll all pending until one is left
POLL_SEG = tuple(int(x) for x in os.environ.get("FT_POLL_SEG", "0-8").replace("-", ",").split(","))  # FT_POLL_TAIL=3 segment starts


@asm((Float32,) * 8 + (Uint64,))
def poll_wait_seg(pmask, wmask, base, stride_bytes, words, segs=(0,), prewait=False, fast=False):
    """Turn 13 (FT_POLL_TAIL=3): poll_wait_sum with a segmented sum. segs = segment starts (first 0). The main path
    waits for sources in order and, once a segment's sources are all ready (pre-detection), adds them (acc from +0 at
    source 0, in order). A wait for source k that was the last pending one jumps to SUM_g, g = k's segment; the main
    path's acc then holds exactly the segments before g (it adds a segment only when passing the segment's end, after
    all its waits), and SUM_g adds segments g, g+1, ... in order (straight-line, chained). Every column adds sources
    0..15 in order from +0 exactly once. Returns the sums and clock64 at the last wait's exit (debug)."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    W0 = 13
    starts = list(segs) + [n]
    seg_of = {s: max(i for i, b in enumerate(starts[:-1]) if b <= s) for s in range(n)}

    def adds(s):
        return "".join(f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                       f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; " for j in range(4))
    code = "{ .reg .pred q, d, m; .reg .b16 l, h; .reg .b32 t; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${W0 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "mov.u64 $8, 0; " + "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    code += ".reg .b32 pm, wm; mov.b32 pm, $9; mov.b32 wm, $10; "
    if prewait:
        # While two or more sources are pending in the warp, reload every pending fragment each round (per-lane
        # masks, warp-uniform exit), so that only the last-landing source is waited for in order below. Without this,
        # a source pending at the first pass that lands before an earlier-ordered late one is reloaded after it
        # (one L2 round trip after detection).
        code += "popc.b32 t, wm; setp.le.u32 q, t, 1; @q bra.uni FTG_PWE; FTG_PW: "
        for s in range(n):
            code += (f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $12, {s}; add.u64 a, a, $11; "
                     f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                     f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
                     + "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
                     + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xffffffff}; ")
        code += ("redux.sync.or.b32 wm, pm, 0xffffffff; popc.b32 t, wm; setp.gt.u32 q, t, 1; @q bra.uni FTG_PW; "
                 "FTG_PWE: ")
    if fast:
        # Nothing pending in the warp: one jump to the full sum (the "pre" case's last-launched CTAs run this code
        # cold; every taken branch on the way is a cold instruction fetch).
        code += "setp.eq.u32 q, wm, 0; @q bra.uni FTG_SUM0; "
    for s in range(n):
        code += f"and.b32 t, wm, {1 << s}; setp.ne.b32 q, t, 0; @q bra.uni FTG_S{s}; FTG_R{s}: "
        g = seg_of[s]
        if s + 1 == starts[g + 1] and g + 1 < len(starts) - 1:  # main path passes the end of a non-final segment
            for k in range(starts[g], starts[g + 1]):
                code += adds(k)
    code += f"bra.uni FTG_SUM{len(starts) - 2}; "
    for s in range(n):
        code += (f"FTG_S{s}: and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; "
                 f"mul.lo.u64 a, $12, {s}; add.u64 a, a, $11; FTG_L{s}: ")
        code += f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
        code += f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; "
        code += "".join(f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))
        code += f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTG_L{s}; mov.u64 $8, %clock64; "
        if s + 1 < n:
            code += f"shr.b32 t, wm, {s + 1}; setp.ne.b32 q, t, 0; @q bra.uni FTG_R{s}; "
        code += f"bra.uni FTG_SUM{seg_of[s]}; "
    for g in range(len(starts) - 1):  # SUM_g: segments g.. in order, straight-line
        code += f"FTG_SUM{g}: " + "".join(adds(k) for k in range(starts[g], starts[g + 1]))
    code += "}"
    cons = ",".join(["=f"] * 8 + ["=l", "r", "r", "l", "l"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (Int32(pmask), Int32(wmask), base, Int64(stride_bytes)) + tuple(Uint32(x) for x in words)


@asm((Float32,) * 8 + (Uint64,))
def poll_seg_lazy(active, base, stride_bytes, words, segs=(0, 4, 8, 12), prewait=True):
    """Turn 13 (FT_POLL_TAIL=4). Sources 0..15 summed in order (add.rn.f32.bf16 per BF16 half, acc from +0), in
    segments (starts `segs`). Main path, per segment g: each lane tests its first-pass fragments of g (waiting only for
    those loads), vote.any; if nothing of g is pending in the warp, add g in place (the all-ready path overlaps the adds
    with later loads and takes no branch into wait code). Otherwise (bra.uni) SLOW_g: the lane's full pending mask pm
    and the warp's wm = OR(pm) (redux); optionally (prewait) reload every pending fragment until at most one source is
    pending in the warp; then wait for g's pending sources in order (per-lane predicated ld.volatile reloads, vote.any
    exit). A wait that ends with nothing pending after it jumps to SUM_g (segments g.. in order, straight-line), so after
    the late source lands only that jump and the adds remain. Otherwise SLOW_g adds g and returns to the main path.
    Requires a converged full warp; lanes with active == 0 never wait (their sums are unused). Returns the sums and
    clock64 at the last wait's exit (debug stamps; 0 if none)."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    W0 = 12  # $0..$7 sums, $8 clock, $9 base, $10 stride, $11 active, $12.. words
    starts = list(segs) + [n]
    G = len(starts) - 1

    def adds(s):
        return "".join(f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                       f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; " for j in range(4))

    def dirty(s, d):
        return (f"setp.eq.u32 {d}, {w(s, 0)}, 0x80000000; "
                + "".join(f"setp.eq.or.u32 {d}, {w(s, j)}, 0x80000000, {d}; " for j in range(1, 4)))
    code = "{ .reg .pred q, d, m, act; .reg .b16 l, h; .reg .b32 t, pm, wm; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${W0 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "mov.u64 $8, 0; setp.ne.u32 act, $11, 0; " + "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for g in range(G):  # main path
        code += "setp.ne.u32 m, 0, 0; "
        for s in range(starts[g], starts[g + 1]):
            code += dirty(s, "d") + "or.pred m, m, d; "
        code += f"and.pred m, m, act; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTL_SLOW{g}; "
        code += "".join(adds(s) for s in range(starts[g], starts[g + 1])) + f"FTL_N{g}: "
    code += "bra.uni FTL_END; "
    for g in range(G):
        code += f"FTL_SLOW{g}: mov.b32 pm, 0; "
        for s in range(n):
            code += dirty(s, "d") + f"selp.b32 t, {1 << s}, 0, d; or.b32 pm, pm, t; "
        code += "selp.b32 t, 0xffffffff, 0, act; and.b32 pm, pm, t; redux.sync.or.b32 wm, pm, 0xffffffff; "
        if prewait:
            code += f"popc.b32 t, wm; setp.le.u32 q, t, 1; @q bra.uni FTL_PWE{g}; FTL_PW{g}: "
            for s in range(n):
                code += (f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                         f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                         + dirty(s, "d") + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xffffffff}; ")
            code += (f"redux.sync.or.b32 wm, pm, 0xffffffff; popc.b32 t, wm; setp.gt.u32 q, t, 1; "
                     f"@q bra.uni FTL_PW{g}; FTL_PWE{g}: ")
        for s in range(starts[g], starts[g + 1]):
            code += (f"and.b32 t, wm, {1 << s}; setp.eq.b32 q, t, 0; @q bra.uni FTL_D{s}; "
                     f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                     f"FTL_L{s}: @m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                     + dirty(s, "d") + f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTL_L{s}; "
                     f"mov.u64 $8, %clock64; ")
            if s + 1 < n:
                code += f"shr.b32 t, wm, {s + 1}; setp.eq.b32 q, t, 0; @q bra.uni FTL_SUM{g}; "
            else:
                code += f"bra.uni FTL_SUM{g}; "
            code += f"FTL_D{s}: "
        code += "".join(adds(s) for s in range(starts[g], starts[g + 1])) + f"bra.uni FTL_N{g}; "
    for g in range(G):  # SUM_g: segments g.. in order, straight-line
        code += f"FTL_SUM{g}: " + "".join(adds(s) for s in range(starts[g], starts[g + 1]))
    code += "FTL_END: }"
    cons = ",".join(["=f"] * 8 + ["=l", "l", "l", "r"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (base, Int64(stride_bytes), Int32(active)) + tuple(Uint32(x) for x in words)


@asm((Float32,) * 8 + (Uint64,))
def poll_seg_shared(active, base, stride_bytes, words, segs=(0, 4, 8, 12), prewait=True):
    """Turn 13 (FT_POLL_TAIL=5): poll_seg_lazy with ONE slow block shared by all segments (entered with the segment
    index), so ptxas does not wedge per-segment slow blocks between main-path segments (the all-ready path then has no
    taken branch: in "pre" the last-launched CTAs run this code cold). The slow block skips the segments the main path
    already added, waits for the pending sources in order (with the optional all-pending prewait), adds each segment
    once its waits are done, and jumps from the last pending source's wait into the straight-line suffix sum."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    W0 = 12  # $0..$7 sums, $8 clock, $9 base, $10 stride, $11 active, $12.. words
    starts = list(segs) + [n]
    G = len(starts) - 1
    seg_of = {s: max(i for i, b in enumerate(starts[:-1]) if b <= s) for s in range(n)}

    def adds(s):
        return "".join(f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
                       f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; " for j in range(4))

    def dirty(s, d):
        return (f"setp.eq.u32 {d}, {w(s, 0)}, 0x80000000; "
                + "".join(f"setp.eq.or.u32 {d}, {w(s, j)}, 0x80000000, {d}; " for j in range(1, 4)))
    code = "{ .reg .pred q, d, m, act; .reg .b16 l, h; .reg .b32 t, pm, wm, gi; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${W0 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "mov.u64 $8, 0; setp.ne.u32 act, $11, 0; " + "".join(f"mov.f32 ${i}, 0f00000000; " for i in range(8))
    for g in range(G):  # main path: no taken branch when nothing is pending
        code += "setp.ne.u32 m, 0, 0; "
        for s in range(starts[g], starts[g + 1]):
            code += dirty(s, "d") + "or.pred m, m, d; "
        code += f"and.pred m, m, act; vote.sync.any.pred q, m, 0xffffffff; @q mov.u32 gi, {g}; @q bra.uni FTS_SLOW; "
        code += "".join(adds(s) for s in range(starts[g], starts[g + 1]))
    code += "bra.uni FTS_END; "
    code += "FTS_SLOW: mov.b32 pm, 0; "
    for s in range(n):
        code += dirty(s, "d") + f"selp.b32 t, {1 << s}, 0, d; or.b32 pm, pm, t; "
    code += "selp.b32 t, 0xffffffff, 0, act; and.b32 pm, pm, t; redux.sync.or.b32 wm, pm, 0xffffffff; "
    if prewait:
        code += "popc.b32 t, wm; setp.le.u32 q, t, 1; @q bra.uni FTS_PWE; FTS_PW: "
        for s in range(n):
            code += (f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                     f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                     + dirty(s, "d") + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xffffffff}; ")
        code += ("redux.sync.or.b32 wm, pm, 0xffffffff; popc.b32 t, wm; setp.gt.u32 q, t, 1; @q bra.uni FTS_PW; "
                 "FTS_PWE: ")
    for g in range(G):
        # segments before the entry segment gi were added on the main path
        code += f"setp.gt.u32 q, gi, {g}; @q bra.uni FTS_K{g + 1}; "
        for s in range(starts[g], starts[g + 1]):
            code += (f"and.b32 t, wm, {1 << s}; setp.eq.b32 q, t, 0; @q bra.uni FTS_D{s}; "
                     f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                     f"FTS_L{s}: @m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                     + dirty(s, "d") + f"and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; @q bra.uni FTS_L{s}; "
                     f"mov.u64 $8, %clock64; ")
            if s + 1 < n:
                code += f"shr.b32 t, wm, {s + 1}; setp.eq.b32 q, t, 0; @q bra.uni FTS_SUM{g}; "
            else:
                code += f"bra.uni FTS_SUM{g}; "
            code += f"FTS_D{s}: "
        code += "".join(adds(s) for s in range(starts[g], starts[g + 1])) + f"FTS_K{g + 1}: "
    code += "bra.uni FTS_END; "
    for g in range(G):  # SUM_g: segments g.. in order, straight-line
        code += f"FTS_SUM{g}: " + "".join(adds(s) for s in range(starts[g], starts[g + 1]))
    code += "FTS_END: }"
    cons = ",".join(["=f"] * 8 + ["=l", "l", "l", "r"] + ["r"] * len(words) + ["~{memory}"])
    return code, cons, (base, Int64(stride_bytes), Int32(active)) + tuple(Uint32(x) for x in words)


def duff_adds(pos, acc, words):
    """acc[2 k + e] += half e of word k of sources pos..15 in order (add.rn.f32.bf16, as add_bf16), entered by one
    brx.idx at source `pos` (0..16) and running straight-line to the end."""
    n = len(words) // 4
    code = "{ .reg .b16 l,h; "
    code += "".join(f"mov.f32 ${i}, ${8 + i}; " for i in range(8))
    code += "FTD_TS: .branchtargets " + ", ".join(f"FTD_{s}" for s in range(n + 1)) + f"; brx.idx{'.uni' if DUFF_UNI else ''} $16, FTD_TS; "
    for s in range(n):
        code += f"FTD_{s}: "
        for k in range(4):
            code += (f"mov.b32 {{l,h}}, ${17 + 4 * s + k}; add.rn.f32.bf16 ${2 * k}, l, ${2 * k}; "
                     f"add.rn.f32.bf16 ${2 * k + 1}, h, ${2 * k + 1}; ")
    code += f"FTD_{n}: }}"
    cons = ",".join(["=f"] * 8 + ["f"] * 8 + ["r"] + ["r"] * len(words))
    ops = [Float32(a) for a in acc] + [Int32(pos)] + [Uint32(w) for w in words]
    return prim.ptx(code, cons, ops, (Float32,) * 8, effects=False)
# Turn 13: emit the GEMV FMAs in an order searched offline for fewer FHFMA register-bank conflicts (gemv_walk.py).
WALK = os.environ.get("FT_WALK", "0") == "1"
if WALK:
    import importlib
    WALK_ORDER = importlib.import_module(os.environ.get("FT_WALK_MODULE", "gemv_walk")).ORDER


class FastTail7:
    threads, grid, cluster = 256, 112, 16

    def __init__(self, batch, stamps=False, xor=XOR, early_w=EARLY_W):
        assert 4 < batch <= 8
        self.batch, self.stamps = batch, stamps
        self.xor, self.early_w = xor, early_w
        self.tma_entry, self.balanced_rearm = TMA_ENTRY, BALANCED_REARM
        self.pre_addr, self.rowpair, self.hadd = PRE_ADDR, ROWPAIR, HADD
        self.smem_reduce, self.smem_tree = False, os.environ.get("FT_SMEM_TREE", "0") == "1"
        self.stagger, self.tma_weights = 0, True
        self.smem = 116 * 1024  # one CTA per SM, as Base
        # bytes: xs [4][512] BF16 (at byte 16384) | tsum [4][16] F32 | cells [8][32] F32 | rs_sum [32] F32 | 3 barriers |
        # obuf [32] BF16 | leaves [8][32] F32 | red [8][704] F32 (weights live in registers, loaded at entry)
        self.layout = dict(x=16384, t=3584, cell=3840, rs=4864, bar=4992, obuf=5120, leaf=5248, red=6400, w=32768,
                           raw=98304)  # raw: TPAIR's [4 tokens][448] BF16 latent sums (3.5 KiB)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, cluster=self.cluster, preferred_smem_carveout=100,
               min_blocks_per_mp=1)

    @cute.jit
    def stamp(self, sbuf, block, warp, lane, k: cutlass.Constexpr[int]):
        if cutlass.const_expr(self.stamps):
            if lane == 0:
                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + k), globaltimer())
                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + (12 + k if k <= 9 else 22)), clock64())

    @cute.jit
    def cstamp(self, sbuf, block, warp, lane, slot: cutlass.Constexpr[int], dep):
        """Debug: clock64 into `slot` once `dep` (a Float32) is available (stamps build only)."""
        if cutlass.const_expr(self.stamps):
            if (lane == 0) & (dep != Float32(-1.25e-37)):
                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + slot), clock64())

    @cute.jit
    def rearm(self, latent, rs, parity, wrap, gtid):
        """Re-arm exactly rows [0, wrap) of every source of `parity`, using 16-byte sentinel stores.

        The default flattens fixed eight-row slots and skips rows >= wrap, including at the step boundary.
        The comparison path uses the original per-source rotated thread mapping.
        """
        fill = (Uint32(SENT),) * 4
        nth = self.grid * self.threads
        if cutlass.const_expr(self.balanced_rearm):
            # Fixed eight-row indexing keeps every CTA involved, including B5..7.
            for j in cutlass.range_constexpr(2):
                i = gtid + j * nth
                s, t, f = i // (8 * 448), (i // 448) % 8, i % 448
                if t < wrap:
                    store_words(latent.iterator + ((parity * TP + s) * CAP + t) * H + 8 * f, fill)
            if gtid < TP * 8 * 56:
                s, t, f = gtid // (8 * 56), (gtid // 56) % 8, gtid % 56
                if t < wrap:
                    store_words(rs.iterator + ((parity * TP + s) * CAP + t) * SHARD + 8 * f, fill)
        else:
            for s in cutlass.range_constexpr(TP):
                for which in cutlass.range_constexpr(2):
                    frags = H // 8 if which == 0 else SHARD // 8
                    rot = (s * frags) % nth
                    i = gtid - rot
                    if i < 0:
                        i = i + nth
                    if i < wrap * frags:
                        if cutlass.const_expr(which == 0):
                            store_words(latent.iterator + ((parity * TP + s) * CAP) * H + 8 * i, fill)
                        else:
                            store_words(rs.iterator + ((parity * TP + s) * CAP) * SHARD + 8 * i, fill)

    @cute.kernel
    def kernel(self, args):
        latent, rs, weight, gamma, sbuf = args[0:5]
        output_mc, par, rank, rearm_par, wrap, eps = args[5:11]
        tid, warp, lane, block = thread()
        if cutlass.const_expr(DEBUG_SPIN > 0 and DEBUG_FROM_ENTRY):
            c_entry = clock64()
        self.sbuf_ref, self.block_ref = sbuf, block
        self.stamp(sbuf, block, warp, lane, 0)
        q = cute.arch.block_idx_in_cluster()
        batch = self.batch
        chunk, tau = q // 2, q % 2
        rows0 = block // 16 * 64  # the cluster's 64 shard rows
        owner = chunk < batch
        tl, h = warp // 2, warp % 2  # polling role: token 4 tau + tl, slice 2 chunk + h
        token = 4 * tau + tl
        token_valid = token < batch
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 128).iterator
        L = self.layout
        xs = view(sm, L["x"], BFloat16, 4 * 512).iterator
        rx_buf = view(sm, L["raw"], BFloat16, 4 * 448).iterator
        tsum = view(sm, L["t"], Float32, 64)
        cells = view(sm, L["cell"], Float32, 256)
        rs_sum = view(sm, L["rs"], Float32, 32)
        bar = view(sm, L["bar"], Uint64, 4).iterator
        obuf = view(sm, L["obuf"], BFloat16, 32).iterator
        leaves = view(sm, L["leaf"], Float32, 256).iterator + warp * 32
        red = view(sm, L["red"], Float32, 8 * RED_W).iterator + warp * RED_W
        wsm = view(sm, L["w"], BFloat16, 64 * 512).iterator
        tile = weight.iterator + (block // 16 * 8 + chunk) * 32768
        ntok = min(4, batch - 4 * tau)  # valid tokens of this CTA
        if tid == 0:
            if cutlass.const_expr(TPAIR):
                cute.arch.mbarrier_init(bar + 3, 256)  # raw sums stored: every thread arrives (CTA-local)
            init_barriers(bar, 3)
            cute.arch.mbarrier_arrive_and_expect_tx(bar, TP * ntok * 4)  # T_p of its tokens from 16 CTAs
            size = cutlass.select_(owner, Int32(1024), Int32(0))  # 8 chunks x 32 rows
            cute.arch.mbarrier_arrive_and_expect_tx(bar + 1, size)
            if cutlass.const_expr(self.tma_weights and self.early_w != 3):
                cute.arch.mbarrier_arrive_and_expect_tx(bar + 2, 64 * 512 * 2)
                if cutlass.const_expr(self.tma_entry):
                    # Issue in the initialization branch, before unrelated per-thread address work.
                    copy_g2s(wsm, tile, size=65536, barrier=bar + 2, evict_first=True)
        cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(CLWAIT_ENTRY):
            cute.arch.cluster_wait()  # peers' barriers initialized; nothing in flight yet
        p = lane % 16
        wp = cute.make_rmem_tensor(64, Uint32)  # [16 i + 8 v + 4 hh + k]
        if cutlass.const_expr(self.early_w == 3):
            # Weights straight into registers (Base's early_weights load + evict_first); filled while we poll.
            rx = (p >> 2) if cutlass.const_expr(self.xor) else Int32(0)
            for i in cutlass.range_constexpr(4):
                for v in cutlass.range_constexpr(2):
                    for hh in cutlass.range_constexpr(2):
                        wword = load_words(tile + (8 * warp + 4 * (lane // 16) + (i ^ rx)) * 512 + 256 * hh
                                           + 8 * (p + 16 * v), count=4, evict_first=True, mutable=True)
                        for k in cutlass.range_constexpr(4):
                            wp[16 * i + 8 * v + 4 * hh + k] = wword[k]
        else:
            if cutlass.const_expr(not self.tma_entry):
                if tid == 0:
                    copy_g2s(wsm, tile, size=65536, barrier=bar + 2, evict_first=True)
        # Pad both operands with literal +0: virtual lanes 28..31 stay +0 through every FMA.
        store_shared_words(xs + tid * 8, (Uint32(0),) * 4)
        cute.arch.sync_threads()
        # Poll roles (FastTail2's); `col` is the fragment's column within the chunk (0..447).
        rs_lane = (h == 1) & (tl == 0) & (lane >= 28) & owner
        lat = (lane < 28) | (h == 0)
        group = lane  # h == 0: slice A group L (L < 28), slice B group L - 28 (L >= 28)
        col = 8 * lane
        if h == 1:
            group = cutlass.select_(lane < 24, lane + 4, lane - 24)
            col = 224 + 8 * group
        active = (lat & token_valid) | rs_lane
        slot = par * TP * CAP
        rs_j = lane - 28
        lat_ptr = latent.iterator + (slot + token) * H + 448 * chunk + col
        rs_ptr = rs.iterator + (slot + chunk) * SHARD + rows0 + 32 * tau + 8 * max(rs_j, 0)
        ptr = lat_ptr if lat else rs_ptr
        stride = CAP * (H if lat else SHARD)
        g = cute.make_rmem_tensor(4, Uint32)
        # TPAIR normalize role: thread n < 224 takes token pair n // 112, columns 4 (n % 112) .. + 3 of the chunk.
        n_act = tid < 224
        n_tp = cutlass.select_(tid >= 112, Int32(1), Int32(0))
        n_m = tid - 112 * n_tp
        if cutlass.const_expr(NORM_PACKED):
            # Seven full warps, visiting xs quad/vlane slots in storage order.
            # The same four raw columns and gamma words follow the new n_m.
            n_hh = cutlass.select_(n_m >= 56, Int32(1), Int32(0))
            n_i = n_m - 56 * n_hh
            n_quad = cutlass.select_(n_i >= 28, Int32(1), Int32(0))
            n_m = 56 * n_hh + 2 * (n_i - 28 * n_quad) + n_quad
        gq = cute.make_rmem_tensor(2, Uint32)
        if cutlass.const_expr(TPAIR):
            if n_act:
                gw2 = load_words(gamma.iterator + 448 * chunk + 4 * n_m, count=2)
                for k in cutlass.range_constexpr(2):
                    gq[k] = gw2[k]
        if cutlass.const_expr(not TPAIR):
            if lat:
                gw = load_words(gamma.iterator + 448 * chunk + col, count=4)
                for k in cutlass.range_constexpr(4):
                    g[k] = gw[k]
        va = cute.make_rmem_tensor((TP, 4), Uint32)
        if active:
            for s in cutlass.range_constexpr(TP):
                wa = poll_load(ptr + s * stride)
                for k in cutlass.range_constexpr(4):
                    va[s, k] = wa[k]
        if cutlass.const_expr(self.pre_addr):
            # Data-independent addresses, before the spin (they used to sit on the post-detection path): T push
            # targets, K-partial push targets, the output fragment's multicast address.
            t_peer = 2 * (lane % 8) + tau
            t_dst = mapa_shared(tsum.iterator + tl * TP + 2 * chunk + h, t_peer)
            t_bar = mapa_shared(bar, t_peer)
            # Lane p's final destination: TPAIR row 2 p3 + p1, token 2 p2 + p0; otherwise row p // 4, token p % 4.
            d_row = lane // 4
            d_tok = lane % 4
            if cutlass.const_expr(TPAIR and BFLY_SEL_FIRST):
                d_row = 4 * (lane // 16) + 2 * ((p >> 1) & 1) + ((p >> 3) & 1)
                d_tok = 2 * (p & 1) + ((p >> 2) & 1)
            elif cutlass.const_expr(TPAIR):
                d_row = 4 * (lane // 16) + 2 * ((p >> 3) & 1) + ((p >> 1) & 1)
                d_tok = 2 * ((p >> 2) & 1) + (p & 1)
            p_peer = 2 * (4 * tau + d_tok) + warp // 4
            p_dst = mapa_shared(cells.iterator + 32 * chunk + 8 * (warp % 4) + d_row, p_peer)
            p_bar = mapa_shared(bar + 1, p_peer)
            o_addr = pin_i64(output_mc + Int64(chunk * 7168 + rank * SHARD + rows0 + 32 * tau + 8 * lane) * 2)
        self.rearm(latent, rs, rearm_par, wrap, block * self.threads + tid)
        if cutlass.const_expr(DEBUG_SPIN > 0):
            # Timing tool only (scratch/t7/loop.py): hold every warp ~DEBUG_SPIN cycles after its first poll pass so
            # the weight tile is resident and the measured launch time isolates the post-detection chain.
            c0 = c_entry if cutlass.const_expr(DEBUG_FROM_ENTRY) else clock64()
            while clock64() - c0 < Uint64(DEBUG_SPIN):
                pass
        if cutlass.const_expr(self.early_w == 1):
            self.load_weights(wsm, wp, bar, warp, lane, p)
        loaded = Int32(0)
        self.stamp(sbuf, block, warp, lane, 1)
        acc = cute.make_rmem_tensor(8, Float32)
        acc.fill(0)
        spins = Int32(0)
        if cutlass.const_expr(POLL_UNI or POLL_TAIL):
            # Whole warp, converged (bra.uni / vote.sync inside); see poll_sum_uni / poll_sum_tail.
            pmask = Int32(0)
            for s in cutlass.range_constexpr(TP):
                pmask = pmask | cutlass.select_(dirty([va[s, k] for k in range(4)]), Int32(1 << s), Int32(0))
            # Lanes without a fragment (va never loaded) never wait; their sums are never used (no T push, raw store or
            # RS store reads them). Zero-filling va instead made the first pass wait for its loads (pre +0.6 us).
            pmask = cutlass.select_(active, pmask, Int32(0))
            if cutlass.const_expr(POLL_TAIL in (4, 5)):
                fn = poll_seg_shared if cutlass.const_expr(POLL_TAIL == 5) else poll_seg_lazy
                sums = fn(cutlass.select_(active, Int32(1), Int32(0)), ptr, Int64(stride) * Int64(2),
                                     [va[s, k] for s in range(TP) for k in range(4)], segs=POLL_SEG,
                                     prewait=POLL_PREWAIT)
                if cutlass.const_expr(self.stamps):
                    if (lane == 0) & (sums[8] != Uint64(0)):  # debug: clock64 at the last wait's exit (slot 10)
                        store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 10), sums[8])
            elif cutlass.const_expr(POLL_TAIL in (2, 3)):
                if cutlass.const_expr(POLL_TAIL == 3):
                    sums = poll_wait_seg(pmask, warp_or(pmask), ptr, Int64(stride) * Int64(2),
                                         [va[s, k] for s in range(TP) for k in range(4)], segs=POLL_SEG,
                                         prewait=POLL_PREWAIT, fast=POLL_FAST)
                else:
                    sums = poll_wait_sum(pmask, warp_or(pmask), ptr, Int64(stride) * Int64(2),
                                         [va[s, k] for s in range(TP) for k in range(4)])
                if cutlass.const_expr(self.stamps):
                    if (lane == 0) & (sums[8] != Uint64(0)):  # debug: clock64 at the last wait's exit (slot 10)
                        store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 10), sums[8])
            else:
                fn = poll_sum_tail if cutlass.const_expr(POLL_TAIL == 1) else poll_sum_uni
                sums = fn(pmask, warp_or(pmask), ptr, Int64(stride) * Int64(2),
                          [va[s, k] for s in range(TP) for k in range(4)])
            for k in cutlass.range_constexpr(8):
                acc[k] = sums[k]
        elif active:
            if cutlass.const_expr(POLL_OOL):
                pmask = Int32(0)
                for s in cutlass.range_constexpr(TP):
                    pmask = pmask | cutlass.select_(dirty([va[s, k] for k in range(4)]), Int32(1 << s), Int32(0))
                sums = poll_sum_ool(pmask, ptr, Int64(stride) * Int64(2), [va[s, k] for s in range(TP) for k in range(4)])
                for k in cutlass.range_constexpr(8):
                    acc[k] = sums[k]
            elif cutlass.const_expr(POLL_DUFF):
                # Turn 13: the post-detection tail is instruction-fetch-bound on taken branches (NCU: no_instructions
                # 40-54% of the add region's samples, on branch targets). Pending sources are handled by one dynamic
                # loop in source order: add the ready range [pos, pn) (predicated), spin on the next pending source pn,
                # add it, continue after it; once nothing is pending past pos, one indirect jump (brx.idx) enters a
                # straight-line add sequence at source pos (Duff's device). Every column still adds sources 0..15 in
                # order from zero.
                pmask = Int32(0)
                for s in cutlass.range_constexpr(TP):
                    pmask = pmask | cutlass.select_(dirty([va[s, k] for k in range(4)]), Int32(1 << s), Int32(0))
                pos = Int32(0)
                go = Int32(1)
                iters = Int32(0)
                while go != Int32(0):
                    iters = iters + Int32(1)
                    rest = pmask >> pos
                    if rest == Int32(0):
                        if cutlass.const_expr(DUFF_PLAIN):  # bisection: the suffix as predicated adds
                            for s in cutlass.range_constexpr(TP):
                                if pos <= Int32(s):
                                    for k in cutlass.range_constexpr(8):
                                        acc[k] = add_bf16(va[s, k // 2], acc[k], high=k % 2 == 1)
                        else:
                            if cutlass.const_expr(self.stamps):
                                if lane == 0:  # debug: clock64 at the Duff entry (slot 11)
                                    store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 11), clock64())
                            sums = duff_adds(pos, [acc[k] for k in range(8)],
                                             [va[s, k] for s in range(TP) for k in range(4)])
                            for k in cutlass.range_constexpr(8):
                                acc[k] = sums[k]
                        go = Int32(0)
                    else:
                        pn = pos + ctz32(rest)
                        for s in cutlass.range_constexpr(TP):
                            if (pos <= Int32(s)) & (Int32(s) < pn):
                                for k in cutlass.range_constexpr(8):
                                    acc[k] = add_bf16(va[s, k // 2], acc[k], high=k % 2 == 1)
                        words = poll_load(ptr + pn * stride)  # dirty at the first pass: reload
                        pend = dirty(words)
                        while pend:
                            words = poll_load(ptr + pn * stride)
                            pend = dirty(words)
                        if cutlass.const_expr(self.stamps):
                            if lane == 0:  # debug: clock64 when this warp's last pending source landed (slot 10)
                                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 10), clock64())
                        for k in cutlass.range_constexpr(8):
                            acc[k] = add_bf16(words[k // 2], acc[k], high=k % 2 == 1)
                        pos = pn + Int32(1)
                if cutlass.const_expr(DUFF_DEBUG):  # debug: lane 0's mask, iterations, final pos, acc[0] bits
                    if lane == 0:
                        dbase = sbuf.iterator + ((block * 8 + warp) * 32)
                        store_u64(dbase + 0, Uint64(pmask))
                        store_u64(dbase + 1, Uint64(iters))
                        store_u64(dbase + 2, Uint64(pos))
                        store_u64(dbase + 3, Uint64(Uint32(prim.float_bits(acc[0]))))
            elif cutlass.const_expr(POLL_MASK and POLL_GROUP > 1):
                # Turn 13: the first pass's readiness as a 16-bit mask (bit s: source s unpublished then), computed
                # before the spin. After the late source lands, a ready group costs one bit test + its adds (it used to
                # re-test its 16 cached words); a pending group adds each source right after that source's spin.
                pmask = Int32(0)
                for s in cutlass.range_constexpr(TP):
                    pmask = pmask | cutlass.select_(dirty([va[s, k] for k in range(4)]), Int32(1 << s), Int32(0))
                pmask = pin_i32(pmask)
                for first in cutlass.range_constexpr(0, TP, POLL_GROUP):
                    if (pmask & Int32(((1 << POLL_GROUP) - 1) << first)) != Int32(0):
                        for j in cutlass.range_constexpr(POLL_GROUP):
                            if (pmask & Int32(1 << (first + j))) != Int32(0):
                                words = poll_load(ptr + (first + j) * stride)  # dirty at the first pass: reload
                                pend = dirty(words)
                                while pend:
                                    words = poll_load(ptr + (first + j) * stride)
                                    pend = dirty(words)
                                for k in cutlass.range_constexpr(4):
                                    va[first + j, k] = words[k]
                                if cutlass.const_expr(self.stamps):
                                    if lane == 0:  # debug: clock64 when this warp's last pending source landed (slot 10)
                                        store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 10), clock64())
                            for k in cutlass.range_constexpr(8):
                                acc[k] = add_bf16(va[first + j, k // 2], acc[k], high=k % 2 == 1)
                    else:
                        for j in cutlass.range_constexpr(POLL_GROUP):
                            for k in cutlass.range_constexpr(8):
                                acc[k] = add_bf16(va[first + j, k // 2], acc[k], high=k % 2 == 1)
            elif cutlass.const_expr(POLL_GROUP > 1):
                # Ready groups skip their per-source spin regions. A pending group uses the original
                # single-fragment polling loops; additions still occur in source order, after the group is ready.
                for first in cutlass.range_constexpr(0, TP, POLL_GROUP):
                    pending = dirty([va[first, k] for k in range(4)])
                    for j in cutlass.range_constexpr(1, POLL_GROUP):
                        pending = pending | dirty([va[first + j, k] for k in range(4)])
                    if pending:
                        for j in cutlass.range_constexpr(POLL_GROUP):
                            pend = dirty([va[first + j, k] for k in range(4)])
                            while pend:
                                words = poll_load(ptr + (first + j) * stride)
                                for k in cutlass.range_constexpr(4):
                                    va[first + j, k] = words[k]
                                pend = dirty(words)
                                if cutlass.const_expr(self.stamps):
                                    spins = spins + 1
                    for j in cutlass.range_constexpr(POLL_GROUP):
                        for k in cutlass.range_constexpr(8):
                            if cutlass.const_expr(self.hadd):
                                acc[k] = add_bf16(va[first + j, k // 2], acc[k], high=k % 2 == 1)
                            else:
                                acc[k] = acc[k] + bf16(va[first + j, k // 2], k % 2)
            else:
                for s in cutlass.range_constexpr(TP):
                    pend = dirty([va[s, k] for k in range(4)])
                    if cutlass.const_expr(self.stagger > 0):
                        # Two loads in flight, offset by ~half a poll round trip (~450 ns under the next layer's L2
                        # prefetch): the fragment is sampled twice per round trip.
                        if pend:
                            wb = cute.make_rmem_tensor(4, Uint32)
                            wx = poll_load(ptr + s * stride)
                            prim.sleep_ns(self.stagger)
                            wy = poll_load(ptr + s * stride)
                            for k in cutlass.range_constexpr(4):
                                va[s, k] = wx[k]
                                wb[k] = wy[k]
                            pend = dirty([va[s, k] for k in range(4)])
                            while pend:
                                wx = poll_load(ptr + s * stride)  # A was dirty: reissue it
                                pend = dirty([wb[k] for k in range(4)])
                                if pend:
                                    wy = poll_load(ptr + s * stride)  # B dirty too: reissue it, then check A
                                    for k in cutlass.range_constexpr(4):
                                        va[s, k] = wx[k]
                                        wb[k] = wy[k]
                                    pend = dirty([va[s, k] for k in range(4)])
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        va[s, k] = wb[k]
                                if cutlass.const_expr(self.stamps):
                                    spins = spins + 1
                    else:
                        if cutlass.const_expr(self.early_w == 4):
                            # A remote source is still out: its rows land after this rank's experts end, by then the
                            # weight tile has landed. Move the weights into registers now (waiting for the tile), so
                            # their LDS traffic is done before the RMS hop. Own-rank rows (the "pre" case) do not.
                            if pend & (loaded == 0) & (rank != s):
                                self.load_weights(wsm, wp, bar, warp, lane, p)
                                loaded = Int32(1)
                        if cutlass.const_expr(ABLATE != 4):  # ABLATE 4 (timing tool only): no spin, inputs assumed landed
                            while pend:
                                wa = poll_load(ptr + s * stride)
                                if cutlass.const_expr(self.early_w == 2):
                                    # While this lane must wait anyway (its poll is in flight): weights into registers once
                                    # the TMA tile landed, so their LDS traffic does not compete with the RMS hop's.
                                    if loaded == 0:
                                        if test_wait0_relaxed(bar + 2) != 0:
                                            self.load_weights(wsm, wp, bar, warp, lane, p)
                                            loaded = Int32(1)
                                for k in cutlass.range_constexpr(4):
                                    va[s, k] = wa[k]
                                pend = dirty(wa)
                                if cutlass.const_expr(self.stamps):
                                    spins = spins + 1
                    for k in cutlass.range_constexpr(8):
                        if cutlass.const_expr(self.hadd):
                            acc[k] = add_bf16(va[s, k // 2], acc[k], high=k % 2 == 1)
                        else:
                            acc[k] = acc[k] + bf16(va[s, k // 2], k % 2)
        cute.arch.sync_warp()
        self.stamp(sbuf, block, warp, lane, 2)
        if cutlass.const_expr(self.stamps):
            if lane == 0:  # debug: lane 0's spin iteration count, and the SM id
                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 28), Uint64(spins))
                store_u64(sbuf.iterator + ((block * 8 + warp) * 32 + 29), Uint64(smid()))
        # BF16 latent words and the group's square sum (Base's latent_words); RS lanes: Base's rs_words.
        xw = cute.make_rmem_tensor(4, Uint32)
        s2 = Float32(0)
        for j in cutlass.range_constexpr(4):
            xw[j] = pack_pair(acc[2 * j], acc[2 * j + 1])
            sq = round_pair_square(xw[j])
            if cutlass.const_expr(SQHADD):
                # s2 + BF16 square with one FP32 rounding (FHADD.BF16), as s2 += bf16(sq) without the unpack
                s2 = add_bf16(sq, s2)
                s2 = add_bf16(sq, s2, high=True)
            else:
                s2 += bf16(sq)
                s2 += bf16(sq, True)
        if cutlass.const_expr(not self.pre_addr):
            if rs_lane:
                for k in cutlass.range_constexpr(8):
                    rs_sum[8 * rs_j + k] = Float32(BFloat16(acc[k]))
        leaf = cutlass.select_((h == 0) | (lane < 24), s2, Float32(0))
        # T_p: warp_sum's butterfly tree (lane j + lane j^16, then ^8, ^4, ^2, ^1) from shared memory.
        tq = Float32(0)
        self.cstamp(sbuf, block, warp, lane, 23, leaf)
        if cutlass.const_expr(self.smem_tree):
            store_shared_f32(leaves + lane, leaf)
            cute.arch.sync_warp()
            lv = []
            for j in cutlass.range_constexpr(8):
                lv += [bits_float(x) for x in smem_words(leaves + 4 * j)]
            self.cstamp(sbuf, block, warp, lane, 24, lv[31])
            tq = fsum_tree(lv, (16, 8, 4, 2, 1))
        else:
            tq = prim.warp_sum(leaf)
        self.cstamp(sbuf, block, warp, lane, 25, tq)
        # Peers arrived at entry; their barriers are initialized before the T pushes write them. (Waiting before
        # the spin instead cost ~0.6 us: runs/bench-20261125-175459.json.)
        if cutlass.const_expr(not CLWAIT_ENTRY and ABLATE != 7):  # ABLATE 7: timing probe only (no cluster wait)
            cute.arch.cluster_wait()
        self.stamp(sbuf, block, warp, lane, 3)
        if cutlass.const_expr(self.pre_addr):
            if token_valid & (lane < 8):
                st_async_mapped(t_dst, tq, t_bar)
            if cutlass.const_expr(TPAIR):
                # Raw BF16 sums for the token-pair normalize (slice B groups 0..3 are stored by h = 0 lanes 28..31).
                if token_valid & ((h == 0) | (lane < 24)):
                    store_shared_words(rx_buf + (tl * 448 + col), [xw[j] for j in range(4)])
                cute.arch.mbarrier_arrive(bar + 3)  # release: this thread's raw store
            if rs_lane:  # read by the owner after the CTA barrier below; off the T path
                for k in cutlass.range_constexpr(8):
                    rs_sum[8 * rs_j + k] = Float32(BFloat16(acc[k]))
        else:
            if token_valid & (lane < 8):
                push_float(tsum.iterator + tl * TP + 2 * chunk + h, tq, bar, 2 * lane + tau)
        if cutlass.const_expr(self.early_w == 0):
            self.load_weights(wsm, wp, bar, warp, lane, p)
        if cutlass.const_expr(self.early_w == 5):
            self.load_weights(wsm, wp, bar, warp, lane, p, halves=(0,))
        if cutlass.const_expr(self.early_w == 2 or self.early_w == 4):
            if loaded == 0:
                self.load_weights(wsm, wp, bar, warp, lane, p)
        r0 = cute.make_rmem_tensor(2, Uint32)
        r1 = cute.make_rmem_tensor(2, Uint32)
        if cutlass.const_expr(TPAIR):
            # xs2 element offset of this thread's 4 words: [n_tp][slice][quad][vlane][4]
            hh_n = cutlass.select_(n_m >= 56, Int32(1), Int32(0))
            n_slot = pin_i32(((((n_tp * 2 + hh_n) * 2 + (n_m & 1)) * 32 + ((n_m - 56 * hh_n) >> 1)) * 4) * 2)
            if n_act:
                if cutlass.const_expr(not RAW_LATE):
                    # Raw sums of all 8 warps stored (acquire.cta; arrivals are CTA-local). Unlike a CTA barrier, this
                    # neither waits for the waiter's own outstanding weight loads nor releases all warps' loads at once.
                    wait(bar + 3, scope="cta")
                    w0 = smem_words(rx_buf + (2 * n_tp) * 448 + 4 * n_m, count=2)
                    w1 = smem_words(rx_buf + (2 * n_tp + 1) * 448 + 4 * n_m, count=2)
                    for k in cutlass.range_constexpr(2):
                        r0[k] = w0[k]
                        r1[k] = w1[k]
        wait_hint(bar)
        cute.arch.sync_warp()
        self.stamp(sbuf, block, warp, lane, 4)
        if cutlass.const_expr(TPAIR):
            if n_act:
                tw = [[], []]
                e_t = lane & 1
                if cutlass.const_expr(TSPLIT):
                    for q4 in cutlass.range_constexpr(4):
                        tw[0] += list(smem_words(tsum.iterator + (2 * n_tp + e_t) * TP + 4 * q4))
                else:
                    for j in cutlass.range_constexpr(2):
                        for q4 in cutlass.range_constexpr(4):
                            tw[j] += list(smem_words(tsum.iterator + (2 * n_tp + j) * TP + 4 * q4))
                if cutlass.const_expr(RAW_LATE):
                    # T arrival implies this CTA's warps pushed T, and each stores its raw sums right after: the raw
                    # barrier is complete here. Its loads overlap the T sums and inverses.
                    wait(bar + 3, scope="cta")
                    w0 = smem_words(rx_buf + (2 * n_tp) * 448 + 4 * n_m, count=2)
                    w1 = smem_words(rx_buf + (2 * n_tp + 1) * 448 + 4 * n_m, count=2)
                    for k in cutlass.range_constexpr(2):
                        r0[k] = w0[k]
                        r1[k] = w1[k]
                inv = [Float32(0), Float32(0)]
                if cutlass.const_expr(TSPLIT):
                    tot = Float32(0)
                    for pp in cutlass.range_constexpr(TP):
                        tot += bits_float(tw[0][pp])
                    if cutlass.const_expr(batch < 8):
                        tot = cutlass.select_(4 * tau + 2 * n_tp + e_t < batch, tot, Float32(1))
                    mine = exact_inverse_fast_first(tot, eps)
                    other = cute.arch.shuffle_sync_bfly(mine, 1)  # lane ^ 1: the pair's other token
                    inv = [cutlass.select_(e_t == 0, mine, other), cutlass.select_(e_t == 0, other, mine)]
                else:
                    tot0, tot1 = Float32(0), Float32(0)
                    for pp in cutlass.range_constexpr(TP):
                        tot0 += bits_float(tw[0][pp])
                        tot1 += bits_float(tw[1][pp])
                    if cutlass.const_expr(batch < 8):
                        # Tokens past the batch: their T slots are never written; keep the inverse off its rare path.
                        tot0 = cutlass.select_(4 * tau + 2 * n_tp < batch, tot0, Float32(1))
                        tot1 = cutlass.select_(4 * tau + 2 * n_tp + 1 < batch, tot1, Float32(1))
                    inv = list(exact_inverse_pair(tot0, tot1, eps))
                words = []
                for k in cutlass.range_constexpr(4):
                    v0 = bf16(r0[k // 2], k % 2 == 1) * inv[0] * bf16(gq[k // 2], k % 2 == 1)
                    v1 = bf16(r1[k // 2], k % 2 == 1) * inv[1] * bf16(gq[k // 2], k % 2 == 1)
                    if cutlass.const_expr(batch < 8):  # tokens past the batch: +0 (never pushed)
                        v0 = cutlass.select_(4 * tau + 2 * n_tp < batch, v0, Float32(0))
                        v1 = cutlass.select_(4 * tau + 2 * n_tp + 1 < batch, v1, Float32(0))
                    words.append(pack_pair(v0, v1))  # low half token 2 tp, high half token 2 tp + 1
                store_shared_words(xs + n_slot, [words[j ^ XSWAP] for j in range(4)])
        elif token_valid & (lane < 28):  # lanes 28..31 of warp 2 t' hold slice B groups 0..3 for T only
            tw = []
            for j in cutlass.range_constexpr(4):
                tw += list(smem_words(tsum.iterator + tl * TP + 4 * j))
            total = Float32(0)
            for pp in cutlass.range_constexpr(TP):
                total += bits_float(tw[pp])
            inverse = exact_inverse_fast_first(total, eps) if cutlass.const_expr(FAST_FIRST) else exact_inverse(total, eps)
            scaled = lambda k, e: bf16(xw[k], e) * inverse * bf16(g[k], e)  # noqa: E731
            packed = [pack_pair(scaled(k, False), scaled(k, True)) for k in range(4)]
            store_shared_words(xs + tl * 512 + col + 32 * h, packed)
        cute.arch.sync_threads()
        self.stamp(sbuf, block, warp, lane, 5)
        # GEMV: chains [8 i + 2 t + v] over (hh, k, e) in Base's front_gemv order.
        gacc = cute.make_rmem_tensor(32, Float32)
        gacc.fill(0)
        if cutlass.const_expr(ABLATE == 5):  # timing tool only (wrong output): the same GEMV code twice (dynamic loop)
            for _rep in cutlass.range(2 + (wrap >> 24), unroll=1):
                self.gemv_tpair(wp, xs, gacc, p, wsm, bar, warp, lane)
        elif cutlass.const_expr(TPAIR):
            self.gemv_tpair(wp, xs, gacc, p, wsm, bar, warp, lane)
        else:
            self.gemv_pairs(wp, xs, gacc, p, wsm, bar, warp, lane)
        if cutlass.const_expr(ABLATE == 3):  # timing tool only (wrong output): the FMA body a second time
            if cutlass.const_expr(TPAIR):
                self.gemv_tpair(wp, xs, gacc, p, wsm, bar, warp, lane)
            else:
                self.gemv_pairs(wp, xs, gacc, p, wsm, bar, warp, lane)
        cute.arch.sync_warp()
        self.stamp(sbuf, block, warp, lane, 26)
        # Level l^16 is local; zero-padded operands make virtual lanes 28..31 exactly +0.
        # Then scatter_reduce's offsets 8, 4, 2, 1 in each half.
        if cutlass.const_expr(self.smem_reduce):
            for d in cutlass.range_constexpr(16):
                upper = gacc[2 * d + 1]
                store_shared_f32(red + (lane // 16) * RED_H + d * RED_D + p, gacc[2 * d] + upper)
            cute.arch.sync_warp()
            sv = []
            for j in cutlass.range_constexpr(4):
                sv += [bits_float(x) for x in smem_words(red + (lane // 16) * RED_H + p * RED_D + 4 * j)]
            value = fsum_tree(sv, (8, 4, 2, 1))  # destination d = p: row 4 (lane // 16) + p // 4, token p % 4
        else:
            for d in cutlass.range_constexpr(16):
                upper = gacc[2 * d + 1]
                gacc[d] = gacc[2 * d] + upper
            for stage in cutlass.range_constexpr(4):
                distance = 8 >> stage
                if cutlass.const_expr(TPAIR):
                    if cutlass.const_expr((distance >= 4) != BFLY_SEL_FIRST):
                        # slot bits 3, 2 are XOR-swizzled by p bits 3, 2: keep [0, D), send [D, 2D) to lane ^ D
                        for d in cutlass.range_constexpr(distance):
                            gacc[d] = gacc[d] + cute.arch.shuffle_sync_bfly(gacc[d + distance], distance)
                    else:
                        # slot bits 1, 0 are the static half selectors (row bit 0, token bit 0): pick by lane bit
                        up = (lane & distance) != 0
                        for d in cutlass.range_constexpr(distance):
                            send = cutlass.select_(up, gacc[d], gacc[d + distance])
                            keep = cutlass.select_(up, gacc[d + distance], gacc[d])
                            gacc[d] = keep + cute.arch.shuffle_sync_bfly(send, distance)
                elif cutlass.const_expr(self.rowpair and distance >= 4):
                    # Rows are not swizzled (static weight half selectors): stages 8 and 4 pick by lane bit.
                    up = (lane & distance) != 0
                    for d in cutlass.range_constexpr(distance):
                        send = cutlass.select_(up, gacc[d], gacc[d + distance])
                        keep = cutlass.select_(up, gacc[d + distance], gacc[d])
                        gacc[d] = keep + cute.arch.shuffle_sync_bfly(send, distance)
                elif cutlass.const_expr(self.xor or self.rowpair):
                    # slot d holds destination d ^ p: keep [0, D), send [D, 2D) to lane ^ D (same destination)
                    for d in cutlass.range_constexpr(distance):
                        gacc[d] = gacc[d] + cute.arch.shuffle_sync_bfly(gacc[d + distance], distance)
                else:
                    up = (lane & distance) != 0
                    for d in cutlass.range_constexpr(distance):
                        send = gacc[d] if up else gacc[d + distance]
                        keep = gacc[d + distance] if up else gacc[d]
                        gacc[d] = keep + cute.arch.shuffle_sync_bfly(send, distance)
            value = gacc[0]
        t = 4 * tau + lane % 4
        if cutlass.const_expr(TPAIR):
            t = 4 * tau + (2 * (p & 1) + ((p >> 2) & 1) if cutlass.const_expr(BFLY_SEL_FIRST)
                           else 2 * ((p >> 2) & 1) + (p & 1))
        row = lane // 4
        output_valid = t < batch
        if cutlass.const_expr(self.pre_addr):
            if output_valid:
                st_async_mapped(p_dst, value, p_bar)
        else:
            if output_valid:
                push_float(cells.iterator + 32 * chunk + 8 * (warp % 4) + row, value, bar + 1, 2 * t + warp // 4)
        self.stamp(sbuf, block, warp, lane, 6)
        if owner & (warp == 0):
            wait_hint(bar + 1)
            cute.arch.sync_warp()
            self.stamp(sbuf, block, warp, lane, 7)
            total = Float32(0)  # Base's owner: chunk-ordered sum, BF16, + RS sum, BF16 (-0 -> +0), multicast
            for c in cutlass.range_constexpr(8):
                total += cells[32 * c + lane]
            if cutlass.const_expr(OWNER_BF16):
                half = owner_bf16(total, prim.float_bits(rs_sum[lane]))
            else:
                rounded = Float32(BFloat16(total))
                out = Float32(BFloat16(rounded + rs_sum[lane]))
                half = Uint32(prim.float_bits(out)) >> 16  # logical shift: the BF16 bits of `out`
            half = cutlass.select_(half == Uint32(0x8000), Uint32(0), half)
            store_shared_u16(obuf + lane, half)
            cute.arch.sync_warp()
            if lane < 4:
                words = smem_words(obuf + 8 * lane)
                if cutlass.const_expr(self.pre_addr):
                    prim.multicast_words(o_addr, words)
                else:
                    offset = chunk * 7168 + rank * SHARD + rows0 + 32 * tau
                    prim.multicast_words(output_mc + Int64(offset + 8 * lane) * 2, words)
            self.stamp(sbuf, block, warp, lane, 8)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        self.stamp(sbuf, block, warp, lane, 9)
        if cutlass.const_expr(self.stamps):
            if (block == 0) & (tid == 0):  # debug: the experts stand-in's end stamp (address in sbuf[31])
                store_u64(sbuf.iterator + 30, load_u64(load_u64(sbuf.iterator + 31)))

    @cute.jit
    def load_weights(self, wsm, wp, bar, warp, lane, p, halves: cutlass.Constexpr = (0, 1), wait_tile=True):
        """TMA tile -> registers: wp[16 i + 8 v + 4 hh + k] = row (i, or i ^ (p >> 2) under FT_XOR) of the lane's
        half-warp, vlane p + 16 v, slice hh, word k."""
        if cutlass.const_expr(self.rowpair):
            # Row-pair tile [32 row pairs][2 slices][2 quads][32 vlanes][4 columns][2 rows]: word j of (pair, slice,
            # vlane) holds column j of both rows. wp[8 ((ip 2 + v) 2 + hh) + j] for rows 2 ip, 2 ip + 1 of the half-warp.
            if cutlass.const_expr(wait_tile):
                if cutlass.const_expr(WSEM > 0):
                    wait(bar + 2, scope="cta")  # the TMA tile is this CTA's own copy
                else:
                    wait(bar + 2)
            sr = Int32(0)  # slot ip holds row pair ip ^ sr
            if cutlass.const_expr(TPAIR):
                sr = ((p >> 1) & 1) if cutlass.const_expr(BFLY_SEL_FIRST) else ((p >> 3) & 1)
            for ip in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(2):
                    for hh in halves:
                        for q in cutlass.range_constexpr(2):
                            wword = smem_words(wsm + ((((4 * warp + 2 * (lane // 16) + (ip ^ sr)) * 2 + hh) * 2 + q)
                                                      * 32 + p + 16 * v) * 8)
                            for k in cutlass.range_constexpr(4):
                                wp[8 * ((ip * 2 + v) * 2 + hh) + 4 * q + k] = wword[k]
            return
        if cutlass.const_expr(self.tma_weights):
            if cutlass.const_expr(wait_tile):
                wait(bar + 2)
            if cutlass.const_expr(self.stamps and wait_tile):
                if lane == 0:  # debug: when this warp saw the weight tile landed (slot 27)
                    store_u64(self.sbuf_ref.iterator + ((self.block_ref * 8 + warp) * 32 + 27), globaltimer())
            rx = (p >> 2) if cutlass.const_expr(self.xor) else Int32(0)
            for i in cutlass.range_constexpr(4):
                for v in cutlass.range_constexpr(2):
                    for hh in halves:
                        wword = smem_words(wsm + (8 * warp + 4 * (lane // 16) + (i ^ rx)) * 512 + 256 * hh
                                           + 8 * (p + 16 * v))
                        for k in cutlass.range_constexpr(4):
                            wp[16 * i + 8 * v + 4 * hh + k] = wword[k]

    @cute.jit
    def gemv_tpair(self, wp, xs, gacc, p, wsm, bar, warp, lane):
        """Token-pair GEMV. Slot s = 8 ips + 4 tps + 2 i0 + t0 (accumulator 2 s + v) holds row 2 (ips ^ sr) + i0 and
        token 2 (tps ^ st) + t0 of the half-warp, sr = p bit 3, st = p bit 2: logical destination s ^ (p & 12).
        Each chain still runs over (hh, column 0..7) in Base's order."""
        st = (p & 1) if cutlass.const_expr(BFLY_SEL_FIRST) else ((p >> 2) & 1)
        # [v][hh][tps] -> 8 words in slot order (column c in word c ^ XSWAP)
        # xs2 words [token pair][slice][quad][vlane][4]: a half-warp's LDS.128 covers 16 consecutive 16-byte chunks.
        xall = [[[list(smem_words(xs + (((((tps ^ st) * 2 + hh) * 2 + 0) * 32 + p + 16 * v) * 4) * 2))
                  + list(smem_words(xs + (((((tps ^ st) * 2 + hh) * 2 + 1) * 32 + p + 16 * v) * 4) * 2))
                  for tps in range(2)] for hh in range(2)] for v in range(2)]
        if cutlass.const_expr(self.early_w == 5):
            self.load_weights(wsm, wp, bar, warp, lane, p, halves=(1,), wait_tile=False)
        if cutlass.const_expr(WALK and not BFLY_SEL_FIRST):
            # Turn 13: emission order found offline (solution/gemv_walk.py); same FMAs, each chain in (hh, c) order.
            for hh, c, ips, tps, i0, t0, v in WALK_ORDER:
                w = wp[8 * ((ips * 2 + v) * 2 + hh) + c]
                x = xall[v][hh][tps][c ^ XSWAP]
                a = 2 * (8 * ips + 4 * tps + 2 * i0 + t0) + v
                gacc[a] = fma_bf16_sel(w, x, gacc[a], a_high=i0 == 1, b_high=t0 == 1)
            return
        for hh in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(8):
                for ips in cutlass.range_constexpr(2):
                    for tps in cutlass.range_constexpr(2):
                        for i0 in cutlass.range_constexpr(2):
                            for t0 in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(2):
                                    w = wp[8 * ((ips * 2 + v) * 2 + hh) + c]
                                    x = xall[v][hh][tps][c ^ XSWAP]
                                    if cutlass.const_expr(BFLY_SEL_FIRST):
                                        a = 2 * (8 * i0 + 4 * t0 + 2 * ips + tps) + v
                                    else:
                                        a = 2 * (8 * ips + 4 * tps + 2 * i0 + t0) + v
                                    gacc[a] = fma_bf16_sel(w, x, gacc[a], a_high=i0 == 1, b_high=t0 == 1)

    @cute.jit
    def gemv_pairs(self, wp, xs, gacc, p, wsm=None, bar=None, warp=None, lane=None):
        tx = (p & 3) if cutlass.const_expr(self.xor) else Int32(0)  # FT_XOR: x slot t holds token t ^ (p & 3)
        xall = [[[smem_words(xs + (t ^ tx) * 512 + 256 * hh + 8 * (p + 16 * v))
                  for t in range(4)] for hh in range(2)] for v in range(2)]
        if cutlass.const_expr(self.early_w == 5):
            self.load_weights(wsm, wp, bar, warp, lane, p, halves=(1,), wait_tile=False)
        if cutlass.const_expr(self.rowpair):
            # A weight word carries one column of two rows, so a run on it spans 2 rows x 4 tokens = 8 independent
            # chains (the old word held a chain's two consecutive columns). Same chains, same order (hh, k, e).
            for hh in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(4):
                            for t in cutlass.range_constexpr(4):
                                for v in cutlass.range_constexpr(2):
                                    w = wp[8 * (((i // 2) * 2 + v) * 2 + hh) + 2 * k + e]
                                    a = 8 * i + 2 * t + v
                                    gacc[a] = fma_bf16_sel(w, xall[v][hh][t][k], gacc[a], a_high=i % 2 == 1,
                                                           b_high=e == 1)
            return
        for hh in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(4):
                        for t in cutlass.range_constexpr(4):
                            for v in cutlass.range_constexpr(2):
                                w = wp[16 * i + 8 * v + 4 * hh + k]
                                a = 8 * i + 2 * t + v
                                gacc[a] = fma_bf16(w, xall[v][hh][t][k], gacc[a], high=e == 1)
