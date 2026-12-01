# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent routed experts: TMA producer, MXFP8 activations, FP4 x MXFP8 FC1/FC2 MMAs,
SiTU hidden exchange and output epilogue. Capacity <= 8 keeps the batch's activations in
SMEM; capacity > 8 (grouped) runs (expert, <= 8 tokens) units whose FC1 stages gather
8-row slices of the grid-quantized batch. Capacity > 64 (wide, up to `WIDE_ROWS`
tokens) is the grouped engine over a wide workspace (`WIDE_UNITS` unit slots, a
`WIDE_ROWS`-row plan), always pregrouped by `ExpertsGroupKernel`."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import STEP_CAP
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    acquire_tensormap,
    alloc,
    asm,
    bf16,
    bf16x2,
    bits_float,
    commit,
    commit_asm,
    copy_evict,
    copy_g2s,
    fence_tmem,
    float_bits,
    fma,
    fp8_bits,
    group_barrier,
    launch,
    load_tma3,
    load_tmem,
    load_volatile,
    load_words,
    multicast_words,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    pack_pair,
    prefetch_bulk,
    prefetch_bytes,
    prefetch_map,
    free_tmem,
    release_tmem,
    shared_address,
    situ,
    smem_desc,
    smem_words,
    store_shared_words,
    store_words,
    thread,
    unpack_bf16,
    view,
    wait,
    wait_tmem,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.twoshot import push

shuffle = cute.arch.shuffle_sync

import os as _os

# KDA knobs (A/B): AHEAD_EARLY: the ahead prefetch is issued in the prologue (before the
# dependency wait; the table is static) instead of after the last weight stage.
AHEAD_EARLY = _os.environ.get("KDA_AHEAD_EARLY", "0") == "1"
AHEAD_NONE = _os.environ.get("KDA_AHEAD_NONE", "0") == "1"
# AHEAD_DROP (diagnostic, the reader then pays ~3 us): the prologue issues no ahead prefetch at all.
AHEAD_DROP = _os.environ.get("KDA_AHEAD_DROP", "0") == "1"
# PF: the producer prefetches weight stage n + PF into L2 (box + scales) when it issues stage n.
PF = int(_os.environ.get("KDA_PF", "0"))
# DYN: TP16 streamed B<=8 claims every FC2 job (DYN consecutive tiles of one unit) from a grid-wide counter.
DYN = int(_os.environ.get("KDA_DYN", "2"))
# NOFC2: with DYN, the grid's last NOFC2 CTAs claim no FC2 work (they exit after FC1, freeing SMs for the
# shared expert's down GEMM beside the experts).
NOFC2 = int(_os.environ.get("KDA_NOFC2", "0"))
# DYNA: with DYN, FC2(A) keeps Base's static per-CTA slices (no claims); only FC2(B) jobs are claimed.
DYNA = _os.environ.get("KDA_DYNA", "0") == "1"
# CDEPTH: claims in flight per CTA (1 or 2).
CDEPTH = int(_os.environ.get("KDA_CDEPTH", "1"))
# DYNT=P (> 0, a multiple of DYN): Base's static FC2(A) and FC2(B) slices, except the last P tiles of every CTA's
# FC2(B) slice, which go to a grid-wide pool claimed (DYN tiles per claim) by CTAs that finish their slices.
DYNT = int(_os.environ.get("KDA_DYNT", "0"))
# DYNORDER: claims walk Base's static FC2 slices round-robin (grain k of every CTA's A slice, then B) instead of
# unit-major order.
DYNORDER = _os.environ.get("KDA_DYNORDER", "0") == "1"
# HBUF: hidden-image SMEM buffers (Base: 2). != 2 moves the hidden full/empty barriers to misc + 4800 (TP16).
HBUF = int(_os.environ.get("KDA_HBUF", "2"))
# TAIL1=n: the last n FC2 tiles (unit-major) are claimed one tile per claim (DYN tiles before them).
TAIL1 = int(_os.environ.get("KDA_TAIL1", "0"))
# FAKECLAIM (timing experiment): fc2_dynamic16 takes jobs cta, cta + grid, ... (same order, no atomics).
FAKECLAIM = _os.environ.get("KDA_FAKECLAIM", "0") == "1"
# STEAL16=Z (> 0): TP16 FC2 work stealing. Each CTA streams its static FC2(A) slice and the head of its FC2(B)
# slice, then the last Z grains (DYN tiles each) of its B slice claimed from the front of its own counter;
# finished CTAs steal grains from the back of the next VICTIMS CTAs' zones. Per-CTA counters by call parity.
STEAL16 = int(_os.environ.get("KDA_STEAL16", "0"))
# BOOST=k: once the first `stages` weight stages are issued, L2-prefetch stages stages .. stages + k - 1.
BOOST = int(_os.environ.get("KDA_BOOST", "0"))
# XEARLY: warps 2..11 issue their x loads right after the dependency wait, before the dedup's barriers.
XEARLY = _os.environ.get("KDA_XEARLY", "0") == "1"
# CONSUME16: with DYN (TP16), the MMA warp walks the static FC1 stages without reading slot metadata (Base's
# walk_fc1) and reads metadata only for the claimed FC2 stages (consume16).
CONSUME16 = _os.environ.get("KDA_CONSUME16", "0") == "1"
# SPLITMMA: with DYN (TP16), the MMA warp's per-slot bookkeeping (metadata, accumulator/x/hidden waits and
# hand-offs, epilogue signals) moves to warp 3 (after its re-arm), which writes each slot's resolved operands
# into an SMEM record; warp 1 only waits for the record and issues (same MMAs, same order, same thread).
SPLITMMA = _os.environ.get("KDA_SPLITMMA", "0") == "1"
# Records [stages][16] Int32 and their `prepared` barriers [stages] in the misc block (free bytes 4224-4608).
REC_OFF, PREP_OFF = 4224, 4544
VICTIMS = int(_os.environ.get("KDA_VICTIMS", "3"))
# SHPF: the prologue also L2-prefetches a second (address, bytes) table (the layer's shared-expert down weights).
SHPF = _os.environ.get("KDA_SHPF", "0") == "1"
# EARLYREL (timing experiment only, WRONG results): ring slots are released as soon as they land.
EARLYREL = _os.environ.get("KDA_EARLYREL", "0") == "1"
# AHEAD_END: also prefetch the ahead table after the last weight stage (as Base does), besides the early pass.
AHEAD_END = _os.environ.get("KDA_AHEAD_END", "0") == "1"
# PFWARP: the warp whose 32 lanes issue the prologue prefetches (warp 3: TMEM alloc + rearm, off the
# producer's path).
PFWARP = int(_os.environ.get("KDA_PFWARP", "3"))
# PFCTAS: only CTAs below this index issue the prologue prefetches (in the bench layout CTAs >= 128 start
# ~1 us before the inputs are ready, behind the shared gate/up GEMM; their prologue is on the critical path).
PFCTAS = int(_os.environ.get("KDA_PFCTAS", "128"))
# HOIST_WEIGHTS: finalize loads its line's 16 routing weights before polling the staged rows.
HOIST_WEIGHTS = _os.environ.get("KDA_HOIST", "1") == "1"
# Experimental TP16 B8 reduction with native BF16-operand / FP32-accumulator FMAs.
# Routing weights stay as BF16 bits; the slot order and accumulator rounding are
# unchanged. It removes 48 SASS instructions but has no repeatable timing gain
# (12 interleaved measurements per arm in one process), so it stays off.
BF16_FINALIZE = _os.environ.get("KDA_BF16_FINALIZE", "0") == "1"
# Keep the line's routing weights in registers throughout the epilogue pipeline.
# At capacity 8 and grid >= 64, every epilogue warp owns at most one final line.
EARLY_WEIGHTS = _os.environ.get("KDA_EARLY_WEIGHTS", "0") == "1"
# FEATURE_BATCHES: batches that get DYN / SHPF / AHEAD_EARLY (others run Base's static FC2 and end-prefetch).
FEATURE_BATCHES = tuple(int(b) for b in _os.environ.get("KDA_BATCHES", "8").split(",") if b)
# W2FULL: TP16 FC2 boxes read whole 128 B rows (chunks at 64 B: K 0-127, 128-255) instead of Base's
# overlapping chunks at 32 B (K 0-127, 64-191); K 192-255 is zero padding the MMAs do not read.
W2FULL = _os.environ.get("KDA_W2FULL", "0") == "1"
# ATMEM_HACK (timing experiment only, WRONG results): the stage MMAs read A from TMEM columns 384.. (garbage; FP4
# is always finite) instead of the SMEM weight slot: the tensor pipe's cost of A-in-TMEM (~125 vs ~353 cycles per
# FC1 stage, scratch/mb3/tc_lat.cu) without the unpacking that real A-in-TMEM needs.
ATMEM_HACK = _os.environ.get("KDA_ATMEM_HACK", "0") == "1"
# ENDSTAMP (with STAMP; diagnostic): claimed T8 stamps the failing claim (60, claims 63) and the producer's last
# weight TMA (61, stages issued 62).
ENDSTAMP = _os.environ.get("KDA_ENDSTAMP", "0") == "1"
# WAITSTAMP (with STAMP; diagnostic): claimed T8 sums clock64 cycles of the MMA warp's waits per cause into stamp
# slots 80-87 (FC2: full, hidden, acc, tiles, hidden switches; FC1: full, acc, x), the producer's item waits (88)
# and warp 2's hidden polls / hempty waits / units (89-91).
WAITSTAMP = _os.environ.get("KDA_WAITSTAMP", "0") == "1"
# CLKPROBE (with STAMP and ICPROBE; diagnostic): warp 0 lane 0's clock64 at wait return (89), route done (90),
# partition done (91), early fetch start (92) and after the early fetches (93): cycle-accurate startup gaps.
CLKPROBE = _os.environ.get("KDA_CLKPROBE", "0") == "1"
# ATMEM_HACK_KINDS: the stage kinds the hack applies to ("fc1,fc2" = all).
ATMEM_HACK_KINDS = tuple(_os.environ.get("KDA_ATMEM_HACK_KINDS", "fc1,fc2").split(","))
# ATMEM: TP16 B8 (dyn16) MMAs read the FP4 weights (A) from TMEM instead of the 16U4 SMEM slot. Four converter
# warps (12-15, 512 threads per CTA) unpack each landed stage's 16U4 image into TMEM A buffer (stage % 2, columns
# 384 + 64 b): one byte per element, nibble << 2 (bit-identical, scratch/mb3/tmem_a.cu). The tensor pipe then costs
# ~20 instead of ~39 cycles per M128 N8 K32 MMA (KDA_ATMEM_HACK bound: experts -0.5 us).
ATMEM = _os.environ.get("KDA_ATMEM", "0") == "1"
ATMEM_BUFS = int(_os.environ.get("KDA_ATMEM_BUFS", "2"))  # TMEM A buffers: columns 384, 448 (, 192)
# ATMEM_NOCONV (timing experiment only, WRONG results): the converter warps synchronize but do not unpack.
ATMEM_NOCONV = _os.environ.get("KDA_ATMEM_NOCONV", "0") == "1"
ATMEM_BAR = 4800  # misc offsets: aready[ATMEM_BUFS] (4 converter-warp arrivals), afree[ATMEM_BUFS] (MMA commit)
# NOMMA (timing experiment only, WRONG results): the stage asm issues no tcgen05.cp / tcgen05.mma.
NOMMA = _os.environ.get("KDA_NOMMA", "0") == "1"
# STAGES: weight ring slots of the TP16 B<=8 engine (Base: 5; 32 KB SMEM each).
STAGES = int(_os.environ.get("KDA_STAGES", "5"))
# Explicit cyclic slot/phase counters instead of division at each MMA stage.
RINGWALK = _os.environ.get("KDA_RINGWALK", "0") == "1"
# Experimental sixth FC2 slot aliases the now-dead x image; FC1 still uses five.
# The xfree tcgen05 commit orders the first alias TMA after every FC1 MMA read.
OVERLAY = _os.environ.get("KDA_OVERLAY", "0") == "1"
# Debug-only ordering probe. UNSAFE deliberately bypasses xfree and is incorrect.
OVERLAY_DELAY = int(_os.environ.get("KDA_OVERLAY_DELAY", "0"))
OVERLAY_UNSAFE = _os.environ.get("KDA_OVERLAY_UNSAFE", "0") == "1"
# AHEAD_LD: the prologue's ahead prefetch touches every 128 B line with an LSU-path load (cp.async.ca 4 B, L2::128B,
# into a dummy SMEM word) instead of bulk L2 prefetches: lines that a load brought into L2 serve a later reader faster
# than prefetched lines (scratch/tlb/probe.py: reader 4.14 vs 4.61 us, L2-hot 3.78). SHPF_LD: the same for the
# shared-expert down weights.
AHEAD_LD = _os.environ.get("KDA_AHEAD_LD", "0") == "1"
# AHEAD_TOUCH: keep the prologue's bulk ahead prefetch (DRAM -> L2 before the inputs are ready), and once the
# producer has issued its last weight stage, the producer warp's 32 lanes touch every 128 B line of the ahead table
# (cp.async.ca 4 B, L2 hits; lines dealt lane-major over the grid): the reader after the experts then finds the
# lines as if a load had brought them in (scratch/tlb/probe.py: bulk 4.54 -> bulk + touch 4.10 us).
AHEAD_TOUCH = _os.environ.get("KDA_AHEAD_TOUCH", "0") == "1"
# AHEAD_TMA: the prologue's ahead prefetch is a TMA bulk *load* of each 16 KB chunk into a 16 KB dummy SMEM buffer
# (same DRAM traffic and dealing as the bulk L2 prefetch): lines a load brought into L2 serve the next reader faster
# (scratch/tlb/probe2.py: reader 4.56 -> 4.06-4.13 us, L2-hot 3.71). SHPF_TMA: the same for the shared down weights.
AHEAD_TMA = _os.environ.get("KDA_AHEAD_TMA", "0") == "1"
SHPF_TMA = _os.environ.get("KDA_SHPF_TMA", "0") == "1"
# AHEAD_SINK_END: keep the prologue's bulk L2 prefetch; after the producer's last weight stage, its warp's lanes load
# every 16 KB ahead chunk (L2 hits by then) into the SMEM sink with bulk TMA loads, dealt lane-major over the grid.
AHEAD_SINK_END = _os.environ.get("KDA_AHEAD_SINK_END", "0") == "1"
# AHEAD_SINK_START (turn 11, TP16 dyn16): keep the prologue's bulk L2 prefetch of the ahead table; after the dedup, warp
# 3's lanes also bulk-load every 16 KB ahead chunk (L2 hits by then, dealt lane-major over the whole grid) into the
# 16 KB SMEM sink, so the reader after the experts finds load-state lines (AHEAD_TMA: charge 0.62 -> 0.16 us). The
# loads land in the first ~1 us of the FC1 stream, which has slack (KDA_STARTDELAY <= 800 ns is free). AHEAD_TMA's
# prologue sink loads instead delay every CTA's ids load (route done 0.64 -> 1.13 us median). 1: issued before warp
# 3's x quantization, 2: after it.
AHEAD_SINK_START = int(_os.environ.get("KDA_AHEAD_SINK_START", "0"))
# AHEAD_TOUCH3=k: warp 3 (idle after its rearm) touches every 128 B ahead line with cp.async.ca (L2 hits: the
# prologue's bulk prefetch has landed) once the x image is quantized, k touches per lane in flight (throttled so the
# SM's load path stays free for the epilogue and hidden loader). DEFAULT ON since turn 11 (k=4, with TOUCH_NOX; T8 /
# dyn16 only): the reader after the experts finds load-state lines, reader charge ~0.6 -> ~0.13-0.16 us for experts
# end +0.17..0.36 us, net latency -0.17 us (14/14 paired rounds). k=1/2/4 measure alike; k=8 +0.5 / all at once
# +0.78 us experts (the cost follows the instantaneous touch rate). Output bits unchanged.
AHEAD_TOUCH3 = int(_os.environ.get("KDA_AHEAD_TOUCH3", "4"))
# TOUCH_STRIDE (turn 11): AHEAD_TOUCH3 touches one 128 B line per TOUCH_STRIDE lines (1: every line).
TOUCH_STRIDE = int(_os.environ.get("KDA_TOUCH_STRIDE", "1"))
# TOUCH_DYN (turn 11): AHEAD_TOUCH3's walk over the table rows is a dynamic loop (one copy of the touch loop instead
# of PREFETCH_ROWS unrolled copies: ~1.1k fewer SASS instructions).
TOUCH_DYN = _os.environ.get("KDA_TOUCH_DYN", "0") == "1"
# TOUCH_NOX (turn 11): AHEAD_TOUCH3 starts right after warp 3's rearm instead of waiting for the whole x image
# (all 14 xready barriers), i.e. inside the first FC1 burst's window.
TOUCH_NOX = _os.environ.get("KDA_TOUCH_NOX", "1") == "1"
SHPF_LD = _os.environ.get("KDA_SHPF_LD", "0") == "1"
# STATIC1: with DYN (TP16), CTA c's first FC2 job is job c (no claim); claims start at job `grid`. The first
# claim's atomic round trip (~0.5-1 us with 142 CTAs on one counter) no longer sits between the CTA's last FC1 stage
# and its first FC2 stage.
STATIC1 = _os.environ.get("KDA_STATIC1", "0") == "1"
# STAMP: globaltimer stamps per CTA [160, 32] u64 at the workspace's `ws_stamp` (debug).
STAMP = _os.environ.get("KDA_STAMP", "0") == "1"
# STAMPLITE: with STAMP, only the per-iteration data-wait timers in the MMA loop (no per-stage stamps/inner timers).
STAMPLITE = _os.environ.get("KDA_STAMPLITE", "0") == "1"
# STAMPMIN: with STAMP, no clock reads inside the MMA loop at all (only per-CTA milestone stamps). The per-stage
# clock reads of STAMP / STAMPLITE slow the MMA warp enough to move the MMA end by ~1.5 us (turn 5).
STAMPMIN = _os.environ.get("KDA_STAMPMIN", "0") == "1"
IDSTAMP = _os.environ.get("KDA_IDSTAMP", "0") == "1"
IDSTAMP_OTHER = _os.environ.get("KDA_IDSTAMP_OTHER", "0") == "1"
# IDSTAMP_ROW8 (turn 13 diagnostic): warp 1's probe reads ids row 8 (same buffer/page, never written by RouteSitu at
# T <= 8; harness-specific) instead of row 7. Every IDSTAMP probe warp also stamps its own wait return (100 + warp).
IDSTAMP_ROW8 = _os.environ.get("KDA_IDSTAMP_ROW8", "0") == "1"
# WAITPROBE (turn 13 diagnostic, with STAMP): every warp's lane 0 stamps right after its griddepcontrol.wait, in the
# same code for every warp (slot 100 + warp); 2: also right before the wait (slot 112 + warp... only warps 0-11 -> 112-123).
WAITPROBE = int(_os.environ.get("KDA_WAITPROBE", "0"))
# PAGEPROBE (turn 13 diagnostic, with STAMP): thread 0, right after the wait, a chain of dependent volatile loads, each
# stamped on return (slots 100-104 after a start stamp in 105): 1 = w13 scales of expert (37 cta + 11) % 896 (a page
# not touched by this call yet), then ids[0], then w2 scales of expert (53 cta + 7) % 896, then ids row 7, then the
# CTA's stamp word (touched before the wait). 2 = ids[0] first, then the same chain without it.
PAGEPROBE = int(_os.environ.get("KDA_PAGEPROBE", "0"))
# STARTSTAMP (turn 13 diagnostic, with STAMP): 106 the MMA warp reaches its first full wait, 107 its first
# x-ready wait returns, 108 the producer's arrive/expect of its first item's stage 0.
STARTSTAMP = _os.environ.get("KDA_STARTSTAMP", "0") == "1"
# ICPROBE (turn 3 diagnostic, with STAMP): stamps 51 kernel entry, 54 partition done, 53/52 the claimed producer's
# early fetch start/issued; ICPROBE_ALU=1 adds a ~1000-instruction ALU block run twice right after the wait (stamps
# 46/47 around pass 0, 48/49 around pass 1): cold vs warm instruction fetch.
ICPROBE = _os.environ.get("KDA_ICPROBE", "0") == "1"
ICPROBE_ALU = _os.environ.get("KDA_ICPROBE_ALU", "0") == "1"
# LATCHAIN (turn 3 diagnostic, with STAMP): thread 128, right after the wait, 12 dependent volatile loads (stamps
# 60..71) of a CTA-private workspace word, or LATCHAIN_IDS=k: of ids (CTAs with cta % k == 0 only).
LATCHAIN = _os.environ.get("KDA_LATCHAIN", "0") == "1"
LATCHAIN_IDS = int(_os.environ.get("KDA_LATCHAIN_IDS", "0"))
# FIN_NARROW: finalize polls all 16 staged words once, then only the slots whose 32 words are not all published yet
# (a lane mask reduced with redux.sync.and): a round of 16 strided 128 B lines costs ~420 ns, a single line ~220 ns
# (scratch/t7/poll_shape.cu), so the last slot of the critical line is seen sooner. Same words: bit-identical.
FIN_NARROW = _os.environ.get("KDA_FIN_NARROW", "0") == "1"
# FIN_PUBFIRST: finalize multicasts its line before re-arming the 16 staged words (re-armed with 4 x 16-byte stores,
# lane l: slot 4 i + l / 8, words 4 (l % 8)..+3) instead of issuing 16 re-arm stores ahead of the publish (~120 ns
# of store issue on the critical tail). Same values, same addresses: bit-identical.
FIN_PUBFIRST = _os.environ.get("KDA_FIN_PUBFIRST", "0") == "1"
# FC2FAST (default; TP16 B8 dyn16 only): the FC2 epilogue stages only the unit's present tokens: the 8 slot bytes are read as two words, a
# warp-uniform bitmask of present tokens is walked with ctz, the token's accumulator value is selected with selp
# (no local memory). Base reads the 8 slot bytes one by one, each behind a branch (~0.4 us per FC2 tile, serial,
# on the tail's critical path: the last tile's staging). Same words, same addresses, same stores: bit-identical.
FC2FAST = _os.environ.get("KDA_FC2FAST", "1") == "1"
# FIN3: TP16 B8 (dyn16) final lines are published by warp 3 of every CTA (idle after its re-arm) instead of the
# epilogue warps of CTAs 0-55: line l by CTA l % grid. Warp 3 starts once its producer has issued its last FC1
# stage (mbarrier misc + FIN3_BAR), polls each line's 16 staged words (then only the slots not yet published,
# FIN3_SLEEP ns apart) and multicasts the line before re-arming it. With Base's assignment the critical line's
# warp belongs to the CTA that staged last and only starts its 16-row gather (~0.45 us) after that; here the
# poller is already waiting. Same words, same FMA order, same stores: bit-identical.
FIN3 = _os.environ.get("KDA_FIN3", "0") == "1"
FIN3_SLEEP = int(_os.environ.get("KDA_FIN3_SLEEP", "200"))
FIN3_BAR = 4776  # misc offset (free bytes 4768-4800 with HBUF == 2 and ATMEM off)
# FINCLAIM (default; TP16 B8 dyn16 only): final lines are claimed, not owned: each epilogue warp, once its epilogue loop ends,
# takes a line from one of 8 workspace counters (`finalize_claimed`; one counter for all 1136 warps serialized
# the atomics: ~0.6 us per claim), so the earliest-finishing warps publish the lines and the critical line's
# poller is already waiting when its last slot lands. Base: line = cta * 8 + warp - 4, so the late token's lines
# belong to CTAs that may finish their own FC2 work last and only then start a 16-row gather (~0.45 us). The
# claimed line is polled like FIN3 (first round all 16 slots, then only the missing ones, no sleep) and
# multicast before it is re-armed. Same words, same FMA order, same stores: bit-identical.
FINCLAIM = _os.environ.get("KDA_FINCLAIM", "1") == "1"
# SPLITFIN (TP16 B8 dyn16 only): no finalize here; the epilogue warps exit after their FC2 staging and the separate
# small `experts_final.ExpertsFinal` kernel (launched right after this one) polls, sums and publishes the lines, so this
# kernel's 213 KB CTAs free their SMs for the MoE tail's clusters before the last line is published.
SPLITFIN = _os.environ.get("KDA_SPLITFIN", "0") == "1"
# TAILSTAMP: with STAMP, per epilogue warp w = warp - 4, stamp slots 64 + 6 w + {0: epilogue loop end, 1: finalize
# poll start, 2: line ready, 3: finalize end, 4: poll rounds, 5: line} (epilogue/finalize warps only).
TAILSTAMP = _os.environ.get("KDA_TAILSTAMP", "0") == "1"
# EPI_SPIN=k:n (timing experiment, results unchanged): after each FC2 accumulator, the epilogue warps on SMSP k
# (warp % 4 == k) execute n rounds of 4 independent FP32 FMAs (issue-slot load beside the MMA warp (k = 1),
# the producer (k = 0) or the hidden loader (k = 2)).
EPI_SPIN = tuple(int(v) for v in _os.environ.get("KDA_EPI_SPIN", "0:0").split(":"))
# XQ: TP16 B8 FC2 epilogue hand-off. TMEM lane quadrant q can only be read by warps with warp % 4 == q, i.e. on
# SMSP q, and the MMA warp (warp 1) sits on SMSP 1, where every issue slot the epilogue takes delays it
# (KDA_EPI_SPIN=1:60 -> MMA end +1.9 us; the same load on SMSP 2/3: +0). With XQ the quadrant-1 epilogue warps
# (5, 9) only load their accumulator rows and hand the 8 raw FP32 values to SMEM; the quadrant-3 warps (7, 11, on
# SMSP 3, beside the idle warp 3) pack and stage them. Same values, same stores: bit-identical output.
XQ = _os.environ.get("KDA_XQ", "0") == "1"
# FC2LITE: the TP16 B<=8 FC2 epilogue reads its unit's 8 token slots as two words (one LDS each, instead of 8
# dependent byte loads, each followed by a branch) and every lane with lane & 8 == 0 stores its own staged word
# (same words, same addresses as the 4 shuffles + 16-byte stores by lanes 0-3; one 64-byte request either way).
FC2LITE = _os.environ.get("KDA_FC2LITE", "0") == "1"
# MMAPIPE: TP16 B8 (dyn16) MMA warp prepares each stage before its bytes land. The producer arrives on a per-slot
# `issued` barrier (misc + ISSUED_OFF) right after writing the slot's metadata (~1.6 us before the TMA lands); the
# MMA warp waits on it, reads the metadata and does the stage's accumulator / x / hidden waits and bookkeeping, and
# only then waits for the slot's bytes and issues. The slot is no longer held for that bookkeeping (~0.15 us per
# stage of the ~0.3 us between landing and release; KDA_EARLYREL bound: MMA end -1.0 us). Same MMAs, same order.
MMAPIPE = _os.environ.get("KDA_MMAPIPE", "0") == "1"
# TWOMMA: TP16 B8 (dyn16) FC2 MMAs from two warps. The MMA warp's serial per-stage path (metadata, barrier
# waits, descriptors, issue, epilogue signal) is near-critical (KDA_MMADELAY: +n cycles per stage costs ~n x 54
# stages) and FC2 is where it is busiest (~90%; FC2 streams ~5.5 TB/s against a ~6.7 TB/s box ceiling). Warp 1
# issues every FC1 stage and the even FC2 stages, warp 3 (idle after its re-arm, on SMSP 3) the odd FC2 stages.
# Both walk every slot's metadata (identical accumulator / unit / hidden-buffer state); the non-issuing warp
# arrives on the slot's empty barrier (count 2) once it has read the metadata. FC2 accumulators are independent;
# each warp copies the hidden scales into its own TMEM columns and commits its own release of every hidden buffer
# (hempty count 2). Same MMAs on the same operands: bit-identical.
TWOMMA = _os.environ.get("KDA_TWOMMA", "0") == "1"
# TAILTOUCH: TP16 B8 CTAs without finalize lines (cta >= ceil(batch * 56 / 8)) end ~0.7 us before the finalize
# CTAs. Once their epilogue loop ends, their 8 epilogue warps touch every 128 B line of the ahead table with a
# 4-byte cp.async.ca (L2 hits: the prologue's bulk prefetch landed long before), lines dealt lane-major over those
# CTAs. Lines a load has touched serve the reader after the experts faster than bulk-prefetched ones (turn 3:
# charge ~0.6 -> ~0.1 us), and here the touches use otherwise idle SMs at the end.
TAILTOUCH = _os.environ.get("KDA_TAILTOUCH", "0") == "1"
# POLL2=g: finalize polls its line's 16 staged words with two rounds in flight (ping-pong buffers, the second
# issued g ns after the first), so a line whose last slot lands is seen ~half an L2 round trip sooner. The words
# used are the same: bit-identical. 0: one round per round trip (Base).
POLL2 = int(_os.environ.get("KDA_POLL2", "0"))
# MMADELAY=n (timing experiment, results unchanged): the MMA warp spins n clock cycles after each stage's issue.
MMADELAY = int(_os.environ.get("KDA_MMADELAY", "0"))
# STARTDELAY (sensitivity experiment): the producer spins this many ns before its first weight TMA.
STARTDELAY = int(_os.environ.get("KDA_STARTDELAY", "0"))
# Experimental T8 finalization: spread adjacent lines across CTAs, so a late
# token's 56 final lines use 56 CTAs instead of seven. Same ordered reductions.
FINALIZE_SPREAD = _os.environ.get("KDA_FINALIZE_SPREAD", "0") == "1"
ISSUED_OFF = 5056


@asm(Uint64)
def _gtime():
    return "mov.u64 $0,%clock64;", "=l,~{memory}", ()


@asm()
def _red64(pointer, value):
    return "red.global.add.u64 [$0],$1;", "l,l,~{memory}", (pointer, Uint64(value))


@asm()
def _store64(pointer, value):
    return "st.global.u64 [$0],$1;", "l,l,~{memory}", (pointer, Uint64(value))


@asm((Float32, Float32), pure=True)
def _weighted_bf16_pair(word, gain, low, high):
    """Two BF16 values times one BF16 gain, with independent FP32 FMAs.

    The BF16 inputs are exact operands of the original FP32 fma operations.
    Keeping their bits avoids converting both staged values and the routing gain.
    """
    code = ("{ .reg .b16 l,h,g,unused; mov.b32 {l,h},$2; "
            "mov.b32 {g,unused},$3; fma.rn.f32.bf16 $0,l,g,$4; "
            "fma.rn.f32.bf16 $1,h,g,$5; }")
    return code, "=f,=f,r,r,f,f", (word, gain, low, high)


@asm()
def _bar_arrive(barrier, count: int):
    """Named-barrier arrive (no wait) of the calling warp; `barrier` may be a register."""
    return f"bar.arrive $0,{count};", "r,~{memory}", (Int32(barrier),)


@asm()
def _bar_sync(barrier, count: int):
    return f"barrier.sync.aligned $0,{count};", "r,~{memory}", (Int32(barrier),)


@asm()
def _sts4(address, w0, w1, w2, w3):
    code = "st.shared.v4.b32 [$0],{$1,$2,$3,$4};"
    return code, "r,r,r,r,r,~{memory}", (Uint32(address), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3))


@asm()
def _lds4(address):
    code = "ld.shared.v4.b32 {$0,$1,$2,$3},[$4];"
    return code, "=r,=r,=r,=r,r,~{memory}", (Uint32(address),), (Uint32,) * 4


@asm()
def _stamp_dep(pointer, dep):
    """globaltimer into `pointer` once `dep` is available."""
    code = ("{ .reg .pred p; .reg .u64 t; setp.ne.u32 p,$1,0x7fffeeee; @p mov.u64 t,%globaltimer; "
            "@!p mov.u64 t,1; st.global.u64 [$0],t; }")
    return code, "l,r,~{memory}", (pointer, Uint32(dep))


@asm(Uint32)
def _smid():
    return "mov.u32 $0,%smid;", "=r", ()


@asm()
def _sleep(ns: int):
    return f"nanosleep.u32 {ns};", "~{memory}", ()


@asm()
def _prefetch_line(address):
    """One 128 B L2 line prefetch through the LSU (not the TMA unit's bulk queue)."""
    return "prefetch.global.L2 [$0];", "l", (Int64(address),)


@asm()
def _prefetch_line_evl(address):
    """AHEAD_EVL=1 (turn 17, REJECTED, default 0): `_prefetch_line` with L2 eviction priority evict_last.
    The lines land in the GPU's persisting-L2 set-aside (25.4 MB by default here) and stay there after being read:
    they slow whatever runs next by ~0.3-0.4 us. Unreset A/B and the official bench credit that to us (-0.36 us,
    "1.1025"); with cudaCtxResetPersistingL2Cache before every arm the gain is +0.02 us (NOTES, turn 17)."""
    return "prefetch.global.L2::evict_last [$0];", "l", (Int64(address),)


@asm()
def _prefetch_line_evn(address):
    """AHEAD_EVL=2 (turn 17, control): `_prefetch_line` with an explicit evict_normal."""
    return "prefetch.global.L2::evict_normal [$0];", "l", (Int64(address),)


@asm()
def _prefetch_ptr(pointer):
    """`_prefetch_line` of a typed pointer (no data is read: an L2 fill and the address translation only)."""
    return "prefetch.global.L2 [$0];", "l,~{memory}", (pointer,)


@asm()
def _stamp_at(pointer):
    code = "{ .reg .u64 t; mov.u64 t,%globaltimer; st.global.u64 [$0],t; }"
    return code, "l,~{memory}", (pointer,)


@asm()
def _touch_line(dst, src):
    """One 4-byte LSU-path async copy (cp.async.ca, L2 fetch size 128 B) into the dummy SMEM word `dst`."""
    return "cp.async.ca.shared.global.L2::128B [$0],[$1],4;", "r,l,~{memory}", (dst, src)


@asm()
def _sink_chunk(dst, src, size, barrier):
    """expect_tx(size) on `barrier`, then a bulk TMA load of `size` bytes from `src` into the SMEM sink `dst`."""
    code = ("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [$3],$2; "
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0],[$1],$2,[$3];")
    return code, "r,l,r,r,~{memory}", (dst, src, Int32(size), barrier)


@asm(Uint32)
def _poll_word(pointer, keep, old):
    """`old` if `keep` != 0, else a volatile load of the word at `pointer` (predicated, no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; mov.b32 $0,$3; @!p ld.volatile.global.u32 $0,[$1]; }"
    return code, "=r,l,r,r,~{memory}", (pointer, Uint32(keep), Uint32(old))


@asm(Uint32)
def _ctz(value):
    """Index of the lowest set bit of `value` (!= 0)."""
    return "{ .reg .b32 r; brev.b32 r,$1; bfind.shiftamt.u32 $0,r; }", "=r,r", (Uint32(value),)


@asm(Float32)
def _pick8(index, v0, v1, v2, v3, v4, v5, v6, v7):
    """v[index] for index in 0..7 (predicated moves, no branch, no local memory)."""
    code = "{ .reg .pred p; mov.f32 $0,$2; "
    code += " ".join(f"setp.eq.u32 p,$1,{k}; @p mov.f32 $0,${k + 2};" for k in range(1, 8)) + " }"
    return code, "=f,r" + ",f" * 8, (Uint32(index), v0, v1, v2, v3, v4, v5, v6, v7)


@asm(Float32)
def _pick8_tree(index, v0, v1, v2, v3, v4, v5, v6, v7):
    """Select the same value with three bit predicates and seven selps."""
    code = """{ .reg .pred p0,p1,p2; .reg .b32 b; .reg .f32 a,c,d,e;
    and.b32 b,$1,1; setp.ne.u32 p0,b,0;
    and.b32 b,$1,2; setp.ne.u32 p1,b,0;
    and.b32 b,$1,4; setp.ne.u32 p2,b,0;
    selp.f32 a,$3,$2,p0; selp.f32 c,$5,$4,p0;
    selp.f32 d,$7,$6,p0; selp.f32 e,$9,$8,p0;
    selp.f32 a,c,a,p1; selp.f32 d,e,d,p1; selp.f32 $0,d,a,p2; }"""
    return code, "=f,r" + ",f" * 8, (Uint32(index), v0, v1, v2, v3, v4, v5, v6, v7)


@asm(Uint32)
def _redux_and(value):
    """Bitwise AND of `value` over the full warp."""
    return "redux.sync.and.b32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _slot_mask(w0, w1):
    """Pack eight byte sign bits with two four-byte multiply reductions."""
    code = ["{ .reg .b32 a,b;",
            "shr.b32 a,$1,7; and.b32 a,a,0x01010101; mul.lo.u32 a,a,0x01020408; shr.b32 a,a,24;",
            "shr.b32 b,$2,7; and.b32 b,b,0x01010101; mul.lo.u32 b,b,0x01020408; shr.b32 b,b,24;",
            "shl.b32 b,b,4; or.b32 a,a,b; xor.b32 $0,a,255; }"]
    return "\n".join(code), "=r,r,r", (Uint32(w0), Uint32(w1))


@asm()
def _cp_async_wait_all():
    return "cp.async.wait_all;", "~{memory}", ()


@asm()
def _unpack16u4(address):
    """The 8 data bytes of the 16U4 unit at shared `address` (16 FP4, low nibble first) -> four TMEM A words
    (one byte per element, nibble << 2)."""
    code = ("{ .reg .b32 w0,w1,x,y; ld.shared.v2.u32 {w0,w1},[$4]; "
            "shl.b32 x,w0,2; and.b32 x,x,0x3c3c3c3c; shr.b32 y,w0,2; and.b32 y,y,0x3c3c3c3c; "
            "prmt.b32 $0,x,y,0x5140; prmt.b32 $1,x,y,0x7362; "
            "shl.b32 x,w1,2; and.b32 x,x,0x3c3c3c3c; shr.b32 y,w1,2; and.b32 y,y,0x3c3c3c3c; "
            "prmt.b32 $2,x,y,0x5140; prmt.b32 $3,x,y,0x7362; }")
    return code, "=r,=r,=r,=r,r,~{memory}", (Uint32(address),), (Uint32,) * 4


@asm()
def _tmem_st32(address, *words):
    """tcgen05.st.32x32b.x32 of this lane's 32 words at TMEM `address` (warp-collective)."""
    names = ",".join(f"${i + 1}" for i in range(32))
    code = f"tcgen05.st.sync.aligned.32x32b.x32.b32 [$0],{{{names}}};"
    return code, ",".join(["r"] * 33) + ",~{memory}", (Uint32(address), *(Uint32(w) for w in words))


def atmem_column(b):
    """TMEM column of A buffer `b` (0, 1: 384, 448; 2: 192)."""
    if ATMEM_BUFS == 2:
        return 384 + b * 64
    return 192 + Int32(b > 0) * 192 + Int32(b > 1) * 64


@asm()
def _tmem_wait_st():
    return "tcgen05.wait::st.sync.aligned;", "~{memory}", ()


@asm()
def _overlay_commit(barrier):
    return ("{ .reg .pred e; elect.sync _|e,0xffffffff; @e "
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0]; }",
            "r,~{memory}", (shared_address(barrier),))


@asm()
def _overlay_delay():
    return f"nanosleep.u32 {OVERLAY_DELAY};", "~{memory}", ()


# Rows of the experts' next-weights prefetch table (``ExpertsKernel`` ``prefetch``).
PREFETCH_ROWS = 8

# Wide grouped engine (capacity > 64): the most tokens per call, and unit slots for
# the most units such a call makes (sum over experts of ceil(n_e / 8) <= 896 + 2 x
# tokens).
WIDE_ROWS = 1024
WIDE_UNITS = 3072
# Routing lists of the listed wide engine (Int32 words): per-expert pair counts
# [2 parities, 896], then each expert's pairs (token * 16 + slot, any order)
# [2 parities, 896, WIDE_ROWS]. The wide routing kernel appends (parity = the
# workspace's grouped-call generation & 1); the experts read them and clear the other
# parity's counts.
LIST_EXPERTS = 896
LIST_PAIRS = 2 * LIST_EXPERTS
LIST_WORDS = LIST_PAIRS + LIST_PAIRS * WIDE_ROWS


def plan_xsf(rows):
    """Byte offset of the scale words in a `rows`-row plan."""
    return rows * 3584


def plan_bytes(rows):
    return rows * (3584 + 448)


def plan_rows(capacity):
    """Rows of the plan a grouped engine of `capacity` reads (64, or WIDE_ROWS)."""
    return WIDE_ROWS if capacity > 64 else 64


class ExpertsGeometry:
    """Static plain-input geometry. No cluster-local or multicast storage. The workspace
    is capacity-independent; capacity > 8 swaps the batch's SMEM activation image for
    per-slot 8-row images, which frees a sixth weight stage, and keeps per-CTA windows
    of the unit tables (expert, 8 pair rows) in the misc block."""

    def __init__(self, tp, capacity=8):
        self.tp = tp
        self.tiles, self.w13_rows, self.h_chunks, self.fc2_stages = (
            (6, 768, 3, 2) if tp == 8 else (3, 512, 2, 1)
        )
        self.grouped = capacity > 8
        self.overlay = OVERLAY and tp == 16 and capacity <= 8
        self.wide = capacity > 64
        assert capacity <= WIDE_ROWS, capacity
        # Unit slots of the workspace tables and hidden images, the plan's rows and
        # the per-expert token mask words of the grouping (64 tokens: 2).
        self.unit_cap = WIDE_UNITS if self.wide else 1024
        self.plan_rows = plan_rows(capacity)
        self.plan_xsf = plan_xsf(self.plan_rows)
        self.mask_words = max(2, capacity // 32)
        self.stages = stages = 6 if self.grouped else (STAGES if tp == 16 else 5)
        if self.overlay:
            assert STAGES == 5
            self.stages = stages = 6
        self.units = min(16 * capacity, self.unit_cap) if self.grouped else 128
        # Grouping SMEM: masks [mask_words x experts], base [experts], warp totals
        # [<= 32], then the unit tables (12288 for capacity <= 64).
        totals = 4 * (self.mask_words + 1) * 896 + 128
        self.table_base = max(12288, (totals + 1023) // 1024 * 1024)
        self.w13_scale_bytes = self.w13_rows * 112
        self.w2_scale_columns = 4 * self.h_chunks
        self.w2_scale_bytes = 3584 * self.w2_scale_columns
        self.w2_tile_scale_bytes = 128 * self.w2_scale_columns
        self.h_image_bytes = self.h_chunks * 1024
        self.h_scale_bytes = self.h_chunks * 128 + 384
        self.h_compact_bytes = self.h_image_bytes + 128
        self.off_sfa = (5 if self.overlay else stages) * 32768
        self.off_x = self.off_sfa + stages * 1024
        self.off_h = self.off_x + (stages * 2048 if self.grouped else 28672)
        if self.overlay:
            self.off_h = self.off_x + 32768
        self.hbuf = HBUF if tp == 16 and capacity <= 8 else 2
        self.off_xsf = self.off_h + self.hbuf * self.h_image_bytes
        self.off_hsf = self.off_xsf + (stages * 256 if self.grouped else 28 * 128) + 384
        self.off_misc = self.off_hsf + self.hbuf * self.h_scale_bytes
        self.smem_bytes = self.off_misc + 5120
        # XQ: [2 epilogue groups][2 buffers][2 halves][32 lanes][4 words] FP32 hand-off (4 KB).
        self.off_xq = self.smem_bytes
        if XQ and tp == 16 and capacity <= 8:
            self.smem_bytes += 4096
        # AHEAD_LD / SHPF_LD: a 16-byte dummy SMEM word the line-touching async copies land in.
        self.off_dummy = self.smem_bytes
        if (AHEAD_LD or SHPF_LD or AHEAD_TOUCH or AHEAD_TMA or SHPF_TMA or AHEAD_SINK_END or AHEAD_TOUCH3 or TAILTOUCH
                or AHEAD_SINK_START):
            self.smem_bytes += 128
        # AHEAD_TMA / SHPF_TMA: mbarrier at off_dummy + 64, then a 16 KB sink for the prefetch loads.
        self.off_sink = self.smem_bytes
        if AHEAD_TMA or SHPF_TMA or AHEAD_SINK_END or AHEAD_SINK_START:
            self.smem_bytes += 16384
        # Misc barriers (byte offsets): weight full/empty [stages], accumulator
        # full/empty [16], hidden full/empty [2], x ready [14]. Grouped stage metadata
        # and unit windows (4 x 16 units) use the B<=8 routing tables' space.
        self.bar_full, self.bar_empty, self.bar_accfull = (0, 8 * stages, 16 * stages)
        acc = self.bar_accfull
        self.bar_accempty, self.bar_hfull = (acc + 128, acc + 256)
        self.bar_hempty, self.bar_xready = (acc + 272, acc + 288)
        if self.hbuf != 2:  # free misc bytes 4768-5120 (after the queue barriers)
            self.bar_hfull, self.bar_hempty = (4800, 4800 + 8 * self.hbuf)
        self.off_meta = self.off_misc + (1152 if self.grouped else 520)
        if self.overlay:
            self.off_meta = self.off_misc + 5120
            self.bar_xfree = 5216
            self.smem_bytes = self.off_misc + 5248
        self.off_window = self.off_misc + 1280
        # Stealing: FC2 unit queue (producer -> hidden loader) [8], full/empty [8, 8].
        self.off_queue, self.bar_queue = (self.off_misc + 4608, 4640)
        self.ws_partial = 2 * 128 * self.h_compact_bytes
        self.ws_counter = self.ws_partial + 2 * 160 * 8 * 128 * 4
        self.ws_xflag = self.ws_counter + 160 * 4
        self.ws_stage = (self.ws_xflag + 160 * 4 + 255) // 256 * 256
        # Publish stage rows [STEP_CAP tokens x 16 slots, 3584] BF16 (the MoE tail's
        # mailbox tokens, `policy.STEP_CAP`), then grouped: call counters [160] and
        # unit counts [2], hidden images [2, unit_cap].
        self.ws_calls = self.ws_stage + 16 * STEP_CAP * 3584 * 2
        self.ws_units = self.ws_calls + 1024
        # Pregrouped unit table (``ExpertsGroupKernel``): header (units, call, grouped
        # call), experts [unit_cap], rows [unit_cap, 8].
        self.ws_group = self.ws_units + 2 * self.unit_cap * self.h_compact_bytes
        self.group_rows = 16 + 4 * self.unit_cap  # rows' offset in the table
        # FC2(B) tail claim counters [2 parities, 160] (``ExpertsKernel.steal``).
        self.ws_steal = self.ws_group + 16 + 20 * self.unit_cap
        # Dynamic FC2 claim counter (``ExpertsKernel.dynamic``; -1 between calls).
        self.ws_claim = self.ws_steal + 2 * 160 * 4
        self.ws_stamp = (self.ws_claim + 16 + 255) // 256 * 256
        self.workspace_bytes = self.ws_stamp + 160 * 128 * 8

    def wclock(self):
        """WAITSTAMP: clock64, else 0 (compiled away)."""
        if cutlass.const_expr(STAMP and WAITSTAMP):
            return Int64(_gtime())
        return Int64(0)

    def now(self, essential=False):
        """Debug: clock64 (0 unless STAMP; STAMPLITE: only `essential` reads)."""
        if cutlass.const_expr(STAMP and not STAMPMIN and (essential or not (STAMPLITE or STAMPMIN))):
            return Int64(_gtime())
        return Int64(0)

    def stamp_value(self, workspace, slot, value):
        if cutlass.const_expr(STAMP):
            cta = cute.arch.block_idx()[0]
            _store64(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + slot) * 8, value)

    @cute.jit
    def wait_add(self, slot: cutlass.Constexpr, value):
        """WAITSTAMP: add `value` to this CTA's stamp `slot` (red.add)."""
        if cutlass.const_expr(STAMP and WAITSTAMP):
            cta = cute.arch.block_idx()[0]
            if cute.arch.lane_idx() == 0:
                _red64(self._ws.iterator + self.ws_stamp + (Int64(cta) * 128 + slot) * 8, value)

    def stamp(self, workspace, slot):
        """Debug: globaltimer into stamp `slot` of this CTA (every calling lane)."""
        if cutlass.const_expr(STAMP):
            cta = cute.arch.block_idx()[0]
            _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + slot) * 8)

    def image(self, workspace, parity, unit):
        """Compact hidden image of `unit` in the `parity` half of the workspace."""
        if self.grouped:
            base = workspace.iterator + self.ws_units
            return base + (Int64(parity) * self.unit_cap + unit) * self.h_compact_bytes
        return workspace.iterator + (Int64(parity) * 128 + unit) * self.h_compact_bytes


@cute.jit
def swizzled(chunk, row, base=0):
    """Byte offset of 16-byte `chunk` of `row` in a 128B-swizzled 8-row image."""
    return base + chunk // 8 * 1024 + row * 128 + (chunk % 8 ^ row) * 16


@cute.jit
def has_ff_byte(word: Uint32):
    value = ~word
    return value - Uint32(16843009) & ~value & Uint32(2155905152) != 0


@cute.jit
def mx_block(words):
    """MXFP8 of one 32-BF16 block (16 words): eight e4m3x4 words and the E8M0 scale."""
    values = cute.make_rmem_tensor(32, Float32)
    for i in cutlass.range_constexpr(16):
        pair = unpack_bf16(words[i])
        values[2 * i], values[2 * i + 1] = (pair[0], pair[1])
    maxima = cute.make_rmem_tensor(16, Float32)
    for j in cutlass.range_constexpr(16):
        maxima[j] = cute.arch.fmax(abs(values[j]), abs(values[j + 16]))
    for width in (8, 4, 2, 1):
        for j in cutlass.range_constexpr(width):
            maxima[j] = cute.arch.fmax(maxima[j], maxima[j + width])
    scale = mx_exponent(maxima[0])
    reciprocal = mx_rescale(scale)
    packed = [
        pack_fp8(tuple(values[4 * j + i] * reciprocal for i in range(4)))
        for j in range(8)
    ]
    return packed, scale


# Grouped expert plan, written before the experts run (by the routing kernel's copy
# role, or ExpertsPlanKernel): MXFP8 rows [64, 3584] then scale words [64, 28, 16 B]
# (bytes 0-3 used), the layout of the experts' per-slot SMEM images.
PLAN_XSF = 64 * 3584
PLAN_BYTES = PLAN_XSF + 64 * 448


@cute.jit
def plan_chunk(plan, token, chunk, words, xsf: cutlass.Constexpr = PLAN_XSF):
    """Write 8-element `chunk` (four BF16x2 `words`) of `token` as MXFP8 into
    the plan (scale words at `xsf`); lanes 4k..4k+3 hold one 32-element block, 16
    lanes one scale word. Bit-identical to `mx_block` (an exact max, the same
    scaling and packing)."""
    lane, values = (thread()[2], cute.make_rmem_tensor(8, Float32))
    for i in cutlass.range_constexpr(4):
        pair = unpack_bf16(words[i])
        values[2 * i], values[2 * i + 1] = (pair[0], pair[1])
    top = abs(values[0])
    for i in cutlass.range_constexpr(1, 8):
        top = cute.arch.fmax(top, abs(values[i]))
    for width in (1, 2):
        top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, width))
    scale = mx_exponent(top)
    reciprocal = mx_rescale(scale)
    packed = [
        pack_fp8(tuple(values[4 * j + i] * reciprocal for i in range(4)))
        for j in range(2)
    ]
    store_words(plan.iterator + token * 3584 + chunk * 8, packed)
    word = Uint32(scale)
    for s in cutlass.range_constexpr(1, 4):
        word |= shuffle(Uint32(scale), lane + 4 * s) << 8 * s
    if chunk % 16 == 0:
        dst = plan.iterator + xsf + token * 448 + chunk // 16 * 16
        store_words(dst, (word, Uint32(0), Uint32(0), Uint32(0)))


class ExpertsPlanKernel:
    """Standalone plan writer (no routing kernel in front): one CTA per token.
    `early`: it releases the experts at entry (as the routing kernel of early-routed
    batches does)."""

    def __init__(self, batch, early=False):
        self.batch, self.early = batch, early
        self.xsf = plan_xsf(plan_rows(batch))

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.batch, 256)

    @cute.kernel
    def kernel(self, args):
        x, plan = args
        tid, _, _, token = thread()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        for i in cutlass.range_constexpr(2):
            chunk = tid + 256 * i
            if chunk < 448:  # warp-uniform: chunks 256-447 are warps 0-5
                words = load_words(
                    x.iterator + token * 3584 + chunk * 8, count=4, mutable=True
                )
                plan_chunk(plan, token, chunk, words, self.xsf)
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()


@asm()
def stage(mma, weight_scales, activation_scales, release, done, atm=None, *, kind):
    """One FC1/FC2 stage. `mma`: (TMEM accumulator, weight desc, activation desc);
    scales: (TMEM column, desc[, activation copy flag]); `release`: (FC1 accumulate
    or FC2 prior-H release, weight empty barrier); `done`: accumulator barrier."""
    half = kind in ("fc2b", "fc2p")
    steps = 6 if kind == "fc2" else 4 if half else 8
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    arrive = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    code = [
        "{ .reg .pred e,p0,pt,pc,pa,ph; .reg .b32 i<4>; .reg .b64 as1,bs1,bs2;",
        f".reg .b32 af1,bf1,bf2; .reg .b64 xa<{steps}>,xb<{steps}>;",
        "elect.sync _|e,0xffffffff; setp.eq.b32 pt,0,0; setp.ne.b32 pc,$7,0;",
        "and.pred pc,pc,e; setp.ne.b32 pa,$10,0; and.pred pa,pa,e;",
    ]
    if kind == "fc1":
        code.append("setp.ne.b32 p0,$8,0;")
    elif half:
        code.append("setp.eq.b32 p0,0,0;")
    else:
        code.append("setp.eq.b32 p0,0,1; setp.ne.b32 ph,$8,0; and.pred ph,ph,e;")
        code.append(f"@ph {arrive} [$8];")
    code += [f"mov.b32 i{k},{142738048 | k << 29 | k << 4};" for k in range(4)]
    if not half:
        code.append("add.s64 as1,$4,32; add.s64 bs1,$6,8;")
        code.append("add.u32 af1,$3,4; add.u32 bf1,$5,4;")
        if kind == "fc2a":
            code.append("add.s64 bs2,$6,16; add.u32 bf2,$5,8;")
        code += [f"@pc {cp} [$5],$6;", f"@pc {cp} [bf1],bs1;"]
        if kind == "fc2a":
            code.append(f"@pc {cp} [bf2],bs2;")
    code.append(f"@e {cp} [$3],$4;")
    if not half:
        code.append(f"@e {cp} [af1],as1;")
    for k in range(steps):
        a = k // 4 * 1024 + k % 4 * 2 + (4 if kind == "fc2" and k >= 4 and not W2FULL else 0)
        b = k // 4 * 64 + k % 4 * 2
        code.append(f"add.s64 xa{k},$1,{a}; add.s64 xb{k},$2,{b};")
    hack = ATMEM_HACK and atm is None and kind in ATMEM_HACK_KINDS
    if hack:
        code.append(".reg .b32 ta<%d>;" % steps)
        code.append("and.b32 ta0,$0,-65536; add.u32 ta0,ta0,384;")
        code += [f"add.u32 ta{k},ta0,{8 * k};" for k in range(1, steps)]
    if atm is not None:  # A from the converters' TMEM buffer: K32 step k at column + 8 k
        code.append(".reg .b32 ta<%d>;" % steps)
        code.append("mov.b32 ta0,$11;")
        code += [f"add.u32 ta{k},$11,{8 * k};" for k in range(1, steps)]
    for k in range(steps):
        af, bf = ("$3", "$5") if k < 4 else ("af1", "bf1")
        a_op = f"[ta{k}]" if (hack or atm is not None) else f"xa{k}"
        code.append(
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
            f"[$0],{a_op},xb{k},i{k % 4},[{af}],[{bf}],{'p0' if k == 0 else 'pt'};"
        )
    if NOMMA:
        code = [c for c in code if "tcgen05.mma" not in c and "tcgen05.cp" not in c]
    if kind != "fc2p" and not EARLYREL:
        code.append(f"@e {arrive} [$9];")
    if kind != "fc2a":
        code.append(f"@pa {arrive} [$10];")
    if atm is not None:
        code.append(f"@e {arrive} [$12];")  # the A buffer is free once this stage's MMAs are done
    code.append("}")
    kinds = "rllrlrlrrrr" + ("rr" if atm is not None else "")
    operands = (*mma, *weight_scales, *activation_scales, *release, done, *(atm if atm is not None else ()))
    values = [(Uint64 if k == "l" else Uint32)(v) for k, v in zip(kinds, operands)]
    return "\n".join(code), ",".join(kinds) + ",~{memory}", values


@asm(Uint32)
def claim(pointer, value):
    """Relaxed GPU-scope fetch-add (FC2 tail claims): the counter before the add."""
    code = "atom.relaxed.gpu.global.add.u32 $0,[$1],$2;"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(value))


@asm(Uint32)
def claim_if(pointer, lane):
    """`claim(pointer, 1)` by the thread whose `lane` is 0 (others: no access, an
    undefined result), with no branch around it, so nothing waits for the result
    before its first use."""
    code = "{ .reg .pred p; setp.eq.u32 p,$2,0; @p atom.relaxed.gpu.global.add.u32 $0,[$1],1; }"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(lane))


def fc2_pairs(tp, capacity, streamed):
    """TP8 FC2 jobs are tile pairs on the incremental producer from capacity 4 (the
    grouped engine always streams): chunks 0-1 of tiles t and t + 1, then both tiles'
    chunk 2 through one 256-row box (map 5), so every stage is 16 KB."""
    return tp == 8 and streamed and capacity >= 4


class ExpertsKernel(ExpertsGeometry):
    """The engine for one capacity and persistent grid. CTAs wait on other clusters'
    partials (`load_hidden`, `partials`, `finalize`), so
    `PersistentExperts.prepare` checks the grid is co-resident. It is not launched
    cooperatively: that forfeits the PDL prologue overlap (1-2% decode at B4-B8).
    `publish` stages FC2 rows for `finalize`: routing weights replace the output
    arg, and (latent multicast, parity, rank) follow the SiTU scalars; `"twoshot"`:
    (receive slots [3 x TP, 64, 3584/TP], their owners' bases, parity x TP + rank) of
    `common.twoshot` instead. Capacity > 8 (grouped) takes the plan (`PLAN_BYTES`:
    MXFP8 x) in place of x. `stream` runs capacity <= 8 on the incremental producer
    and CTA-scoped waits (grouped always). `listed` (wide, pregrouped) builds its unit
    windows from the routing lists (`LIST_WORDS`, passed as `ids`) instead of a unit
    table. `pregrouped` (grouped) reads the unit table
    `ExpertsGroupKernel` left in the workspace instead of grouping the routes itself.
    `steal` (grouped) balances the end: each CTA's last `zone` FC2(B) grains (TP8 a
    tile pair, TP16 three tiles) are claimed by the owner from the front and by the
    `victims` CTAs before it from the back, through one counter per CTA re-armed by
    call parity; a stolen grain is computed exactly as by its owner."""

    def __init__(
        self, tp, capacity, experts, grid, publish=False,
        stream=True, pregrouped=False, steal=False, listed=False, prefetch=False,
        static=True, dynamic=False, claimed=0, cut_grid=0,
    ):  # fmt: skip
        super().__init__(tp, capacity)
        # ``claimed`` (streamed, capacity 8-16): one grid-wide work list, claimed in
        # order from a counter: FC1(A) tiles, FC1(B) tiles, then FC2(A) and FC2(B)
        # jobs of ``claimed`` tile pairs (TP16: tiles) each. A CTA computes a whole
        # FC1 tile, in the K segments the static split over ``cut_grid`` CTAs makes,
        # each on its own accumulator, and sums them in that order, so every output
        # is bit-identical to the static engine's. CTA stream rates vary by a few us
        # per call; claims let faster CTAs take more work, and FC2(A) behind FC1(B)
        # covers the last FC1 tiles. The grouped engine groups the routes itself.
        self.claimed = claimed if (stream or capacity > 8) and 8 <= capacity <= 64 else 0
        self.cut_grid = cut_grid or grid
        # Claimed grouped SMEM (byte offsets): the unit map [claim_cap] Int16, the FC2
        # unit rows ring [16, 8] Int16 and the routes: capacity <= 16, [256] Int32 in
        # the misc block; wider, [16 x capacity] Int16 in a block after it, and a unit
        # map for the most units 16 x capacity routes make.
        self.claim_wide = bool(self.claimed) and capacity > 16
        self.claim_cap = 256
        self.at_units = self.off_misc + self.CLAIM_UNITS
        self.at_ring = self.off_misc + self.CLAIM_RING
        self.at_ids = self.off_misc + self.CLAIM_IDS
        if self.claim_wide:
            pairs = 16 * capacity
            distinct = min(experts, pairs)
            self.claim_cap = distinct + (pairs - distinct) // 8
            self.at_ring = self.at_units + (2 * self.claim_cap + 15) // 16 * 16
            assert self.at_ring + 256 <= self.off_misc + self.CLAIM_QUEUE
            self.at_ids = self.smem_bytes
            self.smem_bytes += 2 * pairs
        if self.claimed:
            static, dynamic, steal, pregrouped, listed = (False,) * 5
        # ``prefetch``: a trailing [PREFETCH_ROWS, 2] (address, bytes) table of the
        # next weights; each CTA's producer pulls its share into L2 once its last
        # weight stage is issued (the experts' drain leaves HBM idle).
        self.prefetch = prefetch
        self.pregrouped = pregrouped and self.grouped
        self.listed = listed and self.pregrouped and self.wide
        self.steal = steal and self.grouped
        self.streamed = stream or self.grouped
        self.paired = fc2_pairs(tp, capacity, self.streamed)
        # ``static``: the MMA warp walks the streamed B<=8 producer's schedule itself
        # (``consume_static``) instead of reading each slot's metadata.
        self.static = static and self.paired and not self.grouped
        # ``dynamic`` (static walk): every FC2 tile-pair job is claimed from one
        # grid-wide counter per call parity instead of the CTA's static slice, so
        # CTAs that stream faster take more of the tail (a pair job is computed
        # alone: bit-identical wherever it runs).
        self.dynamic = dynamic and self.static
        # TP16 streamed B<=8: FC2 tile jobs (DYN tiles of one unit each) claimed grid-wide.
        self.dyn16 = DYN > 0 and tp == 16 and self.streamed and not self.grouped and not claimed
        # ATMEM (TP16 dyn16 only; compile_experts turns it off outside FEATURE_BATCHES).
        self.atmem = ATMEM and self.dyn16 and not self.overlay and HBUF == 2 and not SPLITMMA and not CONSUME16
        self.pipe = (MMAPIPE and self.dyn16 and not self.overlay and not self.atmem and not SPLITMMA
                     and not CONSUME16 and not EARLYREL and not self.static)
        self.two = (TWOMMA and self.dyn16 and not self.overlay and not self.atmem and not self.pipe
                    and not SPLITMMA and not CONSUME16 and not EARLYREL and not self.static and self.hbuf == 2)
        self.pf_ctas = min(PFCTAS, grid)
        # Per-instance feature switches (compile_experts turns them off outside FEATURE_BATCHES).
        self.shpf = SHPF
        self.ahead_early = AHEAD_EARLY and not AHEAD_NONE
        self.hoist = HOIST_WEIGHTS
        self.early_weights = EARLY_WEIGHTS and tp == 16 and capacity <= 8 and grid >= 64
        # The MMA warp walks each claimed item from its first slot's metadata
        # (`consume_claimed`). TP16 T8 enables this at prepare time as well.
        self.walked = bool(self.claimed) and self.paired
        self.jobs = 14 if self.paired else 28  # FC2 jobs per unit
        self.grain, self.zone, self.victims = (1 if self.paired else 3, 8, 3)
        self.threads = 384
        self.capacity, self.experts, self.grid = (capacity, experts, grid)
        self.publish = publish
        # kopt integration: the boolean of `publish` ("twoshot" at TP16 B33-64) for the feature tests below, which
        # the DSL evaluates with its and_ (a str operand is not supported). Same truthiness as `if publish:`.
        self.publish_on = bool(publish)
        # Wide capacities (> 64) run pregrouped only (``PersistentExperts``).
        assert not self.grouped or self.wide or grid >= capacity
        self.width = min(capacity, 8)
        self.dense = capacity <= 4
        self.rounds = (112 * capacity + 319) // 320 if self.dense else 3

    def sync(self, barrier, phase=0, tmem=False):
        """Parity wait (then tcgen05 ordering if `tmem`). Every barrier here is
        CTA-local, so grouped and streamed waits use CTA scope."""
        scope = "cta" if self.streamed else "cluster"
        (wait_tmem if tmem else wait)(barrier, phase, scope=scope)

    @cute.jit
    def route(self, sm, ids, counters, batch: Int32, warp0_ids=None):
        """Dedupe after the dependency wait. Capacity <= 2: one work item per routing
        pair; else first occurrences across tokens in order, keeping token slots.
        `warp0_ids` (FASTFIRST): warp 0's routes, already loaded (and ranked) by `fast_first`."""
        tid, warp, lane, cta = thread()
        misc = self.off_misc
        table = view(sm.iterator, getattr(self, "off_rtable", 0), Int32, self.experts)
        expert, uof = (view(sm.iterator, misc + o, Int32, 128) for o in (1140, 1652))
        slots = view(sm.iterator, misc + 2176, Int8, 1024)
        slot_words = view(sm.iterator, misc + 2176, Uint32, 256)
        counts = view(sm.iterator, misc + 868, Int32, 4)
        distinct, parity = (view(sm.iterator, misc + o, Int32, 1) for o in (860, 864))
        myid, pairs = (Int32(-1), batch * 16)
        if tid < 128:
            lo, hi = (Uint32(4294967295), Uint32(4294967295))
            if tid < pairs:
                if cutlass.const_expr(warp0_ids is not None):
                    if warp == 0:
                        myid = warp0_ids
                    else:
                        myid = ids[tid]
                else:
                    myid = ids[tid]
                if cutlass.const_expr(self.capacity <= 2):
                    expert[tid] = myid
                    if tid < 16:
                        lo = lo & Uint32(4294967040) | Uint32(tid % 16)
                    else:
                        lo = lo & Uint32(4294902015) | Uint32(tid % 16) << 8
            slot_words[2 * tid], slot_words[2 * tid + 1] = (lo, hi)
        if tid == 160:
            parity[0] = counters[cta]
        if cutlass.const_expr(self.capacity <= 2) and tid == 0:
            distinct[0] = pairs
        cute.arch.sync_threads()
        if cutlass.const_expr(self.capacity > 2):
            if tid < pairs:
                cute.arch.atomic_min(
                    table.iterator + myid, tid, sem="relaxed", scope="cta"
                )
            cute.arch.sync_threads()
            if tid < 128:
                firstk = Int32(-1)
                if tid < pairs:
                    firstk = table[myid]
                first = (tid < pairs) & (firstk == tid)
                ballot = Uint32(cute.arch.vote_ballot_sync(first))
                if lane == 0:
                    counts[warp] = Int32(cute.arch.popc(ballot))
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                base = Int32(0)
                for w in cutlass.range_constexpr(3):
                    if warp > w:
                        base += counts[w]
                rank = base + Int32(cute.arch.popc(ballot & (Uint32(1) << lane) - 1))
                if first:
                    uof[tid] = rank
                    expert[rank] = myid
                if tid == 0:
                    distinct[0] = counts[0] + counts[1] + counts[2] + counts[3]
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if tid < pairs:
                    slots[uof[firstk] * 8 + tid // 16] = Int8(tid % 16)
        # Retire every thread's hash accesses before async weight-ring reuse.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        return (distinct[0], parity[0], expert)

    @cute.jit
    def clear_table(self, sm):
        """`route`'s first-occurrence table, cleared before the dependency wait."""
        table = view(sm.iterator, getattr(self, "off_rtable", 0), Int32, self.experts)
        for i in range(thread()[0], self.experts, 384):
            table[i] = Int32(2147483647)

    def tables(self, sm, window=True):
        """Grouped unit tables: (expert, eight pair rows (Int16, -1 padded), the rows
        as four words per unit) of every unit in the weight-ring scratch during
        routing, or of this CTA's windows. Views all start from the byte pointer."""
        base, units = (self.off_window, 64) if window else (self.table_base, self.units)
        experts = view(sm.iterator, base, Int32, units)
        rows = view(sm.iterator, base + 4 * units, Int16, 8 * units)
        return experts, rows, view(sm.iterator, base + 4 * units, Uint32, 4 * units)

    @cute.jit
    def first_unit(self, ranges, fc2: cutlass.Constexpr, group):
        """First unit of this CTA's FC1 or FC2 range in `group`."""
        first = ranges[group, 4] // self.jobs
        if cutlass.const_expr(not fc2):
            first = ranges[group, 0] + ranges[group, 2] // 14 // self.tiles
        return first

    @cute.jit
    def local(self, ranges, unit, fc2: cutlass.Constexpr, group):
        """Window index of `unit` (windows: FC1 A, FC1 B, FC2 A, FC2 B)."""
        return (2 * fc2 + group) * 16 + unit - self.first_unit(ranges, fc2, group)

    @cute.jit
    def windows(self, sm, ranges):
        """Copy this CTA's four unit windows (<= 16 units each) out of the scratch."""
        tid, _, _, cta = thread()
        experts, _, words = self.tables(sm, False)
        window_experts, _, window_words = self.tables(sm)
        for w in cutlass.range_constexpr(4):
            fc2, group = (w // 2, w % 2)
            lo, hi = (ranges[group, 2 + 2 * fc2], ranges[group, 3 + 2 * fc2])
            if cutlass.const_expr(self.steal and w == 3):
                hi = self.stolen_end(ranges, cta)
            last = (hi - 1) // self.jobs
            if cutlass.const_expr(not fc2):
                last = ranges[group, 0] + (hi - 1) // 14 // self.tiles
            unit = self.first_unit(ranges, fc2, group) + tid % 16
            if (tid // 16 == w) & (lo < hi) & (unit <= last):
                window_experts[tid] = experts[unit]
                for i in cutlass.range_constexpr(4):
                    window_words[4 * tid + i] = words[4 * unit + i]

    @cute.jit
    def stolen_end(self, ranges, cta):
        """End of the FC2(B) jobs of CTAs up to `cta + victims` (window 3's reach)."""
        stop = cta + self.victims + 1
        if stop > self.grid:
            stop = Int32(self.grid)
        count = ranges[1, 1] // (self.tiles * 14)
        return self.jobs * ranges[1, 0] + stop * self.jobs * count // self.grid

    @cute.jit
    def group(self, sm, ids, workspace, batch: Int32, scalars=None):
        """Grouped routing: per-expert token masks; expert e's
        tokens, in token order, fill ceil(n / 8) units numbered in expert order. Unit
        rows hold pair indices (token * 16 + slot), -1 when padded. Misc scalars:
        units, call, grouped call (`scalars` given: the units only)."""
        tid, warp, lane, cta = thread()
        mw: cutlass.Constexpr = self.mask_words
        masks = view(sm.iterator, 0, Uint32, mw * self.experts)
        base = view(sm.iterator, 4 * mw * self.experts, Int32, self.experts)
        totals = view(
            sm.iterator, 4 * (mw + 1) * self.experts, Int32, self.threads // 32
        )
        experts, rows, row_words = self.tables(sm, False)
        counted = scalars is None
        if cutlass.const_expr(counted):
            scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        threads: cutlass.Constexpr = self.threads
        rounds: cutlass.Constexpr = (16 * self.capacity + threads - 1) // threads
        mine = cute.make_rmem_tensor(rounds, Int32)
        for k in cutlass.range_constexpr(rounds):
            mine[k] = Int32(0)
            if tid + self.threads * k < batch * 16:
                mine[k] = ids[tid + self.threads * k]
        if cutlass.const_expr(counted):
            if tid == 0:
                scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            if tid == 1:
                scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        for i in range(tid, mw * self.experts, self.threads):
            masks[i] = Uint32(0)
        for i in range(tid, 4 * self.units, self.threads):
            row_words[i] = Uint32(4294967295)
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                token = pair >> 4
                bit = Uint32(1) << (token & 31)
                word = masks.iterator + mw * mine[k] + (token >> 5)
                cute.arch.atomic_or(word, bit, sem="relaxed", scope="cta")
        cute.arch.sync_threads()
        span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < self.experts:
                n = Int32(0)
                for w in cutlass.range_constexpr(mw):
                    n += Int32(cute.arch.popc(masks[mw * e + w]))
                units[j] = Int32(n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < self.experts:
                base[e] = start
                for v in range(units[j]):
                    experts[start + v] = e
            start += units[j]
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                e, token = (mine[k], pair >> 4)
                rank, word = (Int32(0), Uint32(0))
                for w in cutlass.range_constexpr(mw):
                    if w < token >> 5:
                        rank += Int32(cute.arch.popc(masks[mw * e + w]))
                    elif w == token >> 5:
                        word = Uint32(masks[mw * e + w])
                below = (Uint32(1) << (token & 31)) - 1
                rank += Int32(cute.arch.popc(word & below))
                rows[(base[e] + (rank >> 3)) * 8 + (rank & 7)] = Int16(pair)
        cute.arch.sync_threads()

    @cute.jit
    def fetch_windows(self, sm, workspace):
        """Pregrouped: the misc scalars from the unit table's header (every CTA's call
        counters are equal between calls), then thread w * 16 + i copies unit i of
        window w (FC1 A, FC1 B, FC2 A, FC2 B as `partition`) out of the table. One
        compact block (this code runs cold at kernel start)."""
        tid, _, _, cta = thread()
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        table = workspace.iterator + self.ws_group
        if tid == 0:
            header = load_words(table, count=4, mutable=True)
            for i in cutlass.range_constexpr(3):
                scalars[i] = Int32(header[i])
        cute.arch.sync_threads()
        if tid < 64:
            units, fc2, group = (scalars[0], tid >= 32, tid // 16 % 2 == 1)
            middle = units
            if units > 40:
                middle = (units * 50 + 99) // 100
            start, count = (Int32(0), middle)
            if group:
                start, count = (middle, units - middle)
            per = self.tiles * 14
            lo = cta * per * count // self.grid
            hi = (cta + 1) * per * count // self.grid
            first, last = (start + lo // per, start + (hi - 1) // per)
            if fc2:
                lo = cta * self.jobs * count // self.grid
                hi = (cta + 1) * self.jobs * count // self.grid
                if cutlass.const_expr(self.steal):
                    stop = cta + self.victims + 1
                    if stop > self.grid:
                        stop = Int32(self.grid)
                    if group:
                        hi = stop * self.jobs * count // self.grid
                first, last = (start + lo // self.jobs, start + (hi - 1) // self.jobs)
            unit = first + tid % 16
            if (lo < hi) & (unit <= last):
                expert = load_words(table + 16 + 4 * unit, count=1, mutable=True)
                row = load_words(
                    table + self.group_rows + 16 * unit, count=4, mutable=True
                )
                window_experts, _, window_words = self.tables(sm)
                window_experts[tid] = Int32(expert[0])
                for i in cutlass.range_constexpr(4):
                    window_words[4 * tid + i] = row[i]

    @cute.jit
    def list_windows(self, sm, workspace, lists):
        """Listed: this call's units are ceil(n_e / 8) per expert in expert order over
        the routing lists of parity `generation & 1`; a unit's rows are its expert's
        listed pairs 8v..8v+7 (-1 padded; any pair order: every token's FC1/FC2 column
        is computed alone, so outputs do not depend on it). Every CTA scans the 896
        counts into unit bases (SMEM scratch at 0, before the weight ring is used),
        copies its four windows as `fetch_windows` does, and clears its share of the
        other parity's counts for the next call."""
        tid, warp, lane, cta = thread()
        experts: cutlass.Constexpr = LIST_EXPERTS
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        base = view(sm.iterator, 0, Int32, experts)
        counts = view(sm.iterator, 4 * experts, Int32, experts)
        totals = view(sm.iterator, 8 * experts, Int32, self.threads // 32)
        generation = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        parity = generation & 1
        span: cutlass.Constexpr = (experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < experts:
                n = lists[parity * experts + e]
                counts[e] = n
                units[j] = (n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        if tid == 0:
            scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            scalars[2] = generation
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < experts:
                base[e] = start
            start += units[j]
        lo = cta * experts // self.grid
        hi = (cta + 1) * experts // self.grid
        for e in range(lo + tid, hi, self.threads):
            lists[(parity ^ 1) * experts + e] = Int32(0)
        cute.arch.sync_threads()
        if tid < 64:
            total_units, fc2, group = (scalars[0], tid >= 32, tid // 16 % 2 == 1)
            middle = total_units
            if total_units > 40:
                middle = (total_units * 50 + 99) // 100
            start, count = (Int32(0), middle)
            if group:
                start, count = (middle, total_units - middle)
            per = self.tiles * 14
            lo = cta * per * count // self.grid
            hi = (cta + 1) * per * count // self.grid
            first, last = (start + lo // per, start + (hi - 1) // per)
            if fc2:
                lo = cta * self.jobs * count // self.grid
                hi = (cta + 1) * self.jobs * count // self.grid
                if cutlass.const_expr(self.steal):  # window 3 reaches the victims
                    stop = cta + self.victims + 1
                    if stop > self.grid:
                        stop = Int32(self.grid)
                    if group:
                        hi = stop * self.jobs * count // self.grid
                first, last = (start + lo // self.jobs, start + (hi - 1) // self.jobs)
            unit = first + tid % 16
            if (lo < hi) & (unit <= last):
                below, above = (Int32(0), Int32(experts))  # last e with base <= unit
                for _ in cutlass.range_constexpr(10):
                    probe = (below + above) // 2
                    if above - below > 1:
                        if base[probe] <= unit:
                            below = probe
                        else:
                            above = probe
                expert, n = (below, counts[below])
                first_row = (unit - base[below]) * 8
                pairs = LIST_PAIRS + (parity * experts + expert) * WIDE_ROWS
                window_experts, _, window_words = self.tables(sm)
                window_experts[tid] = expert
                for i in cutlass.range_constexpr(4):
                    word = Uint32(0)
                    for h in cutlass.range_constexpr(2):
                        row = first_row + 2 * i + h
                        pair = Int32(-1)
                        if row < n:
                            pair = lists[pairs + row]
                        word |= (Uint32(pair) & Uint32(65535)) << 16 * h
                    window_words[4 * tid + i] = word

    @cute.jit
    def gather_x(self, sm, plan, ranges, batch):
        """Warp 3 (grouped): cp.async each FC1 stage's 8-row MXFP8 slice and scale
        rows out of the plan (complete before the dependency wait returns) into its
        slot; full[slot] counts the 32 lanes besides the producer (which stands in for
        them on FC2 stages and the end). Padded rows repeat the unit's first token
        (their outputs are dropped)."""
        lane, ws = (thread()[2], plan.iterator)
        stages, rows = (self.stages, self.tables(sm)[1])
        full, empty = (
            view(sm.iterator, self.off_misc + o, Uint64, stages)
            for o in (self.bar_full, self.bar_empty)
        )
        chunk, lanes = (lane & 15, lane // 16)
        image = [self.off_x + swizzled(chunk, 2 * j + lanes) for j in range(4)]
        scale = self.off_xsf + lane // 8 * 128 + (lane & 7) * 16
        sources = cute.make_rmem_tensor(5, Int32)
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            ks, r, index = (lo % 14, lo // 14 % self.tiles, Int32(16 * group))
            if lo < hi:
                self.row_sources(rows, index, sources, batch)
            for s in cutlass.range(lo, hi, unroll=1):
                if issued >= stages:
                    self.sync(empty.iterator + slot, phase ^ 1)
                for j in cutlass.range_constexpr(4):
                    src = sources[j] + ks * 256 + chunk * 16
                    copy_g2s(sm.iterator + image[j] + slot * 2048, ws + src)
                if lane < 16:
                    src = self.plan_xsf + sources[4] + (2 * ks + lane // 8) * 16
                    copy_g2s(sm.iterator + scale + slot * 256, ws + src)
                cute.arch.cp_async_mbarrier_arrive_noinc(full.iterator + slot)
                slot, issued = (slot + 1, issued + 1)
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)
                ks += 1
                if ks == 14:
                    ks, r = (Int32(0), r + 1)
                    if r == self.tiles:
                        r, index = (Int32(0), index + 1)
                        if s + 1 < hi:
                            self.row_sources(rows, index, sources, batch)

    @cute.jit
    def row_sources(self, rows, index, sources, batch):
        """Byte offsets of this lane's four MXFP8 rows and scale row of window unit
        `index` (padded rows repeat its first token)."""
        lane = thread()[2]
        for j in cutlass.range_constexpr(5):
            row = 2 * j + lane // 16 if j < 4 else lane & 7
            pair = Int32(rows[index * 8 + row])
            if pair < 0:
                pair = Int32(rows[index * 8])
            sources[j] = (pair >> 4) * (3584 if j < 4 else 448)

    @cute.jit
    def partition(self, distinct: Int32, cta: Int32):
        """FC1(A), FC1(B), FC2(A), FC2(B) work partitions."""
        middle = distinct
        if distinct > 40:
            middle = (distinct * 50 + 99) // 100
        ranges = cute.make_rmem_tensor((2, 6), Int32)
        for group in cutlass.range_constexpr(2):
            start, end = (Int32(0), middle) if group == 0 else (middle, distinct)
            count = end - start
            size = self.tiles * 14 * count
            ranges[group, 0], ranges[group, 1] = (start, size)
            ranges[group, 2] = cta * size // self.grid
            ranges[group, 3] = (cta + 1) * size // self.grid
            n = self.jobs
            ranges[group, 4] = n * start + cta * n * count // self.grid
            ranges[group, 5] = n * start + (cta + 1) * n * count // self.grid
        if cutlass.const_expr(self.static):
            self.balance(ranges, cta)
        return ranges

    @cute.jit
    def balance(self, ranges, cta: Int32):
        """FC2(B) jobs (three stages each) dealt so that every CTA's FC1 + FC2 stage
        count is within one job of the grid's mean, once FC2(B) has >= 2 jobs per
        CTA (so the cut points stay monotone); else the even split stays. Only FC2
        boundaries move: the FC1 split, hence every FP32 partial sum, is unchanged."""
        n, per = (self.jobs, self.tiles * 14)
        jobs_a, jobs_b = (n * (ranges[0, 1] // per), n * (ranges[1, 1] // per))
        if jobs_b >= 2 * self.grid:
            total = ranges[0, 1] + ranges[1, 1] + 3 * (jobs_a + jobs_b)
            cuts = cute.make_rmem_tensor(2, Int32)
            for i in cutlass.range_constexpr(2):
                c = cta + i
                fc1 = c * ranges[0, 1] // self.grid + c * ranges[1, 1] // self.grid
                x = c * total // self.grid - fc1 - 3 * (c * jobs_a // self.grid)
                cut = (x + 1) // 3
                if cut < 0:
                    cut = Int32(0)
                if cut > jobs_b:
                    cut = jobs_b
                cuts[i] = n * ranges[1, 0] + cut
            ranges[1, 4], ranges[1, 5] = (cuts[0], cuts[1])

    @cute.jit
    def schedule(self, ranges, experts, n: Int32):
        """Returns the stage's (kind, a, b, c) metadata and its TMA arguments."""
        n1a = ranges[0, 3] - ranges[0, 2]
        n1b = ranges[1, 3] - ranges[1, 2]
        n2a = ranges[0, 5] - ranges[0, 4]
        kind, a, b, c = (Int32(0), Int32(0), Int32(0), Int32(0))
        row, chunk, scale_bytes, scale_offset = (Int32(0), Int32(0), Int32(0), Int64(0))
        if n < n1a + n1b:
            group = Int32(n >= n1a)
            s = ranges[group, 2] + (n - n1a if group == 1 else n)
            tile = self.tiles * ranges[group, 0] + s // 14
            ks = s % 14
            expert, r = (experts[tile // self.tiles], tile % self.tiles)
            a, b = (tile, ks)
            opens = Int32((s == ranges[group, 2]) | (ks == 0))
            c = opens | Int32((s == ranges[group, 3] - 1) | (ks == 13)) << 1
            row, chunk = (expert * self.w13_rows + r * 128, 2 * ks)
            scale_offset = Int64(expert) * self.w13_scale_bytes + r * 14336 + ks * 1024
            scale_bytes = Int32(1024)
        else:
            step = n - n1a - n1b
            unit, half = (step // self.fc2_stages, step % self.fc2_stages)
            group = Int32(unit >= n2a)
            job = ranges[group, 4] + (unit - n2a if group == 1 else unit)
            u, tile = (job // 28, job % 28)
            expert = experts[u]
            kind = Int32(1) if half == 0 else Int32(3)
            a, b = (u, tile)
            row, chunk = (expert * 3584 + tile * 128, 2 * half)
            scale_offset = Int64(expert) * self.w2_scale_bytes
            scale_offset += tile * self.w2_tile_scale_bytes
            scale_offset += half * 1024
            scale_bytes = Int32(1024 if half == 0 else self.w2_tile_scale_bytes - 1024)
        return (kind, a, b, c), (row, chunk, scale_offset, scale_bytes)

    @cute.jit
    def poll_hidden(self, sm, source, buffer: Int32):
        """Poll real K data and scale bytes, preserving TP16 padding semantics."""
        lane = thread()[2]
        chunks: cutlass.Constexpr = self.h_image_bytes // 512
        values, scale = (cute.make_rmem_tensor((chunks, 4), Uint32), Uint32(0))
        valid_bytes = min(4, max(0, self.tiles * 2 - 4 * (lane & 3)))
        mask = Uint32(4294967295)
        if valid_bytes < 4:
            mask = (Uint32(1) << 8 * valid_bytes) - 1
        ready = False
        while not ready:
            bad = False
            for v in cutlass.range_constexpr(chunks):
                index = lane + 32 * v
                words = load_volatile(source + index * 16, count=4)
                for w in cutlass.range_constexpr(4):
                    values[v, w] = words[w]
                atom, token, position = (index >> 6, index >> 3 & 7, index & 7)
                if 8 * atom + (position ^ token) < self.tiles * 4:
                    for w in cutlass.range_constexpr(4):
                        bad |= has_ff_byte(words[w])
            scale = load_volatile(source + self.h_image_bytes + lane * 4)[0]
            if valid_bytes > 0:
                bad |= has_ff_byte(scale & mask)
            ready = cute.arch.vote_all_sync(not bad)
        image = sm.iterator + self.off_h + buffer * self.h_image_bytes
        for v in cutlass.range_constexpr(chunks):
            words = tuple(values[v, w] for w in range(4))
            store_shared_words(image + (lane + 32 * v) * 16, words)
        word = cute.arch.shuffle_sync(scale, 4 * (lane & 7) + (lane >> 3))
        if lane < 8 * self.h_chunks:
            sf = sm.iterator + self.off_hsf + buffer * self.h_scale_bytes
            store_shared_words(sf + (lane >> 3) * 128 + (lane & 7) * 16, (word,) * 4)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def load_hidden(self, sm, workspace, ranges, parity, ids=None, batch=None):
        """`ids` (grouped `claimed`): also each unit's rows into the ring entry of
        its ordinal (the epilogue's FC2 rows; a ring entry is reused 16 units later,
        while the epilogue trails the MMA by at most 16 accumulators)."""
        lane = thread()[2]
        full = view(sm.iterator, self.off_misc + self.bar_hfull, Uint64, self.hbuf)
        empty = view(sm.iterator, self.off_misc + self.bar_hempty, Uint64, self.hbuf)
        ordinal = Int32(-1)
        queued: cutlass.Constexpr = self.steal or self.dynamic or bool(self.claimed) or self.dyn16
        if cutlass.const_expr(queued):
            unit = self.pop_unit(sm, Int32(0))
            while unit >= 0:
                ordinal += 1
                buffer = ordinal % self.hbuf
                w0 = self.wclock()
                if ordinal >= self.hbuf:
                    self.sync(empty.iterator + buffer, (ordinal // self.hbuf) - 1 & 1)
                    cute.arch.fence_proxy("async.shared", space="cta")  # MMA read it
                w1 = self.wclock()
                if lane == 0:
                    self.wait_add(90, w1 - w0)
                    self.wait_add(91, Int64(1))
                if cutlass.const_expr(ids is not None):
                    units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
                    entry = self.at_ring + (ordinal & 15) * 16
                    rows = view(sm.iterator, entry, Int16, 8)
                    self.unit_rows(sm, batch, Int32(units_map[unit]), rows)
                image = self.image(workspace, parity, unit)
                self.poll_hidden(sm, image, buffer)
                if lane == 0:
                    self.wait_add(89, self.wclock() - w1)
                    cute.arch.mbarrier_arrive(full.iterator + buffer)
                unit = self.pop_unit(sm, ordinal + 1)
        for g in cutlass.range_constexpr(2 * (not queued)):
            if ranges[g, 5] > ranges[g, 4]:
                lo, hi = (ranges[g, 4] // self.jobs, (ranges[g, 5] - 1) // self.jobs)
                for u in range(lo, hi + 1):
                    ordinal += 1
                    buffer = ordinal & 1
                    if ordinal >= 2:
                        self.sync(empty.iterator + buffer, (ordinal >> 1) - 1 & 1)
                        cute.arch.fence_proxy("async.shared", space="cta")
                    image = self.image(workspace, parity, u)
                    if ordinal == 0:
                        self.stamp(workspace, 19)
                    self.poll_hidden(sm, image, buffer)
                    if ordinal == 0:
                        self.stamp(workspace, 12)
                    self.stamp(workspace, 13)
                    if lane == 0:
                        cute.arch.mbarrier_arrive(full.iterator + buffer)

    @cute.jit
    def queue(self, sm):
        """The unit queue: (units [8], full [8], empty [8] barriers)."""
        bars = self.off_misc + self.bar_queue
        units = view(sm.iterator, self.off_queue, Int32, 8)
        full = view(sm.iterator, bars, Uint64, 8)
        return units, full, view(sm.iterator, bars + 64, Uint64, 8)

    @cute.jit
    def push_unit(self, sm, pushed, unit):
        """Producer: queue `unit` (-1 ends) for the hidden loader."""
        units, full, empty = self.queue(sm)
        slot = pushed % 8
        if pushed >= 8:
            self.sync(empty.iterator + slot, (pushed // 8 - 1) & 1)
        units[slot] = unit
        cute.arch.mbarrier_arrive(full.iterator + slot)
        return pushed + 1

    @cute.jit
    def pop_unit(self, sm, popped):
        """Hidden loader warp: the `popped`-th queued unit."""
        units, full, empty = self.queue(sm)
        slot = popped % 8
        self.sync(full.iterator + slot, popped // 8 & 1)
        unit = units[slot]
        cute.arch.sync_warp()
        if thread()[2] == 0:
            cute.arch.mbarrier_arrive(empty.iterator + slot)
        return unit

    @cute.jit
    def fc2_job(self, ring, state, maps, experts, ranges, j, group: cutlass.Constexpr):
        """FC2 job `j` (absolute) of window `group`: queue a new unit, then issue
        its stages (TP8 a tile pair, TP16 a tile) exactly as the static walk does."""
        slot, phase, issued, pushed, current = state
        unit, job = (j // self.jobs, j % self.jobs)
        if unit != current:
            pushed = self.push_unit(ring[0], pushed, unit)
            current = unit
        index = 32 + 16 * group + unit - self.first_unit(ranges, 1, group)
        expert = experts[index]
        if cutlass.const_expr(self.paired):
            work = (maps.iterator, expert, unit, 2 * job)
            slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *work)
        else:
            row = expert * 3584 + job * 128
            offset = Int64(expert) * self.w2_scale_bytes
            offset += job * self.w2_tile_scale_bytes
            tma = (maps.iterator + 128, ring[3], row, Int32(0), offset, Int32(1024))
            meta = (Int32(1), unit, job, Int32(0))
            slot, phase, issued = self.issue(ring, slot, phase, issued, meta, tma, True)
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_jobs(self, ring, state, maps, experts, ranges, lo, hi, group):
        for j in cutlass.range(lo, hi, unroll=1):
            state = self.fc2_job(ring, state, maps, experts, ranges, j, group)
        return state

    @cute.jit
    def claims(self, ring, state, maps, experts, ranges, counter, base, grains, back):
        """Grains of one zone (`grains` from job `base`) claimed through
        `counter` (baseline -1: low half front claims, high half back claims) from
        the front or the `back`; the next claim is in flight while one issues.
        Returns the state and the grains taken."""
        step = (1 << 16) if back else 1
        pending = claim(counter, step)
        active, taken = (grains > 0, Int32(0))
        while active:
            value = pending + 1
            front, rear = (Int32(value & 65535), Int32(value >> 16))
            active = front + rear < grains
            if active:
                ahead = claim(counter, step)
                index = front
                if back:
                    index = grains - 1 - rear
                lo = base + index * self.grain
                hi = lo + self.grain
                state = self.fc2_jobs(ring, state, maps, experts, ranges, lo, hi, 1)
                pending, taken = (ahead, taken + 1)
        return state, taken

    @cute.jit
    def fc2_steal(self, ring, state, maps, experts, ranges, workspace, parity):
        """FC2 with tail stealing: FC2(A) and the static head of FC2(B), the owner's
        zone from the front, then the zones of CTAs cta + 1 .. cta + victims from the
        back while their units fit window 3; the queue ends with -1."""
        cta = thread()[3]
        n, g = (self.jobs, self.grain)
        head = (ranges[0, 4], ranges[0, 5], 0)
        state = self.fc2_jobs(ring, state, maps, experts, ranges, *head)
        counters = workspace.iterator + self.ws_steal + 640 * parity
        lo, hi = (ranges[1, 4], ranges[1, 5])
        grains = (hi - lo) // g
        if grains > self.zone:
            grains = Int32(self.zone)
        base = hi - grains * g
        state = self.fc2_jobs(ring, state, maps, experts, ranges, lo, base, 1)
        own = (counters + 4 * cta, base, grains, False)
        state, _ = self.claims(ring, state, maps, experts, ranges, *own)
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        first = ranges[1, 4] // n
        victim = cta + 1
        while (victim <= cta + self.victims) & (victim < self.grid):
            lo = n * start + victim * n * count // self.grid
            hi = n * start + (victim + 1) * n * count // self.grid
            grains = (hi - lo) // g
            if grains > self.zone:
                grains = Int32(self.zone)
            if (hi - 1) // n - first > 15:
                victim = cta + self.victims + 1  # beyond window 3: stop
            else:
                counter = counters + 4 * victim
                work = (counter, hi - grains * g, grains, True)
                state, taken = self.claims(ring, state, maps, experts, ranges, *work)
                victim = victim + 1
        slot, phase, issued, pushed, current = state
        pushed = self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fetch(self, sm, desc, scales, full, slot, row, chunk, offset, size, more=None):
        """Weight box and scale bytes (`more`: a second `size`-byte scale run)."""
        offset_smem = slot * 32768
        if cutlass.const_expr(self.overlay):
            if slot == 5:
                offset_smem = Int32(self.off_x)
        load_tma3(sm.iterator + offset_smem, desc, full.iterator + slot, row, chunk)
        dst = sm.iterator + self.off_sfa + slot * 1024
        copy_evict(dst, scales.iterator + offset, size, full.iterator + slot)
        if cutlass.const_expr(more is not None):
            copy_evict(dst + 512, scales.iterator + more, size, full.iterator + slot)

    @cute.jit
    def produce(self, sm, maps, w13_scales, w2_scales, ranges, experts):
        """Producer lane; dynamic scale bytes: 1024, or 512 for the TP8 FC2 tail."""
        stages = self.stages
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        fc1 = ranges[0, 3] - ranges[0, 2] + ranges[1, 3] - ranges[1, 2]
        fc2 = ranges[0, 5] - ranges[0, 4] + ranges[1, 5] - ranges[1, 4]
        total = fc1 + self.fc2_stages * fc2
        for n in cutlass.range(total, unroll=1):
            slot, phase = (n % stages, n // stages % 2)
            meta, tma = self.schedule(ranges, experts, n)
            if n >= stages:
                empty = barriers.iterator + stages + slot
                self.sync(empty, phase ^ 1)
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            cute.arch.mbarrier_arrive_and_expect_tx(
                barriers.iterator + slot, 16384 + tma[3]
            )
            if meta[0] == 0:
                self.fetch(sm, maps.iterator, w13_scales, barriers, slot, *tma)
            else:
                self.fetch(sm, maps.iterator + 128, w2_scales, barriers, slot, *tma)
        slot, phase = (total % stages, total // stages % 2)
        if total >= stages:
            self.sync(barriers.iterator + stages + slot, phase ^ 1)
        for i in cutlass.range_constexpr(4):
            metadata[4 * slot + i] = Int32(2 if i == 0 else 0)
        cute.arch.mbarrier_arrive(barriers.iterator + slot)

    @cute.jit
    def stream(
        self, sm, maps, w13_scales, w2_scales, ranges, experts, steal=None, table=None
    ):
        """Producer lane walking its FC1 then FC2 stages incrementally (no per-stage
        divisions; the expert is re-read only when the unit changes). Grouped expert
        tables are this CTA's windows; else they hold every distinct expert."""
        tiles, w13, w2 = (self.tiles, maps.iterator, maps.iterator + 128)
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        ring = (sm, barriers, metadata, w2_scales)
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        self.stamp(self._ws, 3)
        if cutlass.const_expr(getattr(self, "startdelay", STARTDELAY) > 0):
            t_w = Int64(_gtime())
            while Int64(_gtime()) - t_w < getattr(self, "startdelay", STARTDELAY):
                pass
        n_fc1 = ranges[0, 3] - ranges[0, 2] + ranges[1, 3] - ranges[1, 2]
        n_fc2 = ranges[0, 5] - ranges[0, 4] + ranges[1, 5] - ranges[1, 4]
        total = n_fc1 + self.fc2_stages * n_fc2
        ahead = (maps, w13_scales, w2_scales, ranges, experts)
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            ks, tile = (lo % 14, tiles * ranges[group, 0] + lo // 14)
            r, index = (tile % tiles, self.first_unit(ranges, 0, group))
            if cutlass.const_expr(self.grouped):
                index = Int32(16 * group)
            expert = experts[index]
            for s in cutlass.range(lo, hi, unroll=1):
                opens, closes = ((s == lo) | (ks == 0), (s == hi - 1) | (ks == 13))
                c = Int32(opens) | Int32(closes) << 1
                if cutlass.const_expr(self.overlay):
                    c |= Int32(issued + 1 == n_fc1) << 2
                row = expert * self.w13_rows + r * 128
                offset = Int64(expert) * self.w13_scale_bytes + r * 14336 + ks * 1024
                tma = (w13, w13_scales, row, 2 * ks, offset, Int32(1024))
                if cutlass.const_expr(PF > 0):
                    self.lookahead(*ahead, issued + PF, total)
                if cutlass.const_expr(BOOST > 0):
                    if issued == self.stages:
                        for b in cutlass.range_constexpr(BOOST):
                            self.lookahead(*ahead, issued + b, total)
                slot, phase, issued = self.issue(
                    ring, slot, phase, issued, (Int32(0), tile, ks, c), tma, False
                )
                ks += 1
                if ks == 14:
                    ks, tile, r = (Int32(0), tile + 1, r + 1)
                    if r == tiles:
                        r, index = (Int32(0), index + 1)
                        expert = experts[index]
        self.stamp(self._ws, 4)
        if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
            fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
            cute.arch.mbarrier_arrive(fin3.iterator)
        if cutlass.const_expr(self.steal):
            state = (slot, phase, issued, Int32(0), Int32(-1))
            work = (ring, state, maps, experts, ranges, *steal)
            slot, phase, issued = self.fc2_steal(*work)
        if cutlass.const_expr(self.dynamic):
            work = (ring, slot, phase, issued, maps, experts, ranges, steal[0])
            slot, phase, issued = self.fc2_dynamic(*work)
            self.end_ring(barriers, metadata, slot, phase, issued)
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
        if cutlass.const_expr(self.dyn16):
            work = (ring, slot, phase, issued, maps, experts, ranges, steal[0])
            if cutlass.const_expr(STEAL16 > 0):
                slot, phase, issued = self.fc2_steal16(*work, steal[1])
            elif cutlass.const_expr(DYNORDER):
                slot, phase, issued = self.fc2_rr16(*work)
            elif cutlass.const_expr(DYNT > 0):
                slot, phase, issued = self.fc2_pooled16(*work)
            else:
                slot, phase, issued = self.fc2_dynamic16(*work)
            self.stamp(self._ws, 5)
            if cutlass.const_expr(table is not None and getattr(self, "ahead_hold", 0) > 0):
                # AHEAD_HOLD: end the ring first, then issue this CTA's share of the ahead prefetch only once every
                # producer of the grid has issued its last weight TMA (the grid's last stages queue first).
                self.end_ring(barriers, metadata, slot, phase, issued)
                self.hold_grid(steal[0], steal[1])
                self.prefetch_next(table)
            else:
                if cutlass.const_expr(table is not None):
                    self.prefetch_next(table)
                self.end_ring(barriers, metadata, slot, phase, issued)
        for group in cutlass.range_constexpr(2 * (not (self.steal or self.dynamic or self.dyn16))):
            lo, hi = (ranges[group, 4], ranges[group, 5])
            unit, tile, index = (lo // self.jobs, lo % self.jobs, lo // self.jobs)
            if cutlass.const_expr(self.grouped):
                index = Int32(32 + 16 * group)
            expert = experts[index]
            for _ in cutlass.range(lo, hi, unroll=1):
                if cutlass.const_expr(self.paired):
                    job = (maps.iterator, expert, unit, 2 * tile)
                    slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *job)
                else:
                    for half in cutlass.range_constexpr(self.fc2_stages):
                        size = 1024 if half == 0 else self.w2_tile_scale_bytes - 1024
                        row = expert * 3584 + tile * 128
                        offset = Int64(expert) * self.w2_scale_bytes + half * 1024
                        offset += tile * self.w2_tile_scale_bytes
                        tma = (w2, w2_scales, row, 2 * half, offset, Int32(size))
                        meta = (Int32(1 if half == 0 else 3), unit, tile, Int32(0))
                        if cutlass.const_expr(PF > 0 and not self.paired):
                            self.lookahead(*ahead, issued + PF, total)
                        slot, phase, issued = self.issue(
                            ring, slot, phase, issued, meta, tma, True
                        )
                tile += 1
                if tile == self.jobs:
                    unit, tile, index = (unit + 1, Int32(0), index + 1)
                    expert = experts[index]
        if cutlass.const_expr(not self.dyn16):
            self.stamp(self._ws, 5)
        if cutlass.const_expr(not (self.dynamic or self.dyn16)):
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
            self.end_ring(barriers, metadata, slot, phase, issued)

    @cute.jit
    def hold_grid(self, workspace, parity):
        """AHEAD_HOLD: arrive on the call parity's producer counter (workspace ws_claim + 8 + 4 parity, -1 between
        calls: the 0xff fill, re-armed by the next call's `rearm`), then poll until all `grid` producers arrived.
        A stale counter can only end the wait early (never block): arrivals only add."""
        counter = workspace.iterator + self.ws_claim + 8 + 4 * parity
        claim(counter, 1)
        while Int32(load_volatile(counter)[0]) < Int32(self.grid - 1):
            _sleep(self.ahead_hold)

    @cute.jit
    def lookahead(self, maps, w13_scales, w2_scales, ranges, experts, n, total):
        """L2 prefetch of weight stage `n` (box and scale bytes), if it exists."""
        if n < total:
            meta, tma = self.schedule(ranges, experts, n)
            row, chunk, offset, size = tma
            if meta[0] == 0:
                prefetch_map(maps.iterator, row, chunk)
                prefetch_bytes(w13_scales.iterator + offset, size)
            else:
                prefetch_map(maps.iterator + 128, row, chunk)
                prefetch_bytes(w2_scales.iterator + offset, size)

    @cute.jit
    def end_ring(self, barriers, metadata, slot, phase, issued):
        """The end marker (kind 2) in the next ring slot."""
        if cutlass.const_expr(self.overlay):
            if phase >> (slot + 8) & 1:
                self.sync(barriers.iterator + self.stages + slot, (phase >> slot & 1) ^ 1)
        elif issued >= self.stages:
            self.sync(barriers.iterator + self.stages + slot, phase ^ 1)
        for i in cutlass.range_constexpr(4):
            metadata[4 * slot + i] = Int32(2 if i == 0 else 0)
        if cutlass.const_expr(self.pipe):
            cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
        arrivals = 33 if self.grouped else 1
        cute.arch.mbarrier_arrive(barriers.iterator + slot, arrive_count=arrivals)

    @cute.jit
    def fc2_dynamic(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """Every FC2 tile-pair job (unit-major over all distinct experts) claimed
        from the grid-wide counter (-1 at entry), the next claim in flight while one
        issues; units are queued for the hidden loader as they change, then -1.
        Every CTA ends on exactly one claim past the jobs, so the grid's last claim
        returns total + grid - 2: its CTA re-arms the counter for the next call (no
        CTA of this call touches it again; the next call starts after this one)."""
        units = ranges[1, 0] + ranges[1, 1] // (self.tiles * 14)
        total = self.jobs * units
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)
        pushed, current, active = (Int32(0), Int32(-1), True)
        while active:
            job = Int32(pending) + 1
            active = job < total
            if active:
                ahead = claim(counter, 1)
                unit = job // self.jobs
                if unit != current:
                    pushed = self.push_unit(ring[0], pushed, unit)
                    current = unit
                work = (maps.iterator, experts[unit], unit, 2 * (job % self.jobs))
                slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *work)
                pending = ahead
        if Int32(pending) == total + self.grid - 2:
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_tile(self, ring, slot, phase, issued, maps, expert, unit, tile):
        """One TP16 FC2 stage: tile `tile` (128 rows, full K) of `expert`."""
        row = expert * 3584 + tile * 128
        offset = Int64(expert) * self.w2_scale_bytes + tile * self.w2_tile_scale_bytes
        tma = (maps.iterator + 128, ring[3], row, Int32(0), offset, Int32(1024))
        meta = (Int32(1), unit, tile, Int32(0))
        return self.issue(ring, slot, phase, issued, meta, tma, True)

    @cute.jit
    def fc2_rr16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """DYNORDER: claim g -> grain k of CTA c's static slice (A slices first, then B),
        c = g % grid, k = g // grid; grains past a slice's end are empty claims."""
        rounds: cutlass.Constexpr = 8  # >= ceil(max slice / DYN): slices are <= 16 tiles
        start, count_b = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        count_a = ranges[0, 1] // (self.tiles * 14)
        total = 2 * rounds * self.grid
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)
        pushed, current, active = (Int32(0), Int32(-1), True)
        while active:
            g = Int32(pending) + 1
            active = g < total
            if active:
                ahead = claim(counter, 1)
                half = g // (rounds * self.grid)
                r = g - half * rounds * self.grid
                k, c = (r // self.grid, r % self.grid)
                lo = c * 28 * count_a // self.grid
                hi = (c + 1) * 28 * count_a // self.grid
                if half == 1:
                    lo = 28 * start + c * 28 * count_b // self.grid
                    hi = 28 * start + (c + 1) * 28 * count_b // self.grid
                j = lo + k * DYN
                for t in cutlass.range_constexpr(DYN):
                    if j + t < hi:
                        unit, tile = ((j + t) // 28, (j + t) % 28)
                        if unit != current:
                            pushed = self.push_unit(ring[0], pushed, unit)
                            current = unit
                        work = (maps, experts[unit], unit, tile)
                        slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                pending = ahead
        if pending == Uint32(total + self.grid - 2):
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def zone_claims(self, ring, state, maps, experts, counter, zone, grains, back, pending):
        """Grains [0, grains) of the zone starting at tile job `zone` claimed through
        `counter` (-1 based: low half front claims, high half back claims) from the front
        or the `back`; `pending`: this side's first claim, already issued. The next claim
        is in flight while one issues."""
        step = (1 << 16) if back else 1
        slot, phase, issued, pushed, current = state
        active = grains > 0
        while active:
            value = pending + 1
            front, rear = (Int32(value & 65535), Int32(value >> 16))
            active = front + rear < grains
            if active:
                ahead = claim(counter, step)
                index = front
                if back:
                    index = grains - 1 - rear
                j = zone + index * DYN
                for t in cutlass.range_constexpr(DYN):
                    unit, tile = ((j + t) // 28, (j + t) % 28)
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    work = (maps, experts[unit], unit, tile)
                    slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                pending = ahead
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_steal16(self, ring, slot, phase, issued, maps, experts, ranges, ws, parity):
        """STEAL16: static FC2(A) slice, static head of the FC2(B) slice, own zone from the
        front, then the zones of CTAs cta + 1 .. cta + VICTIMS from the back."""
        cta = thread()[3]
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        counters = ws.iterator + self.ws_steal + 640 * parity
        own = claim(counters + 4 * cta, 1)  # in flight during the static slices
        state = (slot, phase, issued, Int32(0), Int32(-1))
        state = self.fc2_static_tiles(ring, state, maps, experts, ranges[0, 4], ranges[0, 5])
        lo, hi = (ranges[1, 4], ranges[1, 5])
        grains = (hi - lo) // DYN
        if grains > STEAL16:
            grains = Int32(STEAL16)
        zone = hi - grains * DYN
        state = self.fc2_static_tiles(ring, state, maps, experts, lo, zone)
        work = (counters + 4 * cta, zone, grains, False, own)
        state = self.zone_claims(ring, state, maps, experts, *work)
        for v in cutlass.range_constexpr(1, VICTIMS + 1):
            victim = cta + v
            if victim < self.grid:
                v_lo = 28 * start + victim * 28 * count // self.grid
                v_hi = 28 * start + (victim + 1) * 28 * count // self.grid
                v_grains = (v_hi - v_lo) // DYN
                if v_grains > STEAL16:
                    v_grains = Int32(STEAL16)
                counter = counters + 4 * victim
                first = claim(counter, 1 << 16)
                work = (counter, v_hi - v_grains * DYN, v_grains, True, first)
                state = self.zone_claims(ring, state, maps, experts, *work)
        slot, phase, issued, pushed, current = state
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_static_tiles(self, ring, state, maps, experts, lo, hi):
        """Static FC2 jobs [lo, hi) (unit-major absolute tile jobs), units queued as they change."""
        slot, phase, issued, pushed, current = state
        unit, tile = (lo // 28, lo % 28)
        for _ in cutlass.range(lo, hi, unroll=1):
            if unit != current:
                pushed = self.push_unit(ring[0], pushed, unit)
                current = unit
            work = (maps, experts[unit], unit, tile)
            slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
            tile += 1
            if tile == 28:
                unit, tile = (unit + 1, Int32(0))
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_pooled16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """DYNT: this CTA's static FC2(A) slice and FC2(B) slice minus its last DYNT tiles,
        then pool claims: item i = grain i % (DYNT / DYN) of CTA i // (DYNT / DYN)'s pooled
        tail. The grid's last claim (items + grid - 2) re-arms the counter."""
        per: cutlass.Constexpr = DYNT // DYN
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)  # in flight during the static slices
        state = (slot, phase, issued, Int32(0), Int32(-1))
        state = self.fc2_static_tiles(ring, state, maps, experts, ranges[0, 4], ranges[0, 5])
        lo, hi = (ranges[1, 4], ranges[1, 5])
        cut = hi - DYNT
        if cut < lo:
            cut = lo
        state = self.fc2_static_tiles(ring, state, maps, experts, lo, cut)
        slot, phase, issued, pushed, current = state
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        total = per * self.grid
        active = True
        while active:
            item = Int32(pending) + 1
            active = item < total
            if active:
                ahead = claim(counter, 1)
                owner = item // per
                o_lo = 28 * start + owner * 28 * count // self.grid
                o_hi = 28 * start + (owner + 1) * 28 * count // self.grid
                o_cut = o_hi - DYNT
                if o_cut < o_lo:
                    o_cut = o_lo
                j = o_cut + (item - owner * per) * DYN
                for t in cutlass.range_constexpr(DYN):
                    if j + t < o_hi:
                        unit, tile = ((j + t) // 28, (j + t) % 28)
                        if unit != current:
                            pushed = self.push_unit(ring[0], pushed, unit)
                            current = unit
                        work = (maps, experts[unit], unit, tile)
                        slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                pending = ahead
        if pending == Uint32(total + self.grid - 2):
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_dynamic16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """TP16: FC2 jobs (DYN consecutive tiles of one unit, unit-major) claimed from
        the grid-wide counter (-1 at entry), CDEPTH claims in flight; DYNA: this CTA's
        static FC2(A) slice first and only the FC2(B) units' jobs are claimed. Units are
        queued for the hidden loader as they change, then -1. The grid's last claim
        (total + CDEPTH * claimers - 2) re-arms the counter."""
        per: cutlass.Constexpr = 28 // DYN
        claimers: cutlass.Constexpr = self.grid - NOFC2
        units = ranges[1, 0] + ranges[1, 1] // (self.tiles * 14)
        first = Int32(0)
        pushed, current = (Int32(0), Int32(-1))
        unit, tile = (Int32(0), Int32(0))
        if cutlass.const_expr(DYNA):
            first = ranges[1, 0]
            lo, hi = (ranges[0, 4], ranges[0, 5])
            unit, tile = (lo // 28, lo % 28)
            for _ in cutlass.range(lo, hi, unroll=1):
                if unit != current:
                    pushed = self.push_unit(ring[0], pushed, unit)
                    current = unit
                work = (maps, experts[unit], unit, tile)
                slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                tile += 1
                if tile == 28:
                    unit, tile = (unit + 1, Int32(0))
        tiles_all = 28 * (units - first)
        single = Int32(0)
        if cutlass.const_expr(TAIL1 > 0):
            single = (Int32(TAIL1) // DYN) * DYN
            if single > tiles_all:
                single = tiles_all
        grained = (tiles_all - single) // DYN  # DYN-tile jobs, then `single` one-tile jobs
        total = grained + (tiles_all - grained * DYN)
        counter = ws.iterator + self.ws_claim
        active = True
        pending, later = (Uint32(total), Uint32(total))
        static1: cutlass.Constexpr = STATIC1 and CDEPTH == 1 and not FAKECLAIM
        offset = Uint32(claimers if static1 else 0)  # claimed jobs start at `claimers` (STATIC1)
        if cutlass.const_expr(FAKECLAIM):
            pending = Uint32(thread()[3] - 1)
        elif thread()[3] < claimers:
            if cutlass.const_expr(static1):
                pending = Uint32(thread()[3] - 1)  # the first job is this CTA's index
                if thread()[3] >= total:  # no static job: the one failing claim every claimer makes
                    pending = claim(counter, 1) + offset
            else:
                pending = claim(counter, 1)
            if cutlass.const_expr(CDEPTH > 1):
                later = claim(counter, 1)
        else:
            active = False
        while active:
            job = Int32(pending) + 1
            active = job < total
            if active:
                ahead = Uint32(0)
                if cutlass.const_expr(FAKECLAIM):
                    ahead = Uint32(job + self.grid - 1)
                else:
                    ahead = claim(counter, 1) + offset
                if job < grained:
                    unit = first + job // per
                    tile = (job - (unit - first) * per) * DYN
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    expert = experts[unit]
                    for t in cutlass.range_constexpr(DYN):
                        work = (maps, expert, unit, tile + t)
                        slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                else:
                    j = grained * DYN + job - grained
                    unit = first + j // 28
                    tile = j % 28
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    work = (maps, experts[unit], unit, tile)
                    slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                if cutlass.const_expr(CDEPTH > 1):
                    pending, later = (later, ahead)
                else:
                    pending = ahead
        last = Uint32(total + CDEPTH * claimers - 2)
        if cutlass.const_expr(static1):
            # total claims = (total - claimers) successful + one failing claim per claimer = total;
            # the last returns total - 2 (pending carries the + claimers offset).
            last = Uint32(total - 2) + offset
        mine = thread()[3] < claimers
        if (pending == last) & mine:
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        if cutlass.const_expr(CDEPTH > 1):
            if (later == last) & mine:
                store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def prefetch_rows(self, table, rows: cutlass.Constexpr, dummy=None, sink=None, ctas: cutlass.Constexpr = 0):
        """The calling warp's share of the (address, bytes) rows in 16 KB L2 prefetches:
        lane r loads row r (one round trip), rows are shuffled to the warp, chunks are
        dealt round-robin over the grid's lanes (lane-major) in table order. `dummy`
        (an SMEM address): every 128 B line is touched by a 4-byte cp.async into it
        instead (lines dealt lane-major); the caller waits for them before exit.
        `sink` (SMEM sink address, mbarrier address): each chunk is a bulk TMA load
        into the sink instead; every lane arrives on the barrier once after its loads
        (the caller waits for phase 0 before exit)."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        # Lane-major workers: chunk i goes to CTA i % pf_ctas, lane i // pf_ctas (every CTA issues a few).
        n_ctas: cutlass.Constexpr = ctas if ctas > 0 else self.pf_ctas
        worker, workers, phase = (Int32(lane * n_ctas + cta), Int32(n_ctas * 32), Int32(0))
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            if cutlass.const_expr(dummy is not None):
                lines = nbytes >> 7
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(dummy, address + Int64(index) * 128)
                    index += workers
                phase += lines
            else:
                chunks = (nbytes + 16383) >> 14
                index = (worker - phase % workers + workers) % workers
                while index < chunks:
                    size = nbytes - index * 16384
                    if size > 16384:
                        size = Int32(16384)
                    size = size & Int32(-16)
                    if size > 0:
                        if cutlass.const_expr(sink is not None):
                            _sink_chunk(sink[0], (address + Int64(index) * 16384) & Int64(-16), size, sink[1])
                        else:
                            prefetch_bulk((address + Int64(index) * 16384) & Int64(-16), size)
                    index += workers
                phase += chunks
        if cutlass.const_expr(sink is not None):
            cute.arch.mbarrier_arrive(sink[2])

    @cute.jit
    def touch_rows(self, table, rows: cutlass.Constexpr, dummy):
        """AHEAD_TOUCH: the calling warp's share of every 128 B line of the (address,
        bytes) rows, one 4-byte cp.async each into `dummy` (lines dealt lane-major over
        the grid's CTAs); waits for them."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, workers, phase = (Int32(lane * self.grid + cta), Int32(self.grid * 32), Int32(0))
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            lines = nbytes >> 7
            index = (worker - phase % workers + workers) % workers
            while index < lines:
                _touch_line(dummy, address + Int64(index) * 128)
                index += workers
            phase += lines
        _cp_async_wait_all()

    @cute.jit
    def touch_share(self, table, rows: cutlass.Constexpr, dummy, worker, workers):
        """TAILTOUCH: lines index = worker (mod workers) of the (address, bytes) rows, one 4-byte cp.async.ca each
        into `dummy`; waits for them."""
        lane = thread()[2]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        phase = Int32(0)
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            lines = nbytes >> 7
            index = (worker - phase % workers + workers) % workers
            while index < lines:
                _touch_line(dummy, address + Int64(index) * 128)
                index += workers
            phase += lines
        _cp_async_wait_all()

    @cute.jit
    def touch_throttled(self, table, rows: cutlass.Constexpr, dummy, depth: cutlass.Constexpr):
        """AHEAD_TOUCH3: `touch_rows` with at most `depth` touches per lane in flight."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, workers, phase = (Int32(lane * self.grid + cta), Int32(self.grid * 32), Int32(0))
        inflight = Int32(0)
        if cutlass.const_expr(TOUCH_DYN):
            for r in cutlass.range(rows, unroll=1):
                a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
                nbytes = Int32(shuffle(lo_n, r))
                address = Int64(a_hi) << 32 | Int64(a_lo)
                lines = nbytes >> 7
                if cutlass.const_expr(TOUCH_STRIDE > 1):
                    lines = (lines + TOUCH_STRIDE - 1) // TOUCH_STRIDE
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(dummy, (address + Int64(index) * (128 * TOUCH_STRIDE)) & Int64(-16))
                    index += workers
                    inflight += 1
                    if inflight == depth:
                        _cp_async_wait_all()
                        inflight = Int32(0)
                phase += lines
        else:
            for r in cutlass.range_constexpr(rows):
                a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
                nbytes = Int32(shuffle(lo_n, r))
                address = Int64(a_hi) << 32 | Int64(a_lo)
                lines = nbytes >> 7
                if cutlass.const_expr(TOUCH_STRIDE > 1):
                    lines = (lines + TOUCH_STRIDE - 1) // TOUCH_STRIDE
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(dummy, (address + Int64(index) * (128 * TOUCH_STRIDE)) & Int64(-16))
                    index += workers
                    inflight += 1
                    if inflight == depth:
                        _cp_async_wait_all()
                        inflight = Int32(0)
                phase += lines
        _cp_async_wait_all()

    @cute.jit
    def prefetch_next(self, table, lanes: cutlass.Constexpr = 1):
        """This CTA's share of the (address, bytes) rows in 16 KB L2 prefetches,
        chunks dealt round-robin over the grid in table order (zero rows skipped).
        `lanes` > 1: every lane of the calling warp is a worker (CTA-major). AHEAD_WAIT
        (`self.ahead_wait` chunks): the first chunks (table order) went out at the wait."""
        skip: cutlass.Constexpr = getattr(self, "ahead_wait", 0) if self.dyn16 else 0
        cta = Int64(thread()[3])
        workers, phase, row = Int64(self.grid), Int64(0), Int32(0)
        if cutlass.const_expr(lanes > 1):
            cta = Int64(thread()[3] * lanes + thread()[2])
            workers = Int64(self.grid * lanes)
        while row < table.shape[0]:
            base, nbytes = table[row, 0], table[row, 1]
            if (base != 0) & (nbytes > 0):
                chunks = (nbytes + 16383) // 16384
                index = cta - phase % workers
                if index < 0:
                    index += workers
                while index < chunks:
                    size = nbytes - index * 16384
                    if size > 16384:
                        size = Int64(16384)
                    size = size & Int64(-16)
                    if cutlass.const_expr(skip > 0):
                        if (size > 0) & (phase + index >= skip):
                            address = (base + index * 16384) & Int64(-16)
                            prefetch_bulk(address, size.to(Int32))
                    else:
                        if size > 0:
                            address = (base + index * 16384) & Int64(-16)
                            prefetch_bulk(address, size.to(Int32))
                    index += workers
                phase += chunks
            row += 1

    @cute.jit
    def prefetch_lines(self, table, worker: Int32, workers: cutlass.Constexpr):
        """`prefetch_next`'s share of this CTA (16 KB chunks round-robin over the grid in
        table order) as 128 B LSU line prefetches dealt over `workers` threads."""
        cta, grid = Int64(thread()[3]), Int64(self.grid)
        phase, row = Int64(0), Int32(0)
        while row < table.shape[0]:
            base, nbytes = table[row, 0], table[row, 1]
            if (base != 0) & (nbytes > 0):
                chunks = (nbytes + 16383) // 16384
                index = cta - phase % grid
                if index < 0:
                    index += grid
                while index < chunks:
                    start = base + index * 16384
                    end = start + 16384
                    if end > base + nbytes:
                        end = base + nbytes
                    address = (start & Int64(-128)) + Int64(worker) * 128
                    while address < end:
                        if cutlass.const_expr(getattr(self, "ahead_evl", 0) == 1):
                            _prefetch_line_evl(address)
                        elif cutlass.const_expr(getattr(self, "ahead_evl", 0) == 2):
                            _prefetch_line_evn(address)
                        else:
                            _prefetch_line(address)
                        address += workers * 128
                    index += grid
                phase += chunks
            row += 1

    @cute.jit
    def prefetch_head(self, table, rows: cutlass.Constexpr, count: cutlass.Constexpr):
        """AHEAD_WAIT: the first `count` 16 KB chunks (table order) of the (address, bytes) rows, dealt over the
        calling warp's lanes of every CTA (lane-major: chunk i -> CTA i % grid, lane i // grid)."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, phase = (Int32(lane * self.grid + cta), Int32(0))
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            chunks = (nbytes + 16383) >> 14
            index = worker - phase
            if (index >= 0) & (index < chunks) & (worker < count):
                size = nbytes - index * 16384
                if size > 16384:
                    size = Int32(16384)
                size = size & Int32(-16)
                if size > 0:
                    prefetch_bulk((address + Int64(index) * 16384) & Int64(-16), size)
            phase += chunks

    # Claimed grouped engine: SMEM (misc) unit map [256] Int16 (expert | v << 12, v
    # the expert's 8-token group), FC2 unit rows ring [16, 8] Int16 (by hidden
    # ordinal), the routes [16 x 16] Int32.
    CLAIM_UNITS, CLAIM_RING, CLAIM_IDS = 1280, 1792, 2080

    @cute.jit
    def fast_first(self, sm, ids, maps, w13_scales, batch: Int32):
        """FASTFIRST (claimed T8, warp 0, right after the dependency wait): warp 0 alone ranks the
        first occurrences of all routes (position p = 32 r + lane; `route`'s table and rule: the
        atomic minimum position per expert, then rank by position) and requests the first ring
        stages of this CTA's first item (FC1 tile `cta` = expert rank cta // tiles, row tile
        cta % tiles) before the CTA-wide `route`, which then reproduces the same ranks.
        The table is outside the weight ring (`off_rtable`), so these TMAs cannot race
        `route`'s table. Returns warp 0's routes (positions 0-31) for `route`."""
        lane, cta = (thread()[2], thread()[3])
        table = view(sm.iterator, self.off_rtable, Int32, self.experts)
        pairs = batch * 16
        routes = cute.make_rmem_tensor(4, Int32)
        routes.fill(-1)
        for r in cutlass.range_constexpr(4):
            if lane + 32 * r < pairs:
                routes[r] = ids[lane + 32 * r]
        for r in cutlass.range_constexpr(4):
            if routes[r] >= 0:
                cute.arch.atomic_min(table.iterator + routes[r], lane + 32 * r, sem="relaxed", scope="cta")
        cute.arch.sync_warp()
        k = cta // self.tiles
        below = (Uint32(1) << Uint32(lane)) - Uint32(1)
        count, found = (Int32(0), Int32(-1))
        for r in cutlass.range_constexpr(4):
            owner = Int32(-2)  # never a position
            if routes[r] >= 0:
                owner = table[routes[r]]
            first = owner == lane + 32 * r
            bits = Uint32(cute.arch.vote_ballot_sync(first))
            rank = count + Int32(cute.arch.popc(bits & below))
            hit = Uint32(cute.arch.vote_ballot_sync(first & (rank == k)))
            if hit != Uint32(0):
                found = shuffle(routes[r], Int32(_ctz(hit)))
            count += Int32(cute.arch.popc(bits))
        if found >= 0:  # warp-uniform: this CTA's first item is an FC1 tile
            r = cta % self.tiles
            row = found * self.w13_rows + r * 128
            base = Int64(found) * self.w13_scale_bytes + r * 14336
            barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
            if cutlass.const_expr(STAMP and ICPROBE):
                if lane == 0:
                    self.stamp(self._ws, 53)
                    if cutlass.const_expr(CLKPROBE):
                        self.stamp_value(self._ws, 92, Int64(_gtime()))
            if lane == 0:
                for ks in cutlass.range(min(self.stages, 14), unroll=1):
                    work = (row, 2 * ks, base + ks * 1024, Int32(1024))
                    self.fetch(sm, maps.iterator, w13_scales, barriers, ks, *work)
            if cutlass.const_expr(STAMP and ICPROBE):
                if lane == 0:
                    self.stamp(self._ws, 52)
                    if cutlass.const_expr(CLKPROBE):
                        self.stamp_value(self._ws, 93, Int64(_gtime()))
        return routes[0]

    @cute.jit
    def early_after_route(self, sm, maps, w13_scales, experts, distinct: Int32):
        """FASTFIRST=2 (warp 0): `stream_claimed`'s early requests of the CTA's first item (FC1 tile `cta`
        when the list has one), issued as soon as `route` has ranked the experts."""
        lane, cta = (thread()[2], thread()[3])
        if cta < self.tiles * distinct:
            first = Int32(experts[cta // self.tiles])
            r = cta % self.tiles
            row = first * self.w13_rows + r * 128
            base = Int64(first) * self.w13_scale_bytes + r * 14336
            barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
            if cutlass.const_expr(STAMP and ICPROBE):
                if lane == 0:
                    self.stamp(self._ws, 53)
                    if cutlass.const_expr(CLKPROBE):
                        self.stamp_value(self._ws, 92, Int64(_gtime()))
            if lane == 0:
                if cutlass.const_expr(self.fast_start(3)):
                    # FASTFIRST=3: each early stage is published whole (metadata with segment mask 0, which no
                    # real mask is: bit 13 is always set; the MMA warp derives the first item's mask itself),
                    # arrive/expect and request; `fc1_tile` then only advances past them.
                    metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
                    for ks in cutlass.range(min(self.stages, 14), unroll=1):
                        metadata[4 * ks], metadata[4 * ks + 1] = (Int32(0), cta)
                        metadata[4 * ks + 2], metadata[4 * ks + 3] = (ks, Int32(0))
                        if cutlass.const_expr(self.pipe):
                            cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + ks)
                        cute.arch.mbarrier_arrive_and_expect_tx(barriers.iterator + ks, 16384 + 1024)
                        work = (row, 2 * ks, base + ks * 1024, Int32(1024))
                        self.fetch(sm, maps.iterator, w13_scales, barriers, ks, *work)
                else:
                    for ks in cutlass.range_constexpr(min(self.stages, 14)):
                        work = (row, Int32(2 * ks), base + ks * 1024, Int32(1024))
                        self.fetch(sm, maps.iterator, w13_scales, barriers, Int32(ks), *work)
            if cutlass.const_expr(STAMP and ICPROBE):
                if lane == 0:
                    self.stamp(self._ws, 52)
                    if cutlass.const_expr(CLKPROBE):
                        self.stamp_value(self._ws, 93, Int64(_gtime()))

    @cute.jit
    def first_mask(self, sm, experts, distinct: Int32):
        """FASTFIRST=3 (MMA warp, before its first wait): the segment-close mask of the CTA's first item, if
        an FC1 tile -- `decode`'s, for the item `stream_claimed` no longer decodes; else 0."""
        cta = thread()[3]
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        mask = Int32(0)
        if cta < fc1:
            _, mask, _ = self.decode(sm, cta, middle, t0, fc1, per, distinct, experts, Int32(8), None)
        return mask

    @cute.jit
    def claim_plan(self, distinct: Int32):
        """(middle, FC1(A) tiles, FC1 tiles, items, FC2 items per unit) of the claimed
        work list; the groups are `partition`'s."""
        middle = distinct
        if distinct > 40:
            middle = (distinct * 50 + 99) // 100
        per = (self.jobs + self.claimed - 1) // self.claimed
        fc1 = self.tiles * distinct
        return middle, self.tiles * middle, fc1, fc1 + per * distinct, per

    @cute.jit
    def claimed_units(self, sm, ids, workspace, batch: Int32):
        """Grouped `claimed`: each expert's token count, then (in expert order) its
        ceil(n / 8) units into the unit map, and the misc scalars (units, call,
        grouped call), as `group` numbers them. Scratch at SMEM 0 (the weight ring
        is not in use yet): a byte per (expert, token), cleared before the
        dependency wait; each route sets its own byte (no shared atomics, which
        drain slowly ahead of the loads after them), each expert's count is the
        popcount of its 16 bytes."""
        if cutlass.const_expr(self.claim_wide):
            self.claimed_units_wide(sm, ids, workspace, batch)
        else:
            tid, warp, lane, cta = thread()
            marks = view(sm.iterator, 0, Uint8, 16 * self.experts)
            totals = view(sm.iterator, 16 * self.experts, Int32, self.threads // 32)
            units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
            routes = view(sm.iterator, self.at_ids, Int32, 256)
            scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
            mine = Int32(0)
            if tid < batch * 16:
                mine = ids[tid]
            if tid == 0:
                scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            if tid == 1:
                scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
            if tid < batch * 16:
                routes[tid] = mine
                marks[mine * 16 + (tid >> 4)] = Uint8(1)
            cute.arch.sync_threads()
            span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
            units = cute.make_rmem_tensor(span, Int32)
            count = Int32(0)
            for j in cutlass.range_constexpr(span):
                units[j], e = (Int32(0), span * tid + j)
                if e < self.experts:
                    words = smem_words(sm.iterator + e * 16)
                    n = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        n += Int32(cute.arch.popc(words[w]))
                    units[j] = (n + 7) >> 3
                count += units[j]
            total = count
            for shift in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(total, 1 << shift)
                if lane >= 1 << shift:
                    total += other
            if lane == 31:
                totals[warp] = total
            cute.arch.sync_threads()
            start = total - count
            for w in cutlass.range_constexpr(self.threads // 32 - 1):
                if warp > w:
                    start += totals[w]
            if tid == self.threads - 1:
                scalars[0] = start + count
            for j in cutlass.range_constexpr(span):
                e = span * tid + j
                if e < self.experts:
                    for v in range(units[j]):
                        units_map[start + v] = Int16(e | v << 12)
                start += units[j]
            cute.arch.sync_threads()


    @cute.jit
    def claimed_units_wide(self, sm, ids, workspace, batch: Int32):
        """`claimed_units` for capacity > 16: a byte per (expert, token) over
        `capacity` tokens, rounds of 384 pairs; each route is kept as Int16 expert |
        rank << 10 (rank: the expert's earlier tokens), so `unit_rows_wide` places
        a unit's pairs without a scan."""
        tid, warp, lane, cta = thread()
        cap: cutlass.Constexpr = self.capacity
        marks = view(sm.iterator, 0, Uint8, cap * self.experts)
        totals = view(sm.iterator, cap * self.experts, Int32, self.threads // 32)
        units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
        routes = view(sm.iterator, self.at_ids, Int16, 16 * cap)
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        if tid == 0:
            scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
        if tid == 1:
            scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        rounds: cutlass.Constexpr = (16 * cap + self.threads - 1) // self.threads
        mine = cute.make_rmem_tensor(rounds, Int32)
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            mine[k] = Int32(0)
            if pair < batch * 16:
                mine[k] = ids[pair]
                marks[mine[k] * cap + (pair >> 4)] = Uint8(1)
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                token, rank = (pair >> 4, Int32(0))
                for q in cutlass.range_constexpr(cap // 16):
                    if 16 * q < token:
                        words = smem_words(sm.iterator + mine[k] * cap + 16 * q)
                        for w in cutlass.range_constexpr(4):
                            below = token - (16 * q + 4 * w)
                            if below >= 4:
                                rank += Int32(cute.arch.popc(words[w]))
                            elif below > 0:
                                keep = (Uint32(1) << (8 * below)) - 1
                                rank += Int32(cute.arch.popc(words[w] & keep))
                routes[pair] = Int16(mine[k] | rank << 10)
        span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < self.experts:
                n = Int32(0)
                for q in cutlass.range_constexpr(cap // 16):
                    words = smem_words(sm.iterator + e * cap + 16 * q)
                    for w in cutlass.range_constexpr(4):
                        n += Int32(cute.arch.popc(words[w]))
                units[j] = (n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < self.experts:
                for v in range(units[j]):
                    units_map[start + v] = Int16(e | v << 12)
            start += units[j]
        cute.arch.sync_threads()

    @cute.jit
    def unit_rows(self, sm, batch: Int32, word: Int32, rows):
        """Warp: the pair indices (token * 16 + slot) of unit `word` (expert | v << 12:
        the expert's tokens 8v..8v+7 in token order, as `group` fills units) into
        `rows` (8 x Int16, -1 padded), from the routes in SMEM. Lane l scans pairs
        8l..8l+7."""
        if cutlass.const_expr(self.claim_wide):
            self.unit_rows_wide(sm, batch, word, rows)
        else:
            lane = thread()[2]
            expert, v = (word & 4095, word >> 12)
            first = lane * 8
            hits = Uint32(0)
            if first < batch * 16:
                for h in cutlass.range_constexpr(2):
                    routes = sm.iterator + self.at_ids + (first + 4 * h) * 4
                    words = smem_words(routes)
                    for i in cutlass.range_constexpr(4):
                        if Int32(words[i]) == expert:
                            hits |= Uint32(1) << (4 * h + i)
            count = Int32(cute.arch.popc(hits))
            total = count
            for shift in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(total, 1 << shift)
                if lane >= 1 << shift:
                    total += other
            if lane < 8:
                rows[lane] = Int16(-1)
            cute.arch.sync_warp()
            for i in cutlass.range_constexpr(8):
                if hits >> i & 1 != 0:
                    rank = total - count + Int32(cute.arch.popc(hits & (1 << i) - 1))
                    row = rank - 8 * v
                    if (row >= 0) & (row < 8):
                        rows[row] = Int16(first + i)
            cute.arch.sync_warp()


    @cute.jit
    def unit_rows_wide(self, sm, batch: Int32, word: Int32, rows):
        """`unit_rows` for capacity > 16: routes hold expert | rank << 10, so each
        lane places its own pairs (8 per 256-pair pass) at row rank - 8v."""
        lane = thread()[2]
        expert, v = (word & 4095, word >> 12)
        if lane < 8:
            rows[lane] = Int16(-1)
        cute.arch.sync_warp()
        for p in cutlass.range_constexpr((16 * self.capacity + 255) // 256):
            first = p * 256 + lane * 8
            if first < batch * 16:
                words = smem_words(sm.iterator + self.at_ids + first * 2)
                for i in cutlass.range_constexpr(8):
                    route = Int32(words[i // 2] >> (16 * (i % 2)) & Uint32(65535))
                    row = (route >> 10) - 8 * v
                    if ((route & 1023) == expert) & (row >= 0) & (row < 8):
                        rows[row] = Int16(first + i)
        cute.arch.sync_warp()

    # Claimed work queue (misc): two decoded items [2, 8] Int32 (item, unit word,
    # FC1 segment-close mask or FC2 first job, FC2 end job, FC1 unit rows [8] Int16),
    # full [2] and started barriers.
    CLAIM_QUEUE, CLAIM_BARS = 4224, 4288

    @cute.jit
    def decode(self, sm, item, middle, t0, fc1, per, distinct, experts, batch, rows):
        """(unit word, a, b) of claimed item `item`: FC1 tiles a = the 14-bit mask of
        stages that close a K segment (where the static split over `cut_grid` CTAs
        cuts the tile's group, ``partition``) and grouped, the unit's rows into
        `rows` (warp); FC2 items (a, b) = their tile-pair (TP16: tile) jobs."""
        tiles = self.tiles
        word, a, b = (Int32(0), Int32(0), Int32(0))
        if item < fc1:
            word = Int32(experts[item // tiles])
            local, count = (item, middle)
            if item >= t0:
                local, count = (item - t0, distinct - middle)
            grid = self.cut_grid
            size = tiles * 14 * count
            first = 14 * local
            cut_index = ((first + 1) * grid + size - 1) // size  # first cut past it
            cut = size
            if cut_index < grid:
                cut = cut_index * size // grid
            mask = Int32(1 << 13)
            for ks in cutlass.range(13, unroll=1):
                if first + ks + 1 == cut:
                    mask |= Int32(1) << ks
                    while (cut == first + ks + 1) & (cut_index < grid):
                        cut_index += 1
                        cut = size
                        if cut_index < grid:
                            cut = cut_index * size // grid
            a = mask
            if cutlass.const_expr(self.grouped):
                self.unit_rows(sm, batch, word, rows)
        else:
            q = item - fc1
            unit = q // per
            word = Int32(experts[unit])
            a = (q - unit * per) * self.claimed
            b = a + self.claimed
            if b > self.jobs:
                b = Int32(self.jobs)
        return word, a, b

    @cute.jit
    def claim_items(self, sm, experts, workspace, batch: Int32, distinct: Int32, pf=None):
        """Scheduler warp of the claimed list: once the producer starts item j it
        claims item j + 1 (lookahead one, as a claim in flight), decodes it into
        queue entry j & 1 and signals full[j & 1]; an item past the list ends the
        producer. Every CTA with a first item claims until one claim fails: items
        claims in all, so the grid's last claim returns items - 2 and its CTA re-arms
        the counter (-1) for the next call (no CTA touches it again)."""
        lane, cta = (thread()[2], thread()[3])
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        counter = workspace.iterator + self.ws_claim + 4
        queue = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE, Int32, 16)
        bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
        j, item = (Int32(0), Int32(cta))
        while item < total:
            if lane == 0:  # one poller; the warp parks at its barrier
                self.sync(bars.iterator + 2, j & 1)  # the producer started item j
            cute.arch.sync_warp()
            value = shuffle(Int32(claim_if(counter, lane)), 0)
            if lane == 0:
                if value == total - 2:
                    store_words(counter, (Uint32(4294967295),), scope="gpu")
            item = value + 1 + self.grid
            entry = (j & 1) * 8
            rows = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE + entry * 4 + 16, Int16, 8)
            word, a, b = (Int32(0), Int32(0), Int32(0))
            if item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, rows
                )
            if lane == 0:
                queue[entry], queue[entry + 1] = (item, word)
                queue[entry + 2], queue[entry + 3] = (a, b)
                cute.arch.mbarrier_arrive(bars.iterator + (j & 1))
            if cutlass.const_expr(pf is not None):
                # TAILPF (turn 11): the grid's last `tail_pf` items, if FC2, are L2-prefetched (boxes and
                # scale bytes) as soon as they are claimed, one item ahead of the producer's TMA.
                if lane == 0:
                    if (item >= fc1) & (item < total) & (item + self.tail_pf >= total):
                        for jj in cutlass.range(a, b, unroll=1):
                            prefetch_map(pf[0].iterator + 128, word * 3584 + jj * 128, Int32(0))
                            offset = Int64(word) * self.w2_scale_bytes + jj * self.w2_tile_scale_bytes
                            prefetch_bytes(pf[1].iterator + offset, Int32(1024))
            cute.arch.sync_warp()
            j += 1
        if cutlass.const_expr(STAMP and ENDSTAMP):
            if lane == 0:
                self.stamp(self._ws, 60)  # this CTA's claim past the list returned
                self.stamp_value(self._ws, 63, Int64(j))

    @cute.jit
    def stream_claimed(
        self, sm, maps, w13_scales, w2_scales, experts, plan, ids, workspace,
        batch: Int32, distinct: Int32, table=None,
    ):  # fmt: skip
        """The `claimed` producer: grouped, the whole warp (lane 0 issues the weights,
        every lane cp.asyncs the FC1 stages' x slices); else lane 0 alone. CTA c's
        first item is c (decoded here), the next ones come decoded from the
        scheduler warp (`claim_items`)."""
        lane, cta = (thread()[2], thread()[3])
        grouped: cutlass.Constexpr = self.grouped
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        ring = (sm, barriers, metadata, w2_scales)
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        queue = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE, Int32, 16)
        bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
        # Item 0's rows go to entry 1 (item j's are in entry (j - 1) & 1); the
        # scheduler writes entry 1 once item 1 has started.
        own = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE + 48, Int16, 8)
        item = Int32(cta)
        # Item 0 (an FC1 tile when the list has enough): its first ring stages' bytes
        # are requested before decoding it; their barriers expect them later.
        early = Int32(0)
        if item < fc1:
            first = Int32(experts[item // self.tiles])
            if cutlass.const_expr(grouped):
                first = first & 4095
            r = item % self.tiles
            row = first * self.w13_rows + r * 128
            base = Int64(first) * self.w13_scale_bytes + r * 14336
            if cutlass.const_expr(not self.fast_start()):  # FASTFIRST: `fast_first` requested them
                if cutlass.const_expr(STAMP and ICPROBE):
                    if lane == 0:
                        self.stamp(self._ws, 53)
                        if cutlass.const_expr(CLKPROBE):
                            self.stamp_value(self._ws, 92, Int64(_gtime()))
                if lane == 0:
                    for ks in cutlass.range_constexpr(min(self.stages, 14)):
                        work = (row, Int32(2 * ks), base + ks * 1024, Int32(1024))
                        self.fetch(sm, maps.iterator, w13_scales, barriers, Int32(ks), *work)
                if cutlass.const_expr(STAMP and ICPROBE):
                    if lane == 0:
                        self.stamp(self._ws, 52)
                        if cutlass.const_expr(CLKPROBE):
                            self.stamp_value(self._ws, 93, Int64(_gtime()))
            early = Int32(min(self.stages, 14))
        word, a, b = (Int32(0), Int32(0), Int32(0))
        if cutlass.const_expr(STAMP and STARTSTAMP):
            if lane == 0:
                self.stamp(self._ws, 109)
        if cutlass.const_expr(self.fast_start(3)):
            if item < fc1:  # published by `early_after_route`; its mask is the MMA warp's (`first_mask`)
                word = Int32(experts[item // self.tiles])
            elif item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, own
                )
        else:
            if item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, own
                )
        if cutlass.const_expr(STAMP and STARTSTAMP):
            if lane == 0:
                _stamp_dep(self._ws.iterator + self.ws_stamp + (Int64(cta) * 128 + 110) * 8, Uint32(a | 1))
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        pushed, current, j = (Int32(0), Int32(-1), Int32(0))
        lateskip: cutlass.Constexpr = getattr(self, "ahead_lateskip", 0) > 0 and not grouped
        last = Int32(-1)
        while item < total:
            if cutlass.const_expr(lateskip):
                last = item
            sources = None
            if cutlass.const_expr(grouped):  # this lane's x rows of an FC1 tile
                entry = self.off_misc + self.CLAIM_QUEUE + ((j - 1) & 1) * 32 + 16
                rows = view(sm.iterator, entry, Int16, 8)
                sources = cute.make_rmem_tensor(5, Int32)
                for k in cutlass.range_constexpr(5):
                    row = 2 * k + lane // 16 if k < 4 else lane & 7
                    pair = Int32(rows[row])
                    if pair < 0:
                        pair = Int32(rows[0])
                    sources[k] = (pair >> 4) * (3584 if k < 4 else 448)
                cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(bars.iterator + 2)  # started item j
            if cutlass.const_expr(STAMP and STARTSTAMP):
                if (lane == 0) & (j == 0):
                    self.stamp(self._ws, 111)
            if item < fc1:
                slot, phase, issued = self.fc1_tile(
                    ring, (slot, phase, issued), maps, w13_scales, plan, item,
                    word & 4095 if grouped else word, a, sources, early,
                )  # fmt: skip
                early = Int32(0)
            else:
                slot, phase, issued, pushed, current = self.claimed_fc2(
                    ring, (slot, phase, issued, pushed, current), maps, w2_scales,
                    word, (item - fc1) // per, a, b,
                )  # fmt: skip
            if lane == 0:
                w0 = self.wclock()
                self.sync(bars.iterator + (j & 1), j >> 1 & 1)  # item j + 1, decoded
                self.wait_add(88, self.wclock() - w0)
            if cutlass.const_expr(grouped):  # (else lane 0 runs alone)
                cute.arch.sync_warp()
            entry = (j & 1) * 8
            item, word = (queue[entry], queue[entry + 1])
            a, b = (queue[entry + 2], queue[entry + 3])
            j += 1
        if lane == 0:
            if cutlass.const_expr(STAMP and ENDSTAMP):
                self.stamp(self._ws, 61)  # the producer's last weight TMA is out
                self.stamp_value(self._ws, 62, Int64(issued))
            self.push_unit(sm, pushed, Int32(-1))
            self.end_ring(barriers, metadata, slot, phase, issued)
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
        if cutlass.const_expr(lateskip):
            # AHEAD_LATESKIP (turn 19): 1 if this producer's last item is among the list's final `ahead_lateskip`
            # items (a late finisher: its CTA skips its share of the ahead prefetch), else 0.
            late = Int32(0)
            if last >= total - Int32(self.ahead_lateskip):
                late = Int32(1)
            return late
        return None

    @cute.jit
    def claimed_fc2(self, ring, state, maps, w2_scales, word, unit, lo, hi):
        """Claimed FC2 item: jobs lo..hi-1 (TP8 tile pairs, TP16 tiles) of `unit`,
        issued by lane 0 (grouped: the warp then takes its ring)."""
        sm = ring[0]
        lane = thread()[2]
        slot, phase, issued, pushed, current = state
        expert = word
        if cutlass.const_expr(self.grouped):
            expert = word & 4095
        if lane == 0:
            if unit != current:
                pushed = self.push_unit(sm, pushed, unit)
                current = unit
            for j in cutlass.range(lo, hi, unroll=1):
                if cutlass.const_expr(self.paired):
                    job = (maps.iterator, expert, unit, 2 * j)
                    slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *job)
                else:
                    row = expert * 3584 + j * 128
                    offset = Int64(expert) * self.w2_scale_bytes
                    offset += j * self.w2_tile_scale_bytes
                    tma = (maps.iterator + 128, w2_scales, row, Int32(0), offset)
                    tma += (Int32(1024),)
                    meta = (Int32(1), unit, j, Int32(0))
                    slot, phase, issued = self.issue(
                        ring, slot, phase, issued, meta, tma, True
                    )
        if cutlass.const_expr(self.grouped):  # the warp follows lane 0's ring
            slot, phase = (shuffle(slot, 0), shuffle(phase, 0))
            issued, pushed = (shuffle(issued, 0), shuffle(pushed, 0))
            current = shuffle(current, 0)
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc1_tile(
        self, ring, state, maps, w13_scales, plan, item, expert, closes, sources=None,
        early=None,
    ):  # fmt: skip
        """FC1 tile `item` (unit item // tiles, row tile item % tiles) whole: 14
        stages; `closes` marks the stages that close a K segment (`decode`). Stage
        flags: bit 0 opens a segment, bit 1 closes it, bit 2 the tile's first
        segment, bit 3 its last stage. `sources`: grouped, the warp gathers each
        stage's x slice. `early`: its first `early` stages' bytes were requested
        already (the CTA's first item)."""
        slot, phase, issued = state
        r = item % self.tiles
        row = expert * self.w13_rows + r * 128
        base = Int64(expert) * self.w13_scale_bytes + r * 14336
        for ks in cutlass.range(14, unroll=1):
            flags = closes  # the walker (`consume_claimed`) reads the tile's mask
            if cutlass.const_expr(not self.walked):  # `consume` reads stage flags
                before = closes & ((Int32(1) << ks) - 1)
                close = closes >> ks & 1
                opens = Int32(ks == 0) | ((closes << 1) >> ks & 1)
                flags = opens | close << 1 | Int32(before == 0) << 2
                flags |= Int32(ks == 13) << 3
            tma = (maps.iterator, w13_scales, row, 2 * ks, base + ks * 1024)
            tma += (Int32(1024),)
            meta = (Int32(0), item, ks, flags)
            loaded = ks < early
            if cutlass.const_expr(sources is not None):
                slot, phase, issued = self.issue_x(
                    ring, slot, phase, issued, meta, tma, plan, sources, ks, loaded
                )
            else:
                slot, phase, issued = self.issue(
                    ring, slot, phase, issued, meta, tma, False, None, loaded
                )
            if cutlass.const_expr(STAMP and STARTSTAMP):
                if (ks == 0) & (early > 0):
                    self.stamp(self._ws, 108)
        return slot, phase, issued

    @cute.jit
    def issue_x(self, ring, slot, phase, issued, meta, tma, plan, sources, ks, loaded):
        """One grouped FC1 stage from the whole producer warp: lane 0 publishes the
        metadata and issues the weight box and scales, every lane cp.asyncs its share
        of the stage's 8-row x slice and scale rows (as `gather_x`) and arrives once
        (full: 32 + 1 arrivals and the TMA bytes)."""
        sm, barriers, metadata = ring[:3]
        desc, scales, row, chunk, offset, size = tma
        lane = thread()[2]
        if issued >= self.stages:
            if lane == 0:  # one poller; the warp parks at its barrier
                self.sync(barriers.iterator + self.stages + slot, phase ^ 1)
            cute.arch.sync_warp()
        full = barriers.iterator + slot
        if lane == 0:
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            cute.arch.mbarrier_arrive_and_expect_tx(full, 16384 + size)
            if not loaded:
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        part, half = (lane & 15, lane // 16)
        for j in cutlass.range_constexpr(4):
            dst = self.off_x + swizzled(part, 2 * j + half) + slot * 2048
            src = sources[j] + ks * 256 + part * 16
            copy_g2s(sm.iterator + dst, plan.iterator + src)
        if lane < 16:
            dst = self.off_xsf + lane // 8 * 128 + (lane & 7) * 16 + slot * 256
            src = self.plan_xsf + sources[4] + (2 * ks + lane // 8) * 16
            copy_g2s(sm.iterator + dst, plan.iterator + src)
        cute.arch.cp_async_mbarrier_arrive_noinc(full)
        slot += 1
        if slot == self.stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, issued + 1

    @cute.jit
    def fc2_pair(self, ring, slot, phase, issued, maps, expert, unit, tile):
        """The three 16 KB stages of FC2 tiles `tile` and `tile + 1`: chunks 0-1 of
        each (1 KB scales), then chunk 2 of both (map 5, two 512 B scale runs)."""
        w2, scales, step = (maps + 128, ring[3], self.w2_tile_scale_bytes)
        row = expert * 3584 + tile * 128
        offset = Int64(expert) * self.w2_scale_bytes + tile * step
        for t in cutlass.range_constexpr(2):
            tma = (w2, scales, row + 128 * t, Int32(0), offset + t * step, Int32(1024))
            meta = (Int32(1), unit, tile + t, Int32(0))
            slot, phase, issued = self.issue(ring, slot, phase, issued, meta, tma, True)
        tma = (maps + 640, scales, row, Int32(2), offset + 1024, Int32(512))
        meta = (Int32(3), unit, tile, Int32(0))
        more = offset + step + 1024
        return self.issue(ring, slot, phase, issued, meta, tma, True, more)

    @cute.jit
    def issue(
        self, ring, slot, phase, issued, meta, tma, fc2: cutlass.Constexpr, more=None,
        loaded=None,
    ):  # fmt: skip
        """One grouped stage: wait for its slot, publish the metadata, expect and issue
        the weight box and scales (FC2: standing in for the gather warp's 32
        arrivals); returns the advanced (slot, phase, issued). `loaded` (claimed):
        the box and scales were already requested (`stream_claimed`)."""
        sm, barriers, metadata = ring[:3]
        desc, scales, row, chunk, offset, size = tma
        if cutlass.const_expr(self.overlay):
            if phase >> (slot + 8) & 1:
                self.sync(barriers.iterator + self.stages + slot, (phase >> slot & 1) ^ 1)
            elif slot == 5:
                if cutlass.const_expr(not OVERLAY_UNSAFE):
                    ready = view(sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1)
                    self.sync(ready.iterator, 0)
                self.stamp(self._ws, 125)
            phase ^= Int32(1) << slot
            phase |= Int32(1) << (slot + 8)
        elif issued >= self.stages:
            empty = barriers.iterator + self.stages + slot
            self.sync(empty, phase ^ 1)
        full = barriers.iterator + slot
        total = 16384 + size if more is None else 16384 + 2 * size
        if cutlass.const_expr(loaded is not None and self.fast_start(3)):
            if not loaded:  # FASTFIRST=3: loaded stages were published whole by `early_after_route`
                for i in cutlass.range_constexpr(4):
                    metadata[4 * slot + i] = meta[i]
                if cutlass.const_expr(self.pipe):
                    cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
                cute.arch.mbarrier_arrive_and_expect_tx(full, total)
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        else:
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            if cutlass.const_expr(fc2 and getattr(self, "meta_probe", 0)):
                deadline = Int64(_gtime()) + Int64(4000)
                metadata[4 * slot + 3] = Int32(deadline)
            if cutlass.const_expr(self.pipe):
                cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
            if cutlass.const_expr(fc2 and getattr(self, "meta_probe", 0)):
                while Int64(_gtime()) < deadline:
                    pass
            cute.arch.mbarrier_arrive_and_expect_tx(full, total)
        if cutlass.const_expr(loaded is not None and self.fast_start(3)):
            pass
        elif cutlass.const_expr(loaded is not None):
            if not loaded:
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        else:
            self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size, more)
        if cutlass.const_expr(fc2 and self.grouped):
            cute.arch.mbarrier_arrive(full, arrive_count=32)
        slot += 1
        if cutlass.const_expr(self.overlay):
            if slot == (self.stages if fc2 else 5):
                slot = Int32(0)
        elif slot == self.stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, issued + 1

    @cute.jit
    def ownership(self, index: cutlass.Constexpr[int], batch):
        xtid = thread()[0] - 64
        if cutlass.const_expr(self.dense):
            block = xtid + 320 * index
            q = block // 8
            stage = q // batch
            token = q - stage * batch
            kblock = block & 7
            valid = block < 112 * batch
        else:
            stage = 5 * index + xtid // 64
            token = (xtid & 63) // 8
            kblock = xtid & 7
            valid = (stage < 14) & (token < batch)
        return (stage, token, kblock, valid)

    @cute.jit
    def load_x(self, x, raw, batch, lo: cutlass.Constexpr = 0, hi: cutlass.Constexpr = -1):
        """Warps 2..11 preload their 32-BF16 x blocks (rounds lo..hi-1) before the dependent launch."""
        if cutlass.const_expr(lo == 0):
            raw.fill(0)
        last: cutlass.Constexpr = self.rounds if hi < 0 else hi
        if cutlass.const_expr(self.start_knob(64)):
            last = 0
        if cutlass.const_expr(self.start_knob(128)):
            last = min(last, 1)
        for index in cutlass.range_constexpr(lo, last):
            stage, token, kblock, valid = self.ownership(index, batch)
            if valid:
                source = x.iterator + token * 3584 + stage * 256 + kblock * 32
                for fragment in cutlass.range_constexpr(4):
                    words = load_words(
                        source + fragment * 8, count=4, cache_policy="", mutable=True
                    )
                    for j in cutlass.range_constexpr(4):
                        raw[index, fragment, j] = words[j]

    @cute.jit
    def quantize_x(self, sm, raw, barriers, batch, lo: cutlass.Constexpr = 0, hi: cutlass.Constexpr = -1):
        """Each thread quantizes its block (two uint4 fragments, one scale byte) and
        arrives once at xready[stage]: eight arrivals per active token, no DSMEM."""
        for index in cutlass.range_constexpr(lo, self.rounds if hi < 0 else hi):
            stage, token, kblock, valid = self.ownership(index, batch)
            if valid:
                packed, scale = mx_block([raw[index, i // 4, i % 4] for i in range(16)])
                for half, words in enumerate((packed[:4], packed[4:])):
                    offset = swizzled(16 * stage + 2 * kblock + half, token, self.off_x)
                    store_shared_words(sm.iterator + offset, words)
                kb = 8 * stage + kblock
                sm[self.off_xsf + kb // 4 * 128 + token * 16 + kb % 4] = Uint8(scale)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(barriers + stage)

    @cute.jit
    def acquire(self, empty, acc: Int32, uses: Int32):
        if uses >= 16:
            self.sync(empty.iterator + acc, uses // 16 - 1 & 1, True)

    @cute.jit
    def signal(self, metadata, full, acc, values, arrivals: cutlass.Constexpr = 1):
        if thread()[2] == 0:
            for i in cutlass.range_constexpr(4):
                metadata[4 * acc + i] = values[i]
            for _ in cutlass.range_constexpr(arrivals):
                cute.arch.mbarrier_arrive(full.iterator + acc)

    @cute.jit
    def convert(self, sm, tmem):
        """ATMEM converter warps 12-15 (warp 12 + q owns TMEM lanes / weight rows 32 q ..): walk the ring as the
        MMA warp does; for each FC1/FC2 stage unpack this warp's rows of the 16U4 slot image into TMEM A buffer
        `count % 2` (K32 step k at columns 384 + 64 b + 8 k; FC2 steps 4-5 come from chunk 1's units 4-7), then
        arrive on aready[b]. Buffer b is rewritten only after afree[b] (the MMAs of stage count - 2)."""
        _, warp, lane, _ = thread()
        q = warp - 12
        row = q * 32 + lane
        stages = self.stages
        full = view(sm.iterator, self.off_misc + self.bar_full, Uint64, stages)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        nb: cutlass.Constexpr = ATMEM_BUFS
        abars = view(sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * nb)
        rsw = row % 8
        rbase = shared_address(sm.iterator) + (row // 8) * 1024 + rsw * 128
        lanes = Uint32(q * 32) << 16
        count, ended = (Int32(0), False)
        while not ended:
            slot = count % stages
            self.sync(full.iterator + slot, count // stages & 1)
            kind = meta[4 * slot]
            if kind == 2:
                ended = True
            else:
                b = count % nb
                if count >= nb:
                    self.sync(abars.iterator + nb + b, (count // nb - 1) & 1, True)
                base = rbase + slot * 32768
                column = tmem + lanes + atmem_column(b)
                for half in cutlass.range_constexpr(0 if ATMEM_NOCONV else 2):
                    words = cute.make_rmem_tensor(32, Uint32)
                    for kk in cutlass.range_constexpr(4):
                        for uu in cutlass.range_constexpr(2):
                            # FC1: chunk `half`, unit 2 kk + uu; FC2 half 1: chunk 1, units 4 + 2 kk + uu (kk < 2).
                            u = 2 * kk + uu
                            address = base + half * 16384 + Uint32((u ^ rsw) * 16)
                            if cutlass.const_expr(half == 1 and kk < 2):
                                if kind == 1:
                                    address = base + 16384 + Uint32(((u + 4) ^ rsw) * 16)
                            w = _unpack16u4(address)
                            for i in cutlass.range_constexpr(4):
                                words[8 * kk + 4 * uu + i] = w[i]
                    _tmem_st32(column + 32 * half, *[words[i] for i in range(32)])
                _tmem_wait_st()
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(abars.iterator + b)
                count += 1

    @cute.jit
    def consume(self, sm, tmem):
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        abars = None
        if cutlass.const_expr(self.atmem):
            abars = view(sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * ATMEM_BUFS)
        xmask, ended = (Uint32(0), False)
        slot, uses, acc, count = (Int32(0), Int32(0), Int32(0), Int32(0))
        ring_phase = Int32(0)
        ring_size = Int32(5)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        wait_data, wait_hidden, wait_acc = (Int64(0), Int64(0), Int64(0))
        issue_fc1, issue_fc2 = (Int64(0), Int64(0))
        wait_x, wait_acc1, busy = (Int64(0), Int64(0), Int64(0))
        t_b0, busy2, wait2, n2 = (Int64(0), Int64(0), Int64(0), Int32(0))
        seg_pre, seg_post, t_j = (Int64(0), Int64(0), Int64(0))
        prev_fc2 = Int32(0)
        while not ended:
            if cutlass.const_expr(not (RINGWALK or self.overlay)):
                slot = count % stages
            phase_now = ring_phase if RINGWALK else count // stages & 1
            if cutlass.const_expr(self.overlay):
                phase_now = ring_phase >> slot & 1
            ready = (full.iterator + slot, phase_now, True)
            if cutlass.const_expr(self.pipe):  # the slot's metadata (the bytes are waited for before the issue)
                ready = (full.iterator + ISSUED_OFF // 8 - self.bar_full // 8 + slot, phase_now, False)
            t_a = self.now(True)
            if count > 0:
                busy += t_a - t_b0
                if prev_fc2 == 1:
                    busy2 += t_a - t_b0
            self.sync(*ready)
            t_b = self.now(True)
            t_b0 = t_b
            if count > 0:
                wait_data += t_b - t_a
            if cutlass.const_expr(not STAMPLITE and not STAMPMIN and not self.pipe):
                if count < 96:
                    self.stamp(self._ws, 32 + count)
            if count == 0:
                self.stamp(self._ws, 6)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            wd = a0 + slot * 2048
            if cutlass.const_expr(self.overlay):
                if slot == 5:
                    wd = a0 + self.off_x // 16
            if kind == 1:
                wait2 += t_b - t_a
                n2 += 1
            prev_fc2 = Int32(kind == 1)
            if cutlass.const_expr(EARLYREL):
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty.iterator + slot)
                cute.arch.sync_warp()
            if kind == 0:
                if cutlass.const_expr(not STAMPMIN):
                    self.stamp(self._ws, 16)
            if kind == 2:
                self.stamp(self._ws, 7)
                self.stamp_value(self._ws, 20, wait_data)
                self.stamp_value(self._ws, 21, wait_hidden)
                self.stamp_value(self._ws, 22, wait_acc)
                self.stamp_value(self._ws, 23, issue_fc1)
                self.stamp_value(self._ws, 24, issue_fc2)
                self.stamp_value(self._ws, 25, wait_x)
                self.stamp_value(self._ws, 26, wait_acc1)
                self.stamp_value(self._ws, 27, busy)
                self.stamp_value(self._ws, 28, busy2)
                self.stamp_value(self._ws, 29, wait2)
                self.stamp_value(self._ws, 30, Int64(n2) * 1920)
                self.stamp_value(self._ws, 31, seg_pre)
                self.stamp_value(self._ws, 19, seg_post)
            if kind == 2:
                if (lane == 0) & (current >= 0) & (hbuffer < self.hbuf):
                    commit(hempty.iterator + hbuffer)
                for _ in cutlass.range(2, unroll=1):
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                    uses += 1
                    acc = uses % 16
                ended = True
            else:
                publish = False
                if kind == 0:
                    first, last = (c & 1 != 0, c & 2 != 0)
                    if first:
                        t_c = self.now()
                        self.acquire(accempty, acc, uses)
                        wait_acc1 += self.now() - t_c
                    copy_scales = Uint32(0)
                    if cutlass.const_expr(self.grouped):
                        # The slot's own image (its cp.async completed full[slot]).
                        cute.arch.fence_proxy("async.shared", space="cta")
                        copy_scales = Uint32(1)
                    elif xmask >> b & 1 == 0:
                        t_c = self.now()
                        self.sync(xready.iterator + b, 0, True)
                        wait_x += self.now() - t_c
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    xi = slot if self.grouped else b
                    t_i = self.now(True)
                    seg_pre += t_i - t_b
                    if cutlass.const_expr(self.overlay and OVERLAY_DELAY > 0):
                        if c & 4 != 0:
                            _overlay_delay()
                    atm = None
                    if cutlass.const_expr(self.atmem):
                        ab = count % ATMEM_BUFS
                        self.sync(abars.iterator + ab, count // ATMEM_BUFS & 1, True)
                        atm = (tmem + atmem_column(ab), shared_address(abars.iterator + ATMEM_BUFS + ab))
                    if cutlass.const_expr(self.pipe):
                        t_d = self.now(True)
                        self.sync(full.iterator + slot, phase_now, True)
                        wait_data += self.now(True) - t_d
                        if cutlass.const_expr(not STAMPLITE):
                            if count < 96:
                                self.stamp(self._ws, 32 + count)
                    stage(
                        (tmem + acc * 8, wd, x0 + xi * 128),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + xi * 8, xsf0 + xi * 16, copy_scales),
                        (Uint32(not first), shared_address(empty.iterator + slot)),
                        completion,
                        atm,
                        kind="fc1",
                    )
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.overlay):
                        if c & 4 != 0:
                            self.stamp(self._ws, 124)
                            done_x = view(sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1)
                            _overlay_commit(done_x.iterator)
                    t_j = self.now(True)
                    issue_fc1 += t_j - t_i
                    publish = last
                else:
                    copy_scales, release = (Uint32(0), Uint32(0))
                    if a != current:
                        if (current >= 0) & (hbuffer < self.hbuf):
                            release = shared_address(hempty.iterator + hbuffer)
                        current = a
                        ordinal += 1
                        hbuffer = ordinal % self.hbuf
                        if ordinal == 0:
                            self.stamp(self._ws, 15)
                        ready = (hfull.iterator + hbuffer, ordinal // self.hbuf & 1, True)
                        t_h = self.now()
                        self.sync(*ready)
                        wait_hidden += self.now() - t_h
                        if ordinal == 0:
                            self.stamp(self._ws, 18)
                        copy_scales = Uint32(1)
                    if cutlass.const_expr(self.claimed and self.grouped):
                        c = ordinal  # the epilogue's index into the unit rows ring
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    tp16 = cutlass.const_expr(self.tp == 16)
                    if cutlass.const_expr(self.paired):
                        weights = (tmem + 128 + slot * 8, asf0 + slot * 64)
                        released = shared_address(empty.iterator + slot)
                        if kind == 1:  # chunks 0-1 of the pair's tile b
                            target, owner = (acc, uses)
                            if b % 2 == 1:
                                target, owner = ((uses + 1) % 16, uses + 1)
                            self.acquire(accempty, target, owner)
                            stage(
                                (tmem + target * 8, a0 + slot * 2048, hd),
                                weights,
                                (sfbc, hs, copy_scales),
                                (release, released),
                                0,
                                kind="fc2a",
                            )
                        else:  # chunk 2 of tiles b (rows 0-127) and b + 1 (128-255)
                            for t in cutlass.range_constexpr(2):
                                rows = a0 + slot * 2048 + 1024 * t
                                stage(
                                    (tmem + acc * 8, rows, hd + 128),
                                    (weights[0] + 4 * t, weights[1] + 32 * t),
                                    (sfbc + 8, 0, 0),
                                    (0, released),
                                    shared_address(accfull.iterator + acc),
                                    kind="fc2b" if t else "fc2p",
                                )
                                if cutlass.const_expr(t == 0):
                                    cute.arch.sync_warp()
                                    first = (Int32(1), a, b, c)
                                    self.signal(accmeta, accfull, acc, first)
                                    uses += 1
                                    acc = uses % 16
                                    cute.arch.sync_warp()
                            publish, kind, b = (True, Int32(1), b + 1)
                    else:
                        if tp16 or kind == 1:
                            t_c = self.now()
                            self.acquire(accempty, acc, uses)
                            wait_acc += self.now() - t_c
                            atm = None
                            if cutlass.const_expr(self.atmem):
                                ab = count % ATMEM_BUFS
                                self.sync(abars.iterator + ab, count // ATMEM_BUFS & 1, True)
                                atm = (tmem + atmem_column(ab), shared_address(abars.iterator + ATMEM_BUFS + ab))
                            if cutlass.const_expr(self.pipe):
                                t_d = self.now(True)
                                self.sync(full.iterator + slot, phase_now, True)
                                t_e = self.now(True)
                                wait_data += t_e - t_d
                                wait2 += t_e - t_d
                                if cutlass.const_expr(not STAMPLITE):
                                    if count < 96:
                                        self.stamp(self._ws, 32 + count)
                            t_i = self.now(True)
                            seg_pre += t_i - t_b
                            stage(
                                (tmem + acc * 8, wd, hd),
                                (tmem + 128 + slot * 8, asf0 + slot * 64),
                                (sfbc, hs, copy_scales),
                                (release, shared_address(empty.iterator + slot)),
                                shared_address(accfull.iterator + acc) if tp16 else 0,
                                atm,
                                kind="fc2" if tp16 else "fc2a",
                            )
                            cute.arch.sync_warp()
                            t_j = self.now(True)
                            issue_fc2 += t_j - t_i
                            publish = tp16
                        else:
                            stage(
                                (tmem + acc * 8, a0 + slot * 2048, hd + 128),
                                (tmem + 128 + slot * 8, asf0 + slot * 64),
                                (sfbc + 8, 0, 0),
                                (0, shared_address(empty.iterator + slot)),
                                shared_address(accfull.iterator + acc),
                                kind="fc2b",
                            )
                            publish = True
                            kind = Int32(1)
                    cute.arch.sync_warp()
                if publish:
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                    uses += 1
                    acc = uses % 16
                if cutlass.const_expr(self.claimed):
                    # A closed FC1 K segment short of its tile's end: one empty use,
                    # so the tile's next segment reaches the same epilogue group.
                    if (kind == 0) & (c & 10 == 2):
                        self.acquire(accempty, acc, uses)
                        self.signal(accmeta, accfull, acc, (Int32(6), a, b, c), 2)
                        uses += 1
                        acc = uses % 16
                if cutlass.const_expr(MMADELAY > 0):
                    t_w = Int64(_gtime())
                    while Int64(_gtime()) - t_w < MMADELAY:
                        pass
                if kind != 2:
                    seg_post += self.now(True) - t_j
                count += 1
                if cutlass.const_expr(self.overlay):
                    ring_phase ^= Int32(1) << slot
                    slot += 1
                    if slot == ring_size:
                        slot = Int32(0)
                    if (kind == 0) & (c & 4 != 0):
                        ring_size = Int32(6)
                elif cutlass.const_expr(RINGWALK):
                    slot += 1
                    if slot == stages:
                        slot, ring_phase = Int32(0), ring_phase ^ 1

    @cute.jit
    def consume2(self, sm, tmem, role: cutlass.Constexpr):
        """TWOMMA (TP16 dyn16): `consume`'s TP16 path split over two MMA warps. Role 0 (warp 1) issues every FC1
        stage and the even FC2 stages and signals the epilogue's end; role 1 (warp 3) the odd FC2 stages. Both
        walk every slot (same accumulator uses, units and hidden buffers); the slot's other warp arrives on its
        empty barrier once it has read the metadata."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        xmask, ended = (Uint32(0), False)
        slot, phase, uses, acc, count = (Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))
        current, ordinal, hbuffer, copied, fc2n = (Int32(-1), Int32(-1), Int32(0), Int32(1), Int32(0))
        hcol: cutlass.Constexpr = 16 * role  # this warp's hidden-scale TMEM columns (184.. for role 1)
        while not ended:
            self.sync(full.iterator + slot, phase, True)
            if cutlass.const_expr(role == 0):
                if count == 0:
                    self.stamp(self._ws, 6)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            wd = a0 + slot * 2048
            if kind == 2:
                if (lane == 0) & (current >= 0):
                    commit(hempty.iterator + hbuffer)
                if cutlass.const_expr(role == 0):
                    self.stamp(self._ws, 7)
                    for _ in cutlass.range(2, unroll=1):
                        self.acquire(accempty, acc, uses)
                        self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                        uses += 1
                        acc = uses % 16
                ended = True
            elif kind == 0:
                first, last = (c & 1 != 0, c & 2 != 0)
                if cutlass.const_expr(role == 0):
                    if first:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0, True)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    stage(
                        (tmem + acc * 8, wd, x0 + b * 128),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + b * 8, xsf0 + b * 16, copy_scales),
                        (Uint32(not first), shared_address(empty.iterator + slot)),
                        completion,
                        kind="fc1",
                    )
                    cute.arch.sync_warp()
                    if last:
                        self.signal(accmeta, accfull, acc, (kind, a, b, c))
                else:
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty.iterator + slot)
                if last:
                    uses += 1
                    acc = uses % 16
            else:
                mine = (fc2n & 1) == role
                release = Uint32(0)
                if a != current:
                    if current >= 0:
                        if mine:
                            release = shared_address(hempty.iterator + hbuffer)
                        elif lane == 0:
                            commit(hempty.iterator + hbuffer)
                    current = a
                    ordinal += 1
                    hbuffer = ordinal % self.hbuf
                    copied = Int32(0)
                    if cutlass.const_expr(role == 0):
                        if ordinal == 0:
                            self.stamp(self._ws, 15)
                if mine:
                    copy_scales = Uint32(0)
                    if copied == 0:
                        self.sync(hfull.iterator + hbuffer, ordinal // self.hbuf & 1, True)
                        copy_scales = Uint32(1)
                        copied = Int32(1)
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns + hcol
                    self.acquire(accempty, acc, uses)
                    stage(
                        (tmem + acc * 8, wd, hd),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (sfbc, hs, copy_scales),
                        (release, shared_address(empty.iterator + slot)),
                        shared_address(accfull.iterator + acc),
                        kind="fc2",
                    )
                    cute.arch.sync_warp()
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                else:
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty.iterator + slot)
                uses += 1
                acc = uses % 16
                fc2n += 1
            cute.arch.sync_warp()
            count += 1
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def walk_fc1(self, bars, descs, tmem, ranges):
        """The FC1 stages of `ranges` as `stream` issues them, consumed as
        `consume` does (same MMAs, scale copies, commits and published metadata):
        one accumulator per tile run, slot bytes the only per-stage wait. Returns
        the ring (slot, phase) and accumulator uses after them."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        stages, wsf = (self.stages, tmem + 128)
        xmask, uses = (Uint32(0), Int32(0))
        slot, phase = (Int32(0), Int32(0))
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            tile, ks = (self.tiles * ranges[group, 0] + lo // 14, lo % 14)
            s = lo
            while s < hi:
                end = s + 14 - ks
                if end > hi:
                    end = hi
                acc = uses % 16
                self.acquire(accempty, acc, uses)
                c = Int32(1) | Int32(2)
                for t in cutlass.range(s, end, unroll=1):
                    self.sync(full.iterator + slot, phase, True)
                    copy_scales = Uint32(0)
                    if xmask >> ks & 1 == 0:
                        self.sync(xready.iterator + ks, 0, True)
                        xmask |= Uint32(1) << ks
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if t == end - 1:
                        completion = shared_address(accfull.iterator + acc)
                    stage(
                        (tmem + acc * 8, a0 + slot * 2048, x0 + ks * 128),
                        (wsf + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + ks * 8, xsf0 + ks * 16, copy_scales),
                        (Uint32(t != s), shared_address(empty.iterator + slot)),
                        completion,
                        kind="fc1",
                    )
                    slot += 1
                    if slot == stages:
                        slot, phase = (Int32(0), phase ^ 1)
                    ks += 1
                if end - s > 1:
                    c = Int32(2)
                cute.arch.sync_warp()
                self.signal(accmeta, accfull, acc, (Int32(0), tile, ks - 1, c))
                uses += 1
                tile, ks, s = (tile + 1, Int32(0), end)
        return slot, phase, uses

    @cute.jit
    def consume16(self, sm, tmem, ranges):
        """`consume` for TP16 with claimed FC2 tiles: FC1 as `walk_fc1` (no slot metadata),
        then each FC2 slot's (1, unit, tile) up to the end marker, with `consume`'s MMAs,
        scale copies, commits and accumulator metadata (bit-identical outputs)."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        walk = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(walk, (a0, asf0, x0, xsf0), tmem, ranges)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ended = False
        while not ended:
            self.sync(full.iterator + slot, phase, True)
            kind, a, b = (meta[4 * slot], meta[4 * slot + 1], meta[4 * slot + 2])
            ended = kind == 2
            if not ended:
                copy_scales, release = (Uint32(0), Uint32(0))
                if a != current:
                    if current >= 0:
                        release = shared_address(hempty.iterator + hbuffer)
                    current = a
                    ordinal += 1
                    hbuffer = ordinal % self.hbuf
                    self.sync(hfull.iterator + hbuffer, ordinal // self.hbuf & 1, True)
                    copy_scales = Uint32(1)
                hd = h0 + hbuffer * (self.h_image_bytes // 16)
                hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                acc = uses % 16
                self.acquire(accempty, acc, uses)
                stage(
                    (tmem + acc * 8, a0 + slot * 2048, hd),
                    (tmem + 128 + slot * 8, asf0 + slot * 64),
                    (sfbc, hs, copy_scales),
                    (release, shared_address(empty.iterator + slot)),
                    shared_address(accfull.iterator + acc),
                    kind="fc2",
                )
                cute.arch.sync_warp()
                self.signal(accmeta, accfull, acc, (kind, a, b, Int32(0)))
                uses += 1
                slot += 1
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1

    def mma_views(self, sm):
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        return tuple(
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )

    @cute.jit
    def write_record(self, records, slot, words):
        for i in cutlass.range_constexpr(16):
            records[16 * slot + i] = Int32(words[i])

    @cute.jit
    def schedule_slots(self, sm, tmem):
        """SPLITMMA bookkeeping warp: walks the ring as `consume` does (TP16, claimed
        FC2), waits for each slot's bytes and every accumulator / x / hidden hand-off,
        writes the slot's resolved MMA operands into its record, arrives on
        prepared[slot] and publishes the accumulator metadata to the epilogue."""
        lane = thread()[2]
        stages = self.stages
        full, empty, accfull, accempty, hfull, hempty, xready = self.mma_views(sm)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        records = view(sm.iterator, self.off_misc + REC_OFF, Int32, 16 * stages)
        prepared = view(sm.iterator, self.off_misc + PREP_OFF, Uint64, stages)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        lo32 = lambda v: Uint32(v & Uint64(4294967295))
        hi32 = lambda v: Uint32(v >> 32)
        xmask, ended = (Uint32(0), False)
        slot, phase, uses, acc = (Int32(0), Int32(0), Int32(0), Int32(0))
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        while not ended:
            self.sync(full.iterator + slot, phase)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            adesc = a0 + slot * 2048
            wsd = asf0 + slot * 64
            if kind == 2:
                release = Uint32(0)
                if current >= 0:
                    release = shared_address(hempty.iterator + hbuffer)
                if lane == 0:
                    words = (Int32(2), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, release, 0, 0)
                    self.write_record(records, slot, words)
                    cute.arch.mbarrier_arrive(prepared.iterator + slot)
                cute.arch.sync_warp()
                for _ in cutlass.range(2, unroll=1):
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                    uses += 1
                    acc = uses % 16
                ended = True
            else:
                if kind == 0:
                    first, last = (c & 1 != 0, c & 2 != 0)
                    if first:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    bdesc = x0 + b * 128
                    xsd = xsf0 + b * 16
                    if lane == 0:
                        words = (
                            Int32(0), Uint32(tmem + acc * 8), lo32(adesc), hi32(adesc),
                            lo32(bdesc), hi32(bdesc), Uint32(tmem + 128 + slot * 8), lo32(wsd),
                            hi32(wsd), Uint32(tmem + 256 + b * 8), lo32(xsd), hi32(xsd),
                            copy_scales, Uint32(not first),
                            shared_address(empty.iterator + slot), completion,
                        )  # fmt: skip
                        self.write_record(records, slot, words)
                        cute.arch.mbarrier_arrive(prepared.iterator + slot)
                    cute.arch.sync_warp()
                    if last:
                        self.signal(accmeta, accfull, acc, (kind, a, b, c))
                        uses += 1
                        acc = uses % 16
                else:
                    copy_scales, release = (Uint32(0), Uint32(0))
                    if a != current:
                        if current >= 0:
                            release = shared_address(hempty.iterator + hbuffer)
                        current = a
                        ordinal += 1
                        hbuffer = ordinal % self.hbuf
                        self.sync(hfull.iterator + hbuffer, ordinal // self.hbuf & 1)
                        copy_scales = Uint32(1)
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    self.acquire(accempty, acc, uses)
                    if lane == 0:
                        words = (
                            Int32(1), Uint32(tmem + acc * 8), lo32(adesc), hi32(adesc),
                            lo32(hd), hi32(hd), Uint32(tmem + 128 + slot * 8), lo32(wsd),
                            hi32(wsd), Uint32(sfbc), lo32(hs), hi32(hs), copy_scales, release,
                            shared_address(empty.iterator + slot),
                            shared_address(accfull.iterator + acc),
                        )  # fmt: skip
                        self.write_record(records, slot, words)
                        cute.arch.mbarrier_arrive(prepared.iterator + slot)
                    cute.arch.sync_warp()
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                    uses += 1
                    acc = uses % 16
                slot += 1
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def issue_slots(self, sm, tmem):
        """SPLITMMA MMA warp: for each slot, wait for its record and issue its stage."""
        lane = thread()[2]
        stages = self.stages
        records = view(sm.iterator, self.off_misc + REC_OFF, Int32, 16 * stages)
        prepared = view(sm.iterator, self.off_misc + PREP_OFF, Uint64, stages)
        slot, phase, ended = (Int32(0), Int32(0), False)
        while not ended:
            self.sync(prepared.iterator + slot, phase, True)
            w = cute.make_rmem_tensor(16, Int32)
            for i in cutlass.range_constexpr(16):
                w[i] = records[16 * slot + i]
            u = lambda i: Uint32(w[i])
            d64 = lambda i: Uint64(Uint32(w[i])) | Uint64(Uint32(w[i + 1])) << 32
            kind = w[0]
            if kind == 2:
                if (lane == 0) & (u(13) != 0):
                    commit_asm(u(13))
                ended = True
            elif kind == 0:
                stage(
                    (u(1), d64(2), d64(4)), (u(6), d64(7)), (u(9), d64(10), u(12)),
                    (u(13), u(14)), u(15), kind="fc1",
                )
                cute.arch.sync_warp()
            else:
                stage(
                    (u(1), d64(2), d64(4)), (u(6), d64(7)), (u(9), d64(10), u(12)),
                    (u(13), u(14)), u(15), kind="fc2",
                )
                cute.arch.sync_warp()
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def consume_static(self, sm, tmem, ranges):
        """`consume` for the streamed B<=8 engine with TP8 FC2 pairs: the MMA warp
        walks `stream`'s FC1 runs (one accumulator per tile segment) and FC2 tile
        pairs from `ranges` and only waits for each slot's bytes. The MMAs, scale
        copies, commits and published accumulator metadata are `consume`'s, in the
        same order (bit-identical outputs). `dynamic`: the FC2 pairs are the ones the
        producer claimed, read from each pair's first slot up to the end marker; else
        the end marker slot is not read."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, 2, 2, 14))
        )
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        bars = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(bars, (a0, asf0, x0, xsf0), tmem, ranges)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)  # type: ignore[assignment]
        if cutlass.const_expr(self.dynamic):
            # The producer's claims: each pair's first slot carries (1, unit,
            # tile, 0), the end marker kind 2.
            meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
            ended = False
            while not ended:
                self.sync(full.iterator + slot, phase, True)
                kind = meta[4 * slot]
                unit, job = (meta[4 * slot + 1], meta[4 * slot + 2] // 2)
                ended = kind == 2
                if not ended:
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)
                    slot, phase, uses, current, ordinal, hbuffer = state
        else:
            for group in cutlass.range_constexpr(2):
                lo, hi = (ranges[group, 4], ranges[group, 5])
                unit, job = (lo // self.jobs, lo % self.jobs)
                for _ in cutlass.range(lo, hi, unroll=1):
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)
                    slot, phase, uses, current, ordinal, hbuffer = state
                    job += 1
                    if job == self.jobs:
                        unit, job = (unit + 1, Int32(0))
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1

    @cute.jit
    def consume_claimed(self, sm, tmem, first=None):
        """`consume` for the claimed list: the MMA warp reads each
        item's first slot metadata (FC1: tile, segment-close mask; FC2: unit, first
        tile or tile pair; end: kind 2) and walks the item's stages (`walk_tile`,
        `single_job` / `pair_job`) with no per-slot metadata: the MMAs, scale copies, commits and
        published accumulator metadata are `consume`'s, in the same order.
        ITEM_META acquires metadata through issued[slot], before the weight bytes.
        Each walker still acquires full[slot] before using those bytes."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, 2, 2, 14))
        )
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        walk = ((full, empty, accfull, accempty, xready, accmeta), (a0, asf0, x0, xsf0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)  # type: ignore[assignment]
        slot, phase, uses, xmask = (Int32(0), Int32(0), Int32(0), Uint32(0))
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        first_closes = Int32(0)
        if cutlass.const_expr(first is not None):  # FASTFIRST=3: (experts, distinct)
            first_closes = self.first_mask(sm, *first)
        early4: cutlass.Constexpr = first is not None and int(getattr(self, "fastfirst", 0)) == 4
        ended = False
        while not ended:
            if cutlass.const_expr(STAMP and STARTSTAMP):
                if uses == 0:
                    self.stamp(self._ws, 106)
            known = Int32(0)  # FASTFIRST=4: the first item is FC1 tile `cta` (mask `first_closes`), unwaited
            kind, a, b, c = (Int32(0), Int32(0), Int32(0), Int32(0))
            if cutlass.const_expr(early4):
                if (uses == 0) & (first_closes != 0):
                    known = Int32(1)
                    a, c = (thread()[3], first_closes)
            if known == 0:
                if cutlass.const_expr(self.pipe):
                    # Only metadata is acquired here. The walker keeps every
                    # data wait before stage(), including the item's first slot.
                    issued_bar = view(sm.iterator, self.off_misc + ISSUED_OFF, Uint64, stages)
                    self.sync(issued_bar.iterator + slot, phase, True)
                else:
                    self.sync(full.iterator + slot, phase, True)
                if cutlass.const_expr(STAMP):
                    if uses == 0:
                        self.stamp(self._ws, 6)
                kind, a = (meta[4 * slot], meta[4 * slot + 1])
                b, c = (meta[4 * slot + 2], meta[4 * slot + 3])
            ended = kind == 2
            if cutlass.const_expr(STAMP):
                if ended:
                    self.stamp(self._ws, 7)
            if kind == 0:
                state = (slot, phase, uses, xmask)
                if cutlass.const_expr(first is not None):
                    if c == 0:  # the first item, published before its mask was known
                        c = first_closes
                if cutlass.const_expr(self.pipe):
                    slot, phase, uses, xmask = self.walk_tile(*walk, tmem, state, a, c, Int32(1))
                elif cutlass.const_expr(early4):
                    slot, phase, uses, xmask = self.walk_tile(*walk, tmem, state, a, c, known)
                else:
                    slot, phase, uses, xmask = self.walk_tile(*walk, tmem, state, a, c)
            elif kind == 1:
                if cutlass.const_expr(self.paired):
                    hi = (b >> 1) + self.claimed
                    if hi > self.jobs:
                        hi = Int32(self.jobs)
                    for job in cutlass.range(b >> 1, hi, unroll=1):
                        state = (slot, phase, uses, current, ordinal, hbuffer)
                        state = self.pair_job(ctx, state, a, job, self.grouped)
                        slot, phase, uses, current, ordinal, hbuffer = state
                else:
                    hi = b + self.claimed
                    if hi > self.jobs:
                        hi = Int32(self.jobs)
                    for job in cutlass.range(b, hi, unroll=1):
                        state = (slot, phase, uses, current, ordinal, hbuffer)
                        if cutlass.const_expr(getattr(self, "meta_probe", 0) < 0):
                            if job == b:
                                self.probe_meta_deadline(sm, slot, 100)
                        probe_sm = sm if cutlass.const_expr(getattr(self, "meta_probe", 0)) else None
                        state = self.single_job(ctx, state, a, job, probe_sm)
                        slot, phase, uses, current, ordinal, hbuffer = state
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1

    @cute.jit
    def walk_tile(self, bars, descs, tmem, state, tile, closes, unwaited=None):
        """The MMA warp's 14 stages of claimed FC1 tile `tile` (its first slot's
        bytes already waited for unless `unwaited` is set): `consume`'s kind-0 handling with the stage
        flags `fc1_tile` derives from the segment-close mask `closes`, then an
        empty accumulator use after every segment short of the tile's end."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        slot, phase, uses, xmask = state
        stages, wsf = (self.stages, tmem + 128)
        acc = uses % 16
        late: cutlass.Constexpr = unwaited is not None  # FASTFIRST=4: the full wait right before the MMAs
        for ks in cutlass.range(14, unroll=1):
            if cutlass.const_expr(not late):
                if ks > 0:
                    w0 = self.wclock()
                    self.sync(full.iterator + slot, phase, True)
                    self.wait_add(85, self.wclock() - w0)
            if cutlass.const_expr(STAMP and not STAMPMIN):
                self.stamp(self._ws, 16)
            before = closes & ((Int32(1) << ks) - 1)
            close = closes >> ks & 1
            opens = Int32(ks == 0) | ((closes << 1) >> ks & 1)
            flags = opens | close << 1 | Int32(before == 0) << 2 | Int32(ks == 13) << 3
            if opens != 0:
                w1 = self.wclock()
                self.acquire(accempty, acc, uses)
                self.wait_add(86, self.wclock() - w1)
            xi, copy_scales = (slot, Uint32(0))
            if cutlass.const_expr(self.grouped):
                # The slot's own image (its cp.async completed full[slot]).
                cute.arch.fence_proxy("async.shared", space="cta")
                copy_scales = Uint32(1)
            else:
                xi = ks
                if xmask >> ks & 1 == 0:
                    w2 = self.wclock()
                    if cutlass.const_expr(STAMP and STARTSTAMP):
                        if ks == 0:
                            self.stamp(self._ws, 112)
                    self.sync(xready.iterator + ks, 0, True)
                    self.wait_add(87, self.wclock() - w2)
                    if cutlass.const_expr(STAMP and STARTSTAMP):
                        if ks == 0:
                            self.stamp(self._ws, 107)
                    xmask |= Uint32(1) << ks
                    copy_scales = Uint32(1)
            if cutlass.const_expr(late):
                if (ks > 0) | (unwaited != 0):
                    w0 = self.wclock()
                    self.sync(full.iterator + slot, phase, True)
                    self.wait_add(85, self.wclock() - w0)
                    if cutlass.const_expr(STAMP):
                        if uses == 0:
                            self.stamp(self._ws, 6)
            completion = Uint32(0)
            if close != 0:
                completion = shared_address(accfull.iterator + acc)
            stage(
                (tmem + acc * 8, a0 + slot * 2048, x0 + xi * 128),
                (wsf + slot * 8, asf0 + slot * 64),
                (tmem + 256 + xi * 8, xsf0 + xi * 16, copy_scales),
                (Uint32(opens == 0), shared_address(empty.iterator + slot)),
                completion,
                kind="fc1",
            )
            cute.arch.sync_warp()
            if close != 0:
                self.signal(accmeta, accfull, acc, (Int32(0), tile, ks, flags))
                uses += 1
                acc = uses % 16
                if ks < 13:  # empty use: the next segment reaches the same group
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (Int32(6), tile, ks, flags), 2)
                    uses += 1
                    acc = uses % 16
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, xmask

    @cute.jit
    def probe_meta_deadline(self, sm, slot, counter: cutlass.Constexpr):
        """Diagnostic: deadline was published before a 4,000-cycle producer delay.
        A negative probe samples before the data wait, then still computes safely."""
        meta = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        deadline = meta[4 * slot + 3]
        early = Int32(Int32(_gtime()) - deadline) < 0
        if thread()[2] == 0:
            dst = self._ws.iterator + self.ws_stamp + (Int64(thread()[3]) * 128 + counter) * 8
            _red64(dst, Int64(early))
            _red64(dst + 8, Int64(1))

    @cute.jit
    def single_job(self, ctx, state, unit, job, probe_sm=None):
        """Walk one TP16 FC2 tile with the same waits, MMAs and accumulator
        handoff as consume(), without loading redundant stage metadata.

        FC2_LATE (default 3): bit 1 moves the weight wait after setup, bit 2
        moves the hidden wait after descriptor setup and accumulator acquire.
        Every wait precedes stage(), the first operation using those operands.
        The item metadata was already acquired by consume_claimed()."""
        full, empty, accfull, accempty, hfull, hempty, accmeta = ctx[:7]
        a0, asf0, h0, hsf0, tmem = ctx[7:]
        slot, phase, uses, current, ordinal, hbuffer = state
        stages, wsf = (self.stages, tmem + 128)
        late: cutlass.Constexpr = int(getattr(self, "fc2_late", 0))
        if cutlass.const_expr(not (late & 1)):
            w0 = self.wclock()
            self.sync(full.iterator + slot, phase, True)
            self.wait_add(80, self.wclock() - w0)
            self.wait_add(83, Int64(1))
        copy_scales, release = (Uint32(0), Uint32(0))
        if unit != current:
            if current >= 0:
                release = shared_address(hempty.iterator + hbuffer)
            current = unit
            ordinal += 1
            hbuffer = ordinal & 1
            if cutlass.const_expr(STAMP):
                if ordinal == 0:
                    self.stamp(self._ws, 15)
            if cutlass.const_expr(not (late & 2)):
                w1 = self.wclock()
                self.sync(hfull.iterator + hbuffer, ordinal >> 1 & 1, True)
                self.wait_add(81, self.wclock() - w1)
                self.wait_add(84, Int64(1))
                if cutlass.const_expr(STAMP):
                    if ordinal == 0:
                        self.stamp(self._ws, 18)
            copy_scales = Uint32(1)
        hd = h0 + hbuffer * (self.h_image_bytes // 16)
        hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
        sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
        acc = uses % 16
        w2 = self.wclock()
        self.acquire(accempty, acc, uses)
        self.wait_add(82, self.wclock() - w2)
        if cutlass.const_expr(late & 2):
            if copy_scales != 0:
                w1 = self.wclock()
                self.sync(hfull.iterator + hbuffer, ordinal >> 1 & 1, True)
                self.wait_add(81, self.wclock() - w1)
                self.wait_add(84, Int64(1))
                if cutlass.const_expr(STAMP):
                    if ordinal == 0:
                        self.stamp(self._ws, 18)
        if cutlass.const_expr(late & 1):
            w0 = self.wclock()
            self.sync(full.iterator + slot, phase, True)
            self.wait_add(80, self.wclock() - w0)
            self.wait_add(83, Int64(1))
        if cutlass.const_expr(probe_sm is not None):
            self.probe_meta_deadline(probe_sm, slot, 102)
        stage(
            (tmem + acc * 8, a0 + slot * 2048, hd),
            (wsf + slot * 8, asf0 + slot * 64),
            (sfbc, hs, copy_scales),
            (release, shared_address(empty.iterator + slot)),
            shared_address(accfull.iterator + acc),
            kind="fc2",
        )
        cute.arch.sync_warp()
        self.signal(accmeta, accfull, acc, (Int32(1), unit, job, Int32(0)))
        uses += 1
        slot += 1
        if slot == stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, current, ordinal, hbuffer

    @cute.jit
    def pair_job(self, ctx, state, unit, job, tagged=False):
        """The MMA warp's three stages of FC2 tile pair `job` of `unit` (chunks
        0-1 of tiles 2 job and 2 job + 1, then chunk 2 of both); returns the state
        (slot, phase, accumulator uses, current unit, hidden ordinal, buffer).
        `tagged`: the published metadata carries the hidden ordinal."""
        full, empty, accfull, accempty, hfull, hempty, accmeta = ctx[:7]
        a0, asf0, h0, hsf0, tmem = ctx[7:]
        slot, phase, uses, current, ordinal, hbuffer = state
        stages, wsf = (self.stages, tmem + 128)
        copy_scales, release = (Uint32(0), Uint32(0))
        if unit != current:
            if current >= 0:
                release = shared_address(hempty.iterator + hbuffer)
            current = unit
            ordinal += 1
            hbuffer = ordinal & 1
            self.sync(hfull.iterator + hbuffer, ordinal >> 1 & 1, True)
            copy_scales = Uint32(1)
        hd = h0 + hbuffer * (self.h_image_bytes // 16)
        hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
        sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
        for t in cutlass.range_constexpr(2):  # chunks 0-1 of tile 2 job + t
            self.acquire(accempty, (uses + t) % 16, uses + t)
            self.sync(full.iterator + slot, phase, True)
            stage(
                (tmem + (uses + t) % 16 * 8, a0 + slot * 2048, hd),
                (wsf + slot * 8, asf0 + slot * 64),
                (sfbc, hs, copy_scales if t == 0 else Uint32(0)),
                (
                    release if t == 0 else Uint32(0),
                    shared_address(empty.iterator + slot),
                ),
                0,
                kind="fc2a",
            )
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)
        self.sync(full.iterator + slot, phase, True)
        released = shared_address(empty.iterator + slot)
        for t in cutlass.range_constexpr(2):  # chunk 2 of both tiles
            acc = (uses + t) % 16
            stage(
                (tmem + acc * 8, a0 + slot * 2048 + 1024 * t, hd + 128),
                (wsf + slot * 8 + 4 * t, asf0 + slot * 64 + 32 * t),
                (sfbc + 8, 0, 0),
                (0, released),
                shared_address(accfull.iterator + acc),
                kind="fc2b" if t else "fc2p",
            )
            cute.arch.sync_warp()
            tag = ordinal if tagged else 0
            self.signal(accmeta, accfull, acc, (Int32(1), unit, 2 * job + t, tag))
            cute.arch.sync_warp()
        uses += 2
        slot += 1
        if slot == stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, current, ordinal, hbuffer

    @cute.jit
    def partials(self, workspace, values, tile, ranges, batch):
        """Publish non-owner fragments, or reduce the owner's remaining pieces."""
        ws, live = (workspace.iterator, 8 if self.grouped else batch)
        _, warp, lane, cta = thread()
        row = 32 * (warp & 3) + lane
        group = Int32(tile >= self.tiles * ranges[1, 0])
        start = (tile - self.tiles * ranges[group, 0]) * 14
        owner = start >= ranges[group, 2]
        if not owner:
            offset = self.ws_partial + ((Int64(group) * 160 + cta) * 1024 + row) * 4
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    store_words(ws + offset + t * 512, (float_bits(values[t]),))
        else:
            peer, size = (cta + 1, ranges[group, 1])
            while (peer < self.grid) & (peer * size // self.grid < start + 14):
                if (peer + 1) * size // self.grid != peer * size // self.grid:
                    source = ws + self.ws_partial
                    source += ((Int64(group) * 160 + peer) * 1024 + row) * 4
                    words = cute.make_rmem_tensor(self.width, Uint32)
                    ready = False
                    while not ready:
                        bad = False
                        for t in cutlass.range_constexpr(self.width):
                            words[t] = Uint32(0)
                            if t < live:
                                words[t] = load_volatile(source + t * 512)[0]
                                bad |= words[t] == Uint32(4294967295)
                        ready = cute.arch.vote_all_sync(not bad)
                    for t in cutlass.range_constexpr(self.width):
                        if t < live:
                            values[t] += bits_float(words[t])
                            store_words(source + t * 512, (Uint32(4294967295),))
                peer += 1
        return owner

    @cute.jit
    def store_hidden(self, sm, workspace, values, tile, parity, scalars):
        _, warp, lane, _ = thread()
        ew, eg = (warp & 3, (warp - 4) // 4)
        expert, chunk = (tile // self.tiles, tile % self.tiles)
        up = lane & 8 == 0
        h, maxima = (cute.make_rmem_tensor(self.width, Float32) for _ in range(2))
        shared_max = view(sm.iterator, self.off_misc + 884, Float32, 64)
        for t in cutlass.range_constexpr(self.width):
            gate = cute.arch.shuffle_sync_bfly(values[t], 8)
            h[t] = situ(gate, values[t], *scalars) if up else Float32(0)
            maxima[t] = abs(h[t])
        for t in cutlass.range_constexpr(self.width):
            for off in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(maxima[t], 1 << off)
                maxima[t] = cute.arch.fmax(maxima[t], other)
            if lane == 0:
                shared_max[(eg * 4 + ew) * 8 + t] = maxima[t]
        group_barrier(eg)
        stage_base, scale_token = (self.off_misc + 3200 + (eg * 4 + ew) * 128, Int32(0))
        for t in cutlass.range_constexpr(self.width):
            peer = shared_max[(eg * 4 + (ew ^ 1)) * 8 + t]
            scale = mx_exponent(cute.arch.fmax(maxima[t], peer))
            if lane == t:
                scale_token = scale
            if up:
                bits = fp8_bits(h[t] * mx_rescale(scale))
                sm[stage_base + t * 16 + 2 * (lane % 8) + lane // 16] = bits
        cute.arch.sync_warp()
        if lane < 8:
            kc, data = (4 * chunk + ew, (Uint32(0), Uint32(0), Uint32(0), Uint32(0)))
            if lane < self.width:
                data = smem_words(sm.iterator + stage_base + lane * 16)
            image = self.image(workspace, parity, expert)
            store_words(image + swizzled(kc, lane), data)
            if ew & 1 == 0:
                byte = view(image, 0, Uint8, self.h_compact_bytes)
                value = Uint8(scale_token)
                byte[self.h_image_bytes + lane * 16 + 2 * chunk + ew // 2] = value
        group_barrier(eg)

    @cute.jit
    def segment(self, sm, workspace, values, tile_sum, tile, c, batch, parity, scalars):
        """`claimed`: one FC1 K segment of `tile` (flags `c`, bit 2 the tile's first
        segment, bit 3 its last) into the tile's running sum, in segment order: the
        same FP32 adds as the static owner's `partials` (live token columns only);
        the last segment stores the hidden."""
        live = 8 if self.grouped else batch
        if c & 4 != 0:
            for t in cutlass.range_constexpr(self.width):
                tile_sum[t] = values[t]
        else:
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    tile_sum[t] += values[t]
        if c & 8 != 0:
            self.store_hidden(sm, workspace, tile_sum, tile, parity, scalars)

    def pair(self, t, slot):
        """Expanded row of unit row `t`: its pair (grouped), or token t's `slot`."""
        return Int64(slot) if self.grouped else Int64(t) * 16 + slot

    @cute.jit
    def fc2(self, sm, workspace, output, values, unit, tile, ranges, ordinal=None, quad=None):
        """Rows of `unit`: slots of tokens 0..7, or grouped pair indices (`ordinal`:
        the claimed engine's ring entry)."""
        _, warp, lane, _ = thread()
        lite: cutlass.Constexpr = FC2LITE and self.publish_on and not self.grouped and ordinal is None
        if cutlass.const_expr(lite):
            slot_words = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
            packed = (slot_words[2 * unit], slot_words[2 * unit + 1])
            quadrant = warp & 3 if quad is None else quad
            # Staged word 4 p + j of this warp's 16 comes from lane 2 p + (j >> 1) + 16 (j & 1) (see below).
            index = 4 * ((lane & 7) >> 1) + (lane & 1) * 2 + (lane >> 4)
            base = workspace.iterator + self.ws_stage + (Int64(tile) * 64 + quadrant * 16 + index) * 4
            for t in cutlass.range_constexpr(self.width):
                byte = packed[t // 4] >> (8 * (t % 4)) & Uint32(255)
                if byte < Uint32(128):  # the token's slot (>= 0) of this unit
                    partner = cute.arch.shuffle_sync_down(values[t], 8)
                    staged = pack_pair(values[t], partner, policy="stage")
                    if lane & 8 == 0:
                        store_words(base + (Int64(t) * 16 + Int64(byte)) * 7168, (staged,))
        # The T8 claimed scheduler has the same per-unit slot table as dyn16.
        fast: cutlass.Constexpr = (FC2FAST and (self.dyn16 or getattr(self, "claimed_epilogue", 0) & 1)
                                   and self.publish_on and not self.grouped and ordinal is None
                                   and not lite and self.width == 8)
        if cutlass.const_expr(fast):
            f_w0, f_w1, f_present = self.fc2_slotmeta(sm, unit)
            f_q = lane & 3
            f_column = tile * 64 + (warp & 3 if quad is None else quad) * 16 + 4 * f_q
            while f_present != Uint32(0):
                f_t = _ctz(f_present)
                f_present &= f_present - Uint32(1)
                if cutlass.const_expr(getattr(self, "epi_pick", 0)):
                    f_value = _pick8_tree(f_t, *(values[k] for k in range(8)))
                else:
                    f_value = _pick8(f_t, *(values[k] for k in range(8)))
                f_byte = (f_w1 if f_t >= Uint32(4) else f_w0) >> ((f_t & Uint32(3)) * Uint32(8)) & Uint32(255)
                f_other = cute.arch.shuffle_sync_down(f_value, 8)
                f_word = pack_pair(f_value, f_other, policy="stage")
                f_words = [shuffle(f_word, f_s + 2 * f_q) for f_s in (0, 16, 1, 17)]
                f_row = (Int64(f_t) * 16 + Int64(f_byte)) * 1792 + f_column
                if lane < 4:
                    store_words(workspace.iterator + self.ws_stage + f_row * 4, f_words)
        if cutlass.const_expr(not lite and not fast):
            if cutlass.const_expr(ordinal is not None):
                slots = view(sm.iterator, self.at_ring, Int16, 128)
                unit = ordinal & 15
            elif cutlass.const_expr(self.grouped):
                slots = self.tables(sm)[1]
                unit = self.local(ranges, unit, 1, Int32(unit >= ranges[1, 0]))
            else:
                slots = view(sm.iterator, self.off_misc + 2176, Int8, 1024)
            for t in cutlass.range_constexpr(self.width):
                slot = Int32(slots[unit * 8 + t])
                if slot >= 0:
                    other = cute.arch.shuffle_sync_down(values[t], 8)
                    if cutlass.const_expr(self.publish_on):
                        # Stage row [token, slot]: lane q < 4 stores this warp's 8q..8q+7.
                        word, q = pack_pair(values[t], other, policy="stage"), lane & 3
                        words = [shuffle(word, s + 2 * q) for s in (0, 16, 1, 17)]
                        row = self.pair(t, slot) * 1792 + tile * 64 + (warp & 3 if quad is None else quad) * 16
                        stage = workspace.iterator + self.ws_stage + (row + 4 * q) * 4
                        if lane < 4:
                            store_words(stage, words)
                    elif lane & 8 == 0:
                        column = tile * 128 + (warp & 3 if quad is None else quad) * 32 + 4 * (lane % 8) + lane // 8
                        dst = output.iterator + self.pair(t, slot) * 3584 + column
                        store_words(dst, (bf16x2(values[t], other),))

    @cute.jit
    def fc2_slotmeta(self, sm, unit):
        slots = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
        w0, w1 = (slots[2 * unit], slots[2 * unit + 1])
        present = Uint32(0)
        if cutlass.const_expr(getattr(self, "epi_mask", 0)):
            present = _slot_mask(w0, w1)
        else:
            for k in cutlass.range_constexpr(8):
                src = w0 if k < 4 else w1
                present |= ((src >> (8 * (k % 4) + 7) & Uint32(1)) ^ Uint32(1)) << k
        return w0, w1, present

    @cute.jit
    def finalize(self, workspace, weights, batch, box, prefetched=None):
        """Each epilogue warp polls (and re-arms) the 16 staged rows of its 64-column
        lines and multicasts their weighted sum into latent slot (parity, rank) of the
        [3, TP, STEP_CAP, 3584] mailbox (two-shot: pushes every 8 columns to their
        owner); lines stride over every CTA's epilogue warps."""
        _, warp, lane, cta = thread()
        first_line = cta * 8 + warp - 4
        if cutlass.const_expr(FINALIZE_SPREAD and self.dyn16):
            first_line = (warp - 4) * self.grid + cta
        for line in range(first_line, batch * 56, self.grid * 8):
            token, column = line // 56, line % 56 * 64
            source = workspace.iterator + self.ws_stage
            source += (Int64(token) * 16 * 1792 + column // 2 + lane) * 4
            words = cute.make_rmem_tensor(16, Uint32)
            direct: cutlass.Constexpr = BF16_FINALIZE and self.dyn16
            gain_bits = view(weights.iterator, 0, Uint16, self.capacity * 16)
            gains = prefetched
            if cutlass.const_expr(prefetched is None):
                gains = cute.make_rmem_tensor(16, Uint32 if direct else Float32)
                if cutlass.const_expr(self.hoist):  # routing weights read before the poll, not after
                    for slot in cutlass.range_constexpr(16):
                        if cutlass.const_expr(direct):
                            gains[slot] = Uint32(gain_bits[token * 16 + slot])
                        else:
                            gains[slot] = Float32(weights[token * 16 + slot])
            ready = False
            tail_slot = 64 + 6 * (warp - 4)
            rounds = Int32(0)
            if cutlass.const_expr(STAMP and TAILSTAMP):
                self.stamp(workspace, tail_slot + 1)
            if cutlass.const_expr(POLL2 > 0):
                other = cute.make_rmem_tensor(16, Uint32)
                for slot in cutlass.range_constexpr(16):
                    words[slot] = load_volatile(source + slot * 7168)[0]
                _sleep(POLL2)
                for slot in cutlass.range_constexpr(16):
                    other[slot] = load_volatile(source + slot * 7168)[0]
                from_other = Int32(0)
                while not ready:
                    bad = False
                    for slot in cutlass.range_constexpr(16):
                        bad |= words[slot] == Uint32(4294967295)
                    ready = cute.arch.vote_all_sync(not bad)
                    if not ready:
                        for slot in cutlass.range_constexpr(16):
                            words[slot] = load_volatile(source + slot * 7168)[0]
                        bad = False
                        for slot in cutlass.range_constexpr(16):
                            bad |= other[slot] == Uint32(4294967295)
                        ready = cute.arch.vote_all_sync(not bad)
                        if ready:
                            from_other = Int32(1)
                        else:
                            for slot in cutlass.range_constexpr(16):
                                other[slot] = load_volatile(source + slot * 7168)[0]
                if from_other == 1:
                    for slot in cutlass.range_constexpr(16):
                        words[slot] = other[slot]
            if cutlass.const_expr(FIN_NARROW and POLL2 == 0):
                # Bit s of `done`: all 32 words of slot s are published (warp-uniform); only the others reload.
                done = Uint32(0)
                words.fill(Uint32(0))
                while done != Uint32(65535):
                    for slot in cutlass.range_constexpr(16):  # predicated loads: no branch between them
                        words[slot] = _poll_word(source + slot * 7168, (done >> slot) & Uint32(1), words[slot])
                    mask = Uint32(0)
                    for slot in cutlass.range_constexpr(16):
                        mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
                    done = _redux_and(mask)
                    if cutlass.const_expr(STAMP and TAILSTAMP):
                        rounds += 1
                ready = True
            while not ready:
                bad = False
                for slot in cutlass.range_constexpr(16):
                    words[slot] = load_volatile(source + slot * 7168)[0]
                    bad |= words[slot] == Uint32(4294967295)
                ready = cute.arch.vote_all_sync(not bad)
                if cutlass.const_expr(STAMP and TAILSTAMP):
                    rounds += 1
            if cutlass.const_expr(STAMP and TAILSTAMP):
                self.stamp(workspace, tail_slot + 2)
            low, high = Float32(0), Float32(0)
            for slot in cutlass.range_constexpr(16):
                if cutlass.const_expr(not FIN_PUBFIRST):
                    store_words(source + slot * 7168, (Uint32(4294967295),))
                weight = gains[slot]
                if cutlass.const_expr(not self.hoist and prefetched is None):
                    if cutlass.const_expr(direct):
                        weight = Uint32(gain_bits[token * 16 + slot])
                    else:
                        weight = Float32(weights[token * 16 + slot])
                if cutlass.const_expr(direct):
                    if cutlass.const_expr(prefetched is not None):
                        weight = float_bits(weight) >> 16
                    low, high = _weighted_bf16_pair(words[slot], weight, low, high)
                else:
                    low = fma(bf16(words[slot]), weight, low)
                    high = fma(bf16(words[slot], True), weight, high)
            word = pack_pair(low, high, policy="latent")
            packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
            if lane < 8:
                if cutlass.const_expr(self.publish == "twoshot"):
                    push(*box, token, column + 8 * lane, packed)
                else:
                    mc, parity, rank = box
                    offset = (parity * self.tp + rank) * STEP_CAP + token
                    offset = offset * 3584 + column
                    offset += 8 * lane
                    multicast_words(mc + Int64(offset) * 2, packed)
            if cutlass.const_expr(FIN_PUBFIRST):
                line_base = workspace.iterator + self.ws_stage  # word 0 of slot 0 of this line
                line_base += (Int64(token) * 16 * 1792 + column // 2) * 4
                for i in cutlass.range_constexpr(4):
                    rearm = line_base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16  # slot rows 7168 B apart
                    store_words(rearm, (Uint32(4294967295),) * 4)
            if cutlass.const_expr(STAMP and TAILSTAMP):
                self.stamp(workspace, tail_slot + 3)
                self.stamp_value(workspace, tail_slot + 4, Int64(rounds))
                self.stamp_value(workspace, tail_slot + 5, Int64(line))

    @cute.jit
    def final_line(self, workspace, weights, line, box, sleep_ns: cutlass.Constexpr = 0):
        """FIN3 / FINCLAIM: `finalize` of one line by the calling warp. The first round loads the 16 staged
        words, later rounds only the slots not yet published (predicated loads, `sleep_ns` apart); the line
        is multicast, then re-armed (4 x 16-byte stores)."""
        lane = thread()[2]
        token, column = line // 56, line % 56 * 64
        base = workspace.iterator + self.ws_stage + (Int64(token) * 16 * 1792 + column // 2) * 4
        source = base + lane * 4
        # The token's 16 BF16 routing weights as two 16-byte loads (16 scalar loads cost ~13 ns of issue each
        # ahead of the first poll round); BF16 -> FP32 is the exact 16-bit shift.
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
        rounds = Int32(0)
        while done != Uint32(65535):
            for slot in cutlass.range_constexpr(16):
                words[slot] = _poll_word(source + slot * 7168, (done >> slot) & Uint32(1), words[slot])
            mask = Uint32(0)
            for slot in cutlass.range_constexpr(16):
                mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
            done = _redux_and(mask)
            if cutlass.const_expr(sleep_ns > 0):
                if done != Uint32(65535):
                    _sleep(sleep_ns)
            if cutlass.const_expr(STAMP and TAILSTAMP):
                rounds += 1
        if cutlass.const_expr(STAMP and TAILSTAMP):
            tail_slot = 64 + 6 * (thread()[1] - 4)
            self.stamp(workspace, tail_slot + 2)
            self.stamp_value(workspace, tail_slot + 4, Int64(rounds))
        low, high = Float32(0), Float32(0)
        for slot in cutlass.range_constexpr(16):
            low = fma(bf16(words[slot]), gains[slot], low)
            high = fma(bf16(words[slot], True), gains[slot], high)
        word = pack_pair(low, high, policy="latent")
        packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
        if lane < 8:
            mc, parity, rank = box
            offset = (parity * self.tp + rank) * STEP_CAP + token
            offset = offset * 3584 + column + 8 * lane
            multicast_words(mc + Int64(offset) * 2, packed)
        for i in cutlass.range_constexpr(4):
            rearm = base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16  # slot rows 7168 B apart
            store_words(rearm, (Uint32(4294967295),) * 4)

    @cute.jit
    def finalize3(self, workspace, weights, batch, box):
        """FIN3 (warp 3): lines cta, cta + grid, ... (rejected: one warp per CTA is too slow at the end)."""
        cta = thread()[3]
        for line in range(cta, batch * 56, self.grid):
            self.final_line(workspace, weights, line, box, FIN3_SLEEP)
        if cutlass.const_expr(STAMP and TAILSTAMP):
            self.stamp(workspace, 126)

    @cute.jit
    def finalize_claimed(self, workspace, weights, batch, box):
        """FINCLAIM: this warp's claim of a final line. Epilogue warp w = warp - 4 claims from counter w
        (ws_steal + 128 w: one 128 B line each, -1 between calls; the grid's last claimer of a counter re-arms
        it), so each counter takes `grid` claims per call; claim k of counter w is line 8 (55 - k) + w (the
        late tokens' lines go to the earliest-finishing warps)."""
        _, warp, lane, _ = thread()
        counter = workspace.iterator + self.ws_steal + (warp - 4) * 128
        got = claim_if(counter, lane)
        k = Int32(shuffle(got, 0)) + 1  # the counter is -1 between calls
        if (k == self.grid - 1) & (lane == 0):  # the grid's last claim of this counter: re-arm it
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        line = (batch * 7 - 1 - k) * 8 + warp - 4
        if cutlass.const_expr(STAMP and TAILSTAMP):
            self.stamp(workspace, 64 + 6 * (warp - 4) + 1)
        if k < batch * 7:
            self.final_line(workspace, weights, line, box)
            if cutlass.const_expr(STAMP and TAILSTAMP):
                warp = thread()[1]
                tail_slot = 64 + 6 * (warp - 4)
                self.stamp(workspace, tail_slot + 3)
                self.stamp_value(workspace, tail_slot + 5, Int64(line))

    @cute.jit
    def epilogue(self, sm, workspace, output, tmem, ranges, batch, parity, scalars, ahead=None):
        _, warp, lane, cta = thread()
        ew, eg = (warp & 3, (warp - 4) // 4)
        gains = None
        if cutlass.const_expr(self.publish_on and self.early_weights):
            gains = cute.make_rmem_tensor(16, Float32)
            gains.fill(0)
            line = cta * 8 + warp - 4
            if cutlass.const_expr(FINALIZE_SPREAD and self.dyn16):
                line = (warp - 4) * self.grid + cta
            if line < batch * 56:
                for slot in cutlass.range_constexpr(16):
                    gains[slot] = Float32(output[(line // 56) * 16 + slot])
        full = view(sm.iterator, self.off_misc + self.bar_accfull, Uint64, 16)
        empty = view(sm.iterator, self.off_misc + self.bar_accempty, Uint64, 16)
        meta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        acc, phase, ended = (eg, Int32(0), False)
        tile_sum = None
        if cutlass.const_expr(self.claimed):  # an FC1 tile's sum over its segments
            tile_sum = cute.make_rmem_tensor(self.width, Float32)
        first_acc = Int32(1)
        xq: cutlass.Constexpr = XQ and self.tp == 16 and self.capacity <= 8 and not self.grouped and not self.claimed
        handed = Int32(0)  # XQ: FC2 accumulators handed from the quadrant-1 warp to the quadrant-3 warp
        xbase = shared_address(sm.iterator + self.off_xq) + Uint32(eg * 2048 + lane * 16)
        while not ended:
            self.sync(full.iterator + acc, phase, True)
            if (first_acc == 1) & (warp == 4):
                self.stamp(workspace, 8)
            first_acc = Int32(0)
            kind, a, b = (meta[4 * acc], meta[4 * acc + 1], meta[4 * acc + 2])
            if cutlass.const_expr(self.claimed):
                c = meta[4 * acc + 3]
            if kind == 2:
                ended = True
            else:
                if cutlass.const_expr(STAMP and TAILSTAMP):
                    self.stamp(workspace, 112 + 2 * (warp - 4))
                raw = load_tmem(tmem + (Uint32(32 * ew) << 16) + acc * 8, 8)
                values = cute.make_rmem_tensor(self.width, Float32)
                for t in cutlass.range_constexpr(self.width):
                    values[t] = raw[t]
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty.iterator + acc)
                acc += 2
                if acc >= 16:
                    acc -= 16
                    phase ^= 1
                if cutlass.const_expr(self.claimed):
                    if kind == 0:
                        work = (tile_sum, a, c, batch, parity, scalars[:4])
                        self.segment(sm, workspace, values, *work)
                    elif kind == 1:  # 6: an empty use between a tile's segments
                        ordinal = c if self.grouped else None
                        self.fc2(sm, workspace, output, values, a, b, ranges, ordinal)
                elif kind == 0:
                    if self.partials(workspace, values, a, ranges, batch):
                        self.store_hidden(sm, workspace, values, a, parity, scalars[:4])
                    if warp == 4:
                        self.stamp(workspace, 9)
                elif cutlass.const_expr(xq):
                    par = handed & 1
                    buf = xbase + par * 1024
                    if ew == 1:  # hand the raw rows to the quadrant-3 warp (named barriers 8-11 full, 12-15 free)
                        if handed >= 2:
                            _bar_sync(12 + eg * 2 + par, 64)
                        _sts4(buf, *(float_bits(values[t]) for t in range(4)))
                        _sts4(buf + 512, *(float_bits(values[t]) for t in range(4, 8)))
                        _bar_arrive(8 + eg * 2 + par, 64)
                    else:
                        self.fc2(sm, workspace, output, values, a, b, ranges)
                        if ew == 3:
                            _bar_sync(8 + eg * 2 + par, 64)
                            lo, hi = (_lds4(buf), _lds4(buf + 512))
                            _bar_arrive(12 + eg * 2 + par, 64)
                            moved = cute.make_rmem_tensor(8, Float32)
                            for t in cutlass.range_constexpr(4):
                                moved[t] = bits_float(lo[t])
                                moved[t + 4] = bits_float(hi[t])
                            self.fc2(sm, workspace, output, moved, a, b, ranges, None, 1)
                    handed += 1
                else:
                    self.fc2(sm, workspace, output, values, a, b, ranges)
                    if cutlass.const_expr(STAMP and TAILSTAMP):
                        self.stamp(workspace, 113 + 2 * (warp - 4))
                    if cutlass.const_expr(EPI_SPIN[1] > 0):
                        if (warp & 3) == EPI_SPIN[0]:
                            s0, s1, s2, s3 = (values[0], values[1], values[2], values[3])
                            for _ in cutlass.range(EPI_SPIN[1], unroll=4):
                                s0 = fma(s0, Float32(1.0000001), Float32(1e-30))
                                s1 = fma(s1, Float32(1.0000001), Float32(1e-30))
                                s2 = fma(s2, Float32(1.0000001), Float32(1e-30))
                                s3 = fma(s3, Float32(1.0000001), Float32(1e-30))
                            if s0 + s1 + s2 + s3 == Float32(1.2345e30):
                                self.stamp_value(workspace, 127, Int64(1))
                                _store64(workspace.iterator + self.ws_stamp, Uint64(1))
        if cutlass.const_expr(self.exit_early()):
            fence_tmem(before=True)
            _bar_arrive(6, 320)  # this warp's TMEM reads are done (warp 3 frees TMEM)
        if warp == 4:
            self.stamp(workspace, 10)
        if cutlass.const_expr(STAMP and TAILSTAMP):
            self.stamp(workspace, 64 + 6 * (warp - 4))
        if cutlass.const_expr(TAILTOUCH and ahead is not None and self.publish_on and self.dyn16):
            finals = (batch * 56 + 7) // 8  # CTAs with finalize lines
            if cta >= finals:
                ctas = self.grid - finals
                worker = lane * (ctas * 8) + (cta - finals) * 8 + warp - 4
                dummy = shared_address(sm.iterator + self.off_dummy)
                self.touch_share(ahead, PREFETCH_ROWS, dummy, worker, ctas * 256)
        claimed_lines: cutlass.Constexpr = (FINCLAIM and (self.dyn16 or getattr(self, "claimed_epilogue", 0) & 2)
                                           and not FIN3 and STEAL16 == 0)  # ws_steal: counters
        split: cutlass.Constexpr = getattr(self, "splitfin", SPLITFIN) and self.dyn16
        if cutlass.const_expr(self.publish_on and claimed_lines and not split):
            self.finalize_claimed(workspace, output, batch, scalars[4:])
        if cutlass.const_expr(self.publish_on and not claimed_lines and not (FIN3 and self.dyn16) and not split):
            self.finalize(workspace, output, batch, scalars[4:], gains)
        if cutlass.const_expr(xq):
            if ew == 1:  # match the quadrant-3 warp's last frees (clean named-barrier state at exit)
                if handed >= 2:
                    _bar_sync(12 + eg * 2 + (handed & 1), 64)
                if handed >= 1:
                    _bar_sync(12 + eg * 2 + (handed - 1 & 1), 64)
        if warp == 4:
            self.stamp(workspace, 11)
        if warp == 11:
            self.stamp(workspace, 17)

    def start_knob(self, bit):
        """STARTPATH (claimed T8, not grouped) bits. 512 (default, turn 8): load and quantize one round at a time.
        256 (turn 7): warps 2-11 load only x round 0 (stages
        0-4) right after route; rounds 1-2 (stages 5-13) load once round 0 is quantized. All of x at once is 57 KB of
        hot-line L2 reads per SM (7.9 MB machine-wide) exactly when the first weight stages are issued, and costs
        ~0.45 us of span; the later stages' x is needed only ~1.5 us after the first stage lands. Timing
        diagnostics, WRONG results: 64 = no x loads (x quantized as zeros); 128 = only round 0 is ever loaded."""
        return self.claimed and not self.grouped and bool(int(getattr(self, "startpath", 0)) & bit)

    def fast_start(self, mode=0):
        """FASTFIRST (claimed T8, not grouped): 1 = `fast_first` (warp 0 alone, before `route`); 2 = warp 0
        requests its first item's early stages right after `route`, ahead of the partition, the PDL trigger
        and `stream_claimed`'s preamble (`early_after_route`). `mode` 0: either."""
        value = int(getattr(self, "fastfirst", 0)) if self.claimed and not self.grouped else 0
        if mode == 3:  # FASTFIRST=4 is 3 plus the MMA warp's early first-stage prologue (`walk_tile`)
            return value in (3, 4)
        return value != 0 if mode == 0 else value == mode

    def exit_early(self):
        """EARLY_EXIT (claimed T8, walked): TMEM is freed by warp 3 once the MMA warp and the epilogue warps are done
        with it (named barrier 6, 320 threads), before the finalize; then every warp exits on its own (no CTA-wide
        teardown barrier behind the last finalize line)."""
        return (self.claimed and not self.grouped and self.walked and not self.atmem and not self.two
                and bool(getattr(self, "early_exit", 0)))

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 512 if self.atmem else 384, cluster=1)

    @cute.jit
    def initialize(self, sm, maps, batch):
        tid, _, _ = cute.arch.thread_idx()
        barriers = view(sm.iterator, self.off_misc, Uint64, 65)
        tmem_base = view(sm.iterator, self.off_misc + 856, Uint32, 1)
        if tid == 0:
            receive = range(528, 533) if self.capacity == 4 else ()
            for i in (*range(65), *receive):
                acc = 2 * self.stages
                count = 1 if not acc <= i < acc + 32 else 2 if i < acc + 16 else 4
                count = batch * 8 if acc + 36 <= i < acc + 50 else count
                if self.grouped and i < self.stages:
                    count = 33
                if self.two and (self.stages <= i < acc or acc + 34 <= i < acc + 36):
                    count = 2  # empty: issuing warp's commit + the other MMA warp; hempty: both warps' commits
                cute.arch.mbarrier_init(barriers.iterator + i, count)
            if cutlass.const_expr(SPLITMMA):
                prepared = view(sm.iterator, self.off_misc + PREP_OFF, Uint64, self.stages)
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(prepared.iterator + i, 1)
            if cutlass.const_expr(self.hbuf != 2):
                hidden = view(sm.iterator, self.off_misc + self.bar_hfull, Uint64, 2 * self.hbuf)
                for i in cutlass.range_constexpr(2 * self.hbuf):
                    cute.arch.mbarrier_init(hidden.iterator + i, 1)
            if cutlass.const_expr(self.steal or self.dynamic or bool(self.claimed) or self.dyn16):
                queue = view(sm.iterator, self.off_misc + self.bar_queue, Uint64, 16)
                for i in cutlass.range_constexpr(16):
                    cute.arch.mbarrier_init(queue.iterator + i, 1)
            if cutlass.const_expr(self.claimed):  # decoded items full [2], started
                items = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
                for i in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(items.iterator + i, 1)
            if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
                fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
                cute.arch.mbarrier_init(fin3.iterator, 1)
            if cutlass.const_expr(self.pipe):
                issued = view(sm.iterator, self.off_misc + ISSUED_OFF, Uint64, self.stages)
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(issued.iterator + i, 1)
            if cutlass.const_expr(self.atmem):
                abars = view(sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * ATMEM_BUFS)
                for i in cutlass.range_constexpr(ATMEM_BUFS):
                    cute.arch.mbarrier_init(abars.iterator + i, 4)  # aready: one arrival per converter warp
                    cute.arch.mbarrier_init(abars.iterator + ATMEM_BUFS + i, 1)  # afree: the MMA commit
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.overlay):
                ready = view(sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1)
                cute.arch.mbarrier_init(ready.iterator, 1)
                cute.arch.mbarrier_init_fence()
            acquire_tensormap(maps.iterator)
            acquire_tensormap(maps.iterator + 128)
            if cutlass.const_expr(self.paired):
                acquire_tensormap(maps.iterator + 640)
        if tid // 32 == 3:
            cute.arch.alloc_tmem(512, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(not self.grouped):
            self.clear_x(sm, tid, batch)
        cute.arch.fence_proxy("async.shared", space="cta")
        return tmem_base

    @cute.jit
    def clear_x(self, sm, tid, batch):
        """Zero the padded token rows and the scale image (capacity <= 8)."""
        zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        for i in range(tid, (8 - batch) * 224, 384):
            token, chunk = (batch + i // 224, i % 224)
            store_shared_words(sm.iterator + swizzled(chunk, token, self.off_x), zero)
        xsf = sm.iterator + self.off_xsf
        for i in range(tid, 224, 384):
            store_shared_words(xsf + (i >> 3) * 128 + (i & 7) * 16, zero)

    @cute.jit
    def rearm(self, workspace, call_count):
        """Re-arm the other parity's images: all 128, or the last grouped call's."""
        _, _, lane, cta = thread()
        items: cutlass.Constexpr = 128 * self.h_compact_bytes // 16
        lo, hi = (cta * items // self.grid, (cta + 1) * items // self.grid)
        if cutlass.const_expr(self.grouped):
            last = view(workspace.iterator, self.ws_calls + 640, Int32, 2)
            used = max(last[call_count & 1 ^ 1], 0) * (self.h_compact_bytes // 16)
            lo, hi = (cta * used // self.grid, (cta + 1) * used // self.grid)
        other = self.image(workspace, call_count & 1 ^ 1, 0)
        for i in range(lo + lane, hi, 32):
            store_words(other + i * 16, (Uint32(4294967295),) * 4)
        if cutlass.const_expr(self.dyn16 and getattr(self, "ahead_hold", 0) > 0):
            if (cta == 0) & (lane == 0):  # AHEAD_HOLD: the other parity's producer counter
                store_words(workspace.iterator + self.ws_claim + 8 + 4 * (call_count & 1 ^ 1), (Uint32(4294967295),))
        if cutlass.const_expr(self.steal or (self.dyn16 and STEAL16 > 0)):
            # Every one of the 160 counters: grids change with the batch.
            base = self.ws_steal + 640 * (call_count & 1 ^ 1)
            counters = view(workspace.iterator, base, Int32, 160)
            if lane == 0:
                counters[cta] = Int32(-1)
                if cta < 160 - self.grid:
                    counters[self.grid + cta] = Int32(-1)

    @cute.kernel
    def kernel(self, args):
        x, ids, maps, w13_scales, w2_scales, workspace, output, batch, *scalars = args
        table = None
        if cutlass.const_expr(self.prefetch):
            table, scalars = scalars[-1], scalars[:-1]
            shared_table = None
            if cutlass.const_expr(self.shpf):
                shared_table, table = table, scalars[-1]
                scalars = scalars[:-1]
        tid, warp, lane, cta = thread()
        if cutlass.const_expr(STAMP and ICPROBE):
            if tid == 0:
                _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 51) * 8)
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem_bytes, 1024)
        tmem_base = self.initialize(sm, maps, batch)
        self._ws = workspace
        if warp == 0:
            self.stamp(workspace, 0)
            if cutlass.const_expr(STAMP):
                self.stamp_value(workspace, 99, Int64(_smid()))
        if cutlass.const_expr(not self.grouped):
            self.clear_table(sm)
        if cutlass.const_expr(self.claimed and not self.grouped):
            distinct_table = view(sm.iterator, self.off_misc + 1140, Int32, 128)
            if tid == 0:  # the decode's first run in a launch, before the wait
                one, tiles = (Int32(1), Int32(self.tiles))
                work = (one, tiles, tiles, one, one, distinct_table, one, None)
                self.decode(sm, Int32(0), *work)
        if cutlass.const_expr(self.claimed and self.grouped):
            zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            marked: cutlass.Constexpr = self.experts * max(self.capacity, 16) // 16
            for i in range(tid, marked, 384):  # `claimed_units`' token marks
                store_shared_words(sm.iterator + i * 16, zero)
            cute.arch.sync_threads()
            # A routeless pass of the grouping and of an FC1 item's decode before the
            # dependency wait: their first run in a launch is slower than a repeat
            # (measured in A/B, stamped bench), and early-released
            # launches hide it behind routing. Its outputs are rewritten after it.
            self.claimed_units(sm, ids, workspace, Int32(0))
            if warp == 0:
                units = view(sm.iterator, self.at_units, Int16, self.claim_cap)
                rows = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE + 16, Int16, 8)
                one = Int32(1)
                self.decode(sm, Int32(0), one, Int32(self.tiles), Int32(self.tiles), one, one, units, Int32(0), rows)
        dummy, sinks = (None, None)
        if cutlass.const_expr(AHEAD_LD or SHPF_LD):
            dummy = shared_address(sm.iterator + self.off_dummy)
        tma_sink = (AHEAD_TMA or SHPF_TMA) and self.prefetch
        if cutlass.const_expr(tma_sink):
            # One mbarrier per sinking pass (shared rows, ahead rows), 32 lane arrivals each.
            sink_bars = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
            if (warp == PFWARP) & (lane == 0):
                cute.arch.mbarrier_init(sink_bars.iterator, 32)
                cute.arch.mbarrier_init(sink_bars.iterator + 1, 32)
                cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            sink_dst = shared_address(sm.iterator + self.off_sink)
            sinks = [(sink_dst, shared_address(sink_bars.iterator + i), sink_bars.iterator + i) for i in range(2)]
        start_sink = None
        if cutlass.const_expr(AHEAD_SINK_START > 0 and self.prefetch and self.ahead_early and self.dyn16):
            start_bar = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
            if (warp == 3) & (lane == 0):
                cute.arch.mbarrier_init(start_bar.iterator + 1, 32)
                cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            start_sink = (shared_address(sm.iterator + self.off_sink), shared_address(start_bar.iterator + 1),
                          start_bar.iterator + 1)
        if cutlass.const_expr(self.prefetch and self.shpf):
            if (warp == PFWARP) & (cta < self.pf_ctas):
                self.prefetch_rows(shared_table, 2, dummy if SHPF_LD else None, sinks[0] if SHPF_TMA else None)
                cute.arch.sync_warp()
        if cutlass.const_expr(self.prefetch and self.ahead_early and not AHEAD_DROP):
            if (warp == PFWARP) & (cta < self.pf_ctas):
                self.prefetch_rows(table, PREFETCH_ROWS, dummy if AHEAD_LD else None, sinks[1] if AHEAD_TMA else None)
                cute.arch.sync_warp()
        if cutlass.const_expr(self.claimed and not self.grouped and int(getattr(self, "prewait", 0)) & 1):
            # PREWAIT bit 1 (turn 13 diagnostic): before the wait, warp 2 L2-prefetches the lines of RouteSitu's
            # outputs (ids 4 lines, weights 2, x's first and last) -- no data is read, only their translation and
            # L2 fill; the loads after the wait read them as before.
            if warp == 2:
                w32 = view(output.iterator, 0, Int32, 64)
                x32 = view(x.iterator, 0, Int32, 8 * 1792)
                # bit 2 (diagnostic, harness buffer extents): rows 8.. of the same buffers instead (same pages,
                # lines RouteSitu does not write at T <= 8).
                rows8: cutlass.Constexpr = bool(int(getattr(self, "prewait", 0)) & 2)
                if lane < 4:
                    _prefetch_ptr(ids.iterator + (128 if rows8 else 0) + lane * 32)
                elif lane < 6:
                    _prefetch_ptr(w32.iterator + (64 if rows8 else 0) + (lane - 4) * 32)
                elif lane == 6:
                    _prefetch_ptr(x32.iterator + (8 * 1792 if rows8 else 0))
                elif lane == 7:
                    _prefetch_ptr(x32.iterator + (8 * 1792 if rows8 else 0) + (batch * 1792 - 32))
        if cutlass.const_expr(STAMP and WAITPROBE >= 2):
            if lane == 0:
                _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 112 + warp) * 8)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(STAMP and WAITPROBE >= 1):
            if lane == 0:
                _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 100 + warp) * 8)
        if cutlass.const_expr(STAMP and PAGEPROBE > 0):
            if tid == 0:
                sbase = workspace.iterator + self.ws_stamp + Int64(cta) * 128 * 8
                _stamp_at(sbase + 105 * 8)
                e1, e2 = ((cta * 37 + 11) % 896, (cta * 53 + 7) % 896)
                probe = Uint32(0)
                order = (0, 1, 2, 3, 4) if PAGEPROBE == 1 else (1, 0, 2, 3, 4)
                for k in cutlass.range_constexpr(5):
                    which = order[k]
                    hop = cutlass.select_(probe == Uint32(0x7fffeeee), Int32(4), Int32(0))
                    if cutlass.const_expr(which == 0):
                        probe = Uint32(load_volatile(view(w13_scales.iterator, Int64(e1) * 57344 + hop, Uint8, 4).iterator)[0])
                    elif cutlass.const_expr(which == 1):
                        probe = Uint32(load_volatile(ids.iterator + hop)[0])
                    elif cutlass.const_expr(which == 2):
                        probe = Uint32(load_volatile(view(w2_scales.iterator, Int64(e2) * 28672 + hop, Uint8, 4).iterator)[0])
                    elif cutlass.const_expr(which == 3):
                        probe = Uint32(load_volatile(ids.iterator + 7 * 16 + hop)[0])
                    else:
                        probe = Uint32(load_volatile(view(workspace.iterator, self.ws_stamp + cta * 1024 + 8 * 127 + hop, Int32, 1).iterator)[0])
                    _stamp_dep(sbase + (100 + which) * 8, probe | Uint32(1))
        if warp == 0:
            self.stamp(workspace, 1)
            if cutlass.const_expr(STAMP and CLKPROBE):
                if lane == 0:
                    self.stamp_value(workspace, 89, Int64(_gtime()))
        if cutlass.const_expr(STAMP and LATCHAIN):
            if (tid == 128) & ((LATCHAIN_IDS <= 1) | (cta % max(LATCHAIN_IDS, 1) == 0)):
                cbase = workspace.iterator + self.ws_stamp + Int64(cta) * 128 * 8
                probe = Uint32(0)
                for k in cutlass.range_constexpr(12):
                    hop = cutlass.select_(probe == Uint32(0x7fffeeee), Int32(4), Int32(0))
                    if cutlass.const_expr(LATCHAIN_IDS > 0):
                        probe = load_volatile(ids.iterator + hop)[0]
                    else:
                        word = view(workspace.iterator, self.ws_stamp + cta * 1024 + 8 * 100 + hop, Int32, 1)
                        probe = load_volatile(word.iterator)[0]
                    _stamp_dep(cbase + (60 + k) * 8, Uint32(probe))
        if cutlass.const_expr(STAMP and ICPROBE and ICPROBE_ALU):
            if warp == 0:
                for it in cutlass.range(2, unroll=1):
                    _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 46 + 2 * it) * 8)
                    acc = [Uint32(tid + 3 * k + it) for k in range(8)]
                    for i in cutlass.range_constexpr(48):
                        for k in cutlass.range_constexpr(8):
                            acc[k] = (acc[k] ^ (acc[k] << Uint32(5 + (i + k) % 7))) + acc[(k + 1) % 8]
                    total = acc[0]
                    for k in cutlass.range_constexpr(1, 8):
                        total = total ^ acc[k]
                    _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 47 + 2 * it) * 8, total)
        if cutlass.const_expr(self.prefetch and self.dyn16 and getattr(self, "ahead_wait", 0) > 0):
            if warp == 4:
                self.prefetch_head(table, PREFETCH_ROWS, self.ahead_wait)
        counters = view(workspace.iterator, self.ws_counter, Int32, 160)
        if cutlass.const_expr(self.grouped):
            # Images and rearm alternate over grouped calls; ``x`` is the plan.
            routed = view(sm.iterator, self.off_misc + 1140, Int32, 3)
            if cutlass.const_expr(self.claimed):
                self.claimed_units(sm, ids, workspace, batch)
            elif cutlass.const_expr(self.listed):
                self.list_windows(sm, workspace, ids)
            elif cutlass.const_expr(self.pregrouped):
                self.fetch_windows(sm, workspace)
            else:
                self.group(sm, ids, workspace, batch)
                self.windows(sm, self.partition(routed[0], cta))
            # Retire the routing scratch's generic accesses before weight-ring reuse.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            distinct, call_count, generation = (routed[0], routed[1], routed[2])
            experts = self.tables(sm)[0]
            if cutlass.const_expr(self.claimed):
                experts = view(sm.iterator, self.at_units, Int16, self.claim_cap)
        else:
            layout = cute.make_layout((self.rounds, 4, 4), stride=(16, 4, 1))
            raw_x = cute.make_rmem_tensor(layout, Uint32)
            if cutlass.const_expr(XEARLY):
                if (warp >= 2) & (warp < 12):
                    self.load_x(x, raw_x, batch)
            if cutlass.const_expr(STAMP and IDSTAMP):
                if tid == 0:  # debug: one volatile load of ids[0] after the wait, stamped when it returns
                    if cutlass.const_expr(IDSTAMP_OTHER):  # a chain of 8 dependent loads of per-CTA words
                        probe = Int32(0)
                        for k in cutlass.range_constexpr(8):
                            hop = cutlass.select_(probe == Int32(0x7fffeeee), Int32(4), Int32(0))  # data-dependent
                            word = view(workspace.iterator, self.ws_stamp + cta * 1024 + 8 * 60 + hop + 128 * k, Int32, 1)
                            probe = load_volatile(word.iterator)[0]
                            _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 41 + k) * 8, Uint32(probe))
                    else:
                        _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 100) * 8)
                        probe = load_volatile(ids.iterator)[0]
                        _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 41) * 8, Uint32(probe))
                if cutlass.const_expr(not IDSTAMP_OTHER):
                    if tid == 32:  # ids row 7 (the other end of the 512 B); ROW8: row 8 (not RouteSitu's)
                        _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 101) * 8)
                        probe = load_volatile(ids.iterator + (8 if IDSTAMP_ROW8 else 7) * 16)[0]
                        _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 42) * 8, Uint32(probe))
                    if tid == 64:  # the routing weights' first word
                        _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 102) * 8)
                        probe = load_volatile(view(output.iterator, 0, Int32, 1).iterator)[0]
                        _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 43) * 8, Uint32(probe))
                    if tid == 96:  # x's first word
                        _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 103) * 8)
                        probe = load_volatile(view(x.iterator, 0, Int32, 1).iterator)[0]
                        _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 44) * 8, Uint32(probe))
                    if tid == 128:  # x's last line
                        _stamp_at(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 104) * 8)
                        probe = load_volatile(view(x.iterator, 8 * 3584 - 64, Int32, 1).iterator)[0]
                        _stamp_dep(workspace.iterator + self.ws_stamp + (Int64(cta) * 128 + 45) * 8, Uint32(probe))
            if warp == 0:
                self.stamp(workspace, 40)
            warp0_ids = None
            if cutlass.const_expr(self.fast_start(1)):
                warp0_ids = Int32(-1)
                if warp == 0:
                    warp0_ids = self.fast_first(sm, ids, maps, w13_scales, batch)
            distinct, call_count, experts = self.route(sm, ids, counters, batch, warp0_ids)
            if cutlass.const_expr(self.fast_start(2) or self.fast_start(3)):
                if warp == 0:
                    self.early_after_route(sm, maps, w13_scales, experts, distinct)
            if warp == 0:
                self.stamp(workspace, 2)
                if cutlass.const_expr(STAMP and CLKPROBE):
                    if lane == 0:
                        self.stamp_value(workspace, 90, Int64(_gtime()))
            generation = call_count
            if cutlass.const_expr(not XEARLY):
                if (warp >= 2) & (warp < 12):
                    self.load_x(x, raw_x, batch, 0, 1 if self.start_knob(256 | 512) else -1)
        fence_tmem()
        tmem = tmem_base[0]
        cute.arch.griddepcontrol_launch_dependents()
        ranges = self.partition(distinct, cta)
        if cutlass.const_expr(STAMP and ICPROBE):
            if warp == 0:
                self.stamp(workspace, 54)
                if cutlass.const_expr(CLKPROBE):
                    if lane == 0:
                        self.stamp_value(workspace, 91, Int64(_gtime()))
        claims = (sm, maps, w13_scales, w2_scales, experts, x, ids, workspace, batch)
        # AHEAD_LATESKIP (turn 19, claimed T8 "lsu" path): a CTA whose producer finishes with one of the list's final
        # `ahead_lateskip` items skips its share of the ahead prefetch. Its ~0.12 MB would be injected into DRAM
        # behind the grid's last weight stages, during the finalize, the completion and the tail's start; the reader
        # absorbs those ~23% cold lines (charge unchanged), the tail ends ~0.1 us earlier (NOTES, turn 19).
        lateskip: cutlass.Constexpr = (self.claimed and not self.grouped and self.prefetch
                                       and getattr(self, "ahead_mode", "end") == "lsu"
                                       and getattr(self, "ahead_lateskip", 0) > 0)
        if warp == 0:
            late = None
            if cutlass.const_expr(lateskip):
                late = Int32(0)
            if cutlass.const_expr(self.claimed and self.grouped):
                self.stream_claimed(*claims, distinct, table)
            elif lane == 0:
                weights = (sm, maps, w13_scales, w2_scales, ranges, experts)
                if cutlass.const_expr(self.claimed):
                    # ahead_mode "end": lane 0's bulk prefetch after its last weight TMA; "lsu": the warp's
                    # line prefetches right after (below); "none": none (diagnostic).
                    end_table = table if getattr(self, "ahead_mode", "end") == "end" else None
                    if cutlass.const_expr(lateskip):
                        late = self.stream_claimed(*claims, distinct, end_table)
                    else:
                        self.stream_claimed(*claims, distinct, end_table)
                elif cutlass.const_expr(self.steal or self.dynamic or self.dyn16):
                    early = self.ahead_early and not self.steal and not self.dynamic and not AHEAD_END
                    if cutlass.const_expr(getattr(self, "ahead_mode", "end") in ("touch", "none") and self.dyn16):
                        early = True  # no end-of-stream bulk prefetch
                    self.stream(*weights, (workspace, generation & 1), None if early else table)
                elif cutlass.const_expr(self.streamed):
                    self.stream(*weights, None, None if self.ahead_early else table)
                else:
                    self.produce(*weights)
            if cutlass.const_expr(self.claimed and not self.grouped and self.prefetch
                                  and getattr(self, "ahead_mode", "end") == "lsu"):
                cute.arch.sync_warp()
                if cutlass.const_expr(lateskip):
                    if shuffle(late, 0) == Int32(0):
                        self.prefetch_lines(table, lane, 32)
                else:
                    self.prefetch_lines(table, lane, 32)
            if cutlass.const_expr(AHEAD_SINK_END and self.prefetch and self.ahead_early and self.dyn16):
                cute.arch.sync_warp()
                end_bar = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
                if lane == 0:
                    cute.arch.mbarrier_init(end_bar.iterator + 1, 32)
                    cute.arch.mbarrier_init_fence()
                cute.arch.sync_warp()
                sink = (shared_address(sm.iterator + self.off_sink), shared_address(end_bar.iterator + 1), end_bar.iterator + 1)
                self.prefetch_rows(table, PREFETCH_ROWS, None, sink, self.grid)
                cute.arch.sync_warp()
                self.sync(end_bar.iterator + 1, 0)
            if cutlass.const_expr(AHEAD_TOUCH and self.prefetch and self.ahead_early and self.dyn16):
                cute.arch.sync_warp()
                self.touch_rows(table, PREFETCH_ROWS, shared_address(sm.iterator + self.off_dummy))
        else:
            if cutlass.const_expr(AHEAD_SINK_START == 1 and start_sink is not None):
                if warp == 3:
                    self.prefetch_rows(table, PREFETCH_ROWS, None, start_sink, self.grid)
            if cutlass.const_expr(not self.grouped):
                ready = view(sm.iterator, self.off_misc + self.bar_xready, Uint64, 14)
                if (warp >= 2) & (warp < 12):
                    if cutlass.const_expr(self.start_knob(512)):
                        # Quantize each round before loading the next one, limiting
                        # the outstanding x traffic and live raw activation registers.
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 0, 1)
                        if cutlass.const_expr(STAMP and STARTSTAMP):
                            if lane == 0:
                                self.stamp(workspace, 111 + warp)
                        for xr in cutlass.range_constexpr(1, self.rounds):
                            self.load_x(x, raw_x, batch, xr, xr + 1)
                            self.quantize_x(sm, raw_x, ready.iterator, batch, xr, xr + 1)
                    elif cutlass.const_expr(self.start_knob(256)):
                        # STARTPATH bit 256: round 0 (stages 0-4) was loaded after route; the later rounds load
                        # only once it is quantized, off the startup's L2 / memory-pipe peak.
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 0, 1)
                        self.load_x(x, raw_x, batch, 1)
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 1)
                    else:
                        self.quantize_x(sm, raw_x, ready.iterator, batch)
            if warp == 1:
                if cutlass.const_expr(self.two):
                    self.consume2(sm, tmem, 0)
                elif cutlass.const_expr(SPLITMMA and self.dyn16):
                    self.issue_slots(sm, tmem)
                elif cutlass.const_expr(CONSUME16 and self.dyn16):
                    self.consume16(sm, tmem, ranges)
                elif cutlass.const_expr(self.static):
                    self.consume_static(sm, tmem, ranges)
                elif cutlass.const_expr(self.walked):
                    self.consume_claimed(sm, tmem, (experts, distinct) if self.fast_start(3) else None)
                    if cutlass.const_expr(self.exit_early()):
                        cute.arch.sync_warp()
                        fence_tmem(before=True)
                        _bar_arrive(6, 320)
                else:
                    self.consume(sm, tmem)
            elif warp == 2:
                rows = (ids, batch) if self.claimed and self.grouped else ()
                self.load_hidden(sm, workspace, ranges, generation & 1, *rows)
            elif warp == 3:
                if cutlass.const_expr(self.grouped and not self.claimed):
                    self.gather_x(sm, x, ranges, batch)
                if cutlass.const_expr(AHEAD_SINK_START == 2 and start_sink is not None):
                    self.prefetch_rows(table, PREFETCH_ROWS, None, start_sink, self.grid)
                self.rearm(workspace, generation)
                if cutlass.const_expr(start_sink is not None):
                    self.sync(start_sink[2], 0)  # the sink loads must land before the CTA exits
                if cutlass.const_expr((AHEAD_LD or SHPF_LD) and self.prefetch):
                    if cutlass.const_expr(PFWARP == 3):
                        _cp_async_wait_all()
                touch3: cutlass.Constexpr = AHEAD_TOUCH3 > 0 and self.prefetch and self.dyn16 and (
                    self.ahead_early or getattr(self, "ahead_mode", "end") in ("touch", "both"))
                if cutlass.const_expr(touch3):
                    if cutlass.const_expr(not TOUCH_NOX):
                        xr = view(sm.iterator, self.off_misc + self.bar_xready, Uint64, 14)
                        for b in cutlass.range_constexpr(14):
                            self.sync(xr.iterator + b, 0)
                    self.touch_throttled(table, PREFETCH_ROWS, shared_address(sm.iterator + self.off_dummy), AHEAD_TOUCH3)
                    self.stamp(self._ws, 50)
                if cutlass.const_expr((AHEAD_TMA or SHPF_TMA) and self.prefetch and PFWARP == 3):
                    if cta < self.pf_ctas:  # the sink loads must land before the CTA exits
                        bars = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
                        if cutlass.const_expr(SHPF_TMA and self.shpf):
                            self.sync(bars.iterator, 0)
                        if cutlass.const_expr(AHEAD_TMA and self.ahead_early):
                            self.sync(bars.iterator + 1, 0)
                if cutlass.const_expr(SPLITMMA and self.dyn16):
                    self.schedule_slots(sm, tmem)
                if cutlass.const_expr(self.two):
                    self.consume2(sm, tmem, 1)
                if cutlass.const_expr(self.claimed):
                    tail_pf = (maps, w2_scales) if getattr(self, "tail_pf", 0) > 0 and not self.grouped else None
                    self.claim_items(sm, experts, workspace, batch, distinct, tail_pf)
                if cutlass.const_expr(self.exit_early()):
                    _bar_sync(6, 320)  # the MMA warp's and the epilogue's last tcgen05 operations
                    fence_tmem()
                    free_tmem(tmem, 512)
                if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
                    fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
                    self.sync(fin3.iterator, 0)
                    self.finalize3(workspace, output, batch, scalars[4:])
            elif warp < 12:
                self.epilogue(
                    sm, workspace, output, tmem, ranges, batch, generation & 1, scalars, table
                )
            else:
                if cutlass.const_expr(self.atmem):
                    self.convert(sm, tmem)
        if cutlass.const_expr(not self.exit_early()):
            release_tmem(tmem, 512, warp, 3)
        if warp == 0:
            self.stamp(workspace, 14)
        if tid == 0:
            counters[cta] = call_count + 1
            if cta < 160 - self.grid:
                counters[self.grid + cta] = call_count + 1
            if cutlass.const_expr(self.grouped):
                grouped = view(workspace.iterator, self.ws_calls, Int32, 162)
                grouped[cta] = generation + 1
                if cta < 160 - self.grid:
                    grouped[self.grid + cta] = generation + 1
                if cta == 0:
                    grouped[160 + (generation & 1)] = distinct


class ExpertsGroupKernel(ExpertsKernel):
    """One CTA groups the routes into the workspace unit table that pregrouped
    `ExpertsKernel` read (launched after routing, beside the shared expert). Every
    experts call advances all 160 call counters, so entry 0 stands for each CTA's."""

    def __init__(self, *args, early=False):
        super().__init__(*args)
        self.threads = 1024
        # early: release the experts at entry, so their launch and prologue overlap
        # this kernel's dependency wait and grouping (they still wait for its end).
        self.early = early

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 1, self.threads)

    @cute.kernel
    def kernel(self, args):
        ids, workspace, batch = args
        tid = thread()[0]
        tables = self.table_base + 20 * self.unit_cap
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, tables + 16, 1024)
        units = view(sm.iterator, tables, Int32, 3)
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        self.group(sm, ids, workspace, batch, units)
        experts, _, words = self.tables(sm, False)
        table = workspace.iterator + self.ws_group
        out_experts = view(table, 16, Int32, self.unit_cap)
        for i in range(tid, units[0], self.threads):
            out_experts[i] = experts[i]
            row = tuple(words[4 * i + k] for k in range(4))
            store_words(table + self.group_rows + 16 * i, row)
        if tid == 0:
            offsets = (self.ws_counter, self.ws_calls)
            calls = [Uint32(view(workspace.iterator, o, Int32, 1)[0]) for o in offsets]
            store_words(table, (Uint32(units[0]), *calls, Uint32(0)))
