# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent routed experts for B<=WIDE_ROWS (B>8: grouped units of <=8 tokens per
expert; B>64: the wide grouped engine, always pregrouped, over its own wide
workspace) over one shared core and model-owned workspace. The entry wait completes
the predecessor (incl. workspace rearm/counters) before shared state is read; output
rows keep the caller's top16 order."""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import check_residency, fake, stream, tensor_maps, to_cute
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import STEP_CAP, W112, batch_table
from .experts_kopt3 import (
    LIST_WORDS,
    PREFETCH_ROWS,
    WIDE_ROWS,
    ExpertsGeometry,
    ExpertsGroupKernel,
    ExpertsKernel,
    ExpertsPlanKernel,
    fc2_pairs,
    plan_bytes,
    plan_rows,
)

DUAL = os.environ.get("KDA_DUAL", "0") == "1"
if DUAL:
    from dual_experts import DualExperts as ExpertsKernel, DualGeometry as ExpertsGeometry


def tensor(value, align=16):
    return to_cute(value.reshape(-1), align)


def streamed(batch):
    """B<=8 on the incremental producer: ~1-1.5% at B4-8, neutral at B1-2, which keep
    the previous producer."""
    return bool(batch_table("4-8:1").get(batch, 0))


def pregrouped(tp, batch):
    """B>8 experts read the unit table a one-CTA kernel builds after routing, beside
    the fused shared expert (hidden at B9-32; at B64 its ~2.3 us after routing outlast
    the shared expert)."""
    table = batch_table(PREGROUP[tp])
    return batch > 64 or batch > 8 and bool(table.get(batch, 0))


PREGROUP = {8: "9-32:1", 16: "9-32:1"}
# With the shared join skipped (moe.prepared.JOIN), TP8 B16 releases at entry.
EARLY = {8: "9-16:1", 16: ""}


def early_group(tp, batch):
    """Pregrouped batches whose unit-table kernel releases the experts at its entry."""
    table = batch_table(EARLY[tp])
    return pregrouped(tp, batch) and bool(table.get(batch, 0))


def stealing(batch):
    """B>8 experts balance the FC2(B) tail by claims."""
    return batch > 8 and bool(batch_table(STEAL).get(batch, 0))


STEAL = "9-64:1"
# K31_W112 (`policy.W112`): the full step's 65-112 rows (the wide listed engine)
# balance their FC2(B) tail by claims too (`ExpertsKernel.list_windows` gives window 3
# the victims' units). A stolen grain is computed exactly as by its owner.
# K31_W112_STEAL=0 keeps them static.
if W112 and os.environ.get("K31_W112_STEAL", "1") == "1":
    STEAL = "9-112:1"


def static(batch):
    """Streamed B<=8 with TP8 FC2 pairs: the MMA warp walks the producer's static
    schedule (`ExpertsKernel.consume_static`). The grouped engines keep the slot
    metadata: walking their FC1 stages gained 1-1.5% alone but lost 0.25% of the
    TP8 R4 step."""
    return bool(batch_table(STATIC).get(batch, 0))


STATIC = "4-8:1"


def dynamic(batch):
    """Static B<=8: FC2 tile-pair jobs claimed from a grid-wide counter
    (`ExpertsKernel.dynamic`): CTA stream rates vary by a few us per call, so a
    static FC2 slice leaves the slowest CTA as the kernel's tail."""
    return static(batch) and bool(batch_table(DYNAMIC).get(batch, 0))


DYNAMIC = "4-8:1"


def tables(spec, default):
    """Per-TP batch tables from "<tp>=<table>;..." ("1": `default`)."""
    out: dict[int, dict] = {8: {}, 16: {}}
    spec = default if spec == "1" else "" if spec == "0" else spec
    for part in filter(None, spec.split(";")):
        tp, _, table = part.partition("=")
        out[int(tp)] = batch_table(table)
    return out


# K31_EXP8: batches whose experts run the claimed work list (`ExpertsKernel.claimed`:
# FC2 tile pairs (TP16: tiles) per claim; bit-identical outputs); "1" = CLAIMED, the
# TP8 verify batches of two and three requests at k = 4 (measured faster in A/B:
# exp8 1-GPU bench and 8-rank layer chain). Opt-in; default off.
# K31_EXP8_GRID: their launch grids (default: the static engine's grid, whose split
# cuts the FC1 tiles either way).
CLAIMED = "8=10:1,15:2"
EXP8 = tables(os.environ.get("K31_EXP8", ""), CLAIMED)
EXP8_GRID = tables(os.environ.get("K31_EXP8_GRID", ""), "")
# K31_EXP8W: more claimed batches, added to K31_EXP8's tables ("1" = CLAIMED_WIDE, the
# TP8 verify batches of four to nine requests at k = 4, measured faster in A/B: exp8
# 1-GPU bench and 8-rank layer chain). Opt-in; default off.
CLAIMED_WIDE = "8=20:1,25:2,30:1,35:2,40:2,45:2"
for _tp, _table in tables(os.environ.get("K31_EXP8W", ""), CLAIMED_WIDE).items():
    EXP8[_tp].update(_table)
# Claimed grouped batches release the experts at the routing kernel's entry
# (front.EARLY_ROUTE; here the standalone plan writer's), so their launch and the
# prologue's pre-wait pass overlap routing as they did the unit-table kernel.
# K31_EXP8_EARLY=0 keeps the late release.
EXP8_EARLY = os.environ.get("K31_EXP8_EARLY", "1") == "1"


def splitfin():
    """KDA_SPLITFIN, read at prepare time (A/B arms in one process)."""
    return os.environ.get("KDA_SPLITFIN", "0") == "1"


def ahead_mode(claimed8=False):
    """KDA_AHEAD_MODE, read at prepare time. T8 dyn16 (AHEAD_EARLY off): "end" = bulk L2 prefetch after the
    producer's last weight TMA (Base); "touch" = warp 3's throttled line touches during the stream (KDA_AHEAD_TOUCH3
    in flight per lane), no bulk prefetch; "both". Claimed T8 (default "lsu"): "lsu" = the producer warp's 32 lanes
    prefetch the CTA's share as 128 B LSU line prefetches right after its last weight TMA; "end" = lane 0's 16 KB
    bulk prefetches there (Base, turn 2); "none" (diagnostic)."""
    return os.environ.get("KDA_AHEAD_MODE", "lsu" if claimed8 else "end")


# Knobs read at prepare time (A/B arms in one process). Claimed T8 epilogue bits:
# 1 = stage only present tokens; 2 = claim final lines from the eight counters.
# The scheduler uses ws_claim + 4, disjoint from finalize's ws_steal counters.
# CLAIM_WALK reads metadata once per claimed item and walks its known stages;
# all weight/activation waits and Base's FC1 reduction boundaries are retained.
# EARLY_EXIT (walked T8): warp 3 frees TMEM once the MMA and epilogue warps are done with it (named barrier 6),
# and no CTA-wide teardown barrier follows the finalize: each warp exits on its own (turn 7, ~-0.2 us).
# STARTPATH (bit mask, `ExpertsKernel.start_knob`): 512 = load and quantize each x round before loading the next
# (turn 8). 256 reproduces turn 7's deferred pair of rounds 1-2; 0 loads all rounds up front.
# ITEM_META + FC2_LATE=3 (turn 14): acquire claimed-item metadata before its weight bytes,
# and prepare FC2 operands before the retained data waits. Both zero reproduce turn 13.
# The issued barriers use the existing misc region; no additional shared memory is needed.
# EPI_MASK/EPI_PICK (turn 16): pack the FC2 present-token mask with two multiply reductions
# and select its token value with a balanced tree. Same bits, stores, waits, and resource sizes.
# Both zero reproduce the turn-14/15 T8 kernel exactly.
PREPARE_KNOBS = (("KDA_STARTDELAY", "startdelay", 0), ("KDA_AHEAD_WAIT", "ahead_wait", 0),
                 ("KDA_AHEAD_HOLD", "ahead_hold", 0), ("KDA_CLAIM_EPILOGUE", "claimed_epilogue", 3),
                 ("KDA_CLAIM_WALK", "claim_walk", 1), ("KDA_EARLY_EXIT", "early_exit", 1),
                 ("KDA_STARTPATH", "startpath", 512), ("KDA_TAILPF", "tail_pf", 0),
                 ("KDA_PREWAIT", "prewait", 0), ("KDA_FASTFIRST", "fastfirst", 4),
                 ("KDA_FC2_LATE", "fc2_late", 3), ("KDA_ITEM_META", "item_meta", 1),
                 ("KDA_META_PROBE", "meta_probe", 0), ("KDA_EPI_MASK", "epi_mask", 1),
                 ("KDA_EPI_PICK", "epi_pick", 1), ("KDA_AHEAD_EVL", "ahead_evl", 0),
                 ("KDA_AHEAD_LATESKIP", "ahead_lateskip", 32), ("KDA_FC2_READY", "fc2_ready", 0),
                 ("KDA_DESC32", "desc32", 0), ("KDA_FC1_UNROLL", "fc1_unroll", 1),
                 ("KDA_FIRST_BURST", "first_burst", 0), ("KDA_FC1_XONCE", "fc1_xonce", 0),
                 ("KDA_CUT_WALK", "cut_walk", 0), ("KDA_STAYFIN", "stayfin", 0),
                 ("KDA_STAYCUT", "staycut", 0), ("KDA_CLAIM_AT", "claim_at", 0),
                 ("KDA_STAY_AHEAD", "stay_ahead", 0), ("KDA_ENDK", "endk", 0),
                 ("KDA_AHEAD_W3", "ahead_w3", 0), ("KDA_CLAIM_FC1", "claim_fc1", 9),
                 ("KDA_CLAIM_FC2", "claim_fc2", 0), ("KDA_CLAIM_DEPTH", "claim_depth", 1),
                 ("KDA_XEARLY0", "xearly0", 0), ("KDA_AHEAD_PRE2", "ahead_pre2", 0),
                 ("KDA_AHEAD_PRE2_SLEEP", "ahead_pre2_sleep", 0),
                 ("KDA_AHEAD_W12", "ahead_w12", 0),
                 ("KDA_AHEAD_W12_CTAS", "ahead_w12_ctas", 136),
                 ("KDA_DIAG_NOHWAIT", "diag_nohwait", 0), ("KDA_SPLIT2", "split2", 0),
                 ("KDA_X_ROLL", "x_roll", 0), ("KDA_BURST_GAP", "burst_gap", 0),
                 ("KDA_FIRST_WARM", "first_warm", 0), ("KDA_FIRST_WARM_CTAS", "first_warm_ctas", 96),
                 ("KDA_FIRST_DIRECT", "first_direct", 0),
                 ("KDA_FIRST_PF", "first_pf", 41), ("KDA_FIRST_PF_CTAS", "first_pf_ctas", 48),
                 ("KDA_FIRST_PF_STRIDE", "first_pf_stride", 2),
                 ("KDA_BURST_MODE", "burst_mode", 0), ("KDA_PTXAS", "ptxas", ""),
                 ("KDA_DIAG_NOMMA_KIND", "diag_nomma_kind", 0), ("KDA_MMA2", "mma2", 0),
                 ("KDA_MMA2_SOLO", "mma2_solo", 0), ("KDA_MMA2_SPIN", "mma2_spin", 0))


def compile_experts(tp, experts, batch, grid, device, publish=False, *knobs):
    extra = tuple((attr, type(d)(os.environ.get(k, d))) for k, attr, d in PREPARE_KNOBS)
    claimed8 = tp == 16 and batch == 8 and len(knobs) > 7 and bool(knobs[7])
    return _compile_experts(tp, experts, batch, grid, device, publish, splitfin(), ahead_mode(claimed8), extra, *knobs)


@functools.cache
def _compile_experts(tp, experts, batch, grid, device, publish, split, amode, extra, *knobs):
    """Only code and geometry are cached; no owner tensors or descriptors. `knobs`:
    (B<=8 stream, pregrouped, steal, listed, ahead, static, dynamic[, claimed, the
    static grid that cuts FC1 tiles])."""
    defaults: tuple = (streamed(batch), False, False, False, False, static(batch))
    defaults += (dynamic(batch), 0, 0)
    stream, grouped, steal, listed, ahead, walk, claims, claimed, cuts = (
        knobs + defaults[len(knobs) :]
    )
    capacity = 1 << (batch - 1).bit_length()
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, claimed, cuts,
    )  # fmt: skip
    from .experts_kopt3 import FEATURE_BATCHES
    if batch not in FEATURE_BATCHES:  # Base's behaviour (static FC2, end-of-stream ahead prefetch)
        moe.dyn16 = moe.shpf = moe.ahead_early = moe.atmem = moe.pipe = moe.two = False
    # SPLITFIN: the dyn16 engine, and (turn 1 of round 3) the claimed T8 engine, whose MoE tail now launches at our
    # trigger (the side stream's first kernel is a plain launch), so freeing the big CTAs early lets it land early.
    moe.splitfin = split and (moe.dyn16 or (bool(claimed) and tp == 16 and batch == 8 and not grouped))
    moe.ahead_mode = amode if moe.dyn16 or (moe.claimed and tp == 16 and batch == 8) else "end"
    if moe.dyn16 or (moe.claimed and tp == 16 and batch == 8):
        for attr, value in extra:
            setattr(moe, attr, value)
        if getattr(moe, "endk", 0):  # ENDK: the end kernel finalizes (and prefetches the ahead)
            moe.splitfin = True
    if moe.claimed and not moe.grouped and (int(getattr(moe, "fastfirst", 0)) == 1
                                          or int(getattr(moe, "first_warm", 0)) > 0
                                          or int(getattr(moe, "first_direct", 0)) > 0):
        # Early first-item TMAs overlap `route`: move its first-occurrence table
        # out of weight ring slot 0 into 3584 B appended to the SMEM block.
        if int(getattr(moe, "first_direct", 0)) in (3, 13):
            assert int(getattr(moe, "first_burst", 0)) == 1
            # Three early stages occupy slots 0..2. Slot 4 remains untouched
            # until route's final CTA fence/barrier, so its hash table can live
            # there without appending shared memory to the kernel.
            moe.off_rtable = 4 * 32768
        else:
            moe.off_rtable = (moe.smem_bytes + 127) // 128 * 128
            moe.smem_bytes = moe.off_rtable + 4 * 896
    if (moe.claimed and tp == 16 and batch == 8 and moe.hbuf == 2 and not moe.overlay
            and getattr(moe, "claim_walk", 0)):
        moe.walked = True
    if int(getattr(moe, "fastfirst", 0)) in (3, 4) and not getattr(moe, "walked", False):
        # FASTFIRST=3 publishes the first item's early stages with a placeholder segment mask that only the
        # walker (`consume_claimed`, which reads an item's first record alone) replaces.
        moe.fastfirst = 2
    if (getattr(moe, "item_meta", 0) and getattr(moe, "walked", False)
            and getattr(moe, "fastfirst", 0) == 4 and not moe.grouped):
        moe.pipe = True
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    box = (c.Int64(0), c.Int32(0), c.Int32(0)) if publish else ()
    if publish == "twoshot":  # receive slots, owners' bases, parity x TP + rank
        recv = fake((3 * tp, STEP_CAP, 3584 // tp))
        box = (recv, fake((tp,), None, c.Int64), c.Int32(0))
    x, ids = fake((batch, 3584), (3584, 1)), flat(batch * 16, c.Int32)
    ids = flat(LIST_WORDS, c.Int32) if moe.listed else ids  # the routing lists
    x = flat(plan_bytes(moe.plan_rows)) if moe.grouped else x  # grouped: MXFP8 plan
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    maps = flat(768 if moe.paired else 256, align=64)
    tensors = (x, ids, maps, *scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (4, 25, 0.25, 0.04)), *box)
    if ahead:  # the next weights' (address, bytes) table
        scalars += (fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),)
        if moe.shpf:  # the shared expert's (address, bytes) rows
            scalars += (fake((2, 2), (2, 1), c.Int64),)
    # KDA_PTXAS (per prepare, round 3 turn 7; "" = none, the default): extra ptxas options for the experts kernel
    # (cute.PtxasOptions), e.g. "--register-usage-level=10" or "-gno-tmem-access-check".
    ptxas = str(getattr(moe, "ptxas", "") or "")
    with torch.accelerator.device_index(device):
        if ptxas:
            return cute.compile[cute.PtxasOptions(ptxas)](moe, *tensors, *scalars, make_fake_stream())
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


def compile_final(tp, capacity, batch, device):
    """SPLITFIN: the B8 finalize kernel (experts_final.ExpertsFinal); args (workspace, weights, mc, parity, rank).
    KDA_FIN_WAIT / KDA_FIN_SLEEP / KDA_FIN_REL / KDA_FIN_WARPS are read here (per prepare)."""
    env = lambda k, d: int(os.environ.get(k, d))  # noqa: E731
    knobs = (env("KDA_FIN_WAIT", "0"), env("KDA_FIN_SLEEP", "0"), env("KDA_FIN_REL", "1"), env("KDA_FIN_WARPS", "8"))
    return _compile_final(tp, capacity, batch, device, *knobs)


@functools.cache
def _compile_final(tp, capacity, batch, device, wait, sleep, release, warps):
    from .experts_final_kopt3 import ExpertsFinal
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import prepare_shared_carveout
    geometry = ExpertsGeometry(tp, capacity)
    kernel = ExpertsFinal(tp, capacity, batch, geometry.ws_stage, warps=warps, wait=bool(wait), sleep=sleep,
                          release=bool(release), ws_stamp=geometry.ws_stamp)
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (flat(geometry.workspace_bytes), flat(capacity * 16, c.BFloat16), c.Int64(0), c.Int32(0), c.Int32(0))
    with torch.accelerator.device_index(device):
        code = cute.compile(kernel, *args, make_fake_stream())
    # Keep the SM's shared-memory carveout at its maximum wherever these small CTAs land first (an SM configured
    # for a small carveout could not take the tail's 116 KB CTAs while they are resident).
    return prepare_shared_carveout(code, device, 100)


class EndLauncher:
    """ENDK: the compiled `experts_final.ExpertsEnd`; called as (workspace, weights, mc, parity, rank, ahead, stream)."""

    def __init__(self, code):
        self.code = code

    def __call__(self, *args):
        return self.code(*args)


def compile_end(tp, capacity, batch, device):
    """ENDK: the end kernel (experts_final.ExpertsEnd). KDA_END_FWARPS / KDA_END_SLEEP / KDA_END_LATESKIP per prepare."""
    env = lambda k, d: int(os.environ.get(k, d))  # noqa: E731
    knobs = (env("KDA_END_FWARPS", "4"), env("KDA_END_SLEEP", "0"), env("KDA_END_LATESKIP", "32"),
             env("KDA_END_SPLIT", "0"), env("KDA_END_GRID", "0"))
    return EndLauncher(_compile_end(tp, capacity, batch, device, *knobs))


@functools.cache
def _compile_end(tp, capacity, batch, device, fwarps, sleep, lateskip, split, grid):
    from .experts_final_kopt3 import ExpertsEnd
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import prepare_shared_carveout
    geometry = ExpertsGeometry(tp, capacity)
    kernel = ExpertsEnd(tp, capacity, batch, geometry.ws_stage, geometry.ws_end, geometry.ws_stay, shares=136,
                        lateskip=lateskip, fwarps=fwarps, sleep=sleep, ws_stamp=geometry.ws_stamp, split=bool(split),
                        grid=grid)
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (flat(geometry.workspace_bytes), flat(capacity * 16, c.BFloat16), c.Int64(0), c.Int32(0), c.Int32(0),
            fake((PREFETCH_ROWS, 2), (2, 1), c.Int64))
    with torch.accelerator.device_index(device):
        code = cute.compile(kernel, *args, make_fake_stream())
    return prepare_shared_carveout(code, device, 100)


@functools.cache
def compile_group(tp, experts, batch, grid, device, early=False):
    """The pregrouped experts' unit-table kernel: (ids, workspace, batch); `early`:
    it releases the experts at entry."""
    capacity = 1 << (batch - 1).bit_length()
    kernel = ExpertsGroupKernel(tp, capacity, experts, grid, early=early)
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (flat(batch * 16, c.Int32), flat(kernel.workspace_bytes), c.Int32(batch))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_plan(batch, device, early=False):
    """Plan writer for callers without the routing kernel's copy role in front."""
    plan = fake((plan_bytes(plan_rows(batch)),), (1,), c.Uint8)
    args = (fake((batch, 3584)), plan, make_fake_stream())
    kernel = ExpertsPlanKernel(batch, early) if early else ExpertsPlanKernel(batch)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args)


def scratch(tp, device, wide=False):
    """Model-owned expert buffers: the workspace and the grouped plan (MXFP8 x, written
    by the routing kernel or `compile_plan`). `wide`: the wide engines' own
    workspace and plan (B > 64), never shared with the B <= 64 engines."""
    geometry = ExpertsGeometry(tp, WIDE_ROWS if wide else 8)
    size, u8 = (geometry.workspace_bytes, torch.uint8)
    workspace = torch.full((size,), 255, device=device, dtype=u8)
    plan = torch.empty(plan_bytes(geometry.plan_rows), device=device, dtype=u8)
    buffers = {"workspace": workspace, "plan": plan}
    if wide:  # the listed engines' routing lists (counts start at 0)
        buffers["lists"] = torch.zeros(LIST_WORDS, device=device, dtype=torch.int32)
    return buffers


# The wide engines fit one CTA per SM and every CTA must be resident: their grid is
# the SM count, capped at the tuned 152 (the FC2 partial slots hold 160 CTAs).
WIDE_GRID = 152


class PersistentExperts:
    def __init__(self, w13, s13, w2, s2, *, beta=4.0, linear_beta=25.0):
        experts, rows, _ = w13.shape
        self.tp, self.grid = (8, 136) if rows == 768 else (16, 152)
        self.device, self.experts = w13.device, experts
        self.weights = (w13, s13, w2, s2)
        # TP8: B3-4 on 148 CTAs; B5-8 publish on 128-136 CTAs, leaving SMs for the
        # one-wave tail; grouped B9-64 on 152.
        # Base chose 144 TP16 B8 CTAs by an end-to-end A/B at c = 1, k = 7.
        # B8 (v2, turn 2): claimed FC1 tiles and two-tile FC2 jobs on 138 CTAs.
        # Turn 13: 136 once the faster start (FASTFIRST) made the shared push the later branch in ~34% of
        # calls; sixteen free SMs let the push finish ~1.5 us before the routed experts (135 ties, 134/132 lose).
        # FC1 reduction cuts stay at Base's 144, independently of the launch grid.
        grids = "3-4:148,5-6:128,7:132,9-64:152" if self.tp == 8 else os.environ.get("KDA_GRIDS", "8:136")
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        grids += f",65-{WIDE_ROWS}:{min(WIDE_GRID, sms)}"  # wide: one CTA per SM
        self.grids = batch_table(grids)
        scalars = (beta, linear_beta, 1 / beta, 1 / linear_beta)
        self.scalars = tuple(map(c.Float32, scalars))
        # The experts kernel uses maps 0-1 (L2 promotion on w13); the TP8 B1 cluster
        # experts use maps 2-4 (w13, w2 two-chunk and one-chunk boxes, promoted); TP8
        # FC2 pairs (B4-64) use map 5 (w2 chunk 2 of 256 rows).
        from .experts_kopt3 import W2FULL
        w2_tile = (192, 3, 64) if self.tp == 8 else (128, 2, 64 if W2FULL else 32)
        specs = [(w13, rows, 1792, 28, 64, 2, True), (w2, 3584, *w2_tile, 2, False)]
        if self.tp == 8:
            specs += [specs[0]] + [(w2, 3584, 192, 3, 64, box, True) for box in (2, 1)]
        dtype = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
        swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        l2 = cuda.CUtensorMapL2promotion
        l2 = (l2.CU_TENSOR_MAP_L2_PROMOTION_NONE, l2.CU_TENSOR_MAP_L2_PROMOTION_L2_256B)
        promo = cuda.CUtensorMapL2promotion
        w2_promo = {"none": promo.CU_TENSOR_MAP_L2_PROMOTION_NONE, "64": promo.CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
                    "128": promo.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    "256": promo.CU_TENSOR_MAP_L2_PROMOTION_L2_256B}[os.environ.get("KDA_W2PROMO", "none")]
        maps = [
            (weight.data_ptr(), dtype, (128, experts * n, chunks), (row_bytes, stride))
            + ((128, 128, box), swizzle, l2[promote] if i == 0 or self.tp == 8 else w2_promo)
            for i, (weight, n, row_bytes, chunks, stride, box, promote) in enumerate(specs)
        ]
        if DUAL:
            assert self.tp == 16
            dtype = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
            maps = [
                (w13.data_ptr(), dtype, (128, experts * rows, 14), (1792, 128),
                 (128, 128, 1), swizzle, l2[True]),
                (w2.data_ptr(), dtype, (128, experts * 3584, 1), (128, 128),
                 (128, 128, 1), swizzle, w2_promo),
            ]
            from dual_experts import COMPACT_W2
            if COMPACT_W2:
                maps[1] = (w2.data_ptr(), dtype, (32, experts * 3584, 4), (128, 32),
                           (32, 128, 3), cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B, w2_promo)
        if self.tp == 8:
            shape = (128, experts * 3584, 3), (192, 64), (128, 256, 1)
            maps.append((w2.data_ptr(), dtype, *shape, swizzle, l2[False]))
        self.maps = tensor_maps(maps, self.device)
        scales = (tensor(s.view(torch.uint8)) for s in (s13, s2))
        self.views = (to_cute(self.maps[:256], 64), *scales)
        self.all_maps = to_cute(self.maps, 64)  # TP8 FC2 pairs: maps 0-5
        self.prepared, self.ahead = {}, {}

    def prepare(
        self, batch, buffers, out, publish=(), planned=False, twoshot=False,
        early=False, ahead=False, listed=False, claimed=None, release=None,
    ):  # fmt: skip
        """`publish`: (multicast, parity, rank) of the WaveMoeTail latent slot to
        publish (`twoshot`: the `common.twoshot` push box); `planned`: B>8 calls
        find the plan written (by the routing kernel), else run writes it from x first;
        `early`: the caller runs `group` (pregrouped batches) before `run`;
        `listed` (wide): the routing kernel appended the routing lists
        (`buffers["lists"]`, passed to `run` as `ids`) and wrote the plan; no
        unit-table kernel runs. `claimed`: FC2 tile pairs per claim of the claimed
        work list (default: K31_EXP8; 0: the static engine); `release`: claimed
        grouped batches' plan writer releases them at entry (default K31_EXP8_EARLY)."""
        mode = "twoshot" if twoshot else bool(publish)
        grouped = pregrouped(self.tp, batch)
        listed = listed and batch > 64
        args: tuple = (batch, self.grid_for(batch), self.device.index, mode)
        ahead = ahead and (batch > 8 or streamed(batch))  # the stream() producer
        if claimed is None:
            claimed = EXP8[self.tp].get(batch, 0)
            if self.tp == 16 and batch == 8:
                claimed = int(os.environ.get("KDA_CLAIMED", EXP8[self.tp].get(batch, 2)))
        claimed = claimed if (batch > 8 or streamed(batch)) and batch <= 64 else 0
        if claimed:
            # The grouped batches group the routes in the experts kernel itself.
            grouped, cuts = (False, args[1])
            grid = EXP8_GRID[self.tp].get(batch, cuts)
            if self.tp == 16 and batch == 8:
                # Whole tiles retain Base's segment boundaries and ordered FP32
                # additions, even when the scheduler launches fewer CTAs.
                cuts = int(os.environ.get("KDA_CLAIM_CUTS", "144"))
            args = (batch, grid, self.device.index, mode, streamed(batch), False)
            args += (False, False, ahead, False, False, claimed, cuts)
        else:
            args += (streamed(batch), grouped, stealing(batch), listed, ahead)
            args += (static(batch), dynamic(batch))
        code = compile_experts(self.tp, self.experts, *args)
        # CTAs wait on other clusters' partials: the whole grid must be resident.
        from .experts_kopt3 import ATMEM, FEATURE_BATCHES
        threads = 512 if ATMEM and self.tp == 16 and batch in FEATURE_BATCHES and streamed(batch) and not claimed else 384
        if (claimed and self.tp == 16 and batch == 8 and ahead and ahead_mode(True) == "lsu"
                and int(os.environ.get("KDA_AHEAD_W12", "0")) > 0):
            threads = 416
        if claimed and self.tp == 16 and batch == 8 and int(os.environ.get("KDA_MMA2", "0")) > 0:
            threads = 32 * (max(12, int(os.environ["KDA_MMA2"])) + 1)  # MMA2: the odd FC1 stages' warp
        check_residency(code, self.device.index, args[1], threads, "Kimi K3 MoE experts")
        ws, maps = tensor(buffers["workspace"]), self.views[0]
        plan: tuple | None = None
        capacity = 1 << (batch - 1).bit_length()
        if fc2_pairs(self.tp, capacity, batch > 8 or streamed(batch)):
            maps = self.all_maps
        group = None
        if batch > 8:
            need = plan_bytes(plan_rows(capacity))
            if buffers["plan"].numel() < need:
                raise ValueError(f"B{batch} needs the wide expert scratch")
            plan = (tensor(buffers["plan"]), compile_plan(batch, self.device.index))
            if claimed and (EXP8_EARLY if release is None else release):
                plan = (plan[0], compile_plan(batch, self.device.index, True))
            plan = plan[:1] if planned else plan
        if grouped and not listed:
            release = early_group(self.tp, batch)
            grouping = compile_group(self.tp, self.experts, *args[:3], release)
            group = grouping, ws, early
        self.prepared[batch] = (out, tensor(out), ws, code, publish, plan, maps, group)
        from .experts_kopt3 import DYN
        self.finals = getattr(self, "finals", {})
        if (splitfin() and DYN > 0 and mode is True and self.tp == 16 and batch in FEATURE_BATCHES and streamed(batch)
                and (not claimed or batch == 8) and not grouped):
            self.finals[batch] = compile_final(self.tp, capacity, batch, self.device.index)
        if (os.environ.get("KDA_ENDK", "0") == "1" and claimed and batch == 8 and self.tp == 16 and not grouped
                and ahead and publish):
            self.finals[batch] = compile_end(self.tp, capacity, batch, self.device.index)
        self.ahead[batch] = ahead
        from .experts_kopt3 import FEATURE_BATCHES, SHPF
        self.shpf_batches = getattr(self, "shpf_batches", set())
        if SHPF and ahead and batch in FEATURE_BATCHES:
            self.shpf_batches.add(batch)

    def group(self, ids):
        """Pregrouped batches prepared `early`: the unit-table kernel (run it on the
        stream after routing; `run` then skips it)."""
        group = self.prepared[ids.shape[0]][7]
        if group is not None and group[2]:
            self.launch_group(ids, group)

    def launch_group(self, ids, group):
        code, ws, _ = group
        code(tensor(ids), ws, c.Int32(ids.shape[0]), stream(self.device))

    def grid_for(self, batch):
        return self.grids.get(batch, self.grid)

    def run(self, x, ids, weights=None, ahead=None):
        """`ahead`: the next weights' [PREFETCH_ROWS, 2] (address, bytes) table, for
        batches prepared `ahead`."""
        batch = x.shape[0]
        out, output, workspace, code, box, plan, maps, group = self.prepared[batch]
        output = tensor(weights) if box else output
        source = to_cute(x, 16)
        if plan is not None:
            if len(plan) > 1:
                plan[1](source, plan[0], stream(self.device))
            source = plan[0]
        if group is not None and not group[2]:
            self.launch_group(ids, group)
        args = (source, tensor(ids), maps, *self.views[1:], workspace, output)
        tail = (to_cute(ahead, 16),) if self.ahead.get(batch) else ()
        if tail and batch in getattr(self, "shpf_batches", ()):
            tail += (self.shared_view,)
        code(*args, c.Int32(batch), *self.scalars, *box, *tail, stream(self.device))
        final = getattr(self, "finals", {}).get(batch)
        if isinstance(final, EndLauncher):
            final(workspace, output, *box, tail[0], stream(self.device))
        elif final is not None:
            final(workspace, output, *box, stream(self.device))
        return out
