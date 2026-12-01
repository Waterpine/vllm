"""kopt-indexer (KOPT_INDEXER=1): Base's DSA indexer chain at TP16 x DCP16, 8 verify rows (one request, q = 8),
replaced by the round-4 chase kernels (kda/tasks/dsa_indexer_ctx_tp16 @ 0adee71, bit-exact vs Base): IndexFront
(`front`) and IndexerScore -> local select (push) -> ExchangeMerge (`index`).

This module is the chase's solution/kernel.py with its package imports made relative, plus integration changes:
- the indexer query rows / head weights go into the caller's buffers when given (`ctx.q_rows` / `ctx.head_w`: the
  QueryStage scratch, so a stock merge could still read them);
- the scorer's logits scratch (its last word is the reserve ticket counter), the B' rows and counts are shared per
  device (layers run in stream order; the selects reset the counter after their PDL wait), not per layer;
- every compiled kernel (front, scorers, selects, merge) is loaded during prepare (no lazy module load while
  other ranks poll);
- the scorer's GPC-reservation decision uses the requests' row ends instead of the block table's width (the
  deployment's table is the KV manager's padded row) [indexer.py];
- the GPC probe binary ships prebuilt (kopt_bin/), with a no-reservation fallback [reserve.py].
The deployment glue (QueryStage.run_front / IndexerStage.merge_rows hooks) is `glue.py`."""
import os

import cutlass  # noqa: E402
import torch  # noqa: E402

from . import front as F  # noqa: E402
from . import index as IX  # noqa: E402
from . import indexer as I  # noqa: E402
from . import topk_exchange as X  # noqa: E402
from . import fastselect as FS  # noqa: E402
from . import select2 as S2  # noqa: E402
from . import handoff as HO  # noqa: E402
from . import front_k as FK  # noqa: E402
from . import front_x as FX  # noqa: E402

FRONT_K = os.environ.get("DSA_FRONT_K", "0") == "1"  # IndexFront without a cluster (front_k.py)
FRONT_X = os.environ.get("DSA_FRONT_X", "0") == "1"  # IndexFront, normalized-x exchange form (front_x.py)

# select3 (select3.py, diagnostic): a cluster of 8 small CTAs per row, bounded by the scorer's group maxima. Exact
# (check_select3.py), but slower in the two-rank world: its CTAs share SMs with MlaQuery's and both slow down.
SELECT3 = os.environ.get("DSA_SELECT3", "0") == "1"
# The scorer's trigger before select3: "wait" (after its PDL wait: select3's CTAs fit beside the scorer's and are
# resident when it completes) or "end" (at its end).
SELECT3_TRIGGER = os.environ.get("DSA_SELECT3_TRIGGER", "wait")
SELECT3_CARVEOUT = os.environ.get("DSA_SELECT3_CARVEOUT", "1") == "1"  # the scorer and select3: max shared memory
# select4 (select4.py): one 512-thread CTA per row reading only the groups whose maximum reaches the bound.
# DSA_SELECT4=1: select4 for every length (diagnostic; the default mix below uses it for long rows).
SELECT4 = os.environ.get("DSA_SELECT4", "0") == "1"
SELECT4_TRIGGER = os.environ.get("DSA_SELECT4_TRIGGER", "auto")  # wait | end | auto (wait iff tiles > SMs)
FAST_SELECT = os.environ.get("DSA_FASTSELECT", "0") == "1"
SELECT2 = os.environ.get("DSA_SELECT2", "0") == "1"  # select2.LocalSelect: one 1024-thread CTA per row
SELECT_HYBRID = os.environ.get("DSA_SELECT_HYBRID", "1") == "1" and not (SELECT2 or FAST_SELECT or SELECT3 or SELECT4)
TRIGGER_AUTO_DEFAULT = os.environ.get("DSA_SCORE_TRIGGER", "auto") == "auto"
# select4 for the rows the one-CTA select2 does not hold (> SELECT_SHORT_KEYS keys: the 4-CTA cluster select
# otherwise), after a scorer variant that also writes the group maxima ("end" trigger: select4's early launch
# measured MlaQuery ~2 us slower). Shorter rows keep select2 and the plain scorer (select4 measured +0.5 us at 160K:
# the group maxima cost the scorer ~0.2 us, select2 is fast there). DSA_SELECT4_LONG=0: the cluster select.
SELECT4_LONG = os.environ.get("DSA_SELECT4_LONG", "0") == "1" and SELECT_HYBRID
# The mix (default): ONE scorer (the group maxima, "end" trigger) and two selects, chosen per call by the block
# table's width: select2 (one 1024-thread CTA, the keys converted in shared memory) up to SELECT4_FROM keys,
# select4 (only the groups reaching the group-max bound) above. Measured (same allocation, 2-3 runs each):
# select2 is the faster one at 160K (10K keys), select4 at 592K (-1.1 us), even at 352K. The fewest modules: every
# extra compiled + loaded module measured ~+0.35 us on every call (select4 compiled but unused), cause unknown.
SELECT4_MIX = (os.environ.get("DSA_SELECT4_MIX", "1") == "1" and SELECT_HYBRID and not SELECT4_LONG
               and TRIGGER_AUTO_DEFAULT)
SELECT4_FROM = int(os.environ.get("DSA_SELECT4_FROM", "16384"))  # select4 for block tables wider than this
# The mix's long-row select: select5 (select5.py: warp-cooperative candidates, no candidate list) instead of select4.
SELECT5 = os.environ.get("DSA_SELECT5", "0") == "1"
# The mix's long-row select: select6 (select6.py: the keys loaded speculatively beside the group maxima).
SELECT6 = os.environ.get("DSA_SELECT6", "0") == "1"
# The mix's long-row select: select7 (select7.py: the row copied into shared memory while the bound is computed).
SELECT7 = os.environ.get("DSA_SELECT7", "1") == "1"
# The mix with one scorer and one select: the group-max scorer and the long-row select (select7) for every width;
# select2 and the plain scorer are not compiled (two modules instead of four).
SELECT_ONE = os.environ.get("DSA_SELECT_ONE", "0") == "1"
# Mix: the plain scorer (no group maxima) before select2 (the group maxima measured +0.4 us at 160K).
SELECT4_PLAIN = os.environ.get("DSA_SELECT4_PLAIN", "1") == "1"
# The scorer's trigger per call (host metadata: the block table's width bounds the row's keys): "end" (the select
# launched at the scorer's end, MlaQuery's clusters first) when the scorer has fewer tiles than CTAs (MlaQuery can
# start early on the idle SMs) or the cluster select follows (its clusters would block MlaQuery's); else "wait"
# (every SM busy with the scorer anyway: the select launched early). DSA_SCORE_TRIGGER forces one.
TRIGGER_AUTO = os.environ.get("DSA_SCORE_TRIGGER", "auto") == "auto"
SELECT_SHORT_KEYS = int(os.environ.get("DSA_SELECT_SHORT_KEYS", "24576"))  # one CTA per row up to this many keys
SELECT_SHORT_SPECIALIZE = os.environ.get("DSA_SELECT_SHORT_SPECIALIZE", "1") == "1"
SELECT_KW = dict(clusters=int(os.environ.get("DSA_SEL_C", "4")), threads=int(os.environ.get("DSA_SEL_T", "256")),
                 split_from=int(os.environ.get("DSA_SEL_SPLIT", "1024")), cap=int(os.environ.get("DSA_SEL_CAP", "512")))

SD = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"


class Handle:
    pass


_SHARED = {}


def _shared(dev, name, shape, dtype):
    """One zeroed buffer per (device, name, shape, dtype), shared by every DSA layer (stream order)."""
    key = (dev.index, name, tuple(shape), dtype)
    if key not in _SHARED:
        _SHARED[key] = torch.zeros(shape, dtype=dtype, device=dev)
    return _SHARED[key]


_FRONTS = {}


LOGITS_LAYERS = 64  # the most DSA layers per device sharing one logits scratch


def _logits_view(dev, n):
    """This layer's view of the device's logits scratch: n int16, starting 64 elements (128 B) after the previous
    layer's. Every layer's last word (the scorer's reserve ticket counter, reserve.counter) is its own, as with the
    chase's per-layer scratch: a scorer takes its ticket before its PDL wait, so a counter shared across layers could
    be read before the previous DSA layer's select reset it. The logits / group maxima themselves (the first
    rows x pitch + 1/32 of that, written after the PDL wait) overlap between layers, as Base's shared scratch does."""
    base = _shared(dev, "logits", (n + LOGITS_LAYERS * 64,), torch.int16)
    k = _LOGITS_NEXT.get((dev.index, n), 0)
    assert k < LOGITS_LAYERS, "more DSA layers than LOGITS_LAYERS"
    assert 64 * LOGITS_LAYERS < n - (n // 8 + 1024), "the ticket words must lie past every layer's used logits"
    _LOGITS_NEXT[(dev.index, n)] = k + 1
    return base[64 * k: 64 * k + n]


_LOGITS_NEXT = {}


def _views(cache):
    """FusedIndexer's key / scale views of an MXFP4 indexer cache [blocks, 64, 68] uint8."""
    blocks, unit = cache.shape[0], cache.stride(0)
    keys = torch.as_strided(cache, (I.FP4_ROW, I.PAGE, blocks), (1, I.FP4_ROW, unit))
    words = cache.view(torch.int32)
    scales = torch.as_strided(words, (blocks, I.PAGE), (unit // 4, 1),
                              storage_offset=words.storage_offset() + I.PAGE * I.FP4_ROW // 4)
    return keys, scales


def _prepare(layer, ctx):
    """`layer`: common.layer_dict (wq_b, q_a_norm, k_norm_w / k_norm_b, eps, key_eps, ...); `ctx`: common.Ctx (this
    rank's exchange, rescue workspace and output rows, shared by every DSA layer)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import layout, to_cute
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import query_stage as QS
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    h = Handle()
    h.ctx, dev = ctx, ctx.device
    B, Q = ctx.rows, ctx.q
    h.B, h.Q = B, Q
    # --- IndexFront (query_stage._compile_front, "cluster" kind from the packed rows) -----------------------------
    wq = layer["wq_b"]
    if layer.get("wq_b_relayout") is not None:  # kopt: relaid out earlier (glue: before the KV cache is sized)
        wq = layer["wq_b_relayout"]
    elif FRONT_K or FRONT_X:  # front_k's relayout (the only copy of wq_b we keep)
        wq = FK.relayout_wq(wq)
    elif F.FRAG:  # the fragment form's relayout (the only copy of wq_b we keep)
        wq = F.relayout_wq(wq)
    _, key = QS.gate_columns(ctx.heads)
    assert key == ctx.key_col
    mx = mqa_logits_use_mx_scales()
    specs = layout(wq), layout(ctx.index_cache_spec)
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import fake
    from cutlass.cute.runtime import make_fake_stream
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import prepare_shared_carveout
    wq_f, index_kv = fake(*specs[0]), fake(*specs[1])
    projected = fake((B, ctx.pitch), (ctx.pitch, 1))
    slots = fake((B,), (1,), torch.int64, 8)
    norm = fake((I.DIM,), (1,), torch.float32, 4)
    q_out = fake((IX.Q_REPL * B, I.HEADS, I.DIM), None, torch.uint8)
    w_out = fake((IX.Q_REPL * B, I.HEADS), None, torch.bfloat16, 4)
    eps = cutlass.Float32(1e-6)
    fkey = (B, key, mx, specs, ctx.pitch, dev.index, FRONT_K, FRONT_X, IX.Q_REPL)
    assert IX.Q_REPL == 1 or not (FRONT_K or FRONT_X)
    if fkey not in _FRONTS:
        if FRONT_X:
            assert IX.is_fp4_cache(ctx.index_cache_spec)
            front = FX.IndexFrontX(B, key, key + I.DIM, mx=mx)
        elif FRONT_K:
            assert IX.is_fp4_cache(ctx.index_cache_spec)
            front = FK.IndexFrontK(B, key, key + I.DIM, mx=mx)
        else:
            front = F.IndexFront(B, key, key + I.DIM, mx=mx)
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake
        table_f = dynamic_fake(2, torch.int32)
        ends_f = fake((B,), (1,), torch.int32, 4)
        args = (projected, fake((1536,), (1,)), wq_f, norm, norm, index_kv, slots, q_out, w_out, eps, eps, table_f,
                ends_f, fake((HO.FLAGS,), (1,), torch.int32, 4), dynamic_fake(1, torch.int32), cutlass.Int64(0))
        with torch.accelerator.device_index(dev.index):
            k = cutlass.cute.compile(front, *args, make_fake_stream())
            _FRONTS[fkey] = prepare_shared_carveout(k, dev.index, 100)
    h.front = _FRONTS[fkey]
    h.wq_t = wq  # (keeps the relayout alive)
    h.wq = to_cute(wq)
    h.qnorm = to_cute(layer["q_a_norm"])
    h.key_norm = to_cute(layer["k_norm_w"], 4), to_cute(layer["k_norm_b"], 4)
    h.eps, h.key_eps = cutlass.Float32(layer["eps"]), cutlass.Float32(layer["key_eps"])
    # The indexer query rows (4 KiB per row: MXFP4 [32 x 64 B | 32 x 4 B scales]) and head weights (BF16 [B, 32]).
    # (index.Q_REPL copies: copy c in rows [c * B, (c + 1) * B); the scorer's CTA b reads copy b % Q_REPL)
    if getattr(ctx, "q_rows", None) is not None and IX.Q_REPL == 1:  # kopt: the QueryStage scratch rows
        h.q_rows, h.head_w = ctx.q_rows, ctx.head_w
        assert h.q_rows.dtype == torch.uint8 and tuple(h.q_rows.shape[1:]) == (I.HEADS, I.DIM), h.q_rows.shape
        assert h.head_w.dtype == torch.bfloat16 and h.head_w.shape[1] == I.HEADS and h.q_rows.shape[0] >= B
        assert h.q_rows.is_contiguous() and h.head_w.is_contiguous()
    else:
        h.q_rows = torch.zeros((IX.Q_REPL * B, I.HEADS, I.DIM), dtype=torch.uint8, device=dev)
        h.head_w = torch.zeros((IX.Q_REPL * B, I.HEADS), dtype=torch.bfloat16, device=dev)
    # The hand-off flag words (handoff.py): IndexFront's and the scorer's CTAs, tagged with the call's epoch.
    h.flags = torch.zeros(HO.FLAGS, dtype=torch.int32, device=dev)
    # --- the fused DCP indexer (FusedIndexer, packed, with the exchange) ------------------------------------------
    keys, scales = _views(ctx.index_cache_spec)
    h.pitch = ctx.logits_pitch
    h.logits = _logits_view(dev, ctx.max_rows * h.pitch)   # reserve(): rows x pitch (per-layer ticket word)
    # (reserve.counter: the scorer's ticket word, the logits scratch's last word; the front prefetches its line)
    h.ticket_word = cutlass.Int64(h.logits.data_ptr() + h.logits.numel() * 2 - 4)
    h.tops = _shared(dev, "tops", (ctx.max_rows * h.pitch // 8,), torch.int16)
    width = ctx.local_topk + ctx.local_topk // 32
    h.out = _shared(dev, "out", (ctx.max_rows, width), torch.int32)          # select_outputs (fill 0)
    h.valid = _shared(dev, "valid", (ctx.max_rows,), torch.int32)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    cargs = (B, Q, ctx.local_topk, sms, (tuple(keys.shape), tuple(keys.stride())),
             (tuple(scales.shape), tuple(scales.stride())), tuple(h.logits.shape), tuple(h.tops.shape), dev.index,
             False, h.pitch, True)
    with torch.accelerator.device_index(dev.index):
        if SELECT4_MIX:
            from . import select4 as S4
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, resolve_kernel
            assert SELECT4_FROM <= SELECT_SHORT_KEYS
            from . import reserve as RS
            reserve_kw = {}
            if RS.GPCS:
                # The last word is the ticket counter; logits and group maxima end well before it.
                assert h.logits.numel() > B * h.pitch + B * h.pitch // 32 + 2
                assert not (HO.FRONT_ON or HO.SCORE_ON)
                mask, count = RS.topology(dev.index)
                reserve_kw = dict(reserve_mask=mask, reserve_count=count)
            h.sms = sms
            h.score_wait = None
            h.score, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="end", group_max=True, **reserve_kw)
            h.score_plain = None
            if SELECT4_PLAIN and not SELECT_ONE:
                h.score_plain, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="end", **reserve_kw)
            h.local_short = None if SELECT_ONE else cutlass.cute.compile(
                S2.LocalSelect(B, ctx.local_topk, h.pitch, ctx.world,
                               max_keys=SELECT_SHORT_KEYS if SELECT_SHORT_SPECIALIZE else 65536, score_ctas=sms,
                               reset_counter=bool(RS.GPCS)),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake((B,), (1,), torch.int32, 4),
                fake((B, width), (width, 1), torch.int32, 4), fake((B,), (1,), torch.int32, 4),
                dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32), cutlass.Int32(0), cutlass.Int32(1),
                fake((HO.FLAGS,), (1,), torch.int32, 4), make_fake_stream())
            h.gmax = h.logits[B * h.pitch: B * h.pitch + B * h.pitch // 32]  # (the scorer's group maxima)
            cls = S4.LocalSelect4
            if SELECT5:
                from . import select5 as S5
                cls = S5.LocalSelect5
            if SELECT6:
                from . import select6 as S6
                cls = S6.LocalSelect6
            if SELECT7:
                from . import select7 as S7
                cls = S7.LocalSelect7
            h.select4 = cutlass.cute.compile(
                cls(B, ctx.local_topk, h.pitch, ctx.world, reset_counter=bool(RS.GPCS)),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake(tuple(h.gmax.shape), (1,), cutlass.Int16),
                fake((B,), (1,), torch.int32, 4), dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32),
                cutlass.Int32(0), cutlass.Int32(1), make_fake_stream())
            # Resolve every module during prepare: a later shape must not lazily load one while the partner runs.
            h.executors = [resolve_kernel(k, dev.index)[0] for k in (h.score, h.score_plain, h.local_short, h.select4)
                           if k is not None]
            h.merge = X.ExchangeMerge(ctx.exchange, ctx.rescue, B, ctx.topk, ctx.page, False)
            assert h.merge.select == "digits", h.merge.select
            return h
        if SELECT4:
            from . import select4 as S4  # (imported only when on)
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, resolve_kernel
            h.sms = sms
            h.score_wait = None
            if SELECT4_TRIGGER == "auto":
                h.score, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="end", group_max=True)
                h.score_wait, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="wait", group_max=True)
            else:
                h.score, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger=SELECT4_TRIGGER,
                                               group_max=True)
            h.gmax = h.logits[B * h.pitch: B * h.pitch + B * h.pitch // 32]  # (the scorer's group maxima)
            h.select4 = cutlass.cute.compile(
                S4.LocalSelect4(B, ctx.local_topk, h.pitch, ctx.world),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake(tuple(h.gmax.shape), (1,), cutlass.Int16),
                fake((B,), (1,), torch.int32, 4), dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32),
                cutlass.Int32(0), cutlass.Int32(1), make_fake_stream())
            # Resolve the modules during prepare (no lazy loading while the partner runs).
            h.executors4 = [resolve_kernel(k, dev.index)[0] for k in (h.score, h.score_wait, h.select4) if k]
            h.merge = X.ExchangeMerge(ctx.exchange, ctx.rescue, B, ctx.topk, ctx.page, False)
            assert h.merge.select == "digits", h.merge.select
            return h
        if SELECT3:
            from . import select3 as S3  # (imported only when on: the default path never loads it)
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, resolve_kernel
            trig = SELECT3_TRIGGER if TRIGGER_AUTO else None
            h.score, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger=trig, group_max=True)
            h.score_wait = None
            h.sms = sms
            h.gmax = h.logits[B * h.pitch: B * h.pitch + B * h.pitch // 32]  # (the scorer's group maxima)
            h.select3 = cutlass.cute.compile(
                S3.LocalSelect3(B, ctx.local_topk, h.pitch, ctx.world),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake(tuple(h.gmax.shape), (1,), cutlass.Int16),
                fake((B,), (1,), torch.int32, 4), dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32),
                cutlass.Int32(0), cutlass.Int32(1), make_fake_stream())
            # Resolve the modules during prepare (no lazy loading while the partner runs).
            h.executors3 = (resolve_kernel(h.score, dev.index)[0], resolve_kernel(h.select3, dev.index)[0])
            if SELECT3_CARVEOUT:  # (CuTe's launcher drops preferred_smem_carveout: as the driver attribute)
                from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import prepare_shared_carveout
                h.score = prepare_shared_carveout(h.score, dev.index, 100)
                h.select3 = prepare_shared_carveout(h.select3, dev.index, 100)
            h.merge = X.ExchangeMerge(ctx.exchange, ctx.rescue, B, ctx.topk, ctx.page, False)
            assert h.merge.select == "digits", h.merge.select
            return h
        gm = os.environ.get("DSA_SCORE_GMAX", "0") == "1"  # diagnostic: the group maxima written, unused
        h.score, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="end" if TRIGGER_AUTO else None,
                                       group_max=gm)
        h.score_wait = None
        h.sms = sms
        if TRIGGER_AUTO:
            h.score_wait, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="wait", group_max=gm)
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import resolve_kernel
            h.score_executors = (resolve_kernel(h.score, dev.index)[0], resolve_kernel(h.score_wait, dev.index)[0])
        h.local_short = None
        if SELECT2 or SELECT_HYBRID:
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake
            width = ctx.local_topk + ctx.local_topk // 32
            h.local_short = cutlass.cute.compile(
                S2.LocalSelect(B, ctx.local_topk, h.pitch, ctx.world,
                               max_keys=SELECT_SHORT_KEYS if SELECT_HYBRID and SELECT_SHORT_SPECIALIZE else 65536,
                               score_ctas=sms),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake((B,), (1,), torch.int32, 4),
                fake((B, width), (width, 1), torch.int32, 4), fake((B,), (1,), torch.int32, 4),
                dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32), cutlass.Int32(0), cutlass.Int32(1),
                fake((HO.FLAGS,), (1,), torch.int32, 4), make_fake_stream())
        if SELECT2:
            h.local = h.local_short
        elif FAST_SELECT:
            h.local = FS.compile_local(B, ctx.local_topk, h.pitch, ctx.world, dev.index, tuple(h.logits.shape),
                                       **SELECT_KW)
        else:
            _, h.local = I.compile_indexer(*cargs, page=ctx.page, fp4=True, exchange=ctx.world)
        if SELECT_HYBRID:
            # Resolve both CUDA modules during prepare: a later shape must not
            # cause lazy module loading while the partner rank is running.
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import resolve_kernel
            h.local_executors = (resolve_kernel(h.local_short, dev.index)[0], resolve_kernel(h.local, dev.index)[0])
        h.select4 = None
        if SELECT4_LONG:
            from . import select4 as S4
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, resolve_kernel
            h.score_g, _ = I.compile_indexer(*cargs, page=ctx.page, fp4=True, trigger="end", group_max=True)
            h.gmax = h.logits[B * h.pitch: B * h.pitch + B * h.pitch // 32]  # (the scorer's group maxima)
            h.select4 = cutlass.cute.compile(
                S4.LocalSelect4(B, ctx.local_topk, h.pitch, ctx.world),
                fake(tuple(h.logits.shape), (1,), cutlass.Int16), fake(tuple(h.gmax.shape), (1,), cutlass.Int16),
                fake((B,), (1,), torch.int32, 4), dynamic_fake(1, torch.int64), dynamic_fake(1, torch.int32),
                cutlass.Int32(0), cutlass.Int32(1), make_fake_stream())
            h.executors4 = (resolve_kernel(h.score_g, dev.index)[0], resolve_kernel(h.select4, dev.index)[0])
        h.merge = X.ExchangeMerge(ctx.exchange, ctx.rescue, B, ctx.topk, ctx.page, False)
    assert h.merge.select == "digits", h.merge.select
    return h


def front(h, call):
    """IndexFront on the main stream (QueryStage.run_front, "cluster" kind)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import stream, to_cute
    B = h.B
    rows = to_cute(h.q_rows[:IX.Q_REPL * B]), to_cute(h.head_w[:IX.Q_REPL * B], 4)
    key = to_cute(call.index_cache), to_cute(call.index_slots[:B], 8)
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_view
    args = (to_cute(call.projected), h.qnorm, h.wq, *h.key_norm, *key, *rows)
    h.front(*args, h.eps, h.key_eps, dynamic_view(call.index_table), to_cute(call.row_ends[:B], 4),
            to_cute(h.flags, 4), dynamic_view(h.ctx.exchange.epoch), h.ticket_word, stream(call.projected.device))


def index(h, call):
    """FusedIndexer.run_exchange: score this rank's keys, push the local top-N B' rows to every rank, merge every
    rank's into this rank's KV rows (`ctx.rows_out` / `ctx.valid_out`)."""
    index_phase_local(h, call)
    index_phase_merge(h, call)


def index_phase_local(h, call):
    """IndexerScore, then IndexerLocalTopk with its push (the 16-rank simulation runs the phases apart)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_view, stream, to_cute
    from cutlass import Int32, Int64
    B, Q, ctx = h.B, h.Q, h.ctx
    s = stream(call.projected.device)
    ends = call.row_ends[:B]
    table = call.index_table
    if Q > 1 and table.shape[0] == ends.shape[0]:
        table = table[::Q]                       # expanded per row
    packed, q_scales = IX.fp4_query_views(h.q_rows, B)
    query = packed.permute(2, 1, 0)              # [64 B, 32, rows]
    score = h.score
    width = table.shape[1] * ctx.page  # >= every row's local keys
    if SELECT4_MIX:
        if width <= SELECT4_FROM and h.score_plain is not None:
            score = h.score_plain
        score(to_cute(query), to_cute(h.head_w[:B].reshape(-1)), to_cute(call.index_keys),
              to_cute(call.index_scales), Int64(table.data_ptr()), Int32(table.stride(0)), Int32(table.shape[1]),
              to_cute(ends, 4), to_cute(h.logits), to_cute(h.tops), to_cute(q_scales, 4), to_cute(h.flags, 4),
              dynamic_view(ctx.exchange.epoch), s)
        xargs = _exchange_args(ctx.exchange)
        if width > SELECT4_FROM or h.local_short is None:
            h.select4(to_cute(h.logits), to_cute(h.gmax), to_cute(ends, 4), *xargs, s)
        else:
            h.local_short(to_cute(h.logits), to_cute(ends, 4), to_cute(h.out[:B], 4), to_cute(h.valid[:B], 4),
                          *xargs, to_cute(h.flags, 4), s)
        return
    select2_next = SELECT2 or SELECT4 or (SELECT_HYBRID and width <= SELECT_SHORT_KEYS)
    if h.score_wait is not None and select2_next and (width + I.TILE - 1) // I.TILE > h.sms:
        score = h.score_wait  # every scorer CTA has tiles and select2 follows
    long4 = SELECT4_LONG and width > SELECT_SHORT_KEYS and os.environ.get("DSA_SELECT4_UNUSED", "0") != "1"
    if long4:
        score = h.score_g  # (also the group maxima; "end" trigger)
    score(to_cute(query), to_cute(h.head_w[:B].reshape(-1)), to_cute(call.index_keys), to_cute(call.index_scales),
            Int64(table.data_ptr()), Int32(table.stride(0)), Int32(table.shape[1]), to_cute(ends, 4),
            to_cute(h.logits), to_cute(h.tops), to_cute(q_scales, 4), to_cute(h.flags, 4), dynamic_view(ctx.exchange.epoch),
            s)
    ex = ctx.exchange
    if SELECT4 or long4:
        h.select4(to_cute(h.logits), to_cute(h.gmax), to_cute(ends, 4), *_exchange_args(ex), s)
        return
    if SELECT3:
        h.select3(to_cute(h.logits), to_cute(h.gmax), to_cute(ends, 4), *_exchange_args(ex), s)
        return
    # A block-table row bounds every row's local length, without a device read
    # or host synchronization. Padded tables safely choose the cluster path.
    local = h.local
    if SELECT_HYBRID and table.shape[1] * ctx.page <= SELECT_SHORT_KEYS:
        local = h.local_short
    largs = (to_cute(h.logits), to_cute(ends, 4), to_cute(h.out[:B], 4), to_cute(h.valid[:B], 4),
             *_exchange_args(ex))
    if FAST_SELECT:
        local(*largs, s)
    else:
        local(*largs, to_cute(h.flags, 4), s)


def index_phase_merge(h, call):
    """ExchangeMerge (and, for saturated rows, the #63 rescue) of this rank's rows."""
    B, ctx = h.B, h.ctx
    ends = call.row_ends[:B]
    logits = h.logits[: B * h.pitch].view(torch.bfloat16).view(B, h.pitch)
    if call.max_local_len < logits.shape[1]:
        logits = logits[:, : call.max_local_len]
    h.merge(logits, ends, call.req_id, call.mla_table, call.stride_rows, ctx.rows_out[:B], ctx.valid_out[:B], None)


def _exchange_args(ex):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_view
    from cutlass import Int32
    return dynamic_view(ex.peers), dynamic_view(ex.epoch), Int32(ex.rank), Int32(ex.rows)


def prepare(layer, ctx):
    """`_prepare` (the chase's), then every compiled kernel of the handle loaded now (kopt integration: a first
    launch's lazy module load waits for the process's running kernels, some of which poll other ranks)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import resolve_kernel
    h = _prepare(layer, ctx)
    loaded = []
    for name in ("front", "score", "score_plain", "score_wait", "local_short", "local", "select4", "select3"):
        k = getattr(h, name, None)
        if k is None or not hasattr(k, "library"):
            continue
        resolve_kernel(k, ctx.device.index)
        loaded.append(name)
    merge = getattr(getattr(h, "merge", None), "kernel", None)
    if merge is not None and hasattr(merge, "library"):
        resolve_kernel(merge, ctx.device.index)
        loaded.append("merge")
    h.loaded = tuple(loaded)
    return h


def relayout(wq_b):
    """The front's copy of wq_b as `_prepare` would make it (None: the front reads wq_b itself)."""
    if FRONT_K or FRONT_X:
        return FK.relayout_wq(wq_b)
    if F.FRAG:
        return F.relayout_wq(wq_b)
    return None


def reserve(device, max_rows, pitch, local_topk):
    """`_prepare`'s shared per-device scratch, allocated now (kopt glue: before the KV cache is sized)."""
    dev = torch.device(device)
    _shared(dev, "logits", (max_rows * pitch + LOGITS_LAYERS * 64,), torch.int16)
    _shared(dev, "tops", (max_rows * pitch // 8,), torch.int16)
    width = local_topk + local_topk // 32
    _shared(dev, "out", (max_rows, width), torch.int32)
    _shared(dev, "valid", (max_rows,), torch.int32)
