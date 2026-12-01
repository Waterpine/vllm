# SPDX-License-Identifier: Apache-2.0
"""kopt-kdacore2 (KOPT_KDACORE=1 in setup set kopt-beatsa2): the KDA kda_core_ctx_tp16 chase (d579cc0, scored
through the real MoE front). Bit-identical to Base's KdaSplitB / grouped KdaFlushF32:
  core:  kernel_kopt2.KdaSplitB, Base's launch geometry and PDL schedule (48 CTAs in 8-CTA clusters, 192 threads,
         two CTAs per SM, release at entry) with token-split q/k, owner-side query reductions, packed FP32 state
         operations, transposed recurrence lanes; its F_B operand is a packed copy of the layer's f_b (196 KiB per
         layer). Used only where Base itself runs KdaSplitB with schedule 1.8.2.8.0.1: TP16 (6 heads), one request
         of q = 8, deferred RecoverSSM records, projection pitch 3216, gate mode 0.
  flush: kopt_lib2/libkda_*.so's grouped CUDA flush (8f6d684's, with fence_layer0 = 1: layer 0's CTAs fence their
         stores and release last, because the core reads its state / conv rows before its PDL wait). It runs only
         when armed by the step's first KDA core and that core's rows are the flush's layer 0; else Base's flush.
The chase's cross-layer next-layer L2 prefetch is off: each core gets a zero next-layer row (the kernel's own
"no next layer" sentinel), because deployment's per-layer slot tensors are not known at the previous layer's launch.
"""
import ctypes
import glob
import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, layout, stream, to_cute
from . import kernel_kopt2

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.environ.get("KOPT_KDACORE_LIB_DIR", os.path.join(HERE, "kopt_lib2"))
HEADS, K, Q, D, PITCH, MAX_LAYERS = 6, 128, 8, 768, 3216, 72
SCHEDULE = (1, 8, 2, 8, 0, 1)
FB_INDEX = 13  # F_B in PreparedKda._operands' launch order (before the scalars are inserted)
_lib = None
_STATE = {"armed": None}
_FLUSH: dict = {}
_RECORDS: dict = {}
_EXE: dict = {}
_LOGGED: set = set()
COUNTS = {"core": 0, "flush": 0}


def log(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        print(f"=== kopt-kdacore2: {msg}", flush=True)


class _FlushLayer(ctypes.Structure):
    _fields_ = [(f, ctypes.c_ulonglong) for f in ("state", "conv", "corr", "kg", "slot")] + \
               [(f, ctypes.c_longlong) for f in ("state_block", "conv_block", "corr_row", "kg_row")]


class _FlushParams(ctypes.Structure):
    _fields_ = [("L", _FlushLayer * MAX_LAYERS), ("a_log", ctypes.c_void_p), ("dt_bias", ctypes.c_void_p),
                ("record_rows", ctypes.c_void_p), ("pending", ctypes.c_void_p), ("conv_dim", ctypes.c_longlong),
                ("conv_token", ctypes.c_longlong), ("lower_bound", ctypes.c_float), ("null_slot", ctypes.c_int),
                ("layers", ctypes.c_int), ("probe", ctypes.c_void_p)] + \
               [(f, ctypes.c_void_p) for f in ("core0_f_b", "core0_conv_w", "core0_dt_bias", "core0_norm")] + \
               [("fence_layer0", ctypes.c_int)]


def library():
    global _lib
    if _lib is None:
        libs = sorted(glob.glob(os.path.join(LIB_DIR, "libkda_*.so")))
        if len(libs) != 1:
            raise RuntimeError(f"kopt-kdacore2: expected one prebuilt libkda_*.so in {LIB_DIR}, found {libs}")
        L = ctypes.CDLL(libs[0])
        L.kda_flush_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.kda_flush_params_size.restype = ctypes.c_int
        assert L.kda_flush_params_size() == ctypes.sizeof(_FlushParams)
        L.kopt_path = libs[0]
        _lib = L
    return _lib


def _f32(t, what):
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    log(f"{what} is {t.dtype} (contiguous={t.is_contiguous()}): using an FP32 copy")
    return t.detach().float().contiguous()


def pack_fb(fb):
    """F_B [768, 128] BF16 -> the core's MMA A-fragment order, viewed as [768, 128] (a weight copy)."""
    assert fb.shape == (D, K) and fb.dtype == torch.bfloat16 and fb.is_contiguous(), (fb.shape, fb.dtype)
    return fb.view(HEADS, 8, 2, 8, 8, 4, 2, 2).permute(0, 1, 4, 3, 5, 6, 2, 7).contiguous().view(D, K)


_SAME = ("heads", "gate_mode", "has_bias", "record", "lean", "early", "staged", "gate_staged", "tokens",
         "trigger_at_entry", "cluster", "lanes_per_row", "occupancy", "passes", "wave", "chunks", "evict", "chunked",
         "tuned")


def _executable(specs, device):
    key = (specs, device)
    if key not in _EXE:
        args = tuple(fake(shape, stride, dtype) for shape, stride, dtype in specs)
        scalars = (cutlass.Float32(v) for v in (-5, 128 ** -0.5, 1e-6))
        kernel = kernel_kopt2.KdaSplitB(HEADS, 1, 0, False, SCHEDULE, Q)
        with torch.accelerator.device_index(device):
            _EXE[key] = cute.compile(kernel, *args[:13], *scalars, *args[13:], make_fake_stream())
    return _EXE[key]


def prepare_core(prep, core, caches):
    """The layer's kopt core (operands and executable), or None (with the reason logged) where Base does not run
    KdaSplitB 1.8.2.8.0.1 for (1 request, q = 8)."""
    key = (1, Q)
    if core.heads != HEADS or core.has_bias or not core.records or not core.fused or key not in core.flushes:
        log(f"core not used: heads {core.heads} bias {core.has_bias} records {bool(core.records)} "
            f"fused {core.fused} flush key {key in core.flushes}")
        return None
    if tuple(core.policies.get(key, ())) != (PITCH, 0):
        log(f"core not used: {key} policy {core.policies.get(key)}")
        return None
    meta = dict(device="meta")
    projected = torch.empty((Q, PITCH), dtype=torch.bfloat16, **meta)
    out = torch.empty(Q, core.dim, dtype=torch.bfloat16, **meta)
    accepted = torch.empty(1, dtype=torch.int32, **meta)
    slots = torch.empty((1, 1), dtype=torch.int32, **meta)
    deferred = (torch.empty(1, dtype=torch.int32, **meta),
                torch.empty(core.records[0].shape[0], dtype=torch.int32, **meta))
    operands = core._operands(caches, projected, slots, out, accepted, deferred)
    specs = tuple(map(layout, operands))
    stock = prep.core(specs, core.heads, 0, core.has_bias, core.device.index, Q, True, True)
    mine = kernel_kopt2.KdaSplitB(HEADS, 1, 0, False, SCHEDULE, Q)
    diff = [a for a in _SAME if getattr(stock, a, None) != getattr(mine, a, None)]
    if type(stock).__name__ != "KdaSplitB" or diff:
        log(f"core not used: Base runs {type(stock).__name__} (differs in {diff})")
        return None
    conv_w, _, fb, a_log, dt, norm = core.weights
    packed = pack_fb(fb.detach().contiguous())
    nxt = torch.zeros(10, dtype=torch.int64, device=core.device)  # zero F_B: no next-layer prefetch
    ops = list(operands)
    assert ops[FB_INDEX] is fb
    ops[FB_INDEX] = packed
    ops.append(nxt)
    exe = _executable(tuple(map(layout, ops)), core.device.index)
    conv = caches[0] if core.conv_dim_first else caches[0].transpose(-1, -2)
    corr, kg = core.records
    _RECORDS[corr.data_ptr()] = corr
    _RECORDS[kg.data_ptr()] = kg
    return dict(exe=exe, fb=packed, next=nxt, state=caches[1].data_ptr(), conv=conv.data_ptr(),
                conv_w=_f32(conv_w, "conv_w"), dt=_f32(dt, "dt_bias"), norm=_f32(norm, "norm"))


def flush_params(contexts, slots, null_slot):
    """The grouped flush's parameter block over every layer of `contexts` (as commit.prepare_merged), or None."""
    layers = []
    for c, s in zip(contexts, slots):
        n = len(c.checkpoints)
        corr_addr, kg_addr = c.correction_cache_base_addrs.tolist(), c.kg_cache_base_addrs.tolist()
        corr_str, kg_str = c.correction_cache_block_strides.tolist(), c.kg_cache_block_strides.tolist()
        for i in range(n):
            st, cv = c.checkpoints[i], c.conv_states[i]
            corr, kg = _RECORDS.get(corr_addr[i]), _RECORDS.get(kg_addr[i])
            ok = (st.dtype == torch.float32 and st.shape[1:] == (HEADS, K, K) and st.stride()[1:] == (K * K, K, 1)
                  and cv.dtype == torch.float32 and cv.shape[1:] == (3 * D, Q + 2) and cv.stride(2) == 1
                  and cv.stride(1) == Q + 2 and cv.data_ptr() % 16 == 0 and (cv.stride(0) * 4) % 16 == 0
                  and corr is not None and kg is not None and corr.stride(0) == corr_str[i]
                  and kg.stride(0) == kg_str[i] and s.dim() == 1)
            if not ok:
                log(f"flush not used: layer {len(layers)} state {st.dtype} {tuple(st.shape)} conv {cv.dtype} "
                    f"{tuple(cv.shape)} {cv.stride()} records {corr is not None}/{kg is not None}")
                return None
            layers.append(_FlushLayer(st.data_ptr(), cv.data_ptr(), corr_addr[i], kg_addr[i], s.data_ptr(),
                                      st.stride(0) * 4, cv.stride(0) * 4, corr.stride(0) * 4, kg.stride(0) * 2))
    c0 = contexts[0].conv_states[0]
    if len(layers) > MAX_LAYERS or any(cv.stride()[1:] != c0.stride()[1:] for c in contexts for cv in c.conv_states):
        log(f"flush not used: {len(layers)} layers / mixed conv strides")
        return None
    if any(c.lower_bound != contexts[0].lower_bound for c in contexts):
        log("flush not used: mixed lower bounds")
        return None
    p = _FlushParams()
    for j, layer in enumerate(layers):
        p.L[j] = layer
    a_log = torch.cat([c.A_log.reshape(-1, HEADS) for c in contexts]).float().contiguous()
    dt_bias = torch.cat([c.dt_bias.reshape(-1, HEADS * K) for c in contexts]).float().contiguous()
    assert a_log.shape == (len(layers), HEADS) and dt_bias.shape == (len(layers), HEADS * K)
    p.a_log, p.dt_bias = a_log.data_ptr(), dt_bias.data_ptr()
    p.conv_dim, p.conv_token = c0.stride(1) * 4, c0.stride(2) * 4
    p.lower_bound, p.null_slot, p.layers = float(contexts[0].lower_bound), int(null_slot), len(layers)
    p.fence_layer0 = 1
    return dict(params=p, keep=(a_log, dt_bias, tuple(slots)))


def install(prep, commit):
    cls = prep.PreparedKda
    if getattr(cls, "kopt_kdacore2", False):
        return
    library()
    base_init, base_prepare, base_run = cls.__init__, cls.prepare_caches, cls.run
    base_prepare_merged, base_flush_merged = commit.prepare_merged, commit.flush_merged

    def __init__(self, attention, policies, conv_dim_first):
        base_init(self, attention, policies, conv_dim_first)
        self.kopt = None

    def prepare_caches(self, caches):
        out = base_prepare(self, caches)
        self.kopt = prepare_core(prep, self, caches)
        return out

    def run(self, projected, out, *, caches, slots, accepted=None, q=1, deferred=None):
        k = self.kopt
        conv = caches[0] if self.conv_dim_first else caches[0].transpose(-1, -2)
        if (k is None or accepted is None or deferred is None or q != Q or projected.shape[0] != Q
                or projected.stride() != (PITCH, 1) or out.shape != (Q, self.dim) or not out.is_contiguous()
                or caches[1].data_ptr() != k["state"] or conv.data_ptr() != k["conv"]):
            if k is not None and accepted is not None:
                log(f"core fallback: batch {projected.shape[0]} q {q} pitch {projected.stride(0)}")
            return base_run(self, projected, out, caches=caches, slots=slots, accepted=accepted, q=q,
                            deferred=deferred)
        # As Base's run for key (1, q): (1, q) is a flush key (prepare_core), so the step's first core folds the
        # pending replays first; arming lets flush_merged run the fenced CUDA flush for this core.
        if slots.stride() != (slots.shape[1], 1):  # e.g. a block-table slice
            slots = slots.contiguous()
        _STATE["armed"] = self
        try:
            deferred.flush()
        finally:
            _STATE["armed"] = None
        tensors = list(self._operands(caches, projected, slots[:1], out, accepted[:1],
                                      (deferred.record_rows[:1], deferred.pending)))
        tensors[FB_INDEX] = k["fb"]
        tensors.append(k["next"])
        views = tuple(to_cute(t, 16) for t in tensors)
        k["exe"](*views[:13], *self.scalars, *views[13:], stream(self.device))
        self.kopt_last = True
        COUNTS["core"] += 1
        return out

    def prepare_merged(contexts, slots):
        ok = base_prepare_merged(contexts, slots)
        key = commit._merge_key(contexts, slots)
        if ok and key not in _FLUSH:
            _FLUSH[key] = flush_params(contexts, slots, commit.NULL_BLOCK_ID)
        return ok

    def flush_merged(contexts, slots, record_rows, pending):
        core = _STATE["armed"]
        if core is not None and core.kopt is not None:
            entry = _FLUSH.get(commit._merge_key(contexts, slots))
            if entry is not None and slots[0].shape[0] == 1:
                p, k = entry["params"], core.kopt
                if p.L[0].state != k["state"] or p.L[0].conv != k["conv"]:
                    log("flush fallback: the arming core is not the flush's layer 0")
                else:
                    p.record_rows, p.pending = record_rows.data_ptr(), pending.data_ptr()
                    p.core0_f_b, p.core0_conv_w = k["fb"].data_ptr(), k["conv_w"].data_ptr()
                    p.core0_dt_bias, p.core0_norm = k["dt"].data_ptr(), k["norm"].data_ptr()
                    rc = _lib.kda_flush_launch(ctypes.byref(p), ctypes.c_void_p(
                        torch.cuda.current_stream(slots[0].device).cuda_stream))
                    if rc:
                        raise RuntimeError(f"kopt-kdacore2: kda_flush_launch failed: {rc}")
                    COUNTS["flush"] += 1
                    return True
        return base_flush_merged(contexts, slots, record_rows, pending)

    cls.__init__, cls.prepare_caches, cls.run = __init__, prepare_caches, run
    commit.prepare_merged, commit.flush_merged = prepare_merged, flush_merged
    cls.kopt_kdacore2 = True
