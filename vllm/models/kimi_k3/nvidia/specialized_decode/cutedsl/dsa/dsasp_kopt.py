# SPDX-License-Identifier: Apache-2.0
"""kopt-dsasp (KOPT_DSASP=1): the KDA dsa_sparse_dcp_tp16 chase's fused kernel (bf32614, solution/fused.cu),
Base's SparseDcpDecodePx + pushed DcpValue in one launch, bit for bit (outputs, pushes to the 15 other DCP ranks,
q-mailbox and own-mailbox re-arm). Prebuilt for sm_103a; loaded with ctypes from kopt_lib/ next to this file and
launched with PDL on the current stream. Used only where it is exact: DCP16, 6 heads, the pushed "bf16" sparse
core, one request of 8 verify rows (SA c1), projection pitch 3040."""
import ctypes
import glob
import math
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.environ.get("KOPT_DSASP_LIB_DIR", os.path.join(HERE, "kopt_lib"))
B, H, DCP, QH, ROW, TOPK, PITCH, GATE_COL = 8, 6, 16, 128, 576, 2048, 3040, 2112
# DcpBox rows the prebuilt kernels address (fused.cu -DKOPT_CAP): the chase harness used 64; SA c1 deployment
# allocates max(PREPARED_MAX, batches, wide) = 256 rows.
CAPS = (64, 256)
_libs: dict = {}
_LOGGED: set = set()


def log(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        print(f"=== kopt-dsasp: {msg}", flush=True)


class Params(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "q", "kv", "rows", "valid", "proj", "lens", "out", "peers", "lse_peers", "box_partial", "box_lse", "w_uv",
        "stamps")] + [("scale_log2", ctypes.c_float), ("out_scale", ctypes.c_float), ("parity", ctypes.c_int),
                      ("rank", ctypes.c_int)]


def library(cap=256):
    if cap not in _libs:
        d = os.path.join(LIB_DIR, f"cap{cap}")
        libs = sorted(glob.glob(os.path.join(d, "libfused_*.so")))
        if len(libs) != 1:
            raise RuntimeError(f"kopt-dsasp: expected one prebuilt libfused_*.so in {d}, found {libs}")
        lib = ctypes.CDLL(libs[0])
        lib.dsa_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.dsa_launch.restype = ctypes.c_int
        lib.dsa_setup.restype = ctypes.c_int
        rc = lib.dsa_setup()
        if rc:
            raise RuntimeError(f"kopt-dsasp: dsa_setup failed: {rc}")
        lib.kopt_path = libs[0]
        _libs[cap] = lib
    return _libs[cap]


def make_params(box, parity, w_uv, scale_log2, k_scale, batch=B):
    """The launch's static fields from the layer's DcpBox / DcpMailbox (q mailbox, partial / LSE boxes and their
    peers), W_UV [H, 512, 128] (strides (131072, 1, 512)) and the scales."""
    mail = box.mailbox(batch)
    CAP = box.cap
    assert CAP in CAPS, CAP
    assert box.q.shape == (2, CAP, QH, ROW) and box.q.element_size() == 1 and box.q.is_contiguous(), box.q.shape
    assert mail.partial.shape == (2, DCP, CAP, H, 512) and mail.partial.is_contiguous(), mail.partial.shape
    assert mail.lse.shape == (2, DCP, CAP, H) and mail.lse.is_contiguous()
    assert mail.peers.numel() == DCP and mail.lse_peers.numel() == DCP
    assert w_uv.shape == (H, 512, 128) and w_uv.stride() == (131072, 1, 512) and w_uv.dtype == torch.bfloat16, (
        w_uv.shape, w_uv.stride())
    p = Params()
    p.q = box.q.data_ptr()
    p.peers, p.lse_peers = mail.peers.data_ptr(), mail.lse_peers.data_ptr()
    p.box_partial, p.box_lse = mail.partial.data_ptr(), mail.lse.data_ptr()
    p.w_uv = w_uv.data_ptr()
    p.stamps = None
    p.scale_log2, p.out_scale = float(scale_log2), float(k_scale)
    p.parity, p.rank = int(parity), int(box.rank)
    p.keep = (box, mail, w_uv)
    p.lib = library(CAP)
    return p


def launch(p, kv, rows, valid, projected, lens, out):
    assert kv.stride(0) * kv.element_size() == ROW and rows.shape == (B, TOPK) and rows.stride(1) == 1
    assert rows.dtype == torch.int32 and valid.dtype == torch.int32 and lens.dtype == torch.int32
    assert projected.shape[0] == B and projected.stride(0) == PITCH and projected.stride(1) == 1
    assert out.shape == (B, H * 128) and out.is_contiguous() and lens.numel() >= 1
    p.kv, p.rows, p.valid = kv.data_ptr(), rows.data_ptr(), valid.data_ptr()
    p.proj, p.lens, p.out = projected.data_ptr(), lens.data_ptr(), out.data_ptr()
    rc = p.lib.dsa_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream(out.device).cuda_stream))
    if rc:
        raise RuntimeError(f"kopt-dsasp: dsa_launch failed: {rc}")
    return out


def install(mod):
    """Rebind `PreparedDsa.run_dcp` (dsa.prepared) to run the fused kernel where it is exact."""
    cls = mod.PreparedDsa
    base_run_dcp = cls.run_dcp
    base_init = cls.__init__

    def eligible(self, batch, q, projected):
        box, fi = self.box, self.fi
        if box is None or fi is None or getattr(fi, "fmt", None) != "native":
            return False
        if (batch, q) != (B, B) or self.heads != H or box.size != DCP or box.cap not in CAPS or box.q_heads != QH:
            return False
        if not self.pushes(batch, q) or not self.indexer_stage.local_topk:
            return False
        if projected.stride(0) != PITCH or mod.gate_columns(self.heads)[0] != GATE_COL:
            return False
        return True

    def __init__(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        self.kopt_params = None
        if self.box is not None and self.fi is not None and self.box.cap in CAPS:
            library(self.box.cap)  # dsa_setup (the kernel's shared-memory attribute) outside graph capture

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        batch = projected.shape[0]
        if not eligible(self, batch, q, projected):
            if batch == B:
                fi = self.fi
                log(f"stock path at batch {batch} q {q}: heads {self.heads} fi {getattr(fi, 'fmt', None)} "
                    f"pushes {self.box is not None and self.pushes(batch, q)} local_topk "
                    f"{self.indexer_stage.local_topk} pitch {projected.stride(0)} box size/cap/q_heads "
                    f"{getattr(self.box, 'size', None)}/{getattr(self.box, 'cap', None)}/{getattr(self.box, 'q_heads', None)} "
                    f"gate col {mod.gate_columns(self.heads)[0]}")
            return base_run_dcp(self, projected, out, cache, slots, index_slots, metadata, q)
        log(f"fused kernel in use (batch {batch}, q {q}, mailbox cap {self.box.cap}, layer parity {self.parity})")
        # As Base's run_dcp + dcp_core (FlashInfer native sparse path, indexer-stage merged rows), with the
        # sparse decode + DcpValue pair replaced by the fused kernel.
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = mod.pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, value = self.kernels[batch, q]
        stage = self.query_stage
        publish = mod.publish_args(box, p)
        if (batch, q) in self.after_front:  # IndexFront, then the fork
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish)
        else:
            join = self.run_query(projected, cache, slots, q, publish)
            self.run_index(index, projected, index_slots, q)
        md = metadata
        kv, stride_rows = self.fi.rows(cache, md.block_size)
        merged = self.indexer_stage.merge_rows(stage.q_fp8, stage.head_w, md, stride_rows, batch, q)
        if merged is None:
            topk = self.indexer_core(projected, batch)
            interleave = self.indexer.cp_kv_cache_interleave_size
            merged = self.fi.convert(topk, md, batch, stride_rows, interleave)
        if join is not None:
            join()
        if self.kopt_params is None:
            layer = self.layer
            softmax = self.impl.scale * layer._q_scale_float * layer._k_scale_float
            scale_log2 = softmax * math.log2(math.e)
            self.kopt_params = make_params(box, p, stage.weights[4], scale_log2, layer._k_scale_float, batch)
        rows, valid = merged[0], merged[1]
        return launch(self.kopt_params, kv, rows[:batch], valid[:batch], projected, lengths[:reqs], out)

    cls.__init__ = __init__
    cls.run_dcp = run_dcp
    cls.kopt_dsasp = True
