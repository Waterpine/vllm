# SPDX-License-Identifier: Apache-2.0
"""kopt-oproj (KOPT_OPROJ=1): the TP16 B8 fused o-projection + one-shot all-reduce + AttnRes kernel
(`PreparedOproj`'s fused code and its `bind_ahead` variant) replaced by `fast_kopt.FastFused` from
kda/tasks/oproj_ctx_tp16 @ 004554f (kernel 7bb00f6): Base's arithmetic bit for bit (same MMA chains, K-part order,
all-reduce association, AttnRes), faster data movement, reading a re-laid-out copy of the o_proj weight (11 MB per
layer, made here once). Every other batch and every case the kernel was not built for stays on Base's code."""

import logging
import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import dynamic_fake, dynamic_view, fake, stream, to_cute
from . import fast_kopt

logger = logging.getLogger(__name__)
TP, CAP, N, K, B = 16, 64, 7168, 768, 8
LATE = 2  # the chase's default (OPROJ_LATE): late clusters whose weights are L2-prefetched
# KOPT_OPROJ_RELEASE: the fused kernel's PDL release point (the chase's default push0, tuned against Base's
# WsGemm successor; "entry" is Base's, which lets a successor that stages work before its wait (kopt-front's
# FrontWide) become resident early). Timing only: dependents still wait for completion.
RELEASE = os.environ.get("KOPT_OPROJ_RELEASE", "push0")
assert RELEASE in ("entry", "poll0", "seen0", "push0", "xchg0", "last"), RELEASE
_codes: dict = {}
_said: set = set()


def _say(msg):
    if msg not in _said:
        _said.add(msg)
        logger.warning("kopt-oproj: %s", msg)


def _compile(nb, has_delta, ahead_rows, device):
    """= the chase's solution/kernel.py `_compile` (no stamps, release RELEASE, tight poll)."""
    key = (nb, has_delta, ahead_rows, device)
    if key in _codes:
        return _codes[key]
    box = fake((TP, CAP, N), (CAP * N, N, 1))
    x, w = fake((B, K), (K, 1)), fake((N * K,), (1,))
    mc, slot, eps = cutlass.Int64(0), cutlass.Int32(0), cutlass.Float32(1e-6)
    row, weight = dynamic_fake(2), fake((N,), (1,))
    rows = (row, dynamic_fake(3), weight, weight, weight, row, None, None, eps, eps)
    if ahead_rows:
        rows += (weight, weight, fake((ahead_rows, N), None, torch.float32),
                 fake((ahead_rows, 2), None, torch.float32), eps)
    kernel = fast_kopt.FastFused(nb, has_delta=has_delta, ahead=ahead_rows > 0, late=LATE, stamp=False,
                                 release=RELEASE, poll="tight")
    with torch.accelerator.device_index(device):
        code = cute.compile(kernel, x, w, box, mc, slot, *rows, cutlass.Int64(0), make_fake_stream())
    _codes[key] = code
    return code


def install(cls):
    """Wrap PreparedOproj: build the fast kernel for TP16 B8 (fused, no MoE-front publish), route B8 calls to it."""
    base_init, base_bind, base_run = cls.__init__, cls.bind_ahead, cls.run

    def __init__(self, decoder, mailbox, batches, mla, front=None, twoshot=None):
        base_init(self, decoder, mailbox, batches, mla, front, twoshot)
        self.kopt = None
        shape = self.shapes.get(B)
        if mailbox.tp != TP or shape is None:
            return
        k, _, _, nb, delta, _, publish = shape
        weight = decoder.self_attn.o_proj.weight
        local_box, _ = mailbox.slot(decoder.layer_idx % 2)
        why = None
        if publish:
            why = "B8 publishes the MoE front rows"
        elif tuple(weight.shape) != (N, K) or k != K or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            why = f"o_proj weight {tuple(weight.shape)} {weight.dtype}"
        elif tuple(local_box.shape) != (TP, CAP, N) or not local_box.is_contiguous():
            why = f"mailbox view {tuple(local_box.shape)}"
        if why is not None:
            _say(f"Base path for layer {decoder.layer_idx}: {why}")
            return
        dev = weight.device
        with torch.accelerator.device_index(dev.index):
            w2 = fast_kopt.relayout(weight)
        self.kopt = dict(w2=w2, w=to_cute(w2), code=_compile(nb, delta, 0, dev.index), ahead=None,
                         st=cutlass.Int64(0))
        _say(f"FastFused in use for TP16 B8 (oproj_ctx_tp16 @ 004554f, release {RELEASE})")

    def bind_ahead(self, target, mixture, scal, rows):
        bound = base_bind(self, target, mixture, scal, rows)
        if getattr(self, "kopt", None) is not None and B in self.ahead:
            _, _, _, nb, delta, _, _ = self.shapes[B]
            self.kopt["ahead"] = _compile(nb, delta, mixture.shape[0], self.device.index)
            _say("FastFused ahead (next-layer AttnRes statistics) in use")
        return bound

    def run(self, local, prefix, blocks, out):
        kopt = getattr(self, "kopt", None)
        if kopt is None or local.shape[0] != B:
            return base_run(self, local, prefix, blocks, out)
        s = stream(self.device)
        rows = (dynamic_view(prefix), dynamic_view(blocks), *self.views, dynamic_view(out), None, None, *self.eps)
        x = to_cute(local)
        if B in self.ahead:
            if kopt["ahead"] is None:
                return base_run(self, local, prefix, blocks, out)
            kopt["ahead"](x, kopt["w"], *self.head, *rows, *self.ahead_views, kopt["st"], s)
        else:
            kopt["code"](x, kopt["w"], *self.head, *rows, kopt["st"], s)
        return out, prefix, blocks

    cls.__init__, cls.bind_ahead, cls.run = __init__, bind_ahead, run
    cls.kopt_oproj = True
    return cls
