# SPDX-License-Identifier: Apache-2.0
"""kopt-front (KOPT_FRONT=1): the TP16 B8 MoE front and shared expert of `SharedFront` replaced by
kda/tasks/moe_front_ctx_tp16 @ b78d6ff, bit for bit Base's outputs:

- main stream (`route`): FrontWide, one fused kernel (the publish GEMM with Base's MMA chains and K order, the
  multicast publish, the polled top-16 routing and the latent copy; self fragments forwarded locally);
- side stream (`shared_expert`): Base's gate/up split-K arithmetic in 128-row, K=64 tiles (128.64.12), the chase's
  SiTU kernel, Base's down push GEMM with compact shared memory (2 CTAs per SM), then SelfDrain (re-arms this rank's
  own multicast copy of its fragments) before the side stream's join.

The chase's FRONT_EARLYGU capture-edge change (cutting the side stream's cross-call CUDA-graph dependency) is NOT
used: the graph and stream structure stay Base's (the chase's FRONT_EARLYGU=0 mode, check PASS, bench 1.1229).

Lazy module loading: SelfDrain spins until this rank's own fragments land, which FrontWide (a later launch on the
main stream) stores. Until FrontWide has been launched once on a device, an eager call enqueues SelfDrain after it
instead (and the main stream joins the side stream), so a first launch never waits behind a spinning kernel."""

import logging
import os

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass import Int32
from cutlass.cute.runtime import make_fake_stream

from ...common.host import architecture, fake, stream, to_cute
from . import kfront as F
from . import kshared as SH
from . import kshared_ktile as SK

logger = logging.getLogger(__name__)
TP, E, HIDDEN, H, SHARED, CAP, T = 16, 896, 7168, 3584, 384, 64, 8
VALID, SHARD_LAT, PACKED_ROWS = E // TP, H // TP, 288
NCTA, ROUTE0 = 176, 160   # stamp rows (FrontWide's compiled signature; stamps are compiled out)
GU_KTILE = "128.64.12"    # the chase's default gate/up tiles (Base's 4 K slices, MMA chain and split sum)
_compiled: dict = {}
_loaded: set = set()      # devices on which FrontWide and SelfDrain have been launched (modules loaded)
_said: set = set()


def _say(msg):
    if msg not in _said:
        _said.add(msg)
        logger.warning("kopt-front: %s", msg)


def _compile(dev):
    """FrontWide, SelfDrain and Situ as the chase's solution/kernel.py compiles them by default."""
    if dev in _compiled:
        return _compiled[dev]
    W = F.WIDTH
    with torch.accelerator.device_index(dev):
        gemm = cute.compile(F.FrontWide(False, True, True, 1), fake((8, HIDDEN)), fake((PACKED_ROWS, HIDDEN)),
                            fake((1, CAP, W)), c.Int64(0), c.Int32(0), c.Int32(0), fake((8, HIDDEN)),
                            fake((E,), None, c.Float32), fake((8, 16), None, c.Int32), fake((8, 16)), fake((8, H)),
                            c.Float32(1), c.Int64(0), c.Int64(0), fake((1, 8, W)),
                            fake((NCTA * F.NSTAMP + 16 * 256,), None, c.Int64), make_fake_stream())
        drain = cute.compile(F.SelfDrain(), fake((1, CAP, W)), c.Int32(0), c.Int32(0), make_fake_stream())
        situ = cute.compile(F.Situ(SHARED), fake((8, 2 * SHARED), None, c.Float32), fake((8, SHARED)),
                            c.Float32(4), c.Float32(25), make_fake_stream())
    _compiled[dev] = gemm, drain, situ
    return _compiled[dev]


def _why_not(sf, moe, packed, box, storage, batches, gu_t, dn_t):
    if sf.shared != SHARED:
        return f"TP {6144 // sf.shared}"
    if T not in batches:
        return None  # nothing to do, not a fallback
    if T in sf.split or T in sf.merged or T in sf.listed or T in sf.early:
        return "B8 is fused / merged / listed / gated here"
    if T not in sf.pushed:
        return "B8 does not push its down rows (K31_PUB8_DPUSH)"
    if not moe.moe_renormalize:
        return "routing without renormalization"
    if gu_t.get(T) != (64, 8, 4, 8) or dn_t.get(T) != (128, 8, 1, 3):
        return f"shared tactics {gu_t.get(T)} / {dn_t.get(T)}"
    if tuple(box.buffer.shape) != (1, CAP, F.WIDTH) or tuple(packed.shape) != (PACKED_ROWS, HIDDEN):
        return f"front mailbox {tuple(box.buffer.shape)} / packed {tuple(packed.shape)}"
    if packed.dtype != torch.bfloat16 or not packed.is_contiguous():
        return "packed front weight layout"
    experts = moe.shared_experts
    for w in (experts.gate_up_proj.weight, experts.down_proj.weight):
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            return "shared expert weight layout"
    if storage[5].stride(0) != HIDDEN:
        return "shared rows layout"
    return ""


def install(cls, shared_tactics, batch_table):
    """Wrap SharedFront: build the kopt handle for TP16 B8 in __init__; route B8 `route` / `shared_expert` to it."""
    base_init, base_route, base_shared = cls.__init__, cls.route, cls.shared_expert

    def __init__(self, moe, packed, box, storage, batches, beta, linear_beta, plan=None, counters=None, q=1,
                 listed=None):
        base_init(self, moe, packed, box, storage, batches, beta, linear_beta, plan=plan, counters=counters, q=q,
                  listed=listed)
        self._kopt = None
        gu_t, dn_t = (batch_table(t) for t in shared_tactics.get(self.shared, ("", "")))
        why = _why_not(self, moe, packed, box, storage, batches, gu_t, dn_t)
        if why is None:
            return
        if why:
            _say(f"Base path: {why}")
            return
        dev = packed.device
        experts = moe.shared_experts
        gate_up_w, down_w = experts.gate_up_proj.weight, experts.down_proj.weight
        gemm, drain, situ = _compile(dev.index)
        logits, gu, ids, wts, hh, out, latent = (t[:T] for t in storage)
        f = dict(dev=dev.index, gemm=gemm, drain=drain, situ=situ)
        with torch.accelerator.device_index(dev.index):
            # KOPT_FRONT_SIDE_PDL (default 1 = kopt-front as shipped): 0 launches the side stream's first kernel
            # (gate/up) without PDL. Same kernels and bits; under CUDA graphs it keeps the MoE tail's edge from the
            # experts programmatic (round 4 moe_experts_ctx3_tp16 KDA_SIDE_PDL=0). A graph-structure change: sign-off only.
            f["gate_up"] = SK.GateUpKTile(gate_up_w, GU_KTILE, pdl=os.environ.get("KOPT_FRONT_SIDE_PDL", "1") == "1")
            f["push"] = (SH.compile_compact_push(architecture(dev)), self.pushed[T][1])
            f["self_words"] = torch.full((1, 8, F.WIDTH // 2), -2147483648, dtype=torch.int32, device=dev)
            f["stamps"] = torch.zeros(NCTA * F.NSTAMP + 16 * 256, dtype=torch.int64, device=dev)
            f["dummy_x"] = torch.zeros(8, HIDDEN, dtype=torch.bfloat16, device=dev)
            f["bias"] = moe.gate.e_score_correction_bias.float().contiguous()
        f["gu"], f["hh"], f["out"] = gu, hh, out
        f["ret"] = ids, wts, latent
        f["situ_args"] = (to_cute(gu), to_cute(hh), self.scalars[1], self.scalars[2])
        f["drain_args"] = (self.box[0], self.box[2], self.box[3])
        # FrontWide(x, packed, box, mc, logit0, latent0, dummy x, bias, ids, weights, latent, scale, gate/up ptr,
        #           down ptr, self words, stamps, stream)
        f["gemm_args"] = (self.packed, *self.box, to_cute(f["dummy_x"]), to_cute(f["bias"]), to_cute(ids),
                          to_cute(wts), to_cute(latent), self.scalars[0], c.Int64(gate_up_w.data_ptr()),
                          c.Int64(down_w.data_ptr()), to_cute(f["self_words"].view(torch.bfloat16)),
                          to_cute(f["stamps"]))
        f["side"], f["drained"] = None, True
        self._kopt = f
        _say("FrontWide + shared expert in use for TP16 B8 (moe_front_ctx_tp16 @ b78d6ff, no graph-edge change)")

    def shared_expert(self, x, tail):
        f = getattr(self, "_kopt", None)
        if f is None or x.shape[0] != T:
            return base_shared(self, x, tail)
        s = stream(self.device)
        f["side"] = torch.cuda.current_stream(self.device)
        f["gate_up"].run(x, f["gu"])
        f["situ"](*f["situ_args"], s)
        self.down.run_push(f["push"], f["hh"], f["out"], tail.peers, *tail.ring, Int32(CAP))
        f["drained"] = f["dev"] in _loaded or torch.cuda.is_current_stream_capturing()
        if f["drained"]:
            f["drain"](*f["drain_args"], s)
        return f["out"], None

    def route(self, x):
        f = getattr(self, "_kopt", None)
        if f is None or x.shape[0] != T:
            return base_route(self, x)
        f["gemm"](to_cute(x), *f["gemm_args"], stream(self.device))
        if not f["drained"]:  # first eager B8 call on this device: SelfDrain after FrontWide, then join it
            main, side = torch.cuda.current_stream(self.device), f["side"]
            with torch.cuda.stream(side):
                f["drain"](*f["drain_args"], stream(self.device))
            main.wait_stream(side)
            f["drained"] = True
            _loaded.add(f["dev"])
        return f["ret"]

    cls.__init__, cls.route, cls.shared_expert = __init__, route, shared_expert
    cls.kopt_front = True
    return cls
