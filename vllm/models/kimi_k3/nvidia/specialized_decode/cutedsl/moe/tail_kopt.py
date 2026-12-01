# SPDX-License-Identifier: Apache-2.0
"""kopt-tail (KOPT_TAIL=1): FastTail7 from the KDA moe_tail_exact_tp16 chase (c66f71e), bit-identical to
WaveMoeTailExact, for TP16 PUB8 published batches 5..8. Same mailbox contract: polls the 16 latent / RS sources
of `parity`, writes this rank's output rows by multicast (`out_mc`), re-arms rows [0, wrap) of the previous
layer's parity. Layers whose re-arm wraps past 8 rows (ordinal 0 with batches > 8) keep Base's kernel."""
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream
import cutlass
import cutlass.cute as cute

from ..common.host import fake, prepare_shared_carveout, stream, to_cute
from . import fast_tail7_kopt as fast_tail7

BATCHES = (5, 6, 7, 8)
CAP, H, HIDDEN, SHARD, TP = 64, 3584, 7168, 448, 16
STAMP_WORDS = 112 * 8 * 32
_codes, _stamps = {}, {}
_LOGGED: set = set()


def flat(t):
    return to_cute(t.reshape(-1), 16)


def compiled(batch, device):
    key = (batch, device)
    if key not in _codes:
        kern = fast_tail7.FastTail7(batch, stamps=False)
        bf = cutlass.BFloat16
        weight_elems = 7 * 8 * 64 * 512
        args = (fake((3 * TP * CAP * H,), None, bf), fake((3 * TP * CAP * SHARD,), None, bf),
                fake((weight_elems,), None, bf), fake((H,), None, bf),
                fake((STAMP_WORDS,), None, cutlass.Int64),
                Int64(0), Int32(0), Int32(0), Int32(0), Int32(0), Float32(1e-5), make_fake_stream())
        with torch.accelerator.device_index(device):
            code = cute.compile(kern, *args)
            _codes[key] = prepare_shared_carveout(code, device, 100)
    return _codes[key]


def stamp_buffer(device):
    if device not in _stamps:
        _stamps[device] = torch.zeros(STAMP_WORDS, dtype=torch.int64, device=device)
    return _stamps[device]


def pack(up):
    """The rank's up shard [448, 3584] BF16 -> FastTail7's zero-padded row-pair tiles (3.5 MiB)."""
    assert up.shape == (SHARD, H) and up.is_contiguous() and up.dtype == torch.bfloat16, (up.shape, up.dtype)
    padded = torch.zeros((7, 8, 64, 2, 32, 8), dtype=up.dtype, device=up.device)
    padded[:, :, :, :, :28, :].copy_(up.view(7, 64, 8, 2, 28, 8).permute(0, 2, 1, 3, 4, 5))
    assert fast_tail7.ROWPAIR
    return padded.view(7, 8, 32, 2, 2, 32, 2, 4).permute(0, 1, 2, 4, 6, 5, 7, 3).contiguous()


def install(rt):
    """Rebind `rt.MoeTailWeights` (tail_runtime) to a subclass that runs FastTail7 where it is exact."""
    Base = rt.MoeTailWeights

    class MoeTailWeights(Base):
        def __init__(self, tp, weight, gamma, eps, ordinal, count, batches, twoshots=(), dcp=1):
            super().__init__(tp, weight, gamma, eps, ordinal, count, batches, twoshots, dcp=dcp)
            self.kopt = {}
            if tp != TP or (self.wrap and self.wrap > 8):
                print(f"=== kopt-tail: ordinal {ordinal} keeps Base's tail (re-arm wrap {self.wrap} > 8 rows)",
                      flush=True) if tp == TP else None
                return
            fast = [b for b in batches if b in BATCHES and rt.pub8(tp, b) and b not in twoshots
                    and not rt.shares(tp, b, False)]
            if not fast:
                return
            dev = weight.device
            self.kopt_up = pack(weight.contiguous())
            parity, rearm = ordinal % 3, (ordinal - 1) % count % 3
            self.kopt_const = (flat(self.kopt_up), flat(gamma), flat(stamp_buffer(dev.index)))
            self.kopt_par = (Int32(parity), Int32(rearm))
            self.kopt_eps = Float32(eps)
            for b in fast:
                self.kopt[b] = (compiled(b, dev.index), Int32(self.wrap or b))
            self.kopt_heads = {}

        def run(self, box, expanded, weights, shared, code=None, batch=None):
            batch = batch or weights.shape[0]
            entry = self.kopt.get(batch) if code is None else None
            if entry is None:
                return super().run(box, expanded, weights, shared, code=code, batch=batch)
            head = self.kopt_heads.get(id(box))
            if head is None:
                up, gamma, stamps = self.kopt_const
                # MoeTailBox.args = (latent, RS) flat views; .tail = (peers, out, latent mc, out mc).
                latent, rs = box.args
                head = (latent, rs, up, gamma, stamps, box.tail[3], self.kopt_par[0], Int32(box.rank),
                        self.kopt_par[1])
                self.kopt_heads[id(box)] = head
                self.kopt_box = box  # keep the box (and its views' tensors) alive
            fn, wrap = entry
            if not _LOGGED:
                _LOGGED.add(1)
                print(f"=== kopt-tail: FastTail7 in use (first call: batch {batch}, ordinal parity "
                      f"{self.parity}, wrap {self.wrap or batch})", flush=True)
            fn(*head, wrap, self.kopt_eps, stream(expanded.device))

    rt.MoeTailWeights = MoeTailWeights
    return MoeTailWeights
