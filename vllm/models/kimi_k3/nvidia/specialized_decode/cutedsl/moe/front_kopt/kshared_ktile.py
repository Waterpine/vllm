"""Base-exact shared gate/up with finer pipeline stages.

The default 128.64.12 geometry retains Base's 24-CTA grid, four K=1792
slices, per-output sequence of 112 K=16 MMAs, and ordered FP32 split sum.
Only the grouping of loads and MMA/barrier handoffs changes: 28 stages of
K=64, with 12 in flight, instead of 14 stages of K=128 with six in flight.
FRONT_GUKTILE=0 selects the preceding Base 128.8.4.6 implementation.
"""
from .kshared import (cutlass, cute, torch, cache, splitk, projection, host,
                    make_fake_tensor, make_fake_stream, GateUp)


class KTileSplitKGemm(splitk.SplitKGemm):
    def __init__(self, *, tactic, cta_k, pdl=True):
        super().__init__(tactic=tactic)
        assert 1792 % cta_k == 0 and cta_k % 64 == 0
        self.cta_k = cta_k
        self.pdl = pdl

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor, a_map: cutlass.Int64,
                 stream):
        """Base's launch; pdl=False (diagnostic) launches without programmatic stream serialization."""
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(cute.ceil_div(c.layout.shape[0], self.cta_m),
                  cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k, c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape,
            smem=cute.Int64(splitk.utils.get_smem_capacity_in_bytes("sm_100")), stream=stream, use_pdl=self.pdl)


@cache
def compile_gate_up_ktile(spec, arch, keep=False, pdl=True):
    rows, ktile, stages = map(int, spec.split('.'))
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)
    y = fake(0, cutlass.Float32)
    kernel = KTileSplitKGemm(tactic=splitk.SplitKTactic(rows, 8, 4, stages), cta_k=ktile, pdl=pdl)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    options = f'--gpu-arch={arch}' + (' --keep-cubin --keep-ptx' if keep else '')
    return cute.experimental.compile(kernel, *args, options=options)


class GateUpKTile(GateUp):
    def __init__(self, weight, spec, pdl=True):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_ktile(spec, arch, pdl=pdl)
        self.map = projection.weight_map(weight, int(spec.split('.')[0]))
        self.extra = (cutlass.Int64(self.map.data_ptr()),)
