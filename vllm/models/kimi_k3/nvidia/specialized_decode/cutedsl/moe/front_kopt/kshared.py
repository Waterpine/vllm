"""The shared expert's gate/up GEMM: Base's SplitKGemm (tactic 64.8.4.8, FP32 out) whose weight warp, once it has
issued the first round of stages, asks L2 for the rest of the CTA's weight slice (tensor-map box prefetches).
The MMA warp, the K order, the split-K owner sum and the epilogue are Base's code unchanged, so the bits are Base's;
only when the weight bytes arrive changes (the 8-stage TMA pipeline streams them from L2 instead of paying DRAM
latency per stage)."""
import importlib
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

SD = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"
splitk = importlib.import_module(f"{SD}.gemm.splitk")
projection = importlib.import_module(f"{SD}.gemm.projection")
host = importlib.import_module(f"{SD}.common.host")


@dsl_user_op
def _tma_prefetch_l2(tensor_map, k0, row0, *, loc=None, ip=None):
    """L2 prefetch of the {64, rows} box of A at (k0, row0)."""
    code = "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0, {$1, $2}];"
    llvm.inline_asm(None, [tensor_map.ir_value(), k0.ir_value(), row0.ir_value()], code, "l,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class PrefetchSplitKGemm(splitk.SplitKGemm):
    @cute.experimental.jit
    def weight_warp(self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64, row0: cutlass.Int32,
                    k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        splitk._acquire_tensor_map(a_map)
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
            with cute.arch.elect_one():
                k0 = (k_tile_start + k_tile) * self.cta_k
                tile = s_tile[None, None, None, stage].iterator
                for atom in cutlass.range_constexpr(self.cta_k // splitk.ATOM_K):
                    box, mbar = tile + atom * self.cta_m * splitk.ATOM_K, bar_full + stage
                    k = k0 + atom * splitk.ATOM_K
                    splitk._tma_load_evict_first(box, mbar, a_map, k, row0)
            if k_tile == stages - 1:
                # the k tiles beyond the first round of stages: into L2 now, loaded when their stage frees
                with cute.arch.elect_one():
                    for later in cutlass.range(stages, k_tile_count, unroll=1):
                        k1 = (k_tile_start + later) * self.cta_k
                        for atom in cutlass.range_constexpr(self.cta_k // splitk.ATOM_K):
                            _tma_prefetch_l2(a_map, cutlass.Int32(k1 + atom * splitk.ATOM_K), row0)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        cute.arch.griddepcontrol_launch_dependents()
        self.drain(bar_empty, empty_phase, k_tile_count)


@cache
def compile_gate_up(tactic, arch):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = PrefetchSplitKGemm(tactic=splitk.SplitKTactic(*tactic))
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUp:
    """PreparedProjection.run for the gate/up at one batch, with the prefetching kernel."""

    def __init__(self, weight, tactic):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up(tuple(tactic), arch)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)

    def run(self, x, out):
        y = projection.matrix_view(out, output=True)
        self.code(self.view, projection.matrix_view(x), y, y, *self.extra, host.stream(self.weight.device))
        return out


class CompactPushGemm(splitk.SplitKPushGemm):
    """Base's shared down + RS push (tactic 128.8.1.3) launched with 112 KiB of dynamic shared memory instead of
    the opt-in maximum: its three A/B stages need 104448 B, then the barriers and TMEM pointer, so two CTAs (with
    the 1 KiB static allocation each) fit per SM. Kernel body, MMA order and peer stores unchanged (turn 4)."""

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, a_map: cutlass.Int64,
                 peers: cute.Tensor, parity: cutlass.Int32, rank: cutlass.Int32,
                 capacity: cutlass.Int32, stream):
        self.kernel(a, b, c, a_map, peers, parity, rank, capacity).launch(
            grid=(cute.ceil_div(c.layout.shape[0], self.cta_m),
                  cute.ceil_div(c.layout.shape[1], self.cta_n), c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape,
            smem=cute.Int64(112 * 1024), stream=stream, use_pdl=True)


@cache
def compile_compact_push(arch):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    kernel = CompactPushGemm(tactic=splitk.SplitKTactic(128, 8, 1, 3), tp=16)
    peers = make_fake_tensor(cutlass.Int64, (16,), (1,), assumed_align=16)
    args = (fake(1), fake(1), fake(0), cutlass.Int64(0), peers,
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(64), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class CompactSplitKGemm(splitk.SplitKGemm):
    """Base's gate/up kernel body unchanged, launched with only the dynamic shared memory its allocations need
    (`smem` bytes) instead of the opt-in maximum, so two CTAs fit per SM: one CTA's TMA issue streams ~80 GB/s,
    two per SM ~125 GB/s (scratch/lat/ingest.cu). Same tiles, K slices, MMA chains and split-K sum: Base's bits."""

    def __init__(self, *, tactic, smem):
        super().__init__(tactic=tactic)
        self.smem_bytes = smem

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor, a_map: cutlass.Int64,
                 stream):
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(cute.ceil_div(c.layout.shape[0], self.cta_m),
                  cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k, c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape, smem=cute.Int64(self.smem_bytes),
            stream=stream, use_pdl=True)


@cache
def compile_compact_gate_up(tactic, arch, smem):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = CompactSplitKGemm(tactic=splitk.SplitKTactic(*tactic), smem=smem)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


def gate_up_smem(tactic):
    """Dynamic shared memory of Base's SplitKGemm at `tactic` (allocation order of its kernel, 1 KB alignment
    slack for the operand buffers)."""
    m, n, split, stages = tactic
    a, b = stages * m * 128 * 2, stages * n * 128 * 2
    mailbox = (split - 1) * 128 * (m * n // 128) * 4
    return 1024 + a + b + 2 * stages * 8 + 4 * 8 + 4 + 128 + mailbox + 8 + 64


class GateUpCompact(GateUp):
    def __init__(self, weight, tactic):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        self.smem = gate_up_smem(tuple(tactic))
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_compact_gate_up(tuple(tactic), arch, self.smem)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)


# ------------------------------------------------------------------------------------------------------------------
# Diagnostics: Base's gate/up kernel with globaltimer stamps (FRONT_GUSTAMP=1; the `bias` argument, unused by Base's
# kernel, carries the stamp buffer: 8 u64 per CTA). Same instructions otherwise.
from cutlass import Int32, Int64, Uint64  # noqa: E402

utils = splitk.utils
sm100_utils = splitk.sm100_utils
tcgen05 = splitk.tcgen05
cute_ext = splitk.cute_ext


@dsl_user_op
def _stamp(address, slot, *, loc=None, ip=None):
    code = "{ .reg .b64 t; mov.u64 t, %globaltimer; st.global.u64 [$0], t; }"
    llvm.inline_asm(None, [(address + Int64(slot) * 8).ir_value()], code, "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _stamp_smid(address, *, loc=None, ip=None):
    code = "{ .reg .b32 s; .reg .b64 w; mov.u32 s, %smid; cvt.u64.u32 w, s; st.global.u64 [$0], w; }"
    llvm.inline_asm(None, [(address + Int64(7) * 8).ir_value()], code, "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class StampSplitKGemm(splitk.SplitKGemm):
    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor, a_map: cutlass.Int64):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
                                                       self.mma_tiler_mn)
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        sbase = mBias.iterator.toint() + Int64(bidx + 12 * block_idx[1]) * 256
        self._sb = sbase
        if cute.arch.thread_idx()[0] == 0:
            _stamp(sbase, 0)
            _stamp_smid(sbase)
        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_empty = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_mma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = splitk._smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = splitk._smem(cutlass.Int32, 1, 4).iterator
        mailbox = splitk._smem(cutlass.Float32, self.mailbox_elements, 128)
        bar_reduce = splitk._smem(cutlass.Int64, 1, 8).iterator
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()
        if cute.arch.thread_idx()[0] == 0:
            _stamp(sbase, 1)
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, k_blocks, k_tile_count)
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                             cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC),
                             mailbox, bar_reduce, split_rank)
            if cute.arch.thread_idx()[0] == 128:
                _stamp(sbase, 6)

    @cute.experimental.jit
    def weight_warp(self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64, row0: cutlass.Int32,
                    k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        splitk._acquire_tensor_map(a_map)
        with cute.arch.elect_one():
            _stamp(self._sb, 4)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
            with cute.arch.elect_one():
                k0 = (k_tile_start + k_tile) * self.cta_k
                tile = s_tile[None, None, None, stage].iterator
                for atom in cutlass.range_constexpr(self.cta_k // splitk.ATOM_K):
                    box, mbar = tile + atom * self.cta_m * splitk.ATOM_K, bar_full + stage
                    k = k0 + atom * splitk.ATOM_K
                    splitk._tma_load_evict_first(box, mbar, a_map, k, row0)
            if k_tile == stages - 1:
                with cute.arch.elect_one():
                    _stamp(self._sb, 22)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        cute.arch.griddepcontrol_launch_dependents()
        self.drain(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def activation_warp(self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
                        cta_v_map: cute.Layout, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        cute.arch.griddepcontrol_wait()
        with cute.arch.elect_one():
            _stamp(self._sb, 5)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
            cute_ext.tma_load(g_tile[None, None, k_tile_start + k_tile], s_tile[None, None, None, stage],
                              (bar_full + stage).value, cta_v_map=cta_v_map,
                              tma_operation_type=cute_ext.OperationTypeEnum.SM90_TMA_LOAD, update_expect_tx=False)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.drain(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def mma_warp(self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma: cute.TiledMma,
                 sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                 mma_inst_tile_k: cutlass.Constexpr, k_tile_count: cutlass.Int32):
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        splitk._fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            with cute.arch.elect_one():
                _stamp(self._sb, 8 + k_tile)
            if k_tile == 0:
                with cute.arch.elect_one():
                    _stamp(self._sb, 2)
            if k_tile == k_tile_count - 1:
                with cute.arch.elect_one():
                    _stamp(self._sb, 3)
            splitk._fence_tcgen05()
            for k_block in range(mma_inst_tile_k):
                accumulate = k_tile != 0 if k_block == 0 else True
                mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                cute_ext.dot(mma_atom, cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                             cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3), accumulator)
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        splitk._fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)


@cache
def compile_gate_up_stamped(tactic, arch):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = StampSplitKGemm(tactic=splitk.SplitKTactic(*tactic))
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpStamped(GateUp):
    def __init__(self, weight, tactic):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_stamped(tuple(tactic), arch)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)
        self.stamps = torch.zeros(48 * 32, 2, dtype=torch.int64, device=weight.device)

    def run(self, x, out):
        y = projection.matrix_view(out, output=True)
        sv = projection.matrix_view(self.stamps.view(torch.float32), output=True)
        self.code(self.view, projection.matrix_view(x), y, sv, *self.extra, host.stream(self.weight.device))
        return out


# ------------------------------------------------------------------------------------------------------------------
# The gate/up on the main stream (FRONT_WMAIN=1): FrontWide -> MainSplitKGemm -> the experts. FrontWide releases its
# dependents at entry, so this kernel launches while OprojFused still runs and its weight warp streams A while HBM is
# idle. Its activation warp waits for FrontWide's "hidden ready" flag (FrontWide's CTA 0 stores it with release
# semantics right after its griddepcontrol.wait) instead of a grid-dependency wait; every thread waits on the grid
# dependency (FrontWide's completion) before exiting, so the experts' griddepcontrol.wait still covers the front.
# The flag words (`bias` argument): [0] ready, [1] readers; the last of the `ctas` readers re-arms both.
@dsl_user_op
def _poll_flag(address, *, loc=None, ip=None):
    code = "{ .reg .pred p; .reg .b32 v; LAB_POLL: ld.acquire.gpu.global.u32 v, [$0]; setp.eq.u32 p, v, 0; "
    code += "@p bra LAB_POLL; fence.proxy.async.global; }"
    llvm.inline_asm(None, [address.ir_value()], code, "l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _count_rearm(address, ctas, *, loc=None, ip=None):
    code = "{ .reg .pred p; .reg .b32 old; atom.relaxed.gpu.global.add.u32 old, [$0+4], 1; setp.eq.u32 p, old, $1; "
    code += "@p st.relaxed.gpu.global.u32 [$0], 0; @p st.relaxed.gpu.global.u32 [$0+4], 0; }"
    llvm.inline_asm(None, [address.ir_value(), Int32(ctas - 1).ir_value()], code, "l,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _prefetch_l2_last(address, *, loc=None, ip=None):
    llvm.inline_asm(None, [address.ir_value()], "prefetch.global.L2::evict_last [$0];", "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class MainSplitKGemm(splitk.SplitKGemm):
    def __init__(self, *, tactic, ctas, cta_k=None, side=False, pf=0):
        super().__init__(tactic=tactic)
        self.ctas = ctas
        if cta_k is not None:   # finer pipeline tiles (shared_ktile): same MMAs, same order
            assert 1792 % cta_k == 0 and cta_k % 64 == 0
            self.cta_k = cta_k
        # side=True (FRONT_EARLYGU=5): the side stream's gate/up behind GuGate. Base's trigger placement (the weight
        # warp, once every k-tile is issued) and no grid-dependency wait at all: the flag alone orders the x reads
        # after OprojFused (FrontWide stores it after its own griddepcontrol.wait).
        self.side = side
        # pf=1 (FRONT_GUSIDEPF, side only): the idle warp 3 LSU-prefetches (L2, evict_last) the k-tiles the weight
        # warp loads after its first round of stages, while the CTA waits for the flag (before OprojFused ends)
        self.pf = pf
        assert not pf or side

    @cute.experimental.jit
    def prefetch_rows(self, mA: cute.Tensor, row0: cutlass.Int32, k_tile_start: cutlass.Int32,
                      k_tile_count: cutlass.Int32, lane: cutlass.Int32):
        """Lines of k-tiles [stages, count) of rows row0 .. row0 + cta_m (k-tile major, as the TMA consumes them)."""
        kdim = cute.size(mA, mode=[1])
        first = cutlass.Int32(self.num_ab_stage)
        halves = self.cta_k * 2 // 128
        lines_per_tile = self.cta_m * halves
        total = (k_tile_count - first) * lines_per_tile
        base = mA.iterator.toint()
        for i in cutlass.range(lane, total, 32, unroll=1):
            kt = first + i // lines_per_tile
            rem = i % lines_per_tile
            row = row0 + rem // halves
            k = (k_tile_start + kt) * self.cta_k + (rem % halves) * 64
            _prefetch_l2_last(base + (cutlass.Int64(row) * cutlass.Int64(kdim) + cutlass.Int64(k)) * 2)

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor, a_map: cutlass.Int64,
                 stream):
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(cute.ceil_div(c.layout.shape[0], self.cta_m),
                  cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k, c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")), stream=stream, use_pdl=True)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor, a_map: cutlass.Int64):
        if cutlass.const_expr(not self.side):
            cute.arch.griddepcontrol_launch_dependents()
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
                                                       self.mma_tiler_mn)
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        self._flag = mBias.iterator.toint()
        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_empty = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_mma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = splitk._smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = splitk._smem(cutlass.Int32, 1, 4).iterator
        mailbox = splitk._smem(cutlass.Float32, self.mailbox_elements, 128)
        bar_reduce = splitk._smem(cutlass.Int64, 1, 8).iterator
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, k_blocks, k_tile_count)
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                             cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC),
                             mailbox, bar_reduce, split_rank)
        elif warp_idx == 3:
            if cutlass.const_expr(self.pf):
                self.prefetch_rows(mA, bidx * self.cta_m, k_tile_start, k_tile_count, cute.arch.lane_idx())
        if cutlass.const_expr(not self.side):
            cute.arch.griddepcontrol_wait()   # the grid completes only after FrontWide (the experts' wait covers both)

    @cute.experimental.jit
    def activation_warp(self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor, cta_v_map: cute.Layout,
                        k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        """Base's activation warp; the grid-dependency wait replaced by FrontWide's hidden-ready flag."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        _poll_flag(self._flag)
        with cute.arch.elect_one():
            _count_rearm(self._flag, self.ctas)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
            cute_ext.tma_load(g_tile[None, None, k_tile_start + k_tile], s_tile[None, None, None, stage],
                              (bar_full + stage).value, cta_v_map=cta_v_map,
                              tma_operation_type=cute_ext.OperationTypeEnum.SM90_TMA_LOAD, update_expect_tx=False)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.drain(bar_empty, empty_phase, k_tile_count)


@cache
def compile_gate_up_main(tactic, arch, ctas):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = MainSplitKGemm(tactic=splitk.SplitKTactic(*tactic), ctas=ctas)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpMain(GateUp):
    def __init__(self, weight, tactic):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        self.ctas = weight.shape[0] // tactic[0] * tactic[2]
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_main(tuple(tactic), arch, self.ctas)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)
        self.flag = torch.zeros(4, 4, dtype=torch.float32, device=weight.device)   # words 0, 1: ready, readers
        self.flag_view = projection.matrix_view(self.flag, output=True)

    def run(self, x, out):
        y = projection.matrix_view(out, output=True)
        self.code(self.view, projection.matrix_view(x), y, self.flag_view, *self.extra, host.stream(self.weight.device))
        return out


@cache
def compile_gate_up_side(spec, arch, ctas, pf=0):
    rows, ktile, stages = map(int, spec.split('.'))

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = MainSplitKGemm(tactic=splitk.SplitKTactic(rows, 8, 4, stages), ctas=ctas, cta_k=ktile, side=True, pf=pf)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpSide(GateUp):
    """FRONT_EARLYGU=5: the shared gate/up (shared_ktile's 128.64.12: Base's MMAs, K slices and ordered sum) PDL-launched
    behind GuGate on the side stream. GuGate triggers once every FrontWide CTA is resident, so these CTAs take the
    SMs left after FrontWide's (OprojFused's producer clusters exit ~5 us before it ends) and their weight warp
    streams its first 12 k-tiles while HBM is idle. The activation warp acquires FrontWide's hidden-ready flag
    (`ctl` word 0, stored right after FrontWide's griddepcontrol.wait) before its x loads; the last of the 24
    readers re-arms words 0-1. Word 2 is FrontWide's residency count (GuGate resets it)."""

    def __init__(self, weight, spec, pf=0):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        rows = int(spec.split('.')[0])
        self.ctas = weight.shape[0] // rows * 4
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_side(spec, arch, self.ctas, pf)
        self.map = projection.weight_map(weight, rows)
        self.extra = (cutlass.Int64(self.map.data_ptr()),)
        self.flag = torch.zeros(4, 4, dtype=torch.float32, device=weight.device)   # int32 words: ready, readers, count
        self.flag_view = projection.matrix_view(self.flag, output=True)

    def run(self, x, out):
        y = projection.matrix_view(out, output=True)
        self.code(self.view, projection.matrix_view(x), y, self.flag_view, *self.extra, host.stream(self.weight.device))
        return out


# ------------------------------------------------------------------------------------------------------------------
# FRONT_GUWAIT=1/2: Base's gate/up whose weight warp holds its TMA issue until FrontWide's routing is done (a go flag:
# FrontWide clears it at entry and sets it once routing CTA 0 has its token routed), 1: before any stage, 2: after the
# first round of stages. The gate/up's 11 MB of HBM reads then leave the window in which this rank's own fragments
# travel the NVLink and the routing / copy CTAs poll L2 (the traffic slowed that by ~0.3 us). Same instructions
# otherwise (Base's bits); the wait times out after 20 us (a scheduling hint only, never a dependency).
_GO = {}


def go_flag(device):
    """The device's go word (one per GPU: the calls on a device are serialized by the side stream's join)."""
    index = torch.device(device).index or 0
    if index not in _GO:
        _GO[index] = torch.zeros(4, dtype=torch.int32, device=device)
    return _GO[index]


@dsl_user_op
def _wait_go(address, *, loc=None, ip=None):
    code = ("{ .reg .pred p; .reg .u32 v; .reg .u64 t0, t1, d; mov.u64 t0, %globaltimer; "
            "GO_LOOP: ld.acquire.gpu.global.u32 v, [$0]; setp.ne.u32 p, v, 0; @p bra.uni GO_DONE; "
            "mov.u64 t1, %globaltimer; sub.u64 d, t1, t0; setp.gt.u64 p, d, 20000; @p bra.uni GO_DONE; "
            "nanosleep.u32 128; bra.uni GO_LOOP; GO_DONE: }")
    llvm.inline_asm(None, [Int64(address).ir_value()], code, "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class FlagSplitKGemm(splitk.SplitKGemm):
    def __init__(self, *, tactic, flag, mode):
        super().__init__(tactic=tactic)
        self.flag, self.mode = flag, mode

    @cute.experimental.jit
    def weight_warp(self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64, row0: cutlass.Int32,
                    k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        splitk._acquire_tensor_map(a_map)
        if cutlass.const_expr(self.mode == 1):
            _wait_go(self.flag)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            if cutlass.const_expr(self.mode == 2):
                if k_tile == stages:
                    _wait_go(self.flag)
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes)
            with cute.arch.elect_one():
                k0 = (k_tile_start + k_tile) * self.cta_k
                tile = s_tile[None, None, None, stage].iterator
                for atom in cutlass.range_constexpr(self.cta_k // splitk.ATOM_K):
                    box, mbar = tile + atom * self.cta_m * splitk.ATOM_K, bar_full + stage
                    k = k0 + atom * splitk.ATOM_K
                    splitk._tma_load_evict_first(box, mbar, a_map, k, row0)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        cute.arch.griddepcontrol_launch_dependents()
        self.drain(bar_empty, empty_phase, k_tile_count)


@cache
def compile_flag_gate_up(tactic, arch, flag, mode):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = FlagSplitKGemm(tactic=splitk.SplitKTactic(*tactic), flag=flag, mode=mode)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpFlag(GateUp):
    def __init__(self, weight, tactic, mode):
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        self.flag = go_flag(weight.device)
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_flag_gate_up(tuple(tactic), arch, self.flag.data_ptr(), mode)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)


# ------------------------------------------------------------------------------------------------------------------
# FRONT_GULSU=w (turn 11): Base's gate/up kernel body unchanged, plus an LSU L2 prefetch of the CTA's later weight
# k-tiles (the ones its TMA pipeline loads after the first round of stages), issued at kernel start by the idle warp 3
# (w=1) or warps 3-7 (w=2; the epilogue warps before their first barrier). prefetch.global.L2::evict_last of
# 128-byte lines, k-tile major (TMA consumption order). The LSU path is not the TMA engine's queue, so the weight
# warp's box loads are not delayed; the HBM reads move earlier (before the experts' bandwidth-bound phase) and the
# later TMA loads hit L2. MMA, K order, split-K sum and epilogue are Base's: Base's bits.
@dsl_user_op
def _prefetch_l2_last(address, *, loc=None, ip=None):
    llvm.inline_asm(None, [address.ir_value()], "prefetch.global.L2::evict_last [$0];", "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _prefetch_l2(address, *, loc=None, ip=None):
    llvm.inline_asm(None, [address.ir_value()], "prefetch.global.L2 [$0];", "l", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class LsuSplitKGemm(splitk.SplitKGemm):
    def __init__(self, *, tactic, warps, first, last):
        super().__init__(tactic=tactic)
        self.pf_warps, self.pf_first, self.pf_last = warps, first, last

    @cute.experimental.jit
    def prefetch_rows(self, mA: cute.Tensor, row0: Int32, k_tile_start: Int32, k_tile_count: Int32, lane: Int32):
        """Lines of k-tiles [first, count) of rows row0 .. row0 + cta_m: line i = k-tile-major, row, half."""
        kdim = cute.size(mA, mode=[1])
        first = Int32(self.pf_first)
        if cutlass.const_expr(self.pf_first < 0):
            first = Int32(self.num_ab_stage)
        lines_per_tile = self.cta_m * (self.cta_k * 2 // 128)
        total = (k_tile_count - first) * lines_per_tile
        base = mA.iterator.toint()
        for i in cutlass.range(lane, total, 32 * self.pf_warps, unroll=1):
            kt = first + i // lines_per_tile
            rem = i % lines_per_tile
            row = row0 + rem // (self.cta_k * 2 // 128)
            half = rem % (self.cta_k * 2 // 128)
            k = (k_tile_start + kt) * self.cta_k + half * 64
            addr = base + (Int64(row) * Int64(kdim) + Int64(k)) * 2
            if cutlass.const_expr(self.pf_last):
                _prefetch_l2_last(addr)
            else:
                _prefetch_l2(addr)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor, a_map: cutlass.Int64):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
                                                       self.mma_tiler_mn)
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_empty = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_mma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = splitk._smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = splitk._smem(cutlass.Int32, 1, 4).iterator
        mailbox = splitk._smem(cutlass.Float32, self.mailbox_elements, 128)
        bar_reduce = splitk._smem(cutlass.Int64, 1, 8).iterator
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, k_blocks, k_tile_count)
        elif warp_idx == 3:
            self.prefetch_rows(mA, bidx * self.cta_m, k_tile_start, k_tile_count, cute.arch.lane_idx())
        elif warp_idx >= 4:
            if cutlass.const_expr(self.pf_warps > 1):
                self.prefetch_rows(mA, bidx * self.cta_m, k_tile_start, k_tile_count,
                                   cute.arch.thread_idx()[0] - 96)
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                             cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC),
                             mailbox, bar_reduce, split_rank)


@cache
def compile_gate_up_lsu(tactic, arch, warps, first, last):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = LsuSplitKGemm(tactic=splitk.SplitKTactic(*tactic), warps=warps, first=first, last=last)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpLsu(GateUp):
    """FRONT_GULSU=warps[.first[.last]]: LsuSplitKGemm (first k-tile to prefetch: -1 = the number of stages)."""

    def __init__(self, weight, tactic, spec):
        assert weight.is_contiguous()
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        parts = [int(v) for v in spec.split(".")]
        warps, first, last = parts[0], parts[1] if len(parts) > 1 else -1, parts[2] if len(parts) > 2 else 1
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_lsu(tuple(tactic), arch, 5 if warps == 2 else 1, first, last)
        self.map = projection.weight_map(weight, tactic[0])
        self.extra = (cutlass.Int64(self.map.data_ptr()),)


# ------------------------------------------------------------------------------------------------------------------
# FRONT_GUWIDE=rt.stages (turn 11): the shared gate/up on 16 CTAs (4 clusters of 4 K slices) instead of 24, so that
# with the front's 32 SMs released every one of the experts' 136 CTAs has an SM: the experts leave exactly 16 SMs to
# the shared expert, and with 24 gate/up SMs 8 experts CTAs waited for the gate/up's exit (~7.5 us; a footprint
# stand-in shows the layer pays ~0.45 us per us of that wait, a 16-SM footprint almost nothing).
# Each CTA runs Base's 64-row tactic for `rt` adjacent 64-row tiles at once: every pipeline stage holds the rt
# tiles' A boxes of the same K tile (and the one B tile), the MMA warp issues, per K=16 block, one MMA per tile into
# that tile's own TMEM accumulator (accumulate = 0 on the first block of K tile 0, as Base), so each output keeps
# Base's MMA chain over its K slice; the epilogue reduces each tile's 4 K-slice partials in Base's order
# ((s0 + s1) + s2) + s3 (peers' DSMEM partials, owner rank 0). Base's bits.
_store_v4 = splitk._store_shared_remote_v4
OWNER = splitk.OWNER_RANK


ACC_COLS = 16   # TMEM columns between the row tiles' accumulators (N = 8 each)


class WideSplitKGemm(splitk.SplitKGemm):
    def __init__(self, *, tactic, rt):
        super().__init__(tactic=tactic)
        self.rt = rt
        self.vpt1 = tactic.mma_m * tactic.mma_n // self.epilog_threads
        self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * self.vpt1 * rt
        self.expected_transaction_bytes = self.mailbox_elements * 4

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor, a_map: cutlass.Int64,
                 stream):
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(cute.ceil_div(c.layout.shape[0], self.cta_m * self.rt),
                  cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k, c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")), stream=stream, use_pdl=True)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor, a_map: cutlass.Int64):
        stages = self.num_ab_stage
        rt = self.rt
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
                                                       self.mma_tiler_mn)
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        sA = splitk._smem(ab_dtype, None, 1024,
                          sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages * rt))
        sB = splitk._smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages))
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_empty = splitk._smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_mma_epilog = splitk._smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = splitk._smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = splitk._smem(cutlass.Int32, 1, 4).iterator
        mailbox = splitk._smem(cutlass.Float32, self.mailbox_elements, 128)
        bar_reduce = splitk._smem(cutlass.Int64, 1, 8).iterator
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * (self.cta_m * rt), *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, k_blocks, k_tile_count)
        elif warp_idx >= 4:
            self.epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, mC, bidx * rt, n_idx, l_idx,
                             cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC),
                             mailbox, bar_reduce, split_rank)

    @cute.experimental.jit
    def weight_warp(self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64, row0: cutlass.Int32,
                    k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        """Base's weight warp; a stage holds the rt row tiles' A boxes of one K tile."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        splitk._acquire_tensor_map(a_map)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, stage_bytes * self.rt)
            with cute.arch.elect_one():
                k0 = (k_tile_start + k_tile) * self.cta_k
                for r in cutlass.range_constexpr(self.rt):
                    tile = s_tile[None, None, None, stage * self.rt + r].iterator
                    for atom in cutlass.range_constexpr(self.cta_k // splitk.ATOM_K):
                        box, mbar = tile + atom * self.cta_m * splitk.ATOM_K, bar_full + stage
                        splitk._tma_load_evict_first(box, mbar, a_map, k0 + atom * splitk.ATOM_K,
                                                     row0 + r * self.cta_m)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        cute.arch.griddepcontrol_launch_dependents()
        self.drain(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def mma_warp(self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma: cute.TiledMma,
                 sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                 mma_inst_tile_k: cutlass.Constexpr, k_tile_count: cutlass.Int32):
        """Base's MMA warp; per K=16 block one MMA per row tile into the tile's accumulator."""
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        splitk._fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accs = [cute.make_tensor(tmem_ptr + r * ACC_COLS, acc_layout)[None, None, None, 0]
                for r in range(self.rt)]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            splitk._fence_tcgen05()
            for k_block in range(mma_inst_tile_k):
                accumulate = k_tile != 0 if k_block == 0 else True
                mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                for r in cutlass.range_constexpr(self.rt):
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage * self.rt + r], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accs[r],
                    )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        splitk._fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                    mC: cute.Tensor, tile0: cutlass.Int32, n_idx: cutlass.Int32, l_idx: cutlass.Int32,
                    epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr, mailbox,
                    bar_reduce, split_rank: cutlass.Int32):
        """Base's epilogue for each of the rt accumulators; the peers' partials of all tiles in one DSMEM round."""
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        splitk._fence_tcgen05()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_views = [cute.make_tensor(tmem_ptr + r * ACC_COLS, acc_layout)[((None, None), 0, 0, 0)]
                     for r in range(self.rt)]
        acc_view = acc_views[0]
        epi_tile = (self.cta_m, self.cta_n)
        load_op = sm100_utils.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype,
                                               self.acc_dtype, epi_tile, False)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(load_op, acc_view)
        gD_epi = cute.flat_divide(cute.local_tile(mC, (self.cta_m, self.cta_n), (tile0, n_idx, l_idx)), epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        accs = [cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32) for _ in range(self.rt)]
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        splitk._fence_tcgen05()
        for r in cutlass.range_constexpr(self.rt):
            cute_ext.partition_and_copy(thr_t2r, acc_views[r], accs[r])
        cute.arch.fence_view_async_tmem_load()
        splitk._fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        vpt = cutlass.const_expr(cute.size(rmem_layout))
        vpp = cutlass.const_expr(self.epilog_threads * vpt * self.rt)   # values per peer
        if split_rank != OWNER:
            for r in cutlass.range_constexpr(self.rt):
                for i in cutlass.range_constexpr(0, vpt, 4):
                    words = (accs[r][i], accs[r][i + 1], accs[r][i + 2], accs[r][i + 3])
                    slot = mailbox.iterator + (split_rank - Int32(1)) * vpp
                    slot = slot + (r * self.epilog_threads + epi_tid) * vpt + i
                    _store_v4(*words, slot, bar_reduce, Int32(OWNER))
        else:
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            splitk._wait_cluster(bar_reduce, Int32(0))
            for peer in cutlass.range_constexpr(self.split_k - 1):
                for r in cutlass.range_constexpr(self.rt):
                    for i in cutlass.range_constexpr(vpt):
                        accs[r][i] = accs[r][i] + mailbox[peer * vpp + (r * self.epilog_threads + epi_tid) * vpt + i]
        if split_rank == OWNER:
            for r in cutlass.range_constexpr(self.rt):
                rD.store(accs[r].load().to(c_dtype))
                g_r = cute.flat_divide(cute.local_tile(mC, (self.cta_m, self.cta_n), (tile0 + r, n_idx, l_idx)),
                                       epi_tile)
                cute_ext.partition_and_copy(thr_t2r, rD, g_r[None, None, 0, 0])


@cache
def compile_gate_up_wide(tactic, arch, rt):
    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = WideSplitKGemm(tactic=splitk.SplitKTactic(*tactic), rt=rt)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class GateUpWide(GateUp):
    """FRONT_GUWIDE=rt.stages: WideSplitKGemm at 64-row tiles, 4 K slices, rt tiles per CTA."""

    def __init__(self, weight, spec):
        rt, stages = (int(v) for v in spec.split("."))
        tactic = (64, 8, 4, stages)
        assert weight.shape[0] % (64 * rt) == 0
        self.weight = weight
        self.view = projection.matrix_view(weight)
        arch = host.architecture(weight.device)
        with torch.accelerator.device_index(weight.device.index):
            self.code = compile_gate_up_wide(tactic, arch, rt)
        self.map = projection.weight_map(weight, 64)
        self.extra = (cutlass.Int64(self.map.data_ptr()),)
