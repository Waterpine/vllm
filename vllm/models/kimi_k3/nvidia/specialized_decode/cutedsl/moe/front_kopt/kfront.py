"""The MoE front at T = 8 (TP16): the weight-stationary publish GEMM and the routing kernel.

v0: Base's WsGemm (`gemm/ws_gemm.py`, B = 8 geometry 16.7.16.3.2) and RouteSitu's route + copy roles
(`moe/front.py`, polled, B <= 8 path) as local copies, with optional globaltimer stamps (STAMP=1 builds only) so each
phase can be timed inside the chain. Same instructions, same bits."""
from typing import Any

import cutlass
import cutlass as c
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64

SD = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E402
    alloc, asm, at, bits_float, copy_g2s, float_bits, launch, load_words, mma_into, multicast_words, published,
    push_float, redux, store_words,
    routing_sigmoid, routing_add, routing_weight, smem_words, store_words, wait)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox import poll, rearm  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.ws_gemm import (  # noqa: E402
    positive_zero, positive_zero32)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.front import ordered, shared_add  # noqa: E402

WIDTH = 3584 + 2 * 896
NSTAMP = 16   # int64 words per CTA in the stamp buffer


@asm(Uint64)
def gtimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@asm(Uint64)
def clk():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm(Int32)
def test_wait(barrier, phase):
    """Non-suspending probe of an mbarrier phase (acquire, FRONT_SCOPE scope)."""
    scope = __import__("os").environ.get("FRONT_SCOPE", "cluster")
    code = "{ .reg .pred p; mbarrier.test_wait.parity.acquire." + scope + ".shared::cta.b64 p,[$1],$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (barrier, Int32(phase))


@cute.jit
def spin(barrier, phase):
    done = test_wait(barrier, phase)
    while done == 0:
        done = test_wait(barrier, phase)


SPIN = __import__("os").environ.get("FRONT_SPIN", "1") == "1"


@asm()
def nanosleep(ns):
    return "nanosleep.u32 $0;", "r,~{memory}", (Int32(ns),)


@cute.jit
def sleepy(barrier, phase, ns: cutlass.Constexpr[int]):
    done = test_wait(barrier, phase)
    while done == 0:
        nanosleep(ns)
        done = test_wait(barrier, phase)


def bwait(barrier, phase):
    return spin(barrier, phase) if SPIN else wait(barrier, phase)


@asm()
def prefetch_l2(address, size):
    """Bulk L2 prefetch of `size` bytes at global `address`."""
    return "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r,~{memory}", (Int64(address), Int32(size))


@asm()
def remote_arrive(bar, peer):
    """mbarrier arrive (release, cluster scope) on the barrier at `bar`'s offset in cluster CTA `peer`."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a,$0,$1; "
    code += "mbarrier.arrive.release.cluster.shared::cluster.b64 _,[a]; }"
    return code, "r,r,~{memory}", (bar, Int32(peer))


@asm()
def prefetch_line(address):
    """One 128 B L2 line prefetch through the LSU (not the TMA unit's queue)."""
    return "prefetch.global.L2 [$0];", "l,~{memory}", (Int64(address),)


@asm()
def st_release_u32(address, value):
    return "st.release.gpu.global.u32 [$0], $1;", "l,r,~{memory}", (Int64(address), Uint32(value))


@asm()
def red_add_u32(address, value):
    return "red.relaxed.gpu.global.add.u32 [$0], $1;", "l,r,~{memory}", (Int64(address), Uint32(value))


@asm(Uint32)
def ld_relaxed_u32(address):
    return "ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l,~{memory}", (Int64(address),)


@asm()
def st_relaxed_u32(address, value):
    return "st.relaxed.gpu.global.u32 [$0], $1;", "l,r,~{memory}", (Int64(address), Uint32(value))


@asm()
def atom_max_u64(pointer, value):
    return "red.relaxed.gpu.global.max.u64 [$0], $1;", "l,l,~{memory}", (pointer, Uint64(value))


@asm(Uint32)
def smid():
    return "mov.u32 $0, %smid;", "=r", ()


@asm()
def st_u64(pointer, value):
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (pointer, Uint64(value))


@cute.jit
def front_cell(mailbox, token, col):
    """Select the current call's own fragment, or the actual multicast mailbox for a remote rank."""
    if cutlass.const_expr(isinstance(mailbox, tuple)):
        remote, local, slot, base = mailbox[:4]
        ptr = remote.iterator + token * WIDTH + col
        own = ((col >= base) & (col < base + 224)) | ((col >= 3584 + 2 * slot) & (col < 3584 + 2 * slot + 112))
        if own:
            ptr = local.iterator + token * WIDTH + col
        return ptr
    else:
        return mailbox.iterator + token * WIDTH + col


@cute.jit
def front_load(mailbox, token, col):
    if cutlass.const_expr(isinstance(mailbox, tuple) and len(mailbox) == 6):
        remote, _, slot, _, own, bar = mailbox
        words = (Uint32(0x80000000),) * 4
        if (col >= 3584 + 2 * slot) & (col < 3584 + 2 * slot + 112):
            if test_wait(bar, 0) != 0:
                words = load_words(own.iterator + (col - 3584 - 2 * slot) // 2, count=4, shared=True)
        else:
            words = load_words(remote.iterator + token * WIDTH + col, count=4, volatile=True)
        return words
    else:
        return load_words(front_cell(mailbox, token, col), count=4, volatile=True)


@cute.jit
def front_rearm(mailbox, token, col):
    if cutlass.const_expr(isinstance(mailbox, tuple) and len(mailbox) == 6):
        remote, _, slot, _, _, _ = mailbox
        if (col < 3584 + 2 * slot) | (col >= 3584 + 2 * slot + 112):
            rearm(remote.iterator + token * WIDTH + col)
    else:
        rearm(front_cell(mailbox, token, col))


class FrontGemm:
    """Base's WsGemm, grouped path (tg > 0), fixed to n = 288, k = 7168, m = 8, rt = 3, kq = 2, ks = 16, ch = 2."""

    def __init__(self, stamp=False, geometry=(3, 2, 16), early=False):
        rt, kq, ks = geometry  # 16-row tiles per CTA, K quarters per CTA, cluster K split: kq * ks = 32 parts
        assert kq * ks == 32
        n, k, m, staged, split, valid, tg, ch = 288, 7168, 8, 0, 64, 56, 16, 2
        self.stamp, self.early = stamp, early
        self.n, self.k, self.m, self.rt, self.kq = n, k, m, rt, kq
        self.split, self.valid, self.ks = split, valid, ks
        self.staged, self.kb = staged, k // (32 * kq * ks)
        self.rb, self.nt = self.kb - staged, (m + 7) // 8
        self.ng = min(self.nt, tg // 8)
        self.groups, self.chains = -(-self.nt // self.ng), ch
        self.grid, self.threads = n // (16 * rt) * ks, 32 * rt * kq
        self.blocks, self.parts = self.nt * rt, ks * kq
        self.slots = -(-self.blocks // ks)
        self.slice = k // ks
        self.pitch = self.slice // 2 + 16

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, self.ks, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, args):
        x, w = args[0:2]
        smem = cutlass.utils.SmemAllocator()
        block, _, _ = cute.arch.block_idx()
        cta, kpart = block // self.ks, block % self.ks
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        tile, quarter = warp // self.kq, warp % self.kq
        row = (cta * self.rt + tile) * 16 + group
        kofs = (kpart * self.kq + quarter) * self.kb * 32 + part * 8
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        shape = (self.nt, self.rt, self.kq, 8, 17)
        red = smem.allocate_tensor(Float32, cute.make_layout(shape), 16)
        xs = alloc(smem, Uint32, (self.nt * 8, self.pitch))
        bars = alloc(smem, Uint64, (self.groups,), 8)
        recv = alloc(smem, Uint32, (self.slots, self.parts, 32, 4))
        owned = alloc(smem, Uint64, (self.slots,), 8)
        if tid == 0:
            for g in cutlass.range_constexpr(self.groups):
                cute.arch.mbarrier_init(bars.iterator + g, 1)
            for s in cutlass.range_constexpr(self.slots):
                if s * self.ks + kpart < self.blocks:
                    cute.arch.mbarrier_init(owned.iterator + s, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(owned.iterator + s, self.parts * 512)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        wp = w.iterator + row * self.k + kofs
        wr = {}
        for j in cutlass.range_constexpr(self.rb):
            for h in cutlass.range_constexpr(2):
                wr[j, h] = load_words(wp + h * 8 * self.k + j * 32, count=4, evict_first=True)
        cute.arch.griddepcontrol_wait()
        t1 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t1 = gtimer()
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        if warp == 0:
            self.stage_x(x, xs, bars, kpart, lane)
        cute.arch.cp_async_wait_group(0)
        t2 = Uint64(0)
        t3 = Uint64(0)
        for g in cutlass.range_constexpr(self.groups):
            acc = cute.make_rmem_tensor((self.ng, self.chains, 4), Float32)
            acc.fill(0)
            wait(bars.iterator + g)
            if cutlass.const_expr(self.stamp):
                t2 = gtimer()
            for j in cutlass.range_constexpr(self.kb):
                wa, wb = wr[j, 0], wr[j, 1]
                for t in cutlass.range_constexpr(self.tiles(g)):
                    token = (g * self.ng + t) * 8 + group
                    col = (quarter * self.kb + j) * 16 + part * 4
                    xv = smem_words(at(xs, token, col))
                    for h in cutlass.range_constexpr(2):
                        ch = (j * 2 + h) % self.chains
                        a = (wa[2 * h], wb[2 * h], wa[2 * h + 1], wb[2 * h + 1])
                        b = (xv[2 * h], xv[2 * h + 1])
                        mma_into(acc[t, ch, None], a, b, bf16=True)
            if cutlass.const_expr(g == 0):
                cute.arch.cluster_wait()  # owners' barriers are armed
            for t in cutlass.range_constexpr(self.tiles(g)):
                values = []
                for v in cutlass.range_constexpr(4):
                    value = acc[t, 0, v]
                    for ch in cutlass.range_constexpr(1, self.chains):
                        value = value + acc[t, ch, v]
                    values.append(value)
                blk = (g * self.ng + t) * self.rt + tile
                s, peer = blk // self.ks, blk % self.ks
                dst = at(recv, s, kpart * self.kq + quarter, lane, 0)
                push_float(dst, tuple(values), owned.iterator + s, peer)
            if cutlass.const_expr(self.stamp):
                t3 = gtimer()
        self.settle(args, red, recv, owned, cta, kpart, warp, lane, self.groups - 1)
        if cutlass.const_expr(self.stamp):
            if tid == 0:
                base = args[6].iterator + block * NSTAMP
                st_u64(base, Uint64(smid()))
                st_u64(base + 1, t0)
                st_u64(base + 2, t1)
                st_u64(base + 3, t2)
                st_u64(base + 4, t3)
                st_u64(base + 5, gtimer())

    def tiles(self, g):
        return min(self.ng, self.nt - g * self.ng)

    @cute.jit
    def stage_x(self, x, xs, bars, kpart, lane):
        if lane == 0:
            for g in cutlass.range_constexpr(self.groups):
                tokens = min(self.m, (g + 1) * self.ng * 8) - g * self.ng * 8
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + g, tokens * self.slice * 2)
        cute.arch.sync_warp()
        for i in cutlass.range_constexpr(-(-self.m // 32)):
            token = i * 32 + lane
            if i * 32 + 31 < self.m or token < self.m:
                src = x.iterator + token * x.stride[0] + kpart * self.slice
                bar = bars.iterator + token // (8 * self.ng)
                copy_g2s(at(xs, token, 0), src, self.slice * 2, bar)

    @cute.jit
    def settle(self, args, red, recv, owned, cta, kpart, warp, lane, g: cutlass.Constexpr):
        for t in cutlass.range_constexpr(self.tiles(g)):
            for tile in cutlass.range_constexpr(self.rt):
                blk = (g * self.ng + t) * self.rt + tile
                s = blk // self.ks
                if (kpart == blk % self.ks) & (warp == s % (self.rt * self.kq)):
                    wait(owned.iterator + s)
                    total = cute.make_rmem_tensor(4, Float32)
                    for p in cutlass.range_constexpr(self.parts):
                        words = smem_words(at(recv, s, p, lane, 0))
                        for v in cutlass.range_constexpr(4):
                            value = bits_float(words[v])
                            total[v] = value if p == 0 else total[v] + value
                    tt = g * self.ng + t
                    for v in cutlass.range_constexpr(4):
                        col = lane // 4 + v // 2 * 8
                        red[tt, tile, 0, 2 * (lane % 4) + v % 2, col] = total[v]
                    cute.arch.sync_warp()
                    token = tt * 8 + lane // 2
                    if (lane < 16) & (token < self.m):
                        half = lane % 2 * 8
                        values = [red[tt, tile, 0, lane // 2, half + j] for j in range(8)]
                        col = (cta * self.rt + tile) * 16 + half
                        self.epilogue(args, token, col, values)

    @cute.jit
    def epilogue(self, args, token, col, values):
        out, mc, slot, base = args[2:6]
        if col < self.valid:
            for v in cutlass.range_constexpr(2):
                words = tuple(positive_zero32(values[4 * v + i]) for i in range(4))
                offset = token * out.shape[2] + 3584 + 2 * (slot + col + 4 * v)
                multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")
        elif col >= self.split:
            column = base + col - self.split
            words = tuple(positive_zero(*values[i: i + 2]) for i in range(0, 8, 2))
            offset = token * out.shape[2] + column
            multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")


class Route:
    """RouteSitu's route + copy roles at B = 8, polled logits (Base's code path, late release)."""

    def __init__(self, renorm=True, stamp=False):
        self.batch, self.experts, self.renorm, self.stamp = 8, 896, renorm, stamp

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 2 * self.batch, 256)

    @cute.kernel
    def kernel(self, args):
        bias, ids, weights, mailbox, latent, scale, stamps = args
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        token, role = cta % self.batch, cta // self.batch
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        if role == 0:
            self.route(bias, ids, weights, scale, token, tid, mailbox, stamps, cta, t0)
        else:
            base = mailbox.iterator + token * mailbox.shape[2] + tid * 8
            pst = stamps.iterator + 16 * NSTAMP + cta * 256 + tid if self.stamp else None
            if tid < 192:
                self.copy(base, latent, token, tid, 2, pst)
            else:
                self.copy(base, latent, token, tid, 1, pst)
            if cutlass.const_expr(self.stamp):
                cute.arch.sync_threads()
                if tid == 0:
                    sb = stamps.iterator + cta * NSTAMP
                    st_u64(sb, Uint64(smid()))
                    st_u64(sb + 1, t0)
                    st_u64(sb + 5, gtimer())
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def copy(self, base, latent, token, tid, count: c.Constexpr[int], pstamp=None):
        got = poll(base, 2048, count)
        if cutlass.const_expr(pstamp is not None):
            st_u64(pstamp, gtimer())
        for i in c.range_constexpr(count):
            dst = latent.iterator + token * latent.stride[0] + (tid + 256 * i) * 8
            words = [got[i, k] for k in range(4)]
            store_words(dst, words)
            rearm(base + i * 2048)

    @cute.jit
    def route(self, bias, ids, weights, scale, token, tid, mailbox, stamps, cta, t0):
        warp, lane = tid // 32, tid % 32
        smem = c.utils.SmemAllocator()
        km = alloc(smem, Uint32, (8, 32))
        cand, dense = (alloc(smem, Uint64, shape) for shape in ((8, 128), 64))
        sig = alloc(smem, c.Float32, 1024)
        counts = alloc(smem, Int32, 8)
        cutoff = alloc(smem, Uint32, 1)
        chosen = alloc(smem, Int32, 16)
        offsets = cute.make_rmem_tensor(4, c.Float32)
        for i in c.range_constexpr(4):
            offsets[i] = c.Float32(0)
            if tid * 4 + i < self.experts:
                offsets[i] = bias[tid * 4 + i]
        raw = cute.make_rmem_tensor(4, c.Float32)
        key, top = cute.make_rmem_tensor(4, Uint32), Uint32(0)
        for i in c.range_constexpr(4):
            key[i] = Uint32(0)
        if tid < 224:
            cell = mailbox.iterator + token * mailbox.shape[2] + 3584 + tid * 8
            got = poll(cell, 0, 1)
            rearm(cell)
            for i in c.range_constexpr(4):
                raw[i] = bits_float(got[0, i])
        t1 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t1 = gtimer()
        cute.arch.griddepcontrol_wait()
        t2 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t2 = gtimer()
        for i in c.range_constexpr(4):
            expert = tid * 4 + i
            if expert < self.experts:
                score = routing_sigmoid(raw[i])
                sig[expert] = score
                key[i] = ordered(routing_add(score, offsets[i]))
            top = max(top, key[i])
        km[warp, lane] = top
        cute.arch.sync_threads()
        t3 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t3 = gtimer()
        if warp == 0:
            group = km[0, lane]
            for w in c.range_constexpr(1, 8):
                group = max(group, km[w, lane])
            km[0, lane] = group
            cute.arch.sync_warp()
            rank = Int32(0)
            for j in c.range_constexpr(32):
                rank += Int32(km[0, j] > group)
            low = redux(group if rank < 16 else Uint32(0xFFFFFFFF))
            if lane == 0:
                cutoff[0] = low
        cute.arch.sync_threads()
        t4 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t4 = gtimer()
        threshold, offset = cutoff[0], Int32(0)
        for i in c.range_constexpr(4):
            expert = tid * 4 + i
            hit = (expert < self.experts) & (key[i] >= threshold)
            ballot = cute.arch.vote_ballot_sync(hit)
            if hit:
                below = cute.arch.popc(ballot & ((Uint32(1) << lane) - Uint32(1)))
                packed = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
                cand[warp, offset + below] = packed
            offset += cute.arch.popc(ballot)
        if lane == 0:
            counts[warp] = offset
        cute.arch.sync_threads()
        t6 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t6 = gtimer()
        if warp == 0:
            n = Int32(0)
            for v in c.range_constexpr(8):
                n += counts[v]
            for half in c.range_constexpr(2):
                index = lane + 32 * half
                rest, region = Int32(index), Int32(0)
                for v in c.range_constexpr(8):
                    if (region == v) & (rest >= counts[v]):
                        rest -= counts[v]
                        region += 1
                value = Uint64(0)
                if index < n:
                    value = cand[region, rest]
                dense[index] = value
            cute.arch.sync_warp()
            if n <= 64:
                for half in c.range_constexpr(2):
                    mine, rank = dense[lane + 32 * half], Int32(0)
                    for j in c.range_constexpr(64):
                        rank += Int32(dense[j] > mine)
                    if (lane + 32 * half < n) & (rank < 16):
                        chosen[rank] = Int32(~Uint32(mine))
            else:
                for q in range(lane, n, 32):
                    rest, region = Int32(q), Int32(0)
                    for v in c.range_constexpr(8):
                        if (region == v) & (rest >= counts[v]):
                            rest -= counts[v]
                            region += 1
                    mine, rank = cand[region, rest], Int32(0)
                    for v in c.range_constexpr(8):
                        for j in range(counts[v]):
                            rank += Int32(cand[v, j] > mine)
                    if rank < 16:
                        chosen[rank] = Int32(~Uint32(mine))
            cute.arch.sync_warp()
            expert, value = chosen[lane % 16], c.Float32(0)
            if lane < 16:
                ids[token, lane] = expert
                value = sig[expert]
            total = value
            for shift in c.range_constexpr(4):
                total += cute.arch.shuffle_sync_bfly(total, 1 << shift)
            if lane < 16:
                value = routing_weight(value, total, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)
            if cutlass.const_expr(self.stamp):
                if tid == 0:
                    sb = stamps.iterator + cta * NSTAMP
                    st_u64(sb, Uint64(smid()))
                    st_u64(sb + 1, t0)
                    st_u64(sb + 2, t1)
                    st_u64(sb + 3, t2)
                    st_u64(sb + 4, t3)
                    st_u64(sb + 5, gtimer())
                    st_u64(sb + 6, t4)
                    st_u64(sb + 7, t6)


class FastRoute(Route):
    """Route v1: the same outputs as RouteSitu's route role, without its grid-dependency wait (the Lamport poll is
    the barrier) and with fewer serial steps: every warp derives the cutoff itself (no second barrier), candidates
    append through a shared counter (their order does not matter: ranks compare unique (key, ~expert) words), and
    4 threads rank each candidate."""

    def __init__(self, renorm=True, stamp=False, warm=True):
        super().__init__(renorm, stamp)
        self.first = 0 if warm else 1

    @cute.jit
    def route(self, bias, ids, weights, scale, token, tid, mailbox, stamps, cta, t0):
        smem = c.utils.SmemAllocator()
        km = alloc(smem, Uint32, (8, 32))
        dense = alloc(smem, Uint64, (1024,))
        dsig = alloc(smem, c.Float32, (1024,))
        found = alloc(smem, Int32, (4,))
        chosen = alloc(smem, Int32, (16,))
        picked = alloc(smem, c.Float32, (16,))
        offsets = cute.make_rmem_tensor(4, c.Float32)
        for i in c.range_constexpr(4):
            offsets[i] = c.Float32(0)
            if tid * 4 + i < self.experts:
                offsets[i] = bias[tid * 4 + i]
        for it in c.range(self.first, 2, 1, unroll=1):
            self.rank_pass(it, bias, ids, weights, scale, token, tid, mailbox, stamps, cta, t0,
                           (km, dense, dsig, found, chosen, picked), offsets)

    @cute.jit
    def rank_pass(self, it, bias, ids, weights, scale, token, tid, mailbox, stamps, cta, t0, bufs, offsets):
        """One ranking pass; pass 0 (warm builds) ranks dummy keys from the bias only, so the instructions of the
        real pass 1 are in the instruction cache when the fragments land."""
        warp, lane = tid // 32, tid % 32
        km, dense, dsig, found, chosen, picked = bufs
        if tid == 0:
            found[0] = Int32(0)
        key = cute.make_rmem_tensor(4, Uint32)
        sg = cute.make_rmem_tensor(4, c.Float32)
        for i in c.range_constexpr(4):
            key[i] = Uint32(0)
            sg[i] = c.Float32(0)
        if tid < 224:
            raw = cute.make_rmem_tensor(4, c.Float32)
            if it == 1:
                cell = mailbox.iterator + token * mailbox.shape[2] + 3584 + tid * 8
                got = poll(cell, 0, 1)
                rearm(cell)
                if cutlass.const_expr(self.stamp):
                    st_u64(stamps.iterator + 16 * NSTAMP + cta * 256 + tid, gtimer())
                for i in c.range_constexpr(4):
                    raw[i] = bits_float(got[0, i])
            else:
                for i in c.range_constexpr(4):
                    raw[i] = offsets[i]
            for i in c.range_constexpr(4):
                score = routing_sigmoid(raw[i])
                sg[i] = score
                key[i] = ordered(routing_add(score, offsets[i]))
        t1 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t1 = gtimer()
        top = max(max(key[0], key[1]), max(key[2], key[3]))
        km[warp, lane] = top
        cute.arch.sync_threads()
        t3 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t3 = gtimer()
        # every warp: the 16th largest of the 32 lane-group maxima (a lower bound of the 16th largest key)
        group = km[0, lane]
        for w in c.range_constexpr(1, 8):
            group = max(group, km[w, lane])
        rank = Int32(0)
        for j in c.range_constexpr(32):
            rank += Int32(cute.arch.shuffle_sync(group, j) > group)
        threshold = redux(group if rank < 16 else Uint32(0xFFFFFFFF))
        t4 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t4 = gtimer()
        ballots = cute.make_rmem_tensor(4, Uint32)
        total = Int32(0)
        for i in c.range_constexpr(4):
            hit = (tid * 4 + i < self.experts) & (key[i] >= threshold)
            ballots[i] = cute.arch.vote_ballot_sync(hit)
            total += cute.arch.popc(ballots[i])
        offset = Int32(0)
        if (lane == 0) & (total > 0):
            offset = shared_add(found.iterator, total)
        offset = cute.arch.shuffle_sync(offset, 0)
        below = (Uint32(1) << lane) - Uint32(1)
        for i in c.range_constexpr(4):
            if (ballots[i] >> lane) & Uint32(1):
                pos = offset + cute.arch.popc(ballots[i] & below)
                dense[pos] = (Uint64(key[i]) << 32) | Uint64(~Uint32(tid * 4 + i))
                dsig[pos] = sg[i]
            offset += cute.arch.popc(ballots[i])
        cute.arch.sync_threads()
        t6 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t6 = gtimer()
        n = found[0]
        part = tid % 4
        if n <= 64:  # usual: 4 threads per candidate, every compare issued at once
            index = tid // 4
            mine, rk = Uint64(0), Int32(0)
            if index < n:
                mine = dense[index]
            for k in c.range_constexpr(16):
                j = part + 4 * k
                rk += Int32((j < n) & (dense[j] > mine))
            rk += cute.arch.shuffle_sync_bfly(rk, 1)
            rk += cute.arch.shuffle_sync_bfly(rk, 2)
            if (part == 0) & (index < n) & (rk < 16):
                chosen[rk] = Int32(~Uint32(mine))
                picked[rk] = dsig[index]
        else:
            for first in c.range(0, n, 64, unroll=1):
                index = first + tid // 4
                mine, rk = Uint64(0), Int32(0)
                if index < n:
                    mine = dense[index]
                for j in c.range(part, n, 4, unroll=2):
                    rk += Int32(dense[j] > mine)
                rk += cute.arch.shuffle_sync_bfly(rk, 1)
                rk += cute.arch.shuffle_sync_bfly(rk, 2)
                if (part == 0) & (index < n) & (rk < 16):
                    chosen[rk] = Int32(~Uint32(mine))
                    picked[rk] = dsig[index]
        cute.arch.sync_threads()
        if tid < 32:
            value = c.Float32(0)
            if lane < 16:
                ids[token, lane] = chosen[lane]
                value = picked[lane]
            tot = value
            for shift in c.range_constexpr(4):
                tot += cute.arch.shuffle_sync_bfly(tot, 1 << shift)
            if lane < 16:
                value = routing_weight(value, tot, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)
            if cutlass.const_expr(self.stamp):
                if (tid == 0) & (it == 1):
                    sb = stamps.iterator + cta * NSTAMP
                    st_u64(sb, Uint64(smid()))
                    st_u64(sb + 1, t0)
                    st_u64(sb + 2, t1)
                    st_u64(sb + 3, t1)
                    st_u64(sb + 4, t3)
                    st_u64(sb + 5, gtimer())
                    st_u64(sb + 6, t4)
                    st_u64(sb + 7, t6)


@asm()
def mc_store(address, words, when):
    """multimem.st of four 32-bit words (BF16x2 kind, as Base's multicast_words), predicated on `when`."""
    code = "{ .reg .pred p; setp.ne.b32 p,$5,0; @p multimem.st.relaxed.sys.global.v4.bf16x2 [$0],{$1,$2,$3,$4}; }"
    return code, "l,r,r,r,r,r,~{memory}", (Int64(address), *(Uint32(w) for w in words), Int32(when))


@cute.jit
def poll_n(base, stride, count: cutlass.Constexpr[int]):
    """Base's `poll` (mailbox.py) that also counts its polling rounds (STAMP diagnostics)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox import fetch
    values = cute.make_rmem_tensor((count, 4), Uint32)
    pending = Uint32(0)
    for i in cutlass.range_constexpr(count):
        pending = pending | fetch(values, i, base + i * stride)
    rounds = Int32(1)
    while pending != 0:
        again = Uint32(0)
        for i in cutlass.range_constexpr(count):
            if (pending >> i) & 1:
                again = again | fetch(values, i, base + i * stride)
        pending = again
        rounds += 1
    return values, rounds


@asm()
def cp_async_ca(dst, src):
    """16-byte cp.async through L1 (.ca): CTAs on one SM that stage the same x slice share its lines."""
    return "cp.async.ca.shared.global [$0], [$1], 16;", "r,l,~{memory}", (dst, src)


@asm()
def cp_async_cg(dst, src):
    return "cp.async.cg.shared.global [$0], [$1], 16;", "r,l,~{memory}", (dst, src)


class FrontGemm2:
    """The front publish GEMM, Base's bits, placed for the chain.

    Work unit = (16-row tile, K part p of 32): a warp's two m16n8k16 accumulator chains over K [224 p, 224 p + 224),
    exactly Base's WsGemm warp (same operand mapping, chain = (2 j + h) % 2, chain 0 + chain 1). Here a CTA has 4
    warps (part p = 4 kpart + warp) and two tiles (tile 2 c: weights in registers; tile 2 c + 1: weights in shared
    memory, cp.async before the PDL wait); a cluster of 8 CTAs holds all 32 parts of its two tiles; 9 clusters = 72
    CTAs. CTA kpart t (t < 2) owns tile 2 c + t: its warp 0 sums the 32 parts in K order (Base's order) and multicasts.
    Placement: shared memory padded to `pad` bytes so no two front CTAs share an SM (co-resident CTAs return from
    griddepcontrol.wait one after another, ~0.5 us apart) while one fits beside OprojFused; <= 96 registers.
    `warm`: before the PDL wait, one full pass on dummy x (pushes, sums; the multicast stores predicated off) loads
    the instructions the real pass runs into the SM's instruction cache."""

    def __init__(self, stamp=False, warm=True, pad=116 * 1024, early=True):
        self.stamp, self.first, self.pad, self.early = stamp, 0 if warm else 1, pad, early
        self.n, self.k, self.m = 288, 7168, 8
        self.ks, self.kq, self.rt, self.kb = 8, 4, 2, 7
        self.grid, self.threads = 288 // 32 * 8, 128
        self.slice = self.k // self.ks          # 896 K per CTA
        self.pitch = self.slice // 2 + 16       # words per x row (+64 B: token pairs hit disjoint banks)
        self.parts, self.valid, self.split = 32, 56, 64

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, self.ks, min_blocks_per_mp=5)

    @cute.kernel
    def kernel(self, args):
        x, w, out, mc, slot, base, dummy, stamps = args
        smem = cutlass.utils.SmemAllocator()
        block, _, _ = cute.arch.block_idx()
        cta, kpart = block // self.ks, block % self.ks
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        pidx = kpart * self.kq + warp
        kofs = pidx * self.kb * 32 + part * 8
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        xs = alloc(smem, Uint32, (8, self.pitch))
        wst = alloc(smem, Uint32, (self.kq, self.kb, 2, 32, 4))
        recv = alloc(smem, Uint32, (self.parts, 32, 4))
        red = alloc(smem, Float32, (8, 17))
        bars = alloc(smem, Uint64, (2,), 8)
        used = 8 * self.pitch * 4 + self.kq * self.kb * 2 * 32 * 16 + self.parts * 512 + 8 * 17 * 4 + 16
        if cutlass.const_expr(self.pad > used):
            padding = alloc(smem, Uint8, (self.pad - used,))
            if tid == 1024:  # never: keeps the allocation
                padding[0] = Uint8(0)
        xbar, owned = bars.iterator, bars.iterator + 1
        if tid == 0:
            cute.arch.mbarrier_init(xbar, 1)
            if kpart < self.rt:
                cute.arch.mbarrier_init(owned, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 512)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        row0 = (cta * self.rt) * 16 + group
        wp0 = w.iterator + row0 * self.k + kofs
        wp1 = wp0 + 16 * self.k
        for j in cutlass.range_constexpr(self.kb):
            for h in cutlass.range_constexpr(2):
                copy_g2s(at(wst, warp, j, h, lane, 0), wp1 + h * 8 * self.k + j * 32)
        cute.arch.cp_async_commit_group()
        wr = {}
        for j in cutlass.range_constexpr(self.kb):
            for h in cutlass.range_constexpr(2):
                wr[j, h] = load_words(wp0 + h * 8 * self.k + j * 32, count=4, evict_first=True)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.arch.cluster_wait()  # owners' barriers are armed
        t1 = Uint64(0)
        t2 = Uint64(0)
        t3 = Uint64(0)
        for it in cutlass.range(self.first, 2, 1, unroll=1):
            if it == 1:
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.stamp):
                    t1 = gtimer()
            if warp == 0:
                src = dummy.iterator
                if it == 1:
                    src = x.iterator
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.m * self.slice * 2)
                cute.arch.sync_warp()
                if lane < self.m:
                    copy_g2s(at(xs, lane, 0), src + lane * self.k + kpart * self.slice, self.slice * 2, xbar)
            wait(xbar, it)
            if cutlass.const_expr(self.stamp):
                t2 = gtimer()
            acc = cute.make_rmem_tensor((self.rt, 2, 4), Float32)
            acc.fill(0)
            for j in cutlass.range_constexpr(self.kb):
                xv = smem_words(at(xs, group, (warp * self.kb + j) * 16 + part * 4))
                for t in cutlass.range_constexpr(self.rt):
                    if cutlass.const_expr(t == 0):
                        wa, wb = wr[j, 0], wr[j, 1]
                    else:
                        wa = smem_words(at(wst, warp, j, 0, lane, 0))
                        wb = smem_words(at(wst, warp, j, 1, lane, 0))
                    for h in cutlass.range_constexpr(2):
                        a = (wa[2 * h], wb[2 * h], wa[2 * h + 1], wb[2 * h + 1])
                        mma_into(acc[t, h, None], a, (xv[2 * h], xv[2 * h + 1]), bf16=True)
            for t in cutlass.range_constexpr(self.rt):
                values = tuple(acc[t, 0, v] + acc[t, 1, v] for v in range(4))
                push_float(at(recv, pidx, lane, 0), values, owned, t)
            if cutlass.const_expr(self.stamp):
                t3 = gtimer()
            if (kpart < self.rt) & (warp == 0):
                self.settle(out, mc, slot, base, recv, red, owned, cta * self.rt + kpart, lane, it)
            if it == 0:
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()  # pass 0's parts are summed before pass 1 pushes
        if cutlass.const_expr(self.stamp):
            if tid == 0:
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 2, t1)
                st_u64(sb + 3, t2)
                st_u64(sb + 4, t3)
                st_u64(sb + 5, gtimer())

    @cute.jit
    def settle(self, out, mc, slot, base, recv, red, owned, tile, lane, it, sb=None):
        bwait(owned, it)
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 6, gtimer())
                st_u64(sb + 8, clk())
        total = cute.make_rmem_tensor(4, Float32)
        for p in cutlass.range_constexpr(self.parts):
            words = smem_words(at(recv, p, lane, 0))
            for v in cutlass.range_constexpr(4):
                value = bits_float(words[v])
                total[v] = value if p == 0 else total[v] + value
        if it == 0:
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 512)  # arm the real pass
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 10, gtimer() + Uint64(Int64(total[0] == Float32(1.2345))))
        for v in cutlass.range_constexpr(4):
            red[2 * (lane % 4) + v % 2, lane // 4 + v // 2 * 8] = total[v]
        cute.arch.sync_warp()
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 11, gtimer())
        token = lane // 2
        if lane < 16:
            half = lane % 2 * 8
            values = [red[token, half + j] for j in range(8)]
            col = tile * 16 + half
            live = Int32(it)
            if col < self.valid:
                for v in cutlass.range_constexpr(2):
                    words = tuple(positive_zero32(values[4 * v + i]) for i in range(4))
                    offset = token * out.shape[2] + 3584 + 2 * (slot + col + 4 * v)
                    mc_store(mc + Int64(offset) * 2, words, live)
            elif col >= self.split:
                words = tuple(positive_zero(*values[i: i + 2]) for i in range(0, 8, 2))
                offset = token * out.shape[2] + base + col - self.split
                mc_store(mc + Int64(offset) * 2, words, live)
        cute.arch.sync_warp()
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 7, gtimer())
                st_u64(sb + 9, clk())


@asm()
def copy_g2peer(dst, src, size, bar, peer):
    """Bulk copy global -> the shared memory of cluster CTA `peer` (same offset as `dst` here), completing on that
    CTA's mbarrier at `bar`'s offset."""
    code = "{ .reg .b32 d,b; mapa.shared::cluster.u32 d,$0,$4; mapa.shared::cluster.u32 b,$3,$4; "
    code += "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d],[$1],$2,[b]; }"
    return code, "r,l,r,r,r,~{memory}", (dst, src, Int32(size), bar, Int32(peer))


class FrontGemm3:
    """The front publish GEMM, Base's bits: 18 clusters (one 16-row tile each) x 8 CTAs x 4 warps; warp = K part
    p = 4 kpart + warp (Base's WsGemm warp: two accumulator chains over K [224 p, 224 p + 224), weights in
    registers, loaded before the PDL wait). Rank 0 of each cluster sums the 32 parts in K order and multicasts.
    One leader CTA per cluster executes griddepcontrol.wait (after it the predecessor's writes are visible to the
    whole grid) and bulk-copies every CTA's x slice into that CTA's shared memory, completing on its mbarrier: CTAs
    stacked on one SM do not each wait for the (per-SM serialized) PDL wake. `warm`: a first pass on dummy x before
    the wait (multicast stores predicated off) loads the real pass's instructions into the instruction cache."""

    def __init__(self, stamp=False, warm=True, early=True):
        self.stamp, self.first, self.early = stamp, 0 if warm else 1, early
        self.n, self.k, self.m = 288, 7168, 8
        self.ks, self.kq, self.kb = 8, 4, 7
        self.grid, self.threads = 18 * 8, 128
        self.slice = self.k // self.ks
        self.pitch = self.slice // 2 + 16
        self.parts, self.valid, self.split = 32, 56, 64

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, self.ks, min_blocks_per_mp=5)

    @cute.kernel
    def kernel(self, args):
        x, w, out, mc, slot, base, dummy, stamps = args
        smem = cutlass.utils.SmemAllocator()
        block, _, _ = cute.arch.block_idx()
        cta, kpart = block // self.ks, block % self.ks
        lead = (cta + cta // self.ks) % self.ks
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        pidx = kpart * self.kq + warp
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        xs = alloc(smem, Uint32, (8, self.pitch))
        recv = alloc(smem, Uint32, (self.parts, 32, 4))
        red = alloc(smem, Float32, (8, 17))
        bars = alloc(smem, Uint64, (2,), 8)
        xbar, owned = bars.iterator, bars.iterator + 1
        if tid == 0:
            cute.arch.mbarrier_init(xbar, 1)
            if kpart == 0:
                cute.arch.mbarrier_init(owned, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 512)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        wp = w.iterator + (cta * 16 + group) * self.k + pidx * self.kb * 32 + part * 8
        wr = {}
        for j in cutlass.range_constexpr(self.kb):
            for h in cutlass.range_constexpr(2):
                wr[j, h] = load_words(wp + h * 8 * self.k + j * 32, count=4, evict_first=True)
        cute.arch.cluster_wait()  # every CTA's barriers are initialized
        t1 = Uint64(0)
        t2 = Uint64(0)
        t3 = Uint64(0)
        for it in cutlass.range(self.first, 2, 1, unroll=1):
            if tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.m * self.slice * 2)
            if kpart == lead:
                if it == 1:
                    cute.arch.griddepcontrol_wait()
                    if cutlass.const_expr(self.stamp):
                        t1 = gtimer()
                if warp < 2:  # 64 copies: (target CTA, token)
                    idx = warp * 32 + lane
                    peer, token = idx // 8, idx % 8
                    src = dummy.iterator
                    if it == 1:
                        src = x.iterator
                    copy_g2peer(at(xs, token, 0), src + token * self.k + peer * self.slice, self.slice * 2, xbar,
                                peer)
            bwait(xbar, it)
            if cutlass.const_expr(self.stamp):
                t2 = gtimer()
            acc = cute.make_rmem_tensor((2, 4), Float32)
            acc.fill(0)
            for j in cutlass.range_constexpr(self.kb):
                xv = smem_words(at(xs, group, (warp * self.kb + j) * 16 + part * 4))
                wa, wb = wr[j, 0], wr[j, 1]
                for h in cutlass.range_constexpr(2):
                    a = (wa[2 * h], wb[2 * h], wa[2 * h + 1], wb[2 * h + 1])
                    mma_into(acc[h, None], a, (xv[2 * h], xv[2 * h + 1]), bf16=True)
            values = tuple(acc[0, v] + acc[1, v] for v in range(4))
            push_float(at(recv, pidx, lane, 0), values, owned, 0)
            if cutlass.const_expr(self.stamp):
                t3 = gtimer()
            if (kpart == 0) & (warp == 0):
                FrontGemm2.settle(self, out, mc, slot, base, recv, red, owned, cta, lane, it,
                                  stamps.iterator + block * NSTAMP if self.stamp else None)
            if it == 0:
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()  # pass 0 is consumed before pass 1 overwrites x and the parts
        if cutlass.const_expr(self.stamp):
            if tid == 0:
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 2, t1)
                st_u64(sb + 3, t2)
                st_u64(sb + 4, t3)
                st_u64(sb + 5, gtimer())


from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import view  # noqa: E402


class FrontFused:
    """One kernel for the whole main-stream front: 18 GEMM clusters (FrontGemm3's role), one routing cluster (CTA
    rank t ranks token t: RouteSitu's route role on 128 threads) and one copy cluster (CTA rank t copies token t's
    latent: RouteSitu's copy role), 160 CTAs x 128 threads in clusters of 8.

    PDL release: routing and copy CTAs at entry, GEMM CTAs once the grid dependency is known resolved (the leader
    after griddepcontrol.wait, the others when x lands), so the experts launch ~1 us after OprojFused ends (after
    the side stream's gate/up GEMM took its SMs), and their prologue overlaps the rest of the front. The experts'
    griddepcontrol.wait still waits for this whole kernel (routing done)."""

    def __init__(self, stamp=False, warm=True, renorm=True, prefetch=True):
        self.stamp, self.first, self.renorm, self.prefetch = stamp, 0 if warm else 1, renorm, prefetch
        self.xissue = int(__import__("os").environ.get("FRONT_XISSUE", "2"))
        self.go = int(__import__("os").environ.get("FRONT_GO", "0"))
        self.padkb = int(__import__("os").environ.get("FRONT_PADKB", "0"))
        # diagnostic only (garbage outputs): with GO=1, clusters cl % 5 != 0 stage one token row instead of eight,
        # so the SMs they share with clusters 0, 5, 10, 15 ingest ~1/4 of the x bytes
        self.xskip = int(__import__("os").environ.get("FRONT_XSKIP", "0"))
        # diagnostic only (not Base-equivalent timing in the bench): L2-prefetch hidden at entry, as if OprojFused
        # had just written it (deployment); measures the x staging with L2-hot x
        self.xpf = int(__import__("os").environ.get("FRONT_XPF", "0"))
        self.dist = __import__("os").environ.get("FRONT_DIST", "1") == "1"   # 8 owners per cluster
        self.gu_bytes, self.dn_bytes, self.chunk = 768 * 7168 * 2, 7168 * 384 * 2, 16384
        which = __import__("os").environ.get("FRONT_PF_SET", "dn")   # chunks: gate/up 0..671, down 672..1007
        self.pf_range = {"both": (0, 1008), "gu": (0, 672), "dn": (672, 336)}[which]
        self.k, self.m, self.experts = 7168, 8, 896
        self.ks, self.kq, self.kb = 8, 4, 7
        self.ntiles = 18
        self.grid, self.threads = (self.ntiles + 2) * 8, 128
        self.slice = self.k // self.ks
        self.pitch = self.slice // 2 + 16
        self.parts, self.valid, self.split = 32, 56, 64
        self.tstamp = 160 * NSTAMP   # per-thread stamps of the routing and copy CTAs
        # 1: two-phase routing (route3: rank the early fragments, merge the late ones on a hot warp); 0: turn 2's
        self.route_inc = int(__import__("os").environ.get("FRONT_LATE", "1"))
        # Start the provisional ranking with at most two ranks' worth of fragments still pending.
        # 196 / 224 landed leaves <= 28 fragments, within late_loop's 32-lane exact merge.
        self.early_frags = int(__import__("os").environ.get("FRONT_EARLY_FRAGS", "196"))
        # Direct predecessor comparisons implement the same sorted-list insertion.
        # Set 0 to reproduce the original ballot/popc insertion rank.
        self.late_insert = int(__import__("os").environ.get("FRONT_LATE_INSERT", "1"))

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, self.ks, min_blocks_per_mp=5)

    @cute.kernel
    def kernel(self, args):
        x, w, out, mc, slot, base, dummy, bias, ids, weights, latent, scale, gu, dn, stamps = args
        smem = cutlass.utils.SmemAllocator()
        block, _, _ = cute.arch.block_idx()
        cl, kpart = block // self.ks, block % self.ks
        tid, _, _ = cute.arch.thread_idx()
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        xs = alloc(smem, Uint32, (8, self.pitch))
        recv = alloc(smem, Uint32, (self.parts, 32, 4))
        red = alloc(smem, Float32, (8, 17))
        bars = alloc(smem, Uint64, (3,), 8)
        if cutlass.const_expr(self.padkb > 0):   # placement experiments: fewer front CTAs per SM
            pad = alloc(smem, Uint32, (self.padkb * 256,))
            if tid == 4096:
                pad[0] = Uint32(0)
        if cl < self.ntiles:
            if cutlass.const_expr(self.prefetch == 1):
                # the shared expert's weights (its gate/up and down kernels read them on the side stream once
                # OprojFused ends) into L2 while HBM idles before the PDL wait; never from a cluster's leader (its
                # PDL wake would queue behind them): 1008 chunks of 16 KB over the 126 non-leader GEMM CTAs
                lead = (cl + cl // self.ks) % self.ks
                if (tid == 96) & (kpart != lead):
                    slot_ = cl * 7 + kpart - Int32(kpart > lead)
                    first, count = self.pf_range
                    per = -(-count // 126)
                    for q in cutlass.range_constexpr(per):
                        idx = slot_ * per + q
                        if idx < count:
                            self.prefetch_chunk(gu, dn, first + idx)
            self.gemm(x, w, out, mc, slot, base, dummy, stamps, xs, recv, red, bars, cl, kpart, block, tid, t0)
        elif cl == self.ntiles:
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.route_inc):
                bufs = (view(xs.iterator, 0, Uint32, (4, 32), (32, 1)), view(xs.iterator, 128, Uint64, (1024,)),
                        view(xs.iterator, 2176, Float32, (1024,)), view(xs.iterator, 3200, Int32, (4,)),
                        view(xs.iterator, 3204, Int32, (16,)), view(xs.iterator, 3220, Float32, (16,)),
                        view(xs.iterator, 3236, Uint64, (16,)), view(xs.iterator, 3268, Int32, (2, 4), (4, 1)),
                        view(xs.iterator, 3276, Int32, (32,)), bias)
                self.route3(bias, ids, weights, out, scale, kpart, tid, bufs, stamps, block, t0)
            else:
                bufs = (view(xs.iterator, 0, Uint32, (4, 32), (32, 1)), view(xs.iterator, 128, Uint64, (1024,)),
                        view(xs.iterator, 2176, Float32, (1024,)), view(xs.iterator, 3200, Int32, (4,)),
                        view(xs.iterator, 3204, Int32, (16,)), view(xs.iterator, 3220, Float32, (16,)))
                self.route(bias, ids, weights, out, scale, kpart, tid, bufs, stamps, block, t0)
        else:
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.xpf == 1):
                if (kpart == 0) & (tid < 7):
                    prefetch_l2(x.iterator.toint() + Int64(tid) * 16384, 16384)
            if cutlass.const_expr(self.prefetch == 2):  # from the copy CTAs: 126 chunks each, 4 threads
                if tid >= 124:
                    for q in cutlass.range_constexpr(32):
                        idx = (kpart * 4 + tid - 124) * 32 + q
                        if idx < 1008:
                            self.prefetch_chunk(gu, dn, idx)
            self.copy(out, latent, kpart, tid, stamps, block, t0)

    def rsync(self):
        """The routing role's CTA barrier (its CTA has only the 4 routing warps here)."""
        cute.arch.sync_threads()

    def csync(self):
        cute.arch.sync_threads()

    @cute.jit
    def prefetch_chunk(self, gu, dn, ch):
        if ch < self.gu_bytes // self.chunk:
            prefetch_l2(gu + Int64(ch) * self.chunk, self.chunk)
        else:
            prefetch_l2(dn + Int64(ch - self.gu_bytes // self.chunk) * self.chunk, self.chunk)

    # ---------------------------------------------------------------------------------------------- GEMM role
    @cute.jit
    def gemm(self, x, w, out, mc, slot, base, dummy, stamps, xs, recv, red, bars, cta, kpart, block, tid, t0):
        lead = (cta + cta // self.ks) % self.ks
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        pidx = kpart * self.kq + warp
        xbar, owned, go = bars.iterator, bars.iterator + 1, bars.iterator + 2
        if tid == 0:
            cute.arch.mbarrier_init(xbar, 1)
            cute.arch.mbarrier_init(go, 1)
            if cutlass.const_expr(self.dist):
                cute.arch.mbarrier_init(owned, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 64)
            elif kpart == 0:
                cute.arch.mbarrier_init(owned, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 512)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        wp = w.iterator + (cta * 16 + group) * self.k + pidx * self.kb * 32 + part * 8
        wr = {}
        for j in cutlass.range_constexpr(self.kb):
            for h in cutlass.range_constexpr(2):
                wr[j, h] = load_words(wp + h * 8 * self.k + j * 32, count=4, evict_first=True)
        cute.arch.cluster_wait()
        t1 = Uint64(0)
        t2 = Uint64(0)
        t3 = Uint64(0)
        for it in cutlass.range(self.first, 2, 1, unroll=1):
            if cutlass.const_expr(self.go < 2):
                if tid == 0:
                    if cutlass.const_expr(self.xskip == 1):
                        if cta % 5 == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.m * self.slice * 2)
                        else:
                            cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.slice * 2)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.m * self.slice * 2)
            if kpart == lead:
                if it == 1:
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
                    if cutlass.const_expr(self.stamp):
                        t1 = gtimer()
                if cutlass.const_expr(self.go):
                    if (warp == 0) & (lane < self.ks):
                        remote_arrive(go, lane)  # the grid dependency is resolved: every CTA loads its x slice
                else:
                    if cutlass.const_expr(self.xissue == 2):
                        # Four warps each issue 16 bulk copies. Warp-uniform
                        # addresses let ptxas emit UBLKCP directly, avoiding the
                        # 32-lane ELECT loop generated by the original path.
                        # Every peer still receives all eight token rows, and
                        # its existing xbar counts the same number of bytes.
                        src = dummy.iterator
                        if it == 1:
                            src = x.iterator
                        issue_warp = cute.arch.make_warp_uniform(warp)
                        for q in cutlass.range_constexpr(16):
                            peer, token = issue_warp * 2 + q // 8, q % 8
                            with cute.arch.elect_one():
                                copy_g2peer(at(xs, token, 0), src + token * self.k + peer * self.slice,
                                            self.slice * 2, xbar, peer)
                    else:
                        active = warp < 2
                        idx = warp * 32 + lane
                        if cutlass.const_expr(self.xissue == 1):
                            active = lane < 16
                            idx = warp * 16 + lane
                        if active:
                            peer, token = idx // 8, idx % 8
                            src = dummy.iterator
                            if it == 1:
                                src = x.iterator
                            copy_g2peer(at(xs, token, 0), src + token * self.k + peer * self.slice, self.slice * 2,
                                        xbar, peer)
            if cutlass.const_expr(self.go == 1):
                if warp == 0:
                    bwait(go, it)
                    rows = Int32(self.m)
                    if cutlass.const_expr(self.xskip == 1):
                        if cta % 5 != 0:
                            rows = Int32(1)
                    if lane < rows:
                        src = dummy.iterator
                        if it == 1:
                            src = x.iterator
                        copy_g2s(at(xs, lane, 0), src + lane * self.k + kpart * self.slice, self.slice * 2, xbar)
                bwait(xbar, it)
            elif cutlass.const_expr(self.go >= 3):
                # every warp stages its own K part (8 tokens x 224) once the leader's go arrives: no CTA barrier;
                # GO=3 through L1 (.ca), GO=4 L2 only (.cg), GO=5 as 3 plus this CTA's own griddepcontrol.wait
                bwait(go, it)
                if cutlass.const_expr(self.go == 5):
                    if it == 1:
                        cute.arch.griddepcontrol_wait()
                src = dummy.iterator
                if it == 1:
                    src = x.iterator
                for q in cutlass.range_constexpr(7):
                    ch = lane + 32 * q
                    token, cc = ch // 28, ch % 28
                    dst = at(xs, token, warp * 112 + cc * 4)
                    g = src + token * self.k + kpart * self.slice + warp * 224 + cc * 8
                    if cutlass.const_expr(self.go == 4):
                        cp_async_cg(dst, g)
                    else:
                        cp_async_ca(dst, g)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
            elif cutlass.const_expr(self.go == 2):
                bwait(go, it)
                src = dummy.iterator
                if it == 1:
                    src = x.iterator
                for q in cutlass.range_constexpr(7):  # 896 16-byte chunks: 8 tokens x 112
                    ch = tid + 128 * q
                    token, off = ch // 112, ch % 112
                    copy_g2s(at(xs, token, off * 4), src + token * self.k + kpart * self.slice + off * 8)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            else:
                bwait(xbar, it)
            if it == 1:
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.stamp):
                t2 = gtimer()
            acc = cute.make_rmem_tensor((2, 4), Float32)
            acc.fill(0)
            for j in cutlass.range_constexpr(self.kb):
                xv = smem_words(at(xs, group, (warp * self.kb + j) * 16 + part * 4))
                wa, wb = wr[j, 0], wr[j, 1]
                for h in cutlass.range_constexpr(2):
                    a = (wa[2 * h], wb[2 * h], wa[2 * h + 1], wb[2 * h + 1])
                    mma_into(acc[h, None], a, (xv[2 * h], xv[2 * h + 1]), bf16=True)
            values = tuple(acc[0, v] + acc[1, v] for v in range(4))
            if cutlass.const_expr(self.dist):
                # C fragment: lane (g, q) holds rows g, g + 8 of tokens 2q, 2q + 1; owner 2q + h sums rows 8h + g
                rv = view(recv.iterator, 0, Float32, (self.parts, 8, 2), (16, 2, 1))
                push_float(at(rv, pidx, group, 0), (values[0], values[1]), owned, 2 * part)
                push_float(at(rv, pidx, group, 0), (values[2], values[3]), owned, 2 * part + 1)
            else:
                push_float(at(recv, pidx, lane, 0), values, owned, 0)
            if cutlass.const_expr(self.stamp):
                t3 = gtimer()
            if cutlass.const_expr(self.dist):
                if warp == 0:
                    self.settle_dist(out, mc, slot, base, recv, owned, cta, kpart, lane, it,
                                     stamps.iterator + block * NSTAMP if self.stamp else None)
            elif (kpart == 0) & (warp == 0):
                FrontGemm2.settle(self, out, mc, slot, base, recv, red, owned, cta, lane, it,
                                  stamps.iterator + block * NSTAMP if self.stamp else None)
            if it == 0:
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if tid == 0:
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 2, t1)
                st_u64(sb + 3, t2)
                st_u64(sb + 4, t3)
                st_u64(sb + 5, gtimer())

    @cute.jit
    def settle_dist(self, out, mc, slot, base, recv, owned, tile, kpart, lane, it, sb=None):
        """CTA kpart = 2 q + h owns rows 8 h .. 8 h + 7 of tokens 2 q, 2 q + 1: lane 2 g + u (< 16) sums row
        8 h + g of token 2 q + u over the 32 K parts in order; lanes u, u + 2, ... then hold token 2 q + u's 8 rows."""
        bwait(owned, it)
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 6, gtimer())
        rv = view(recv.iterator, 0, Float32, (self.parts, 8, 2), (16, 2, 1))
        g, u = (lane // 2) % 8, lane % 2
        total = Float32(rv[0, g, u])
        for p in cutlass.range_constexpr(1, self.parts):
            total = total + Float32(rv[p, g, u])
        if it == 0:
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(owned, self.parts * 64)  # arm the real pass
        rows = [cute.arch.shuffle_sync(total, 2 * j + u) for j in range(8)]
        q, h = kpart // 2, kpart % 2
        token = 2 * q + u
        col = tile * 16 + 8 * h
        live = Int32(it)
        if lane < 2:
            if col < self.valid:
                for v in cutlass.range_constexpr(2):
                    words = tuple(positive_zero32(rows[4 * v + i]) for i in range(4))
                    offset = token * out.shape[2] + 3584 + 2 * (slot + col + 4 * v)
                    mc_store(mc + Int64(offset) * 2, words, live)
            elif col >= self.split:
                words = tuple(positive_zero(*rows[i: i + 2]) for i in range(0, 8, 2))
                offset = token * out.shape[2] + base + col - self.split
                mc_store(mc + Int64(offset) * 2, words, live)
        cute.arch.sync_warp()
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 7, gtimer())

    # ------------------------------------------------------------------------------------------- copy role
    @cute.jit
    def copy(self, mailbox, latent, token, tid, stamps, block, t0):
        """Token `token`'s 448 latent fragments: thread t polls fragments t + 128 i (Lamport), copies, re-arms."""
        base = mailbox.iterator + token * mailbox.shape[2] + tid * 8
        if tid < 64:
            self.copy_n(base, latent, token, tid, 4, stamps, block)
        else:
            self.copy_n(base, latent, token, tid, 3, stamps, block)
        if cutlass.const_expr(self.stamp):
            self.csync()
            if tid == 0:
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 5, gtimer())

    @cute.jit
    def copy_n(self, base, latent, token, tid, count: c.Constexpr[int], stamps, block):
        if cutlass.const_expr(self.stamp):
            got, rounds = poll_n(base, 1024, count)
            st_u64(stamps.iterator + self.tstamp + (block - 144) * 128 + tid, gtimer())
            st_u64(stamps.iterator + self.tstamp + 2048 + (block - 152) * 128 + tid, Uint64(rounds))
        else:
            got = poll(base, 1024, count)
        for i in c.range_constexpr(count):
            dst = latent.iterator + token * latent.stride[0] + (tid + 128 * i) * 8
            store_words(dst, [got[i, k] for k in range(4)])
            rearm(base + i * 1024)

    # --------------------------------------------------------------------------- two-phase routing role
    @cute.jit
    def route3(self, bias, ids, weights, mailbox, scale, token, tid, bufs, stamps, block, t0):
        """Rank the landed fragments on four warps, then merge the remaining fragments on warp 0.

        Poll until >= early_frags of the token's 224 logit fragments have landed. Rank their 64-bit keys
        (ordered(score + bias) << 32 | ~expert) and emit provisional ids / weights. Compact the unread fragment
        indices into lfr; each lane of warp 0 then polls one fragment and inserts its qualifying keys into the
        sorted top 16, retaining Base's weight reduction order. Keys at or below the list's 16th cannot enter it.
        The default cutoff 196 leaves <= 28 unread fragments (two ranks' worth). If there are more than 32, or
        fewer than 16 provisional candidates, all threads finish polling and rank the complete set instead.
        """
        offsets = cute.make_rmem_tensor(8, c.Float32)
        for i in c.range_constexpr(8):
            offsets[i] = c.Float32(0)
            f = tid + 128 * (i // 4)
            if f < 224:
                offsets[i] = bias[4 * f + i % 4]
        for it in c.range(self.first, 2, 1, unroll=1):
            self.rank3(it, ids, weights, mailbox, scale, token, tid, bufs, offsets, stamps, block, t0)

    @cute.jit
    def rank3(self, it, ids, weights, mailbox, scale, token, tid, bufs, offsets, stamps, block, t0):
        warp, lane = tid // 32, tid % 32
        km, dense, dsig, found, chosen, picked, lkey, wc, lfr, bias = bufs
        nfr = Int32(1) + Int32(tid < 96)
        allq = (Uint32(1) << Uint32(nfr)) - Uint32(1)
        raw = cute.make_rmem_tensor(8, c.Float32)
        for i in c.range_constexpr(8):
            raw[i] = offsets[i]
            if it == 0:
                # Warm pass: distinct dummy logits (one high key per lane group) instead of the bias, so a constant
                # bias (e.g. vLLM's synthetic routing fixture zeroing it) cannot tie all 896 warm keys and send the
                # warm ranking down the O(n^2) path (9.6 -> 171 us per call). The real pass is unchanged.
                raw[i] = c.Float32(4 * (tid + 128 * (i // 4)) + i % 4) * c.Float32(1.0 / 1024)
                if cutlass.const_expr(i == 0):
                    if tid < 32:
                        raw[i] = c.Float32(8.0) + c.Float32(lane) * c.Float32(1.0 / 32)
        arr = allq
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                st_u64(stamps.iterator + block * NSTAMP + 8, gtimer() + Uint64(Uint32(found[0]) & Uint32(0)))
        if it == 1:
            # Phase 0: polling rounds until the provisional ranking has enough fragments.
            arr = Uint32(0)
            rnd = Int32(0)
            going = Int32(1)
            while going != 0:
                for q in c.range_constexpr(2):
                    if ((allq & ~arr) >> q) & Uint32(1):
                        col = 3584 + (tid + q * 128) * 8
                        got = front_load(mailbox, token, col)
                        if published(got):
                            arr = arr | (Uint32(1) << q)
                            front_rearm(mailbox, token, col)
                            for i in c.range_constexpr(4):
                                raw[4 * q + i] = bits_float(got[i])
                total = Int32(redux(Uint32(cute.arch.popc(arr)), "add"))
                if lane == 0:
                    wc[rnd % 2, warp] = total
                self.rsync()
                landed = wc[rnd % 2, 0] + wc[rnd % 2, 1] + wc[rnd % 2, 2] + wc[rnd % 2, 3]
                if landed >= self.early_frags:
                    going = Int32(0)
                rnd = rnd + 1
            if cutlass.const_expr(self.stamp):
                if tid == 0:
                    st_u64(stamps.iterator + block * NSTAMP + 4, gtimer() + Uint64(arr & Uint32(0)))
        passes = Int32(1)
        p = Int32(0)
        while p < passes:
            self.rsync()   # the previous pass's readers are done with the buffers
            if tid == 0:
                found[0] = Int32(0)
                found[3] = Int32(0)
            key = cute.make_rmem_tensor(8, Uint32)
            sg = cute.make_rmem_tensor(8, c.Float32)
            top = Uint32(0)
            for i in c.range_constexpr(8):
                key[i] = Uint32(0)
                sg[i] = c.Float32(0)
                if (tid + 128 * (i // 4) < 224) & (((arr >> (i // 4)) & Uint32(1)) != Uint32(0)):
                    score = routing_sigmoid(raw[i])
                    sg[i] = score
                    key[i] = ordered(routing_add(score, offsets[i]))
                top = max(top, key[i])
            km[warp, lane] = top
            self.rsync()
            group = Uint32(km[0, lane])
            for w_ in c.range_constexpr(1, 4):
                group = max(group, Uint32(km[w_, lane]))
            above = Int32(0)
            for j in c.range_constexpr(32):
                above += Int32(Uint32(cute.arch.shuffle_sync(group, j)) > group)
            low = Uint32(0xFFFFFFFF)
            if above < 16:
                low = group
            threshold = redux(low)
            ballots = cute.make_rmem_tensor(8, Uint32)
            total = Int32(0)
            for i in c.range_constexpr(8):
                hit = ((tid + 128 * (i // 4) < 224) & (((arr >> (i // 4)) & Uint32(1)) != Uint32(0))
                       & (key[i] >= threshold))
                ballots[i] = cute.arch.vote_ballot_sync(hit)
                total += cute.arch.popc(ballots[i])
            offset = Int32(0)
            if (lane == 0) & (total > 0):
                offset = shared_add(found.iterator, total)
            offset = cute.arch.shuffle_sync(offset, 0)
            below = (Uint32(1) << lane) - Uint32(1)
            for i in c.range_constexpr(8):
                if (ballots[i] >> lane) & Uint32(1):
                    pos = offset + cute.arch.popc(ballots[i] & below)
                    expert = 4 * (tid + 128 * (i // 4)) + i % 4
                    dense[pos] = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
                    dsig[pos] = sg[i]
                offset += cute.arch.popc(ballots[i])
            self.rsync()
            n = Int32(found[0])
            if n <= 32:
                if tid < 32:
                    mine, mysig = Uint64(0), c.Float32(0)
                    if lane < n:
                        mine = Uint64(dense[lane])
                        mysig = c.Float32(dsig[lane])
                    lo, hi = Uint32(mine & Uint64(0xFFFFFFFF)), Uint32(mine >> Uint64(32))
                    rk = Int32(0)
                    for j in c.range_constexpr(32):
                        olo = Uint32(cute.arch.shuffle_sync(lo, j))
                        ohi = Uint32(cute.arch.shuffle_sync(hi, j))
                        rk += Int32((ohi > hi) | ((ohi == hi) & (olo > lo)))
                    if (lane < n) & (rk < 16):
                        chosen[rk] = Int32(~lo)
                        picked[rk] = mysig
                        lkey[rk] = mine
                    cute.arch.sync_warp()
            else:
                part = tid % 2
                for first in c.range(0, n, 64, unroll=1):
                    index = first + tid // 2
                    mine, rk = Uint64(0), Int32(0)
                    if index < n:
                        mine = Uint64(dense[index])
                    if n <= 64:
                        for k in c.range_constexpr(32):
                            j = part + 2 * k
                            rk += Int32((j < n) & (Uint64(dense[j]) > mine))
                    else:
                        for j in c.range(part, n, 2, unroll=2):
                            rk += Int32(Uint64(dense[j]) > mine)
                    rk += cute.arch.shuffle_sync_bfly(rk, 1)
                    if (part == 0) & (index < n) & (rk < 16):
                        chosen[rk] = Int32(~Uint32(mine))
                        picked[rk] = c.Float32(dsig[index])
                        lkey[rk] = mine
                self.rsync()
            if tid < 32:
                self.emit(ids, weights, chosen, picked, scale, token, lane)
            if cutlass.const_expr(self.stamp):
                if (tid == 0) & (it == 1) & (p == 0):
                    st_u64(stamps.iterator + block * NSTAMP + 9, gtimer() + Uint64(Uint32(chosen[0]) & Uint32(0)))
            if (it == 1) & (p == 0):
                # phase 2: the late fragments (<= 224 - early_frags) to warp 0's list
                self.rsync()
                late = allq & ~arr
                for q in c.range_constexpr(2):
                    if (late >> q) & Uint32(1):
                        at_ = shared_add(found.iterator + 3, Int32(1))
                        if at_ < 32:
                            lfr[at_] = tid + 128 * q
                self.rsync()
                nlate = Int32(found[3])
                if (nlate > 32) | (n < 16):
                    # fallback (never with early_frags >= 192): every thread waits for its fragments, then the
                    # ranking again over all keys
                    while late != Uint32(0):
                        for q in c.range_constexpr(2):
                            if (late >> q) & Uint32(1):
                                col = 3584 + (tid + q * 128) * 8
                                got = front_load(mailbox, token, col)
                                if published(got):
                                    late = late & ~(Uint32(1) << q)
                                    front_rearm(mailbox, token, col)
                                    for i in c.range_constexpr(4):
                                        raw[4 * q + i] = bits_float(got[i])
                    passes = Int32(2)
                    arr = allq
                elif nlate > 0:
                    if tid < 32:
                        self.late_loop(ids, weights, mailbox, scale, token, lane, nlate, lfr, lkey, picked, bias,
                                       stamps, block)
            p = p + 1
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 6, Uint64(passes))
                st_u64(sb + 5, gtimer() + Uint64(Uint32(found[0]) & Uint32(0)))

    @cute.jit
    def late_loop(self, ids, weights, mailbox, scale, token, lane, nlate, lfr, lkey, picked, bias, stamps, block):
        """Warp 0: lane l < nlate polls late fragment lfr[l] (the next poll is issued before this one's result is
        used); each round keys what landed, inserts keys above the list's 16th one at a time (predecessor comparison,
        shuffle up), and recomputes the weights. Every round runs one insertion trip and the weights even with
        nothing new, so that code is hot when the last fragment lands; the round that completes the set with
        no new key leaves the phase-1 output as it is."""
        lk, lsg = Uint64(0), c.Float32(0)
        if lane < 16:
            lk = Uint64(lkey[lane])
            lsg = c.Float32(picked[lane])
        theta = Uint64(cute.arch.shuffle_sync(lk, 15))
        has = lane < nlate
        f = Int32(0)
        if has:
            f = Int32(lfr[lane])
        col = 3584 + f * 8
        bw = load_words(bias.iterator + 4 * f, count=4)
        pend = Int32(has)
        changed = Int32(0)
        wout = c.Float32(0)
        nxt = (Uint32(0x80000000),) * 4
        if pend != 0:
            nxt = front_load(mailbox, token, col)
        going = Int32(1)
        nround = Int32(0)
        tl0 = Uint64(0)
        tseen = Uint64(0)
        if cutlass.const_expr(self.stamp):
            tl0 = gtimer()
        while going != 0:
            cur = nxt
            if pend != 0:
                nxt = front_load(mailbox, token, col)
            if cutlass.const_expr(self.stamp):
                if (lane == 0) & (nround < 60):
                    st_u64(stamps.iterator + self.tstamp + token * 128 + 2 * nround, gtimer())
            newly = (pend != 0) & published(cur)
            if cutlass.const_expr(self.stamp):
                tchk = gtimer() + Uint64(cur[0] & Uint32(0)) + Uint64(cur[3] & Uint32(0))
                if (lane == 0) & (nround < 60):
                    st_u64(stamps.iterator + self.tstamp + token * 128 + 2 * nround + 1, tchk)
                nround = nround + 1
                if newly:
                    tseen = tchk
            if newly:
                front_rearm(mailbox, token, col)
                pend = Int32(0)
            cmask = Uint32(0)
            keys = []
            sigs = []
            for k in c.range_constexpr(4):
                sig = routing_sigmoid(bits_float(cur[k]))
                k64 = ((Uint64(ordered(routing_add(sig, bits_float(bw[k])))) << Uint64(32))
                       | Uint64(~Uint32(4 * f + k)))
                keys.append(k64)
                sigs.append(sig)
                if newly & (k64 > theta):
                    cmask = cmask | (Uint32(1) << k)
            m = Int32(redux(Uint32(cute.arch.popc(cmask)), "add"))
            done = cute.arch.vote_all_sync(pend == Int32(0))
            if done & (m == 0):
                going = Int32(0)
            else:
                left = cmask
                for _t in c.range(max(m, 1), unroll=1):
                    own = cute.arch.vote_ballot_sync(left != Uint32(0))
                    src = Int32(cute.arch.popc((own & (~own + Uint32(1))) - Uint32(1))) % 32
                    b = Int32(cute.arch.popc((left & (~left + Uint32(1))) - Uint32(1))) % 4
                    mine, msg = keys[0], sigs[0]
                    for k in c.range_constexpr(1, 4):
                        if b == k:
                            mine, msg = keys[k], sigs[k]
                    cand = Uint64(cute.arch.shuffle_sync(mine, src))
                    csig = c.Float32(cute.arch.shuffle_sync(msg, src))
                    if cutlass.const_expr(self.late_insert):
                        # The list is sorted and keys include the unique expert id.
                        # A lane changes iff cand exceeds its old key. It receives
                        # cand at the crossing, otherwise its predecessor's entry.
                        # This is the same stable insertion without ballot/popc rank.
                        upk = Uint64(cute.arch.shuffle_sync_up(lk, 1))
                        ups = c.Float32(cute.arch.shuffle_sync_up(lsg, 1))
                        nk, ns = upk, ups
                        if (lane == 0) | (upk > cand):
                            nk, ns = cand, csig
                        if (own != Uint32(0)) & (lane < 16) & (cand > lk):
                            lk, lsg = nk, ns
                    else:
                        pos = Int32(cute.arch.popc(cute.arch.vote_ballot_sync((lane < 16) & (lk > cand))))
                        upk = Uint64(cute.arch.shuffle_sync_up(lk, 1))
                        ups = c.Float32(cute.arch.shuffle_sync_up(lsg, 1))
                        if (own != Uint32(0)) & (lane < 16):
                            if lane == pos:
                                lk, lsg = cand, csig
                            elif lane > pos:
                                lk, lsg = upk, ups
                    if lane == src:
                        left = left & (left - Uint32(1))
                if m > 0:
                    changed = Int32(1)
                theta = Uint64(cute.arch.shuffle_sync(lk, 15))
                value = c.Float32(0)
                if lane < 16:
                    value = lsg
                tot = value
                for shift in c.range_constexpr(4):
                    tot += cute.arch.shuffle_sync_bfly(tot, 1 << shift)
                wout = routing_weight(value, tot, scale, renorm=self.renorm)
                if done:
                    going = Int32(0)
        if (changed != 0) & (lane < 16):
            ids[token, lane] = Int32(~Uint32(lk & Uint64(0xFFFFFFFF)))
            weights[token, lane] = c.BFloat16(wout)
        if cutlass.const_expr(self.stamp):
            last = tseen
            for sh in c.range_constexpr(5):
                last = max(last, Uint64(cute.arch.shuffle_sync_bfly(last, 1 << sh)))
            if lane == 0:
                st_u64(stamps.iterator + block * NSTAMP + 3, gtimer() + Uint64(Uint32(float_bits(wout)) & Uint32(0)))
                st_u64(stamps.iterator + block * NSTAMP + 7, Uint64(changed))
                st_u64(stamps.iterator + block * NSTAMP + 10, Uint64(nround))
                st_u64(stamps.iterator + block * NSTAMP + 11, tl0)
                st_u64(stamps.iterator + block * NSTAMP + 12, last)

    @cute.jit
    def emit(self, ids, weights, chosen, picked, scale, token, lane):
        """Warp 0: ids and Base's renormalized BF16 weights of the ranked list."""
        value = c.Float32(0)
        if lane < 16:
            ids[token, lane] = Int32(chosen[lane])
            value = c.Float32(picked[lane])
        tot = value
        for shift in c.range_constexpr(4):
            tot += cute.arch.shuffle_sync_bfly(tot, 1 << shift)
        if lane < 16:
            weights[token, lane] = c.BFloat16(routing_weight(value, tot, scale, renorm=self.renorm))

    # ---------------------------------------------------------------------------------------- routing role
    @cute.jit
    def route(self, bias, ids, weights, mailbox, scale, token, tid, bufs, stamps, block, t0):
        """Thread t holds experts 4 f .. 4 f + 3 of logit fragments f = t and t + 128 (< 224)."""
        offsets = cute.make_rmem_tensor(8, c.Float32)
        for i in c.range_constexpr(8):
            offsets[i] = c.Float32(0)
            f = tid + 128 * (i // 4)
            if f < 224:
                offsets[i] = bias[4 * f + i % 4]
        for it in c.range(self.first, 2, 1, unroll=1):
            self.rank_pass(it, ids, weights, mailbox, scale, token, tid, bufs, offsets, stamps, block, t0)

    @cute.jit
    def rank_pass(self, it, ids, weights, mailbox, scale, token, tid, bufs, offsets, stamps, block, t0):
        warp, lane = tid // 32, tid % 32
        km, dense, dsig, found, chosen, picked = bufs
        if tid == 0:
            found[0] = Int32(0)
        raw = cute.make_rmem_tensor(8, c.Float32)
        for i in c.range_constexpr(8):
            raw[i] = offsets[i]
        if it == 1:
            cell = mailbox.iterator + token * mailbox.shape[2] + 3584 + tid * 8
            if tid < 96:
                got = poll(cell, 1024, 2)
                for q in c.range_constexpr(2):
                    rearm(cell + q * 1024)
                    for i in c.range_constexpr(4):
                        raw[4 * q + i] = bits_float(got[q, i])
            else:
                got1 = poll(cell, 1024, 1)
                rearm(cell)
                for i in c.range_constexpr(4):
                    raw[i] = bits_float(got1[0, i])
            if cutlass.const_expr(self.stamp):
                st_u64(stamps.iterator + self.tstamp + (block - 144) * 128 + tid, gtimer())
        key = cute.make_rmem_tensor(8, Uint32)
        sg = cute.make_rmem_tensor(8, c.Float32)
        top = Uint32(0)
        for i in c.range_constexpr(8):
            key[i] = Uint32(0)
            sg[i] = c.Float32(0)
            if tid + 128 * (i // 4) < 224:
                score = routing_sigmoid(raw[i])
                sg[i] = score
                key[i] = ordered(routing_add(score, offsets[i]))
            top = max(top, key[i])
        km[warp, lane] = top
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                st_u64(stamps.iterator + block * NSTAMP + 4, gtimer())
        # the 16th largest of the 32 lane-group maxima (each group: 4 warps x 8 keys) bounds the 16th largest key
        group = Uint32(km[0, lane])
        for w_ in c.range_constexpr(1, 4):
            group = max(group, Uint32(km[w_, lane]))
        above = Int32(0)
        for j in c.range_constexpr(32):
            above += Int32(Uint32(cute.arch.shuffle_sync(group, j)) > group)
        low = Uint32(0xFFFFFFFF)
        if above < 16:
            low = group
        threshold = redux(low)
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                st_u64(stamps.iterator + block * NSTAMP + 3, gtimer() + Uint64(threshold & Uint32(0)))
        ballots = cute.make_rmem_tensor(8, Uint32)
        total = Int32(0)
        for i in c.range_constexpr(8):
            hit = (tid + 128 * (i // 4) < 224) & (key[i] >= threshold)
            ballots[i] = cute.arch.vote_ballot_sync(hit)
            total += cute.arch.popc(ballots[i])
        offset = Int32(0)
        if (lane == 0) & (total > 0):
            offset = shared_add(found.iterator, total)
        offset = cute.arch.shuffle_sync(offset, 0)
        below = (Uint32(1) << lane) - Uint32(1)
        for i in c.range_constexpr(8):
            if (ballots[i] >> lane) & Uint32(1):
                pos = offset + cute.arch.popc(ballots[i] & below)
                expert = 4 * (tid + 128 * (i // 4)) + i % 4
                dense[pos] = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
                dsig[pos] = sg[i]
            offset += cute.arch.popc(ballots[i])
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                st_u64(stamps.iterator + block * NSTAMP + 7, gtimer())
        n = Int32(found[0])
        if n <= 32:  # usual: warp 0 alone, lane i = candidate i, ranks by shuffles (no CTA barrier after)
            if tid < 32:
                mine, mysig = Uint64(0), c.Float32(0)
                if lane < n:
                    mine = Uint64(dense[lane])
                    mysig = c.Float32(dsig[lane])
                lo, hi = Uint32(mine & Uint64(0xFFFFFFFF)), Uint32(mine >> Uint64(32))
                rk = Int32(0)
                for j in c.range_constexpr(32):
                    olo = Uint32(cute.arch.shuffle_sync(lo, j))
                    ohi = Uint32(cute.arch.shuffle_sync(hi, j))
                    rk += Int32((ohi > hi) | ((ohi == hi) & (olo > lo)))
                if (lane < n) & (rk < 16):
                    chosen[rk] = Int32(~lo)
                    picked[rk] = mysig
                cute.arch.sync_warp()
        else:
            part = tid % 2
            for first in c.range(0, n, 64, unroll=1):
                index = first + tid // 2
                mine, rk = Uint64(0), Int32(0)
                if index < n:
                    mine = Uint64(dense[index])
                if n <= 64:
                    for k in c.range_constexpr(32):
                        j = part + 2 * k
                        rk += Int32((j < n) & (Uint64(dense[j]) > mine))
                else:
                    for j in c.range(part, n, 2, unroll=2):
                        rk += Int32(Uint64(dense[j]) > mine)
                rk += cute.arch.shuffle_sync_bfly(rk, 1)
                if (part == 0) & (index < n) & (rk < 16):
                    chosen[rk] = Int32(~Uint32(mine))
                    picked[rk] = c.Float32(dsig[index])
        if n > 32:
            cute.arch.sync_threads()
        if cutlass.const_expr(self.stamp):
            if (tid == 0) & (it == 1):
                st_u64(stamps.iterator + block * NSTAMP + 6, gtimer())
        if tid < 32:
            value = c.Float32(0)
            if lane < 16:
                ids[token, lane] = Int32(chosen[lane])
                value = c.Float32(picked[lane])
            tot = value
            for shift in c.range_constexpr(4):
                tot += cute.arch.shuffle_sync_bfly(tot, 1 << shift)
            if lane < 16:
                value = routing_weight(value, tot, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)
            if cutlass.const_expr(self.stamp):
                if (tid == 0) & (it == 1):
                    sb = stamps.iterator + block * NSTAMP
                    st_u64(sb, Uint64(smid()))
                    st_u64(sb + 1, t0)
                    st_u64(sb + 5, gtimer())
        if it == 0:
            cute.arch.sync_threads()  # the next pass rewrites the buffers


from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import situ_and_mul  # noqa: E402


class FrontWide(FrontFused):
    """The fused front with one 640-thread CTA per SM: 4 clusters x 8 CTAs (the same 61 K registers per SM as
    FrontFused's five stacked 128-thread CTAs). CTA rank r holds K slice r (896 columns) as in FrontFused, now for
    several row tiles at once: warp w < 4 n computes tile 5 c + w // 4 over K part 4 r + w % 4 with FrontFused's
    registers, MMA chains, DSMEM owners and K-order sum (Base's bits). Cluster 3 has tiles 15-17 (warps 0-11), token
    r's routing (warps 12-15: FrontFused.route3 on named barrier 1) and token r's latent copy (warps 16-19).

    Why: FrontFused's x reaches a cluster's CTAs through its leader's TMA unit (64 copies, ~0.45 us of issue) or after
    a go signal (~0.27 us inside a cluster), because a PDL wait in each of 5 co-resident CTAs wakes them in turn.
    Here each SM has one waiter, which stages its CTA's 14 KB x slice itself, once for all its tiles. The warm pass
    and the real pass use separate x buffers, partial buffers and barriers: no cluster barrier between them."""

    def __init__(self, stamp=False, warm=True, renorm=True, prefetch=0):
        super().__init__(stamp, warm, renorm, 0)
        os_ = __import__("os")
        # 0: consume all fragments through the multicast mailbox (incoming implementation).
        # 1/2/3: global self buffer (weak / GPU-scope / GPU-scope before multicast), kept for comparisons.
        # 4: local logits through DSMEM + mbarrier; local latent columns directly to the output.
        # All modes still issue every multicast store. SelfDrain on the side stream consumes the self-copy.
        self.local = int(os_.environ.get("FRONT_LOCAL", "3"))
        assert self.local in (0, 1, 2, 3, 4, 5)   # 5: mode 3's logits + mode 4's direct own latent
        self.per = 5   # row tiles per cluster; cluster 3 has 18 - 15 = 3 plus the routing and copy warps
        self.grid, self.threads = 4 * self.ks, 640
        # FRONT_WXW=1: a 21st warp per CTA only waits on the PDL and issues the real pass's x copies (the GEMM warps'
        # warm pass no longer delays the wake / x: late-placed clusters finished it only after OprojFused ended);
        # FRONT_WXE=1: the warm pass's dummy x copies are issued at entry (beside the weight loads)
        self.wxw = int(os_.environ.get("FRONT_WXW", "0"))
        self.wxe = int(os_.environ.get("FRONT_WXE", "1"))   # turn 9 default
        self.threads += 32 * self.wxw
        self.xwarps = int(os_.environ.get("FRONT_XWARPS", "1"))   # warps that wait and issue the x copies
        # shared expert weight L2 prefetch: 1 the down after the push; 2 the down at entry; 3 the down after the warm
        # pass (before the PDL wait); 4 gate/up + down at entry; 5 at entry FRONT_WPF_N chunks per CTA (down first)
        self.wide_pf = int(os_.environ.get("FRONT_WPF", "2"))
        self.wpf_n = int(os_.environ.get("FRONT_WPF_N", "16"))
        assert self.wpf_n <= 32
        # owner warp of tile lt: K part lt % 4 (1: the owners sit on different schedulers) or 0 (all on scheduler 0)
        self.wown = int(os_.environ.get("FRONT_WOWN", "1"))
        # waits of the GEMM warps: 1 spin (test_wait loop), 0 Base's suspending try_wait
        self.wspin = int(os_.environ.get("FRONT_WSPIN", "1"))   # 2: test_wait loop with a nanosleep back-off
        self.wsleep = int(os_.environ.get("FRONT_WSLEEP", "64"))
        # 1: every GEMM warp blocks in griddepcontrol.wait before its real-pass x wait (no spinning before the PDL
        # wake); 0: only the x-issuing warps wait on the grid dependency, the others spin on the x barrier
        self.wgdw = int(os_.environ.get("FRONT_WGDW", "0"))
        # 0: cluster 3 = tiles 15-17 + routing + copy; 1: cluster 0 = tiles 0-3 + routing, clusters 1-2 = tiles
        # 4-8 / 9-13, cluster 3 = tiles 14-17 + copy (the two polling roles on different SMs)
        self.wlayout = int(os_.environ.get("FRONT_WLAYOUT", "1"))
        assert self.local != 4 or self.wlayout == 1
        # PDL release of the experts (a CTA counts once any of its threads triggers): 0 the PDL wake (x-issuing
        # warps after their wait; routing / copy warps at entry), 1 once the CTA's x has landed, 2 once a tile of
        # the CTA has published, 3 at entry (every thread)
        self.wrel = int(os_.environ.get("FRONT_WREL", "0"))   # turn 9: 0 (was 1); the experts' prologue is co-critical
        self.delay_ns = int(os_.environ.get("FRONT_DELAY_NS", "0"))   # diagnostic only (timing sensitivity)
        # 1: the CTA's weight rows (ntile * 16 rows x 1792 B of its K slice) are bulk-copied (TMA) into shared memory
        # at entry (rows padded to 1808 B for aligned LDS.128), then each GEMM thread loads its 56 registers from
        # there; 0: 14 LSU loads per thread from global (~40 GB/s per SM: late clusters reach the PDL wait late)
        self.wtma = int(os_.environ.get("FRONT_WTMA", "1"))   # turn 9 default
        self.wpitch = self.slice // 2 + 4   # words per staged weight row (1808 B)
        # FRONT_WLATE=1 (with WTMA): the warm pass runs on whatever the weight registers hold (its outputs are never
        # published); the real pass loads them from the staged rows after waiting for the copies
        self.wlate = int(os_.environ.get("FRONT_WLATE", "0"))
        assert not self.wlate or self.wtma
        # 1: after the warm pass (HBM idle before OprojFused ends) every GEMM thread L2-prefetches ~5 lines of the
        # shared gate/up weights (11 MB, LSU prefetches), so the side stream's gate/up reads L2 instead of competing
        # with the experts for HBM
        # 2: the same after the partial push, from the 3 non-owner warps of each tile (7 lines per thread);
        # 3: after the tile's publish, from all 4 warps of each tile (5 lines per thread)
        # 4: at kernel entry (~6 us before OprojFused ends), thread 0 of each CTA bulk-prefetches 21 chunks of 16 KB;
        # 5: at entry, every thread LSU-prefetches 5 lines (0-3: none / before the wake / after the push / after the
        # publish, all measured slower: they delay the PDL wake or the publish)
        self.wgupf = int(os_.environ.get("FRONT_WGUPF", "0"))
        self.wgupf_n = int(os_.environ.get("FRONT_WGUPF_N", "4"))   # modes 8/9: K tiles per (row, slice)
        # 1: the shared gate/up runs on the main stream behind this kernel (shared.MainSplitKGemm): every thread
        # releases dependents at entry, and CTA 0 stores the gate/up's hidden-ready flag (address in `gu`) right
        # after its grid-dependency wait
        self.wmain = int(os_.environ.get("FRONT_WMAIN", "0"))
        assert not (self.wmain and self.wgupf)
        # 1 (with FRONT_GUREG): `gu` is the shared gate/up's go flag: block 0 clears it at entry, routing CTA 0 sets
        # it once its token is routed; GuReg holds its weight loads until then (or a timeout): the gate/up's 11 MB
        # of HBM reads then no longer overlap the front's critical path (a scheduling hint only)
        self.wdefer = int(os_.environ.get("FRONT_GUDEFER", "0") == "1" or os_.environ.get("FRONT_GUWAIT", "0") != "0")
        assert not (self.wdefer and (self.wmain or self.wgupf))
        # FRONT_EARLYGU=5: `gu` is the side gate/up's control block (shared.GateUpSide): every CTA adds 1 to word 2 at
        # entry (GuGate launches the gate/up once all are resident) and CTA 0 stores the hidden-ready flag (word 0)
        # right after its grid-dependency wait
        self.egu5 = int(os_.environ.get("FRONT_EARLYGU", "4")) == 5
        assert not (self.egu5 and (self.wmain or self.wgupf or self.wdefer))

    def rsync(self):
        cute.arch.barrier(barrier_id=1, number_of_threads=128)

    def wwait(self, barrier, phase):
        if self.wspin == 2:
            return sleepy(barrier, phase, self.wsleep)
        return spin(barrier, phase) if self.wspin else wait(barrier, phase)

    def csync(self):
        cute.arch.barrier(barrier_id=2, number_of_threads=128)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, self.ks, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, args):
        x, w, out, mc, slot, base, dummy, bias, ids, weights, latent, scale, gu, dn, selfbuf, stamps = args
        if cutlass.const_expr((self.wmain == 1) | (self.wrel == 3)):
            cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.utils.SmemAllocator()
        block, _, _ = cute.arch.block_idx()
        cl, kpart = block // self.ks, block % self.ks
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // 32
        t0 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            t0 = gtimer()
        if cutlass.const_expr(self.wdefer == 1):   # the gate/up's go flag (`gu`): cleared at entry, set once routed
            if (block == 0) & (tid == 0):
                st_release_u32(gu, 0)
        if cutlass.const_expr(self.egu5):   # residency count for GuGate
            if tid == 0:
                red_add_u32(gu + 8, 1)
        xs = alloc(smem, Uint32, (2, 8, self.pitch))
        recv = alloc(smem, Float32, (2, self.per, self.parts, 16))
        rbuf = alloc(smem, Uint32, (3328,))
        bars = alloc(smem, Uint64, (2 + 2 * self.per + int(self.local == 4),), 8)
        own = None
        if cutlass.const_expr(self.local == 4):
            own = alloc(smem, Uint32, (56,), 16)
        ntile = Int32(self.per) - Int32(2) * Int32(cl == 3)
        first = cl * self.per
        is_route = (cl == 3) & (warp < 16)
        if cutlass.const_expr(self.wlayout == 1):
            ntile = Int32(self.per) - Int32(cl == 0) - Int32(cl == 3)
            first = cl * self.per - Int32(cl != 0)
            is_route = cl == 0
        wbuf = None
        wbar = None
        if cutlass.const_expr(self.wtma >= 1):
            wbuf = alloc(smem, Uint32, (self.per * 16, self.wpitch), 128)
            wbar = alloc(smem, Uint64, (1,), 8)
        if tid == 0:
            if cutlass.const_expr(self.wtma == 1):
                cute.arch.mbarrier_init(wbar.iterator, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(wbar.iterator, ntile * 16 * self.slice * 2)
            if cutlass.const_expr(self.wtma == 2):
                cute.arch.mbarrier_init(wbar.iterator, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(wbar.iterator, ntile * 16 * self.wpitch * 4)
            for i in cutlass.range_constexpr(2):   # x of the warm / real pass
                cute.arch.mbarrier_init(bars.iterator + i, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + i, self.m * self.slice * 2)
            for i in cutlass.range_constexpr(2 * self.per):   # owned partials, per pass and tile
                cute.arch.mbarrier_init(bars.iterator + 2 + i, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + 2 + i, self.parts * 64)
            if cutlass.const_expr(self.local == 4):
                cute.arch.mbarrier_init(bars.iterator + 2 + 2 * self.per, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + 2 + 2 * self.per, 56 * 4)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if cutlass.const_expr(self.wtma == 1):
            # the weight rows of this CTA's tiles (K slice kpart), warps 0-3 issue rows r = warp + 4 q
            wu = cute.arch.make_warp_uniform(warp)
            if wu < 4:
                with cute.arch.elect_one():
                    for q in cutlass.range_constexpr(self.per * 4):
                        r = wu + 4 * q
                        if r < ntile * 16:
                            copy_g2s(at(wbuf, r, 0), w.iterator + (first * 16 + r) * self.k + kpart * self.slice,
                                     self.slice * 2, wbar.iterator, evict_first=True)
        if cutlass.const_expr(self.wtma == 2):
            # prepare() laid the weights out per CTA: block (cluster, kpart) = its ntile * 16 rows of its K slice,
            # rows padded to 1808 B, contiguous at element (first * 16 * 8 + kpart * ntile * 16) * 904: 16 KB copies
            if cute.arch.make_warp_uniform(warp) == 0:
                with cute.arch.elect_one():
                    total = ntile * 16 * self.wpitch * 4
                    src = w.iterator + (first * 16 * 8 + kpart * ntile * 16) * (self.wpitch * 2)
                    for q in cutlass.range_constexpr(9):
                        size = min(total - 16384 * q, 16384)
                        if size > 0:
                            copy_g2s(wbuf.iterator + 4096 * q, src + 8192 * q, size, wbar.iterator,
                                     evict_first=True)
        if cutlass.const_expr((self.wxe == 1) & (self.first == 0)):
            if cute.arch.make_warp_uniform(warp) == 0:
                with cute.arch.elect_one():
                    for token in cutlass.range_constexpr(8):
                        copy_g2s(at(xs, 0, token, 0), dummy.iterator + token * self.k + kpart * self.slice,
                                 self.slice * 2, bars.iterator)
        if cutlass.const_expr(self.wide_pf == 2):
            # the shared expert's down weights into L2 at entry (~6 us before OprojFused ends, HBM mostly idle):
            # 336 chunks of 16 KB, 11 per CTA from warp 0's lanes
            if cute.arch.make_warp_uniform(warp) == 0:
                with cute.arch.elect_one():
                    for q in cutlass.range_constexpr(11):
                        if block * 11 + q < 336:
                            prefetch_l2(dn + Int64(block * 11 + q) * self.chunk, self.chunk)
        if cutlass.const_expr(self.wide_pf == 6):
            # 6: the down weights at entry through the LSU (prefetch.global.L2, 43008 lines over the grid's 20480
            # threads): the TMA unit stays free for the weight rows and the x copies
            for q in cutlass.range_constexpr(3):
                line = block * self.threads + tid + q * self.grid * self.threads
                if line < self.dn_bytes // 128:
                    prefetch_line(dn + Int64(line) * 128)
        if cutlass.const_expr(self.wide_pf == 4):
            # 4: the gate/up (672 chunks) and the down (336) at entry, 32 per CTA from warp 0's lanes
            if warp == 0:
                ch = block * 32 + tid
                if ch < 672:
                    prefetch_l2(gu + Int64(ch) * self.chunk, self.chunk)
                elif ch < 1008:
                    prefetch_l2(dn + Int64(ch - 672) * self.chunk, self.chunk)
        if cutlass.const_expr(self.wide_pf == 5):
            # 5: at entry, wpf_n chunks per CTA: the down's 336, then a prefix of the gate/up's 672
            if (warp == 0) & (tid < self.wpf_n):
                ch = block * self.wpf_n + tid
                if ch < 336:
                    prefetch_l2(dn + Int64(ch) * self.chunk, self.chunk)
                elif ch < 1008:
                    prefetch_l2(gu + Int64(ch - 336) * self.chunk, self.chunk)
        if cutlass.const_expr(self.wgupf == 4):
            if tid == 0:
                for q in cutlass.range_constexpr(21):
                    ch = block * 21 + q
                    if ch < self.gu_bytes // self.chunk:
                        prefetch_l2(gu + Int64(ch) * self.chunk, self.chunk)
        if cutlass.const_expr(self.wgupf in (8, 9)):
            # 8 (turn 11): the routing cluster 0 (weights in ~2.4 us before the wake) bulk-prefetches into L2 the
            # first FRONT_WGUPF_N K tiles (128 columns each) of every (row, K slice) of the shared gate/up's weight
            # (768 rows x 4 slices of 1792), the bytes Base's gate/up streams first; 9: the same over all 4 clusters.
            # The gate/up then reads them from L2 inside the experts' bandwidth-bound phase.
            ncl: cutlass.Constexpr = 1 if self.wgupf == 8 else 4
            if (cl < ncl) & (cute.arch.make_warp_uniform(warp) == 1):
                with cute.arch.elect_one():
                    for i in cutlass.range(cl * self.ks + kpart, 3072, ncl * self.ks, unroll=1):
                        r, q = i // 4, i % 4
                        prefetch_l2(gu + Int64(r * 7168 + q * 1792) * 2, 256 * self.wgupf_n)
        if cutlass.const_expr(self.wgupf == 5):
            for q in cutlass.range_constexpr(5):
                line = block * 640 + tid + 32 * 640 * q
                if line < self.gu_bytes // 128:
                    prefetch_line(gu + Int64(line) * 128)
        is_waiter = Int32(0)
        if cutlass.const_expr(self.wxw == 1):
            is_waiter = Int32(warp == 20)
        if is_waiter != 0:
            self.waiter(x, xs, bars, kpart, stamps, first, ntile)
        elif warp < 4 * ntile:
            self.gemm_w(x, w, out, mc, slot, base, dummy, stamps, xs, recv, bars, cl, kpart, tid, t0, ntile, dn,
                        first, gu, selfbuf, latent, own, wbuf, wbar)
        else:
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.wrel == 0):
                cute.arch.griddepcontrol_launch_dependents()
            if is_route:
                bufs = (view(rbuf.iterator, 0, Uint32, (4, 32), (32, 1)), view(rbuf.iterator, 128, Uint64, (1024,)),
                        view(rbuf.iterator, 2176, Float32, (1024,)), view(rbuf.iterator, 3200, Int32, (4,)),
                        view(rbuf.iterator, 3204, Int32, (16,)), view(rbuf.iterator, 3220, Float32, (16,)),
                        view(rbuf.iterator, 3236, Uint64, (16,)), view(rbuf.iterator, 3268, Int32, (2, 4), (4, 1)),
                        view(rbuf.iterator, 3276, Int32, (32,)), bias)
                rbase = 384   # layout 0: warps 12-15; layout 1: warps 16-19 of cluster 0 (a constant offset keeps the
                if cutlass.const_expr(self.wlayout == 1):   # routing's shuffles provably converged)
                    rbase = 512
                mailbox = out
                if cutlass.const_expr(self.local):
                    mailbox = (out, selfbuf, slot, base)
                    if cutlass.const_expr(self.local == 4):
                        mailbox = (out, selfbuf, slot, base, own, bars.iterator + 2 + 2 * self.per)
                self.route3(bias, ids, weights, mailbox, scale, kpart, tid - rbase, bufs, stamps, 144 + kpart, t0)
                if cutlass.const_expr(self.delay_ns > 0):   # diagnostic: hold the routing CTA's exit
                    tq = gtimer() + Uint64(ids[kpart, 0] & 0)
                    while gtimer() < tq + Uint64(self.delay_ns):
                        pass
                if cutlass.const_expr(self.wdefer == 1):
                    # token 0's routing is done: the shared expert's gate/up may start its weight traffic now
                    if (kpart == 0) & (tid == rbase):
                        st_release_u32(gu, 1)
            else:
                if cutlass.const_expr(self.local):
                    self.copy_local((out, selfbuf, slot, base), latent, kpart, tid - 512, stamps, 152 + kpart, t0)
                else:
                    self.copy(out, latent, kpart, tid - 512, stamps, 152 + kpart, t0)

    @cute.jit
    def waiter(self, x, xs, bars, kpart, stamps, first, ntile):
        """FRONT_WXW: the CTA's PDL waiter, outside the warm pass: wait, release the experts, stage the real x."""
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        tready = Uint64(0)
        t1 = Uint64(0)
        if cutlass.const_expr(self.stamp):
            tready = gtimer()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.wrel == 0):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stamp):
            t1 = gtimer()
        with cute.arch.elect_one():
            for token in cutlass.range_constexpr(8):
                copy_g2s(at(xs, 1, token, 0), x.iterator + token * self.k + kpart * self.slice, self.slice * 2,
                         bars.iterator + 1)
        if cutlass.const_expr(self.stamp):
            lane = cute.arch.lane_idx()
            if lane == 0:
                for q in cutlass.range(ntile, unroll=1):
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 2, t1)
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 8, tready)

    @cute.jit
    def gemm_w(self, x, w, out, mc, slot, base, dummy, stamps, xs, recv, bars, cl, kpart, tid, t0, ntile, dn, first,
               gu, selfbuf, latent, own, wbuf=None, wbar=None):
        lane, warp = tid % 32, tid // 32
        lt, kq = warp // 4, warp % 4
        tile = first + lt
        group, part = lane // 4, lane % 4
        pidx = kpart * self.kq + kq
        cute.arch.cluster_arrive_relaxed()
        wr = {}
        wt = None
        if cutlass.const_expr(self.wlate >= 1):
            wt = cute.make_rmem_tensor((self.kb * 8,), Uint32)
            wt.fill(0)
        elif cutlass.const_expr(self.wtma >= 1):
            # the same 56 words per thread, from the CTA's staged rows (row lt * 16 + group + 8 h, word
            # kq * 112 + 16 j + 4 part of the K slice)
            spin(wbar.iterator, 0)
            for j in cutlass.range_constexpr(self.kb):
                for h in cutlass.range_constexpr(2):
                    wr[j, h] = smem_words(at(wbuf, lt * 16 + group + 8 * h, kq * (self.kb * 16) + 16 * j + 4 * part))
            if cutlass.const_expr(self.wide_pf == 7):
                # 7: the down weights' L2 prefetch once this CTA's weight rows have landed (the TMA unit serves
                # the weight copies first)
                if cute.arch.make_warp_uniform(warp) == 0:
                    with cute.arch.elect_one():
                        blk = cl * self.ks + kpart
                        for q in cutlass.range_constexpr(11):
                            if blk * 11 + q < 336:
                                prefetch_l2(dn + Int64(blk * 11 + q) * self.chunk, self.chunk)
        else:
            wp = w.iterator + (tile * 16 + group) * self.k + pidx * self.kb * 32 + part * 8
            for j in cutlass.range_constexpr(self.kb):
                for h in cutlass.range_constexpr(2):
                    wr[j, h] = load_words(wp + h * 8 * self.k + j * 32, count=4, evict_first=True)
        tw = Uint64(0)
        if cutlass.const_expr(self.stamp):
            if cutlass.const_expr(self.wlate == 0):
                tw = gtimer() + Uint64(wr[self.kb - 1, 1][3] & Uint32(0)) + Uint64(wr[0, 0][0] & Uint32(0))
        cute.arch.cluster_wait()
        tcw = Uint64(0)
        if cutlass.const_expr(self.stamp):
            tcw = gtimer()
        txw = Uint64(0)
        tpw = Uint64(0)
        t1 = Uint64(0)
        t2 = Uint64(0)
        t3 = Uint64(0)
        tready = Uint64(0)
        per_warp = 8 // self.xwarps
        for it in cutlass.range(self.first, 2, 1, unroll=1):
            xbar = bars.iterator + it
            if cutlass.const_expr(self.wgupf == 1):   # before the PDL wake (delays it: diagnostic)
                if it == 1:
                    gidx = (tile * self.ks + kpart) * 128 + kq * 32 + lane
                    for q in cutlass.range_constexpr(5):
                        line = gidx + 18 * self.ks * 128 * q
                        if line < self.gu_bytes // 128:
                            prefetch_line(gu + Int64(line) * 128)
            if cutlass.const_expr(self.wgdw == 1):
                if it == 1:
                    cute.arch.griddepcontrol_wait()
            issue = Int32(warp < self.xwarps)
            if cutlass.const_expr(self.wxw == 1):
                issue = issue & Int32(it == 0)
            if cutlass.const_expr(self.wxe == 1):
                issue = issue & Int32(it == 1)
            if issue != 0:
                if cutlass.const_expr(self.stamp):
                    if it == 1:
                        tready = gtimer()
                if cutlass.const_expr(self.wide_pf == 3):
                    # the shared down weights into L2 after the warm pass, before the PDL wait
                    if (it == 1) & (lane < 11):
                        ch = (cl * self.ks + kpart) * 11 + lane
                        if ch < 336:
                            prefetch_l2(dn + Int64(ch) * self.chunk, self.chunk)
                if it == 1:
                    if cutlass.const_expr(self.wgdw == 0):
                        cute.arch.griddepcontrol_wait()
                    if cutlass.const_expr(self.wmain == 1):
                        if (cl == 0) & (kpart == 0) & (warp == 0) & (lane == 0):
                            st_release_u32(gu, 1)
                    if cutlass.const_expr(self.wrel == 0):
                        cute.arch.griddepcontrol_launch_dependents()
                    if cutlass.const_expr(self.stamp):
                        t1 = gtimer()
                src = dummy.iterator
                if it == 1:
                    src = x.iterator
                xw = cute.arch.make_warp_uniform(warp)
                for q in cutlass.range_constexpr(per_warp):
                    token = xw * per_warp + q
                    with cute.arch.elect_one():
                        copy_g2s(at(xs, it, token, 0), src + token * self.k + kpart * self.slice, self.slice * 2,
                                 xbar)
                if cutlass.const_expr(self.egu5):
                    # the side gate/up's hidden-ready flag, after this warp's x copies are issued: the release
                    # store's fence costs ~0.4 us right after the wake (it delayed cluster 0's x issue and trigger)
                    if (it == 1) & (cl == 0) & (kpart == 0) & (warp == 0) & (lane == 0):
                        st_release_u32(gu, 1)
            if cutlass.const_expr(self.wlate == 2):
                # the same instructions in both passes (hot after the wake): the warm pass does not wait
                wdone = test_wait(wbar.iterator, 0)
                while (wdone == 0) & (it == 1):
                    wdone = test_wait(wbar.iterator, 0)
                for j in cutlass.range_constexpr(self.kb):
                    for h in cutlass.range_constexpr(2):
                        v = smem_words(at(wbuf, lt * 16 + group + 8 * h, kq * (self.kb * 16) + 16 * j + 4 * part))
                        for i in cutlass.range_constexpr(4):
                            wt[(2 * j + h) * 4 + i] = v[i]
            if cutlass.const_expr(self.wlate == 1):
                if it == 1:
                    spin(wbar.iterator, 0)
                    for j in cutlass.range_constexpr(self.kb):
                        for h in cutlass.range_constexpr(2):
                            v = smem_words(at(wbuf, lt * 16 + group + 8 * h, kq * (self.kb * 16) + 16 * j + 4 * part))
                            for i in cutlass.range_constexpr(4):
                                wt[(2 * j + h) * 4 + i] = v[i]
            self.wwait(xbar, 0)
            if cutlass.const_expr(self.stamp):
                if it == 0:
                    txw = gtimer()
            if cutlass.const_expr(self.wrel <= 1):
                if it == 1:
                    cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.stamp):
                t2 = gtimer()
            acc = cute.make_rmem_tensor((2, 4), Float32)
            acc.fill(0)
            for j in cutlass.range_constexpr(self.kb):
                xv = smem_words(at(xs, it, group, (kq * self.kb + j) * 16 + part * 4))
                if cutlass.const_expr(self.wlate >= 1):
                    wa = tuple(wt[(2 * j) * 4 + i] for i in range(4))
                    wb = tuple(wt[(2 * j + 1) * 4 + i] for i in range(4))
                else:
                    wa, wb = wr[j, 0], wr[j, 1]
                for h in cutlass.range_constexpr(2):
                    a = (wa[2 * h], wb[2 * h], wa[2 * h + 1], wb[2 * h + 1])
                    mma_into(acc[h, None], a, (xv[2 * h], xv[2 * h + 1]), bf16=True)
            values = tuple(acc[0, v] + acc[1, v] for v in range(4))
            # C fragment: lane (g, q) holds rows g, g + 8 of tokens 2q, 2q + 1; owner 2q + h sums rows 8h + g
            rv = view(recv.iterator, (it * self.per + lt) * self.parts * 16, Float32, (self.parts, 8, 2), (16, 2, 1))
            owned = bars.iterator + 2 + it * self.per + lt
            push_float(at(rv, pidx, group, 0), (values[0], values[1]), owned, 2 * part)
            push_float(at(rv, pidx, group, 0), (values[2], values[3]), owned, 2 * part + 1)
            if cutlass.const_expr(self.stamp):
                t3 = gtimer()
                if it == 0:
                    tpw = t3
            sb = None
            if cutlass.const_expr(self.stamp):
                sb = stamps.iterator + (tile * self.ks + kpart) * NSTAMP
            owner = Int32(0)
            if cutlass.const_expr(self.wown == 1):
                owner = lt % 4
            if kq == owner:
                self.settle_w(out, mc, slot, base, rv, owned, tile, kpart, lane, it, sb, selfbuf, latent, own,
                              bars.iterator + 2 + 2 * self.per)
                if cutlass.const_expr(self.wrel == 2):
                    if it == 1:
                        cute.arch.griddepcontrol_launch_dependents()
            else:
                if cutlass.const_expr(self.wide_pf == 1):
                    if (it == 1) & (lane == 0):
                        # the shared expert's down weights into L2 (its push GEMM reads them ~4 us later): 336
                        # chunks of 16 KB over the CTAs' non-owner warps (3 per tile)
                        ch = ((first + lt) * self.ks + kpart) * 3 + (kq - owner + 3) % 4
                        if ch < 336:
                            prefetch_l2(dn + Int64(ch) * self.chunk, self.chunk)
                if cutlass.const_expr(self.wgupf == 2):
                    if it == 1:
                        gidx = ((tile * self.ks + kpart) * 3 + (kq - owner + 3) % 4) * 32 + lane
                        for q in cutlass.range_constexpr(7):
                            line = gidx + 18 * self.ks * 96 * q
                            if line < self.gu_bytes // 128:
                                prefetch_line(gu + Int64(line) * 128)
            if cutlass.const_expr(self.wgupf == 3):
                if it == 1:
                    gidx = (tile * self.ks + kpart) * 128 + kq * 32 + lane
                    for q in cutlass.range_constexpr(5):
                        line = gidx + 18 * self.ks * 128 * q
                        if line < self.gu_bytes // 128:
                            prefetch_line(gu + Int64(line) * 128)
        if cutlass.const_expr(self.stamp):
            owner_ = Int32(0)
            if cutlass.const_expr(self.wown == 1):
                owner_ = lt % 4
            if (kq == owner_) & (lane == 0):
                sb = stamps.iterator + (tile * self.ks + kpart) * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 3, t2)
                st_u64(sb + 4, t3)
                st_u64(sb + 5, gtimer())
            if (warp == 0) & (lane == 0):
                for q in cutlass.range(ntile, unroll=1):
                    if cutlass.const_expr(self.wxw == 0):
                        st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 2, t1)
                        st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 8, tready)
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 9, tw)
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 10, tcw)
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 11, txw)
                    st_u64(stamps.iterator + ((first + q) * self.ks + kpart) * NSTAMP + 12, tpw)

    @cute.jit
    def settle_w(self, out, mc, slot, base, rv, owned, tile, kpart, lane, it, sb, selfbuf, latent, own, ownbar):
        """Base-ordered K sum, multicast publish, and optionally forward this rank's fresh values.

        In mode 4 the routing CTA is cluster CTA `token`. Its mbarrier acquires all 56 logits before any
        shared-memory read. The latent copy role skips this rank; these owners are its sole output writers.
        """
        self.wwait(owned, 0)
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 6, gtimer())
        g, u = (lane // 2) % 8, lane % 2
        total = Float32(rv[0, g, u])
        for p in cutlass.range_constexpr(1, self.parts):
            total = total + Float32(rv[p, g, u])
        rows = [cute.arch.shuffle_sync(total, 2 * j + u) for j in range(8)]
        q, h = kpart // 2, kpart % 2
        token = 2 * q + u
        col = tile * 16 + 8 * h
        live = Int32(it)
        if lane < 2:
            if col < self.valid:
                if cutlass.const_expr(self.local == 4):
                    for v in cutlass.range_constexpr(2):
                        words = tuple(positive_zero32(rows[4 * v + i]) for i in range(4))
                        push_float(own.iterator + col + 4 * v, tuple(bits_float(w) for w in words), ownbar, token,
                                   when=live)
                elif cutlass.const_expr(self.local in (3, 5)):
                    if it == 1:
                        for v in cutlass.range_constexpr(2):
                            words = tuple(positive_zero32(rows[4 * v + i]) for i in range(4))
                            offset = token * out.shape[2] + 3584 + 2 * (slot + col + 4 * v)
                            store_words(selfbuf.iterator + offset, words, scope="gpu")
                for v in cutlass.range_constexpr(2):
                    words = tuple(positive_zero32(rows[4 * v + i]) for i in range(4))
                    offset = token * out.shape[2] + 3584 + 2 * (slot + col + 4 * v)
                    mc_store(mc + Int64(offset) * 2, words, live)
                    if cutlass.const_expr(self.local in (1, 2)):
                        if it == 1:
                            store_words(selfbuf.iterator + offset, words, scope={1: None, 2: "gpu"}[self.local])
            elif col >= self.split:
                words = tuple(positive_zero(*rows[i: i + 2]) for i in range(0, 8, 2))
                offset = token * out.shape[2] + base + col - self.split
                if cutlass.const_expr(self.local in (4, 5)):
                    if it == 1:
                        store_words(latent.iterator + token * latent.stride[0] + base + col - self.split, words)
                elif cutlass.const_expr(self.local == 3):
                    if it == 1:
                        store_words(selfbuf.iterator + offset, words, scope="gpu")
                mc_store(mc + Int64(offset) * 2, words, live)
                if cutlass.const_expr(self.local in (1, 2)):
                    if it == 1:
                        store_words(selfbuf.iterator + offset, words, scope={1: None, 2: "gpu"}[self.local])
        cute.arch.sync_warp()
        if cutlass.const_expr(sb is not None):
            if (lane == 0) & (it == 1):
                st_u64(sb + 7, gtimer())


    @cute.jit
    def copy_local(self, mailbox, latent, token, tid, stamps, block, t0):
        sb = None
        if cutlass.const_expr(self.stamp):
            sb = stamps.iterator + block * NSTAMP
            if tid == 0:
                st_u64(sb + 10, Uint64(0))
                st_u64(sb + 12, Uint64(0))
            self.csync()
        if tid < 64:
            self.copy_local_n(mailbox, latent, token, tid, 4, sb, block)
        else:
            self.copy_local_n(mailbox, latent, token, tid, 3, sb, block)
        if cutlass.const_expr(self.stamp):
            self.csync()
            if tid == 0:
                sb = stamps.iterator + block * NSTAMP
                st_u64(sb, Uint64(smid()))
                st_u64(sb + 1, t0)
                st_u64(sb + 5, gtimer())

    @cute.jit
    def copy_local_n(self, mailbox, latent, token, tid, count: c.Constexpr[int], sb=None, block=0):
        ptrs = [front_cell(mailbox, token, (tid + 128 * q) * 8) for q in range(count)]
        got = cute.make_rmem_tensor((count, 4), Uint32)
        done = Uint32(0)
        got.fill(0)
        nround = Int32(0)
        if cutlass.const_expr(self.local in (4, 5)):
            for q in c.range_constexpr(count):
                col = (tid + 128 * q) * 8
                if (col >= mailbox[3]) & (col < mailbox[3] + 224):
                    done = done | (Uint32(1) << q)
        spy = Int32(0)
        if cutlass.const_expr(sb is not None):
            spy = Int32(tid == (mailbox[3] // 8) % 128)   # the thread of the token's first own latent fragment
        while done != Uint32((1 << count) - 1):
            if cutlass.const_expr(sb is not None):
                if (spy != 0) & (nround < 60):
                    st_u64(sb - block * NSTAMP + self.tstamp + 2048 + (block - 152) * 128 + 2 * nround, gtimer())
            for q in c.range_constexpr(count):
                if ((done >> q) & Uint32(1)) == 0:
                    words = load_words(ptrs[q], count=4, volatile=True)
                    if published(words):
                        for k in c.range_constexpr(4):
                            got[q, k] = words[k]
                        done = done | (Uint32(1) << q)
            if cutlass.const_expr(sb is not None):
                if (spy != 0) & (nround < 60):
                    st_u64(sb - block * NSTAMP + self.tstamp + 2048 + (block - 152) * 128 + 2 * nround + 1,
                           gtimer() + Uint64(done & Uint32(0)))
                nround = nround + 1
        if cutlass.const_expr(sb is not None):
            if nround > 1:   # threads that waited for a late (own) fragment
                atom_max_u64(sb + 10, Uint64(nround))
                atom_max_u64(sb + 12, gtimer() + Uint64(done & Uint32(0)))
        for q in c.range_constexpr(count):
            col = (tid + 128 * q) * 8
            skip = Int32(0)
            if cutlass.const_expr(self.local in (4, 5)):
                skip = Int32((col >= mailbox[3]) & (col < mailbox[3] + 224))
            if skip == 0:
                store_words(latent.iterator + token * latent.stride[0] + col, tuple(got[q, k] for k in range(4)))
                rearm(ptrs[q])


class SelfDrain:
    """Re-arm only this rank's actual multicast fragments, after observing their arrival.

    The main stream consumes a separate, fresh Lamport copy. This side-stream kernel is joined before the tail,
    so the real front mailbox is fully re-armed before any next-layer publisher can run. It waits on its grid
    dependency (the down push) before exiting.
    """

    @cute.jit
    def __call__(self, mailbox, slot, base, stream):
        launch(self.kernel, (mailbox, slot, base, stream), 8, 64)

    @cute.kernel
    def kernel(self, args):
        mailbox, slot, base = args
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        if tid < 42:
            col = base + tid * 8
            if tid >= 28:
                col = 3584 + 2 * slot + (tid - 28) * 8
            ptr = mailbox.iterator + token * WIDTH + col
            poll(ptr, 8, 1)
            rearm(ptr)
        # Complete only after the down push (the PDL predecessor) has completed: the side stream's last kernel then
        # implies all of its work, for the tail's join and for the next call's side-stream kernels.
        cute.arch.griddepcontrol_wait()


class GuGate:
    """FRONT_EARLYGU=5: the side stream's first kernel (PDL; in a captured graph its edge from OprojFused is
    programmatic, so it launches at OprojFused's entry). One thread waits until all `n` FrontWide CTAs are resident
    (word 2 of the gate/up's control block, FrontWide adds 1 per CTA at entry), resets the count and releases the
    gate/up. So the gate/up's whole-SM CTAs never take SMs before FrontWide's clusters are placed (turn 13's mode 2
    lost on exactly that) but still land before OprojFused ends. It never waits on its grid dependency: the gate/up
    orders its x reads after OprojFused through FrontWide's hidden-ready flag."""

    def __init__(self, n=32):
        self.n = n

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 1, 32)

    @cute.kernel
    def kernel(self, args):
        (ctl,) = args
        tid, _, _ = cute.arch.thread_idx()
        if tid == 0:
            v = ld_relaxed_u32(ctl + 8)
            while v < Uint32(self.n):
                v = ld_relaxed_u32(ctl + 8)
            st_relaxed_u32(ctl + 8, 0)
        cute.arch.griddepcontrol_launch_dependents()


class Situ:
    """The shared expert's SiTU (RouteSitu's situ role, same operations): h = BF16(situ(BF16(gate), BF16(up))) from
    the FP32 split-K gate/up rows. Releases its dependents (the down GEMM, whose weight loads precede its own PDL
    wait) at entry; 8 CTAs x 384 threads, no shared memory, so it fits beside the experts' CTAs."""

    def __init__(self, shared=384):
        self.shared = shared

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 8, self.shared)

    @cute.kernel
    def kernel(self, args):
        gate_up, hidden, beta, linear_beta = args
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        g = c.Float32(c.BFloat16(gate_up[token, tid]))
        u = c.Float32(c.BFloat16(gate_up[token, self.shared + tid]))
        hidden[token, tid] = c.BFloat16(situ_and_mul(g, u, beta, linear_beta))
