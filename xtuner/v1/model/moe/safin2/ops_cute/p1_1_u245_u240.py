# Copyright (c) OpenMMLab. All rights reserved.
"""PR #8 P1-1 CuTe U245 & U240 kernels for Safin2-35B-A3B (generalized for arbitrary H, incl. H=16).

- ``candidate_u245_accum(a, hi, lo)``: fused split-BF16 state matmul ``a @ hi + a @ lo`` in FP32
  for ``[P, T, 256] x [P, 256, 256]`` (supports both contiguous and transposed B operands).
- ``candidate_u240_reduce(dst, left, right)``: fused Hopper WGMMA batched reduction
  ``dst[b, n] += left[p].T @ right[p]`` in FP32 with chronological K=256 accumulation for
  ``dst: [BH, N, 256, 256]``, ``left/right: [BH*N, R, 256]``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass as d
import cutlass.cute as c
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as hh
import cutlass.utils.hopper_helpers as hop
import torch
from cutlass import BFloat16 as BF
from cutlass import Float32 as F
from cutlass.cute.nvgpu import cpasync as cp
from cutlass.cute.nvgpu import warpgroup as wg
from cutlass.cute.runtime import from_dlpack

# ---------------------------------------------------------------------------
# Sub-operator A: U245 split-BF16 state accumulation (a @ hi + a @ lo -> FP32)
# ---------------------------------------------------------------------------


@c.jit
def _u245_plan(x, rows: d.Constexpr, trans: d.Constexpr):
    kind = wg.SmemLayoutAtomKind.K_SW128 if trans else wg.SmemLayoutAtomKind.MN_SW128
    layout = c.tile_to_shape(
        wg.make_smem_layout_atom(kind, BF),
        (rows, 64, 2),
        order=(0, 1, 2) if trans else (1, 0, 2),
    )
    atom, g = cp.make_tiled_tma_atom(
        cp.CopyBulkTensorTileG2SOp(), x, c.slice_(layout, (None, None, 0)), (rows, 64)
    )
    return (atom, g, layout)


@c.jit
def _u245_part(atom, g, s, i, b, r: d.Constexpr):
    tile = c.local_tile(g, (r, 64, 1), (i, None, b))
    return cp.tma_partition(
        atom,
        0,
        c.make_layout(1),
        c.group_modes(s, 0, 2),
        c.group_modes(tile[None, None, 0, None], 0, 2),
    )


@c.kernel
def _u245_compute(aa, a, sa, ah, h, sh, al, l, sl, o, mma, low_mma, T: d.Constexpr, N: d.Constexpr):
    j, i, b = c.arch.block_idx()
    tid = c.arch.thread_idx()[0]
    # Prefetch descriptors when the grid exceeds one CTA per H200 SM.
    if d.const_expr(((T + 63) // 64) * (256 // N) * o.shape[2] > 132):
        if c.arch.warp_idx() == 0:
            cp.prefetch_descriptor(aa)
            cp.prefetch_descriptor(ah)
            cp.prefetch_descriptor(al)
    sm = d.utils.SmemAllocator()
    A = sm.allocate_tensor(BF, sa.outer, swizzle=sa.inner, byte_alignment=128)
    H = sm.allocate_tensor(BF, sh.outer, swizzle=sh.inner, byte_alignment=128)
    L = sm.allocate_tensor(BF, sl.outer, swizzle=sl.inner, byte_alignment=128)
    # One completion barrier per reusable K=64 slot, shared by the three TMA loads.
    bars = sm.allocate_array(d.Int64, 2)
    da, ga = _u245_part(aa, a, A, i, b, 64)
    dh, gh = _u245_part(ah, h, H, j, b, N)
    dl, gl = _u245_part(al, l, L, j, b, N)
    if c.arch.warp_idx() == 0:
        for k in d.range_constexpr(2):
            with c.arch.elect_one():
                c.arch.mbarrier_init(bars + k, 1)
        c.arch.mbarrier_init_fence()
    c.arch.sync_threads()
    # Warps 0/1/2 issue A/H/L independently. Only warp 0 accounts for all bytes.
    for k in d.range_constexpr(2):
        if c.arch.warp_idx() == 0:
            with c.arch.elect_one():
                c.arch.mbarrier_arrive_and_expect_tx(bars + k, (64 + 2 * N) * 128)
            c.copy(aa, ga[None, k], da[None, k], tma_bar_ptr=bars + k)
        if c.arch.warp_idx() == 1:
            c.copy(ah, gh[None, k], dh[None, k], tma_bar_ptr=bars + k)
        if c.arch.warp_idx() == 2:
            c.copy(al, gl[None, k], dl[None, k], tma_bar_ptr=bars + k)
    thr = mma.get_slice(tid)
    # Load A once per slice and reuse the register fragment for both products.
    atom = c.make_copy_atom(c.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF)
    copy_a = c.make_tiled_copy_A(atom, mma)
    lane = copy_a.get_slice(tid)
    src = lane.partition_S(A)
    ra = mma.make_fragment_A(thr.partition_A(A[None, None, 0]))
    dst = lane.retile(ra)
    rh = mma.make_fragment_B(thr.partition_B(H))
    rl = low_mma.make_fragment_B(low_mma.get_slice(tid).partition_B(L))
    dest = thr.partition_C(c.local_tile(o[None, None, b], (64, N), (i, j)))
    coord = thr.partition_C(c.make_identity_tensor((64, N)))
    x = c.make_rmem_tensor(dest.shape, F)
    y = c.make_rmem_tensor(dest.shape, F)
    x.fill(0.0)
    y.fill(0.0)
    wg.fence()
    mma.set(wg.Field.ACCUMULATE, True)
    low_mma.set(wg.Field.ACCUMULATE, True)
    for k in d.range_constexpr(4):
        c.arch.mbarrier_wait(bars + k % 2, k // 2)
        c.copy(copy_a, src[None, None, None, k % 2], dst)
        wg.fence()
        for u in d.range_constexpr(4):
            c.gemm(mma, x, ra[None, None, u], rh[None, None, u, k % 2], x)
            c.gemm(low_mma, y, ra[None, None, u], rl[None, None, u, k % 2], y)
        wg.commit_group()
        # Finish both products before overwriting the A fragment.
        wg.wait_group(0)
        # All warps must finish reading slot k before TMA refills it for phase 1.
        if d.const_expr(k < 2):
            c.arch.sync_threads()
            if c.arch.warp_idx() == 0:
                with c.arch.elect_one():
                    c.arch.mbarrier_arrive_and_expect_tx(bars + k, (64 + 2 * N) * 128)
                c.copy(aa, ga[None, k + 2], da[None, k], tma_bar_ptr=bars + k)
            if c.arch.warp_idx() == 1:
                c.copy(ah, gh[None, k + 2], dh[None, k], tma_bar_ptr=bars + k)
            if c.arch.warp_idx() == 2:
                c.copy(al, gl[None, k + 2], dl[None, k], tma_bar_ptr=bars + k)
    x.store(x.load() + y.load())
    # Each lane owns two rows with one FP32 pair per eight columns.
    for row in d.range_constexpr(2):
        if i * 64 + coord[2 * row][0] < T:
            for col in d.range_constexpr(N // 8):
                for elem in d.range_constexpr(2):
                    q = 4 * col + 2 * row + elem
                    dest[q] = x[q]


@c.jit
def _u245_run245(a: c.Tensor, h: c.Tensor, l: c.Tensor, o: c.Tensor, N: d.Constexpr, stream: cuda.CUstream):
    a = c.make_tensor(a.iterator, c.select(a.layout, mode=[1, 2, 0]))
    h = c.make_tensor(h.iterator, c.select(h.layout, mode=[2, 1, 0]))
    l = c.make_tensor(l.iterator, c.select(l.layout, mode=[2, 1, 0]))
    o = c.make_tensor(o.iterator, c.select(o.layout, mode=[1, 2, 0]))
    # B operands are indexed as (N, K, batch). Their layouts may differ.
    tr = h.stride[1] == 1
    aa, ga, sa = _u245_plan(a, 64, True)
    ah, gh, sh = _u245_plan(h, N, tr)
    al, gl, sl = _u245_plan(l, N, l.stride[1] == 1)
    mode = c.nvgpu.OperandMajorMode
    mma = hh.make_trivial_tiled_mma(
        BF, BF, mode.K, mode.K if tr else mode.MN, F, (1, 1, 1), (64, N), a_source=wg.OperandSource.RMEM
    )
    low_mma = hh.make_trivial_tiled_mma(
        BF, BF, mode.K, mode.K if l.stride[1] == 1 else mode.MN, F, (1, 1, 1), (64, N), a_source=wg.OperandSource.RMEM
    )
    _u245_compute(aa, ga, sa, ah, gh, sh, al, gl, sl, o, mma, low_mma, o.shape[0], N).launch(
        grid=[256 // N, (a.shape[0] + 63) // 64, a.shape[2]], block=[128, 1, 1], stream=stream
    )


_cache245: dict = {}


@c.kernel
def _pack245_kernel(src, dst):
    row, batch, _ = c.arch.block_idx()
    col = c.arch.thread_idx()[0]
    dst[batch, row, col] = src[batch, row, col]


@c.jit
def _pack245(src: c.Tensor, dst: c.Tensor, stream: cuda.CUstream):
    _pack245_kernel(src, dst).launch(grid=[src.shape[1], src.shape[0], 1], block=[256, 1, 1], stream=stream)


def _tma_input245(x: torch.Tensor, state: bool) -> torch.Tensor:
    # TMA needs one dense mode and 16-byte aligned addresses and pitches.
    batch, row, col = x.stride()
    if not (x.data_ptr() % 16 or batch % 8) and batch > 0:
        if col == 1 and row > 0 and row % 8 == 0:
            return x
        if state and row == 1 and col > 0 and col % 8 == 0:
            return x
    dst = torch.empty_like(x, memory_format=torch.contiguous_format)
    key = ("pack", x.device, x.shape, x.stride())
    fn = _cache245.get(key)
    if fn is None:
        args = [c.runtime.from_dlpack(v, assumed_align=2, enable_tvm_ffi=True) for v in (x, dst)]
        fn = c.compile(
            _pack245,
            *args,
            c.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _cache245[key] = fn
    fn(x, dst)
    return dst


def candidate_u245_accum(a: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    # The compiled TVM FFI binding validates static strides and 16-byte
    # alignment before launch. Reuse those checks on direct cache hits.
    if a.is_contiguous() and hi.is_contiguous() and lo.is_contiguous():
        key = (a.device, a.shape)
        out = torch.empty_like(a, dtype=torch.float32)
    else:
        key = (a.device, a.shape, a.stride(), hi.stride(), lo.stride())
        out = torch.empty_like(a, dtype=torch.float32, memory_format=torch.contiguous_format)
    fn = _cache245.get(key)
    if fn is not None:
        try:
            fn[1](a, hi, lo, out)
            return out
        except ValueError as exc:
            if not str(exc).startswith("Misaligned Tensor data"):
                raise

    # A single vector degenerates to a rank-one TMA transfer. Materialize
    # two identical rows with CuTe and predicate stores by the output length.
    if a.shape[:2] == (1, 1):
        a = a.expand(1, 2, 256)
    a = _tma_input245(a, False)
    hi = _tma_input245(hi, True)
    lo = _tma_input245(lo, True)
    if a.shape != out.shape:
        key = ("padded", a.device, hi.stride(), lo.stride())
    elif a.is_contiguous() and hi.is_contiguous() and lo.is_contiguous():
        key = (a.device, a.shape)
    else:
        key = (a.device, a.shape, a.stride(), hi.stride(), lo.stride())
    fn = _cache245.get(key)
    if fn is None:
        args = [c.runtime.from_dlpack(v, assumed_align=16, enable_tvm_ffi=True) for v in (a, hi, lo, out)]
        fn = c.compile(
            _u245_run245,
            *args,
            64,
            c.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        invoke = getattr(fn, "__tvm_ffi_object__", None)
        fn = (fn, invoke() if invoke is not None else fn)
        _cache245[key] = fn
    fn[1](a, hi, lo, out)
    return out


# ---------------------------------------------------------------------------
# Sub-operator B: U240 batched reduction + commit (dst += left.T @ right)
# ---------------------------------------------------------------------------

_STAGES = 6


@cute.kernel
def _reduce(
    xa: cute.CopyAtom,
    x: cute.Tensor,
    ya: cute.CopyAtom,
    y: cute.Tensor,
    dst: cute.Tensor,
    mma: cute.TiledMma,
    layout: cute.ComposedLayout,
):
    tid = cute.arch.thread_idx()[0]
    bid = cute.arch.block_idx()[0]
    # Four exclusive output tiles per pair. Keep R separate from the pair
    # dimension so TMA zero-fills the tail without crossing documents.
    p = x.shape[2] - 1 - bid // 4
    m, n = bid // 2 % 2, bid % 2
    sm = cutlass.utils.SmemAllocator()
    a = sm.allocate_tensor(BF, layout.outer, 1024, layout.inner)
    b = sm.allocate_tensor(BF, layout.outer, 1024, layout.inner)
    bars = sm.allocate_tensor(cutlass.Int64, _STAGES, 8).iterator
    if cute.arch.warp_idx() == 0:
        for j in cutlass.range_constexpr(_STAGES):
            if tid == 0:
                cute.arch.mbarrier_init(bars + j, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    gx = cute.local_tile(x, (128, 64, 1), (m, None, p))
    gy = cute.local_tile(y, (128, 64, 1), (n, None, p))
    ax, xx = cp.tma_partition(
        xa, 0, cute.make_layout((1,)), cute.group_modes(a, 0, 2), cute.group_modes(gx[None, None, 0, None], 0, 2)
    )
    by, yy = cp.tma_partition(
        ya, 0, cute.make_layout((1,)), cute.group_modes(b, 0, 2), cute.group_modes(gy[None, None, 0, None], 0, 2)
    )
    d_tile = cute.local_tile(dst[p // dst.shape[1], p % dst.shape[1], None, None], (128, 128), (m, n))
    out = mma.get_slice(tid).partition_C(d_tile)
    thr = mma.get_slice(cute.arch.make_warp_uniform(tid // 128) * 128)
    ra = mma.make_fragment_A(thr.partition_A(a))
    rb = mma.make_fragment_B(thr.partition_B(b))
    total = cute.make_rmem_tensor(out.shape, F)
    part = cute.make_rmem_tensor(out.shape, F)
    blocks = (x.shape[1] + 63) // 64
    # Prime five of six slots. One slot stays reserved for the previous
    # in-flight group until both warp groups have retired it at the barrier.
    for i in cutlass.range_constexpr(blocks + _STAGES - 2):
        if cutlass.const_expr(i < blocks):
            if cute.arch.warp_idx() == 0:
                bar = bars + i % _STAGES
                if tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, 32768)
                # For multi-wave grids up to four SM waves, favor retaining
                # the FP32 destination over streaming BF16 inputs in L2.
                if cutlass.const_expr(132 < x.shape[2] * 4 <= 4 * 132):
                    # CuTe SM90 TMA CacheHintSm90::EVICT_FIRST
                    hint = cutlass.Int64(0x12F0000000000000)
                    cute.copy(xa, xx[None, i], ax[None, i % _STAGES], tma_bar_ptr=bar, cache_policy=hint)
                    cute.copy(ya, yy[None, i], by[None, i % _STAGES], tma_bar_ptr=bar, cache_policy=hint)
                else:
                    cute.copy(xa, xx[None, i], ax[None, i % _STAGES], tma_bar_ptr=bar)
                    cute.copy(ya, yy[None, i], by[None, i % _STAGES], tma_bar_ptr=bar)
        # Start the TMA prologue before fetching the initial FP32 tile.
        if cutlass.const_expr(i == _STAGES - 2):
            total.store(out.load())
        if cutlass.const_expr(i >= _STAGES - 2):
            k = i - _STAGES + 2
            st = k % _STAGES
            cute.arch.mbarrier_wait(bars + st, (k // _STAGES) % 2)
            wg.fence()
            for j in cutlass.range_constexpr(4):
                # Discard the previous fragment on the first MMA of each K256.
                mma.set(wg.Field.ACCUMULATE, k % 4 != 0 or j != 0)
                cute.gemm(mma, part, ra[None, None, j, st], rb[None, None, j, st], part)
            wg.commit_group()
            wg.wait_group(0 if k % 4 == 3 or k == blocks - 1 else 1)
            # Only a subsequent producer can overwrite a shared slot.
            # During drain each warp group waits for its own MMA results.
            if cutlass.const_expr(i + 1 < blocks):
                cute.arch.sync_threads()
            if cutlass.const_expr(k % 4 == 3 or k == blocks - 1):
                # Standalone FP32 add (round to nearest) after WGMMA completion.
                total.store(total.load() + part.load())
    out.store(total.load())


@cute.kernel
def _outer_product(x: cute.Tensor, y: cute.Tensor, dst: cute.Tensor):
    i = cute.arch.block_idx()[0]
    j = cute.arch.thread_idx()[0]
    product = F(x[0, 0, i]) * F(y[0, 0, j])
    dst[0, 0, i, j] = dst[0, 0, i, j] + product


@cute.jit
def _launch_outer(x: cute.Tensor, y: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
    _outer_product(x, y, dst).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)


@cute.jit
def _launch(x: cute.Tensor, y: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
    x = cute.make_tensor(
        x.iterator, cute.make_layout((256, x.shape[1], x.shape[0]), stride=(x.stride[2], x.stride[1], x.stride[0]))
    )
    y = cute.make_tensor(y.iterator, cute.make_layout(x.shape, stride=(y.stride[2], y.stride[1], y.stride[0])))
    mode = cute.nvgpu.OperandMajorMode.MN
    mma = hop.make_trivial_tiled_mma(BF, BF, mode, mode, F, (2, 1, 1), (64, 128))
    atom = wg.make_smem_layout_atom(wg.SmemLayoutAtomKind.MN_SW128, BF)
    layout = cute.tile_to_shape(atom, (128, 64, _STAGES), order=(1, 0, 2))
    tile = cute.slice_(layout, (None, None, 0))
    a, tx = cp.make_tiled_tma_atom(cp.CopyBulkTensorTileG2SOp(), x, tile, (128, 64))
    b, ty = cp.make_tiled_tma_atom(cp.CopyBulkTensorTileG2SOp(), y, tile, (128, 64))
    # On H200 each six-stage CTA occupies one SM. For grids larger than
    # one wave, schedule all four tiles of a pair together for input reuse.
    # Smaller grids keep two-CTA clusters for finer scheduling granularity.
    cluster_size = 4 if x.shape[2] * 4 > 132 else 2
    _reduce(a, tx, b, ty, dst, mma, layout).launch(
        grid=(x.shape[2] * 4, 1, 1), cluster=(cluster_size, 1, 1), block=(256, 1, 1), stream=stream
    )


_cache240: dict = {}


def _tma_input240(x: torch.Tensor) -> torch.Tensor:
    s0, s1, s2 = x.stride()
    if x.data_ptr() % 16 == 0 and s2 == 1 and s1 > 0 and s1 % 8 == 0 and s0 > 0 and s0 % 8 == 0:
        return x
    return x.contiguous()


def candidate_u240_reduce(dst: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = _tma_input240(left)
    right = _tma_input240(right)
    args = (left, right, dst)
    key = (left.device, left.shape, dst.shape, dst.stride(), left.stride(), right.stride())

    fn = _cache240.get(key)
    if fn is None:
        # TVM FFI supplies the current stream on every invocation.
        compiled = cute.compile(
            # One pair and one row collapse the TMA input to a vector.
            # Its entire reduction is one FP32 outer product added in place.
            _launch_outer if left.shape[:2] == (1, 1) else _launch,
            *(from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in args),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        invoke = getattr(compiled, "__tvm_ffi_object__", None)
        fn = (compiled, invoke() if invoke is not None else compiled)
        _cache240[key] = fn
    fn[1](*args)
    return dst
