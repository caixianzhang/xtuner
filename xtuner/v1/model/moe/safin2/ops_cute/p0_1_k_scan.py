"""PR #8 P0-1 CuTe K-state reverse scan (extracted from ops_handoff/p0_1_joint_kv_bwd/bench_joint_kv_bwd.py)."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass import Float32, BFloat16, Int32


@cute.jit
def _stage(rd, sr, tile, tiles: cutlass.Constexpr, H: cutlass.Constexpr, vg, w, sv, sw, page_idx, h, slot, tid, warp, bars):
    if warp == 0:
        bar = bars.iterator + slot
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, 65536 + (4096 if cutlass.const_expr(tiles == 64) else 0))
        if cutlass.const_expr(tiles == 64):
            atom, tensor = rd
            src = cute.local_tile(tensor, (256, 4), (0, (page_idx * H + h) * tiles + tile))
            dst = cute.make_tensor(sr.iterator + slot * 1024, cute.make_layout((256, 4)))
            st, gt = cute.nvgpu.cpasync.tma_partition(
                atom, 0, cute.make_layout(1), cute.group_modes(dst, 0, 2), cute.group_modes(src, 0, 2))
            cute.copy(atom, gt, st, tma_bar_ptr=bar)
        # Four 64x64 SW128 tiles per panel. CuTe elects the issuing lane.
        # Issue W first, then VG. Both still use the same completion barrier.
        for task in cutlass.range_constexpr(8):
            i = task ^ 4
            atom, tensor = (vg, w)[i // 4]
            src = cute.local_tile(tensor, (64, 64), (i % 4, page_idx * H + h))
            dst = cute.make_tensor((sv, sw)[i // 4].iterator + slot * 16384 + i % 4 * 4096, cute.make_layout((64, 64)))
            st, gt = cute.nvgpu.cpasync.tma_partition(
                atom, 0, cute.make_layout(1), cute.group_modes(dst, 0, 2), cute.group_modes(src, 0, 2))
            cute.copy(atom, gt, st, tma_bar_ptr=bar)


@cute.jit
def _panel_layout():
    # SW128 uses byte addressing here. Fragment offsets below count BF16s.
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
        cute.make_layout((64, 64), stride=(1, 64)))


@cute.jit
def _descriptor(panel):
    flat = cute.make_tensor(panel.iterator, cute.make_layout((256, cute.size(panel) // 256), stride=(1, 256)))
    atom, tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
        cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), flat, _panel_layout(), (64, 64))
    return atom, tensor


@cute.jit
def _load_fragment(panel, offset, fragment, transpose: cutlass.Constexpr,
                   matrices: cutlass.Constexpr):
    # Each participating lane supplies one aligned row of eight BF16 values.
    op = cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose, matrices)
    atom = cute.make_copy_atom(op, BFloat16)
    row = cute.make_tensor(panel.iterator + offset, cute.make_layout((8,)))
    cute.copy_atom_call(atom, row, fragment[None, 0, 0])


@cute.kernel
def _reverse(rd, vg, w, x: tuple, T: Int32, lo: Int32, hi: Int32, count: Int32,
             H: cutlass.Constexpr, D: cutlass.Constexpr, EXT_ROWS: cutlass.Constexpr):
    read, _, _, dk, dht, ext, mapping, decay, dh, dk2, out = x
    # Group neighboring feature tiles by head on the larger grid.
    if cutlass.const_expr(D == 256):
        tile, h, _ = cute.arch.block_idx()
    else:
        h, tile, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    warp = tid // 32
    lane = tid % 32
    group = tid % 32 // 4
    pair = tid % 4 * 2
    k = tile * 4
    smem = cutlass.utils.SmemAllocator()
    if cutlass.const_expr(D == 256):
        sr = smem.allocate_tensor(Float32, cute.make_layout((256, 4, 2)), byte_alignment=128)
    else:
        sr = ()
    sc = smem.allocate_tensor(BFloat16, cute.make_layout((8, 264), stride=(264, 1)))
    se = smem.allocate_tensor(Float32, cute.make_layout((8, 260), stride=(260, 1)))
    sd = smem.allocate_tensor(BFloat16, cute.make_layout((64, 8), stride=(8, 1)))
    sv = smem.allocate_tensor(BFloat16, cute.make_layout((64, 256, 2), stride=(256, 1, 16384)), byte_alignment=1024)
    sw = smem.allocate_tensor(BFloat16, cute.make_layout((64, 256, 2), stride=(256, 1, 16384)), byte_alignment=1024)
    mma = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
    a = cute.make_rmem_tensor((8, 1, 1), BFloat16)
    b = cute.make_rmem_tensor((4, 1, 1), BFloat16)
    acc = cute.make_rmem_tensor((4, 1, 1), Float32)
    state = cute.make_rmem_tensor(8, Float32)
    # Each consumer owns the same two FP32 slots in all four archive rows.
    # The ordinary branch rotates four archive slots alongside the page parity.
    if cutlass.const_expr(D == 128):
        sx = smem.allocate_tensor(Float32, cute.make_layout((4, 4, 256), stride=(1024, 256, 1)), byte_alignment=16)
    else:
        sx = smem.allocate_tensor(Float32, cute.make_layout((4, 256), stride=(256, 1)), byte_alignment=16)
    # The history grid stages READ alongside both panels. All consumers
    # load it after barrier 1 and before barrier 2 releases the slot.
    bars = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)))
    if tid == 0:
        cute.arch.mbarrier_init(bars.iterator, 1)
        cute.arch.mbarrier_init(bars.iterator + 1, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    # Warp 4 stays two pages ahead. Join the Delta barrier before slot reuse.
    # Keep one TMA issue sequence in the producer loop.
    if warp == 4:
        for step in cutlass.range(hi - lo, unroll=1):
            target = step % 2
            if step >= 2:
                if cutlass.const_expr(D == 128):
                    cute.arch.barrier(barrier_id=4, number_of_threads=160)
                else:
                    cute.arch.barrier(barrier_id=2, number_of_threads=160)
            _stage(rd, sr, tile, D // 4, H, vg, w, sv, sw, hi - lo - 1 - step, h, target, lane, warp - 4, bars)
        # Match the last consumer barriers when no refill remains.
        for drain in range(min(hi - lo, 2)):
            if cutlass.const_expr(D == 128):
                cute.arch.barrier(barrier_id=4, number_of_threads=160)
            else:
                cute.arch.barrier(barrier_id=2, number_of_threads=160)
    else:
        # Each lane owns two adjacent slots across the feature tile.
        base = tid * 2
        for i in cutlass.range_constexpr(8):
            # Only the tail starts at DHT. Earlier windows resume the FP32 state in out.
            if hi == (T + 63) // 64:
                state[i] = dht[h, k + i // 2, base + i % 2]
            else:
                state[i] = out[h, k + i // 2, base + i % 2]
        # Zero-pad the unused four columns of the MMA B operand.
        for i in cutlass.range_constexpr(8):
            sc[4 + i // 2, base + i % 2] = BFloat16(0)
        # Only the tail page can be partial. Duplicate valid DK columns for
        # unused MMA lanes, whose results never enter the four live columns.
        upcoming = cute.make_rmem_tensor(4, BFloat16)
        for i in cutlass.range_constexpr(4):
            t = warp * 16 + group + i // 2 * 8
            token = (hi - 1) * 64 + t
            initial = dk[min(token, T - 1), h, k + pair % 4 + i % 2]
            upcoming[i] = initial if token < T else BFloat16(0)
        # Prime the single archive buffer before entering the paired loop.
        if cutlass.const_expr(EXT_ROWS > 0):
            next_row = mapping[hi - 1]
            if (next_row >= 0) & (next_row < count):
                for f in cutlass.range_constexpr(4):
                    src = ((next_row * H + h) * D + k + f) * 256 + base
                    cute.arch.cp_async_shared_global(sx.iterator + (f * 256 + base), ext.iterator + src, 8, "ca")
                cute.arch.cp_async_commit_group()
            future = mapping[max(hi - 2, 0)] if hi - lo > 1 else Int32(-1)
        else:
            next_row = Int32(-1)
            future = Int32(-1)
        # Each pair reuses one phase. Only the second slot can be absent.
        for step_pair in range((hi - lo + 1) // 2):
            for parity in cutlass.range_constexpr(2):
                j = step_pair * 2 + parity
                if (parity == 0) | (j < hi - lo):
                    p = hi - 1 - j
                    q = p - lo
                    slot = parity
                    # Overlap independent reads with the producer warp.
                    rv = cute.make_rmem_tensor(8, Float32)
                    dv = cute.make_rmem_tensor(2, Float32)
                    # Read adjacent FP32 slots together without numeric conversion.
                    cute.recast_tensor(dv, cutlass.Int64)[0] = cute.recast_tensor(decay, cutlass.Int64)[p, h, tid]
                    if cutlass.const_expr(D == 128):
                        for feature in cutlass.range_constexpr(4):
                            cute.recast_tensor(rv, cutlass.Int64)[feature] = cute.recast_tensor(read, cutlass.Int64)[q, h, k + feature, tid]
                    local = cute.make_rmem_tensor(4, BFloat16)
                    # The next page is complete. Preserve BF16 bits across the prefetch.
                    for row_half in cutlass.range_constexpr(2):
                        t = warp * 16 + group + row_half * 8
                        cute.recast_tensor(local, Int32)[row_half] = cute.recast_tensor(upcoming, Int32)[row_half]
                        cute.recast_tensor(upcoming, Int32)[row_half] = cute.recast_tensor(dk, Int32)[max(p - 1, 0) * 64 + t, h, tile * 2 + lane % 2]
                    # Mask missing pages at lookup so the final iteration issues no copy.
                    if cutlass.const_expr(EXT_ROWS > 0):
                        row = next_row
                        next_row = future
                        future = mapping[max(p - 2, 0)] if p - 2 >= lo else Int32(-1)
                        if cutlass.const_expr(D == 128):
                            slot4 = j % 4
                            if (row >= 0) & (row < count):
                                cute.arch.cp_async_wait_group(0)
                                for i in cutlass.range_constexpr(8):
                                    state[i] += sx[slot4, i // 2, base + i % 2]
                        else:
                            if (row >= 0) & (row < count):
                                cute.arch.cp_async_wait_group(0)
                                for i in cutlass.range_constexpr(8):
                                    state[i] += sx[i // 2, base + i % 2]
                    # Each lane publishes two adjacent BF16 slots as one 32-bit word.
                    dh_words = cute.recast_tensor(dh, Int32)
                    packed = cute.make_rmem_tensor(2, BFloat16)
                    if cutlass.const_expr(D == 128):
                        dh_local = cute.make_rmem_tensor(4, Int32)
                        for feature in cutlass.range_constexpr(4):
                            for col in cutlass.range_constexpr(2):
                                packed[col] = BFloat16(state[feature * 2 + col])
                                sc[feature, base + col] = packed[col]
                            dh_local[feature] = cute.recast_tensor(packed, Int32)[0]
                    else:
                        for feature in cutlass.range_constexpr(4):
                            for col in cutlass.range_constexpr(2):
                                packed[col] = BFloat16(state[feature * 2 + col])
                                sc[feature, base + col] = packed[col]
                            dh_words[0, q, h, k + feature, tid] = cute.recast_tensor(packed, Int32)[0]
                    if cutlass.const_expr(D == 256):
                        if cutlass.const_expr(EXT_ROWS > 0):
                            if (next_row >= 0) & (next_row < count):
                                for f in cutlass.range_constexpr(4):
                                    src = ((next_row * H + h) * D + k + f) * 256 + base
                                    cute.arch.cp_async_shared_global(sx.iterator + (f * 256 + base), ext.iterator + src, 8, "ca")
                                cute.arch.cp_async_commit_group()
                    # Warp 1 acquires both TMA panels. The consumer barrier below
                    # propagates readiness to all four warps before any panel load.
                    if warp == 1:
                        cute.arch.mbarrier_wait(bars.iterator + slot, step_pair % 2)
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    # Only this lane reads its bytes, and it has consumed the previous group.
                    if cutlass.const_expr(D == 128):
                        if cutlass.const_expr(EXT_ROWS > 0):
                            if (next_row >= 0) & (next_row < count):
                                next4 = (j + 1) % 4
                                for f in cutlass.range_constexpr(4):
                                    src = ((next_row * H + h) * D + k + f) * 256 + base
                                    cute.arch.cp_async_shared_global(sx.iterator + (next4 * 1024 + f * 256 + base), ext.iterator + src, 8, "ca")
                                cute.arch.cp_async_commit_group()
                    else:
                        pass
                    if cutlass.const_expr(D == 256):
                        for feature in cutlass.range_constexpr(4):
                            cute.recast_tensor(rv, cutlass.Int64)[feature] = cute.recast_tensor(sr, cutlass.Int64)[tid, feature, slot]
                    weights = cute.make_rmem_tensor(cute.make_layout((16, 8), stride=(8, 1)), BFloat16)
                    # VG @ state.T, one 16-token strip per warp.
                    acc.fill(0.0)
                    # One x4 state load supplies two consecutive K=16 MMA steps.
                    bb = cute.make_rmem_tensor((8, 1, 1), BFloat16)
                    if cutlass.const_expr(D == 256):
                        vga = cute.make_rmem_tensor((8, 1, 1), BFloat16)
                        for u in cutlass.range_constexpr(8):
                            _load_fragment(sc, lane % 8 * 264 + u * 32 + lane // 8 * 8, bb, False, 4)
                            for half in cutlass.range_constexpr(2):
                                r = u * 2 + half
                                _load_fragment(sv, (warp * 16 + lane % 16) * 64 + r // 4 * 4096 + ((r % 4 * 16 + lane // 16 * 8) ^ (lane % 8 * 8)) + slot * 16384, vga, False, 4)
                                _load_fragment(sw, (r % 4 * 16 + lane % 8 + lane // 16 * 8) * 64 + warp * 4096 + ((r // 4 * 16 + lane // 8 % 2 * 8) ^ (lane % 8 * 8)) + slot * 16384, a, True, 4)
                                for z in cutlass.range_constexpr(8):
                                    weights[r, z] = a[z, 0, 0]
                                for z in cutlass.range_constexpr(4):
                                    b[z, 0, 0] = bb[r % 2 * 4 + z, 0, 0]
                                cute.gemm(mma, acc, vga, b, acc)
                    else:
                        for u in cutlass.range_constexpr(8):
                            _load_fragment(sc, lane % 8 * 264 + u * 32 + lane // 8 * 8, bb, False, 4)
                            for half in cutlass.range_constexpr(2):
                                r = u * 2 + half
                                _load_fragment(sw, (r % 4 * 16 + lane % 8 + lane // 16 * 8) * 64 + warp * 4096 + ((r // 4 * 16 + lane // 8 % 2 * 8) ^ (lane % 8 * 8)) + slot * 16384, a, True, 4)
                                for z in cutlass.range_constexpr(8):
                                    weights[r, z] = a[z, 0, 0]
                                _load_fragment(sv, (warp * 16 + lane % 16) * 64 + r // 4 * 4096 + ((r % 4 * 16 + lane // 16 * 8) ^ (lane % 8 * 8)) + slot * 16384, a, False, 4)
                                for z in cutlass.range_constexpr(4):
                                    b[z, 0, 0] = bb[r % 2 * 4 + z, 0, 0]
                                cute.gemm(mma, acc, a, b, acc)
                    # Reuse the same packed Delta for shared and global stores.
                    delta_pair = cute.make_rmem_tensor(2, BFloat16)
                    for half_row in cutlass.range_constexpr(2):
                        t = warp * 16 + group + half_row * 8
                        for col in cutlass.range_constexpr(2):
                            idx = half_row * 2 + col
                            delta_pair[col] = BFloat16(acc[idx] + Float32(local[idx]))
                        word = cute.recast_tensor(delta_pair, Int32)[0]
                        cute.recast_tensor(sd, Int32)[t, pair // 2] = word
                        if (pair < 4) & (p * 64 + t < T):
                            cute.recast_tensor(dk2, Int32)[q * 64 + t, h, tile * 2 + pair // 2] = word
                    if cutlass.const_expr(D == 128):
                        cute.arch.barrier(barrier_id=2, number_of_threads=128)
                        cute.arch.barrier_arrive(barrier_id=4, number_of_threads=160)
                    else:
                        cute.arch.barrier(barrier_id=2, number_of_threads=160)
                    # Delta is visible and both input panels are now in registers
                    # or consumed. Refill this slot while the four warps compute erase.

                    # All four erase strips consume the same four Delta fragments.
                    db = cute.make_rmem_tensor((4, 1, 1, 4), BFloat16)
                    for r in cutlass.range_constexpr(4):
                        _load_fragment(sd, (r * 16 + lane % 16) * 8, db[None, None, None, r], True, 2)
                    # W.T @ delta, four 16-slot strips per warp.
                    for sc_idx in cutlass.range_constexpr(4):
                        if cutlass.const_expr(D == 256):
                            s = 3 - sc_idx
                        else:
                            s = sc_idx
                        acc.fill(0.0)
                        for r in cutlass.range_constexpr(4):
                            # Transposed x4 loads exchange the two off-diagonal 8x8 tiles.
                            for z in cutlass.range_constexpr(8):
                                a[z, 0, 0] = weights[s * 4 + r, z]
                            cute.gemm(mma, acc, a, db[None, None, None, r], acc)
                        if pair < 4:
                            for i in cutlass.range_constexpr(4):
                                m = warp * 64 + s * 16 + group + i // 2 * 8
                                se[pair + i % 2, m] = acc[i]
                    if cutlass.const_expr(D == 128):
                        for feature in cutlass.range_constexpr(4):
                            dh_words[0, q, h, k + feature, tid] = dh_local[feature]
                    # Warp w both writes and consumes slots [64*w, 64*w+64).
                    cute.arch.sync_warp()
                    for i in cutlass.range_constexpr(8):
                        state[i] = state[i] * dv[i % 2] + (rv[i] - se[i // 2, base + i % 2])
        if lo > 0:
            for i in cutlass.range_constexpr(8):
                out[h, k + i // 2, base + i % 2] = state[i]


@cute.jit
def _run_reverse(read, vg_p, w_p, dk_p, dht_p, ext_p, map_p, decay_p, dh_p, dk2_p, out_p,
                 T: Int32, lo: Int32, hi: Int32, count: Int32,
                 PAGES: cutlass.Constexpr, WIDTH: cutlass.Constexpr, EXT_ROWS: cutlass.Constexpr,
                 DK2_ROWS: cutlass.Constexpr, ROWS_DK: cutlass.Constexpr, H: cutlass.Constexpr, D: cutlass.Constexpr, stream):
    def view(ptr, shape, stride):
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    vg = view(vg_p, (WIDTH, H, 64, 256), (H * 64 * 256, 64 * 256, 256, 1))
    w = view(w_p, (WIDTH, H, 64, 256), (H * 64 * 256, 64 * 256, 256, 1))
    dk = view(dk_p, (ROWS_DK, H, D), (H * D, D, 1))
    dht = view(dht_p, (H, D, 256), (D * 256, 256, 1))
    if cutlass.const_expr(EXT_ROWS > 0):
        ext = view(ext_p, (EXT_ROWS, H, D, 256), (H * D * 256, D * 256, 256, 1))
    else:
        # The kernel never reads EXT in its compile-time no-archive branch.
        ext = view(ext_p, (1, H, D, 256), (H * D * 256, D * 256, 256, 1))
    mapping = view(map_p, (PAGES,), (1,))
    decay = view(decay_p, (PAGES, H, 256), (H * 256, 256, 1))
    dh = view(dh_p, (1, WIDTH, H, D, 256), (WIDTH * H * D * 256, H * D * 256, D * 256, 256, 1))
    dk2 = view(dk2_p, (DK2_ROWS, H, D), (H * D, D, 1))
    out = view(out_p, (H, D, 256), (D * 256, 256, 1))
    x = (read, vg, w, dk, dht, ext, mapping, decay, dh, dk2, out)
    grid = (D // 4, H, 1) if cutlass.const_expr(D == 256) else (H, D // 4, 1)
    if cutlass.const_expr(D == 256):
        flat = cute.make_tensor(read.iterator, cute.make_layout((256, cute.size(read) // 256)))
        rd = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), flat, cute.make_layout((256, 4)), (256, 4))
    else:
        rd = ()
    _reverse(rd, _descriptor(x[1]), _descriptor(x[2]), x, T, lo, hi, count, H, D, EXT_ROWS).launch(
        grid=grid, block=(160, 1, 1), stream=stream)


_compiled_scans = {}
_data_ptr = torch.Tensor.data_ptr


def candidate_k_reverse_scan(read, vg, w, dk, dht, ext, page_map, decay, T, lo, hi, count, *, carry=None, dh_out=None, dk2_out=None):
    H = dk.shape[1]
    D = dk.shape[-1]
    if carry is None:
        if hi != (T + 63) // 64:
            raise ValueError("A non-tail window requires the previous window's carry")
        carry = torch.empty_like(dht) if lo else torch.zeros_like(dht)
    elif (carry.shape != dht.shape or carry.dtype != torch.float32 or carry.device != dk.device
          or not carry.is_contiguous() or carry.data_ptr() % 16):
        raise ValueError("carry must be a contiguous, 16-byte aligned FP32 buffer matching DHT")
    dh = dh_out if dh_out is not None else dk.new_empty((1, hi - lo, H, D, 256))
    dk2 = dk2_out if dk2_out is not None else dk.new_empty((min(hi * 64, T) - lo * 64, H, D))
    # Contiguous fixed-dtype inputs and outputs have shapes determined by these dimensions.
    key = (dk.device, H, D, T, lo, hi, ext.shape[0])
    entry = _compiled_scans.get(key)
    if entry is None:
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        gmem = cutlass.AddressSpace.gmem
        rarg = from_dlpack(read, assumed_align=16, enable_tvm_ffi=True)
        ptrs = tuple(make_ptr(dt, 0, gmem, assumed_align=16) for dt in
                     (BFloat16, BFloat16, BFloat16, Float32, Float32, Int32, Float32, BFloat16, BFloat16, Float32))
        compiled = cute.compile(_run_reverse, rarg, *ptrs, T, lo, hi, count,
                                (T + 63) // 64, hi - lo, ext.shape[0], min(hi * 64, T) - lo * 64, T, H, D, stream,
                                options="--enable-tvm-ffi")
        # Retain the CuTe module alongside its native positional TVM FFI entry point.
        entry = (compiled, compiled.__tvm_ffi_object__())
        _compiled_scans[key] = entry
    entry[1](read, _data_ptr(vg), _data_ptr(w), _data_ptr(dk), _data_ptr(dht), _data_ptr(ext),
             _data_ptr(page_map), _data_ptr(decay), _data_ptr(dh), _data_ptr(dk2), _data_ptr(carry),
             T, lo, hi, count)
    return dh, dk2, carry


