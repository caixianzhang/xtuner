# Copyright (c) OpenMMLab. All rights reserved.
"""Packed C=1024 short-document scheduling & P1-1 CuTe (U245/U240) staged reader for Safin2 v6.

Eliminates per-document Python loop launch overhead on packed short-document batches
(e.g. ``8 x 2048``) by running:
  1. Single varlen packed K/V snapshot producer (``chunk_oja2_fwd``/``bwd`` + compact V scan)
     with exact v6 ``read_noscale`` semantics (K scan at ``scale=1.0``, base LSE at ``dk**-0.5``)
     and grad-enabled replay intermediate reuse;
  2. Single batched anchor read across all completed anchors in the pack;
  3. Grouped short-doc Tayra history read with ``branch_norm_eps`` + ``history_content_query``,
     wide ``query_group_size=1024`` scheduling, and optional PR #8 P1-1 CuTe (``U245`` + ``U240``)
     generalized for arbitrary head count ``H`` (including XTuner ``TP=1, H=16``).
"""

from __future__ import annotations

import math
import os
import weakref
from typing import Any

import torch
import torch.nn.functional as F
import triton

from xtuner.v1.model.utils.checkpointing import _CURRENT_ACTIVATION_CHECKPOINT, is_checkpoint_replay

_PACKED_C1024_CALLS = 0
_P11_U245_CALLS = 0
_P11_U240_CALLS = 0
_KV_REPLAY_SKIP_K_CALLS = 0
_KV_REPLAY_SKIP_V_CALLS = 0
_LEAF_REPLAY_SKIP_CALLS = 0
_LEAF_REPLAY_SKIP_ZPY_CALLS = 0


def _K_SKIP_KEY() -> None:
    pass


def _V_SKIP_KEY() -> None:
    pass


def _LEAF_SKIP_KEY() -> None:
    pass


def _compact_tensor(t: torch.Tensor) -> torch.Tensor:
    """Detach and clone sliced CUDA views (< 85% storage utilization) to avoid pinning parent buffers."""
    t = t.detach()
    if t.is_cuda:
        logical_bytes = t.numel() * t.element_size()
        storage_bytes = t.untyped_storage().nbytes()
        if storage_bytes > 0 and logical_bytes * 100 < storage_bytes * 85:
            return t.contiguous().clone()
    return t


# Lightweight per-cu_seqlens-object cache so all 40 layers share one PackedArchiveMetadata
# per microbatch without D2H syncs or leaking tensors.
_META_CACHE: dict[int, tuple[weakref.ref[torch.Tensor], int, int, int, Any]] = {}


def get_packed_c1024_calls() -> int:
    return _PACKED_C1024_CALLS


def get_p11_u245_calls() -> int:
    return _P11_U245_CALLS


def get_p11_u240_calls() -> int:
    return _P11_U240_CALLS


def get_kv_replay_skip_k_calls() -> int:
    return _KV_REPLAY_SKIP_K_CALLS


def get_kv_replay_skip_v_calls() -> int:
    return _KV_REPLAY_SKIP_V_CALLS


def get_leaf_replay_skip_calls() -> int:
    return _LEAF_REPLAY_SKIP_CALLS


def get_leaf_replay_skip_zpy_calls() -> int:
    return _LEAF_REPLAY_SKIP_ZPY_CALLS


def reset_packed_c1024_counters() -> None:
    global _PACKED_C1024_CALLS, _P11_U245_CALLS, _P11_U240_CALLS
    global _KV_REPLAY_SKIP_K_CALLS, _KV_REPLAY_SKIP_V_CALLS
    global _LEAF_REPLAY_SKIP_CALLS, _LEAF_REPLAY_SKIP_ZPY_CALLS
    _PACKED_C1024_CALLS = 0
    _P11_U245_CALLS = 0
    _P11_U240_CALLS = 0
    _KV_REPLAY_SKIP_K_CALLS = 0
    _KV_REPLAY_SKIP_V_CALLS = 0
    _LEAF_REPLAY_SKIP_CALLS = 0
    _LEAF_REPLAY_SKIP_ZPY_CALLS = 0


def _get_packed_metadata(
    cu_seqlens: torch.Tensor,
    total_length: int,
    chunk_size: int,
    cu_seqlens_cpu: torch.Tensor | None,
):
    from loglinear.gsa2_tayra.packed_archive_metadata import build_packed_archive_metadata

    try:
        ver = cu_seqlens._version
    except RuntimeError:
        ver = -1
    key = id(cu_seqlens)
    cached = _META_CACHE.get(key)
    if cached is not None:
        ref, c_ver, c_len, c_chunk, meta = cached
        if ref() is cu_seqlens and ver >= 0 and c_ver == ver and c_len == total_length and c_chunk == chunk_size:
            return meta

    meta = build_packed_archive_metadata(
        cu_seqlens,
        total_length,
        interval=chunk_size,
        cu_seqlens_cpu=cu_seqlens_cpu,
        archive_mode="completed",
    )
    if ver >= 0:
        if len(_META_CACHE) >= 32:
            _META_CACHE.clear()
        _META_CACHE[key] = (weakref.ref(cu_seqlens), ver, total_length, chunk_size, meta)
    return meta


# ---------------------------------------------------------------------------
# Part 1: P1-1 CuTe (U245 + U240) accelerated staged history reader
# ---------------------------------------------------------------------------


def _can_use_u245(a: torch.Tensor, b: torch.Tensor, low: torch.Tensor | None) -> bool:
    return (
        low is not None
        and a.is_cuda
        and a.dtype == b.dtype == low.dtype == torch.bfloat16
        and a.ndim == b.ndim == 3
        and a.shape[-1] == 256
        and b.shape[-2:] == (256, 256)
    )


def _can_use_u240(dst: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        dst.is_cuda
        and dst.dtype == torch.float32
        and left.dtype == right.dtype == torch.bfloat16
        and dst.shape[-2:] == (256, 256)
        and left.shape[-1] == 256
        and right.shape[-1] == 256
        and left.shape[1] > 256
    )


def _staged_read_p11_primal_capture(
    q: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
    chunk: int,
    start: int,
    group_size: int,
    use_p11_cute: bool,
    frame: Any,
) -> torch.Tensor:
    """No-grad first pass for Tayra Leaf: computes output and caches compact tape on ``frame``."""
    global _P11_U245_CALLS
    from loglinear.gsa2_tayra import staged_reader_dynamic as srd

    if use_p11_cute:
        from .ops_cute.p1_1_u245_u240 import candidate_u245_accum

        def state_bmm(a, b, low):
            global _P11_U245_CALLS
            if _can_use_u245(a, b, low):
                _P11_U245_CALLS += 1
                return candidate_u245_accum(a, b, low)
            return srd._state_bmm(a, b, low)
    else:
        state_bmm = srd._state_bmm

    batch, t, heads, dk = q.shape
    count, m, dv = sk.shape[1], sk.shape[-1], sv.shape[-1]
    bh = batch * heads
    c_vis = min(count, (start + t - 1) // chunk)
    qp = q.permute(0, 2, 1, 3).reshape(bh, t, dk).contiguous()
    kp, kl = srd._split_state(sk[:, :c_vis].permute(0, 2, 1, 3, 4).reshape(bh, c_vis, dk, m), q.dtype)
    vp, vl = srd._split_state(sv[:, :c_vis].permute(0, 2, 1, 3, 4).reshape(bh, c_vis, m, dv), q.dtype)
    wp = weights[:, :, :, :c_vis].permute(0, 2, 3, 1).reshape(bh, c_vis, t).contiguous()
    out = torch.zeros(bh, t, dv, device=q.device, dtype=q.dtype)

    total_pair_rows = 0
    for a in range(0, t, group_size):
        z = min(a + group_size, t)
        n = min(c_vis, (start + z - 1) // chunk)
        if n:
            total_pair_rows += bh * n * (z - a)
    max_zpy_mb = int(os.environ.get("XTUNER_SAFIN2_LEAF_ZPY_MAX_MB", "256"))
    save_zpy = (total_pair_rows * (m + m + dv) * q.element_size()) <= (max_zpy_mb * 1024 * 1024)
    saved_zpy: list[torch.Tensor] = []

    with torch.autocast(device_type="cuda", enabled=False):
        for a in range(0, t, group_size):
            z = min(a + group_size, t)
            n = min(c_vis, (start + z - 1) // chunk)
            if not n:
                continue
            qr, kr, vr, wr, klr, vlr = srd._group(qp, kp, vp, wp, kl, vl, a, z, n)
            raw = state_bmm(qr, kr, klr)
            logits = torch.empty_like(raw, dtype=qr.dtype)
            p = torch.empty_like(logits)
            srd._activate[(triton.cdiv(raw.numel(), 512),)](
                raw,
                logits,
                p,
                N=raw.numel(),
                M=raw.shape[-1],
                SCALE=scale,
                R=z - a,
                NC=n,
                OFFSET=a,
                START=start,
                CHUNK=chunk,
                BLOCK=512,
            )
            del raw
            candidate = state_bmm(p, vr, vlr).to(q.dtype)
            if save_zpy:
                saved_zpy.extend((_compact_tensor(logits), _compact_tensor(p), _compact_tensor(candidate)))
            srd._reduce_pairs[(triton.cdiv(bh * (z - a) * dv, 128),)](
                candidate,
                wr,
                out,
                N=bh * (z - a) * dv,
                R=z - a,
                WIDTH=dv,
                T=t,
                NC=n,
                OFFSET=a,
                START=start,
                CHUNK=chunk,
                FACTOR=1.0,
                WEIGHTED=True,
                BC=triton.next_power_of_2(n),
                BLOCK=128,
                num_warps=8,
            )
            del qr, kr, vr, wr, klr, vlr, logits, p, candidate

    result = out.view(batch, heads, t, dv).permute(0, 2, 1, 3).contiguous()
    meta = (q.shape, sk.shape, sv.shape, weights.shape, scale, chunk, start, group_size, q.dtype, q.device)
    frame.save(_LEAF_SKIP_KEY, (_compact_tensor(result), tuple(saved_zpy) if save_zpy else None, meta))
    return result


class _StagedReadP11(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, sk, sv, weights, scale, chunk, start, group_size, use_p11_cute, replay_frame):
        global _P11_U245_CALLS, _LEAF_REPLAY_SKIP_CALLS, _LEAF_REPLAY_SKIP_ZPY_CALLS
        from loglinear.gsa2_tayra import staged_reader_dynamic as srd

        batch, t, heads, dk = q.shape
        count, m, dv = sk.shape[1], sk.shape[-1], sv.shape[-1]
        bh = batch * heads
        c_vis = min(count, (start + t - 1) // chunk)
        qp = q.permute(0, 2, 1, 3).reshape(bh, t, dk).contiguous()
        kp, kl = srd._split_state(sk[:, :c_vis].permute(0, 2, 1, 3, 4).reshape(bh, c_vis, dk, m), q.dtype)
        vp, vl = srd._split_state(sv[:, :c_vis].permute(0, 2, 1, 3, 4).reshape(bh, c_vis, m, dv), q.dtype)
        wp = weights[:, :, :, :c_vis].permute(0, 2, 3, 1).reshape(bh, c_vis, t).contiguous()

        if replay_frame is not None:
            cached_out, saved_zpy, meta = replay_frame.replay(_LEAF_SKIP_KEY)
            expected_meta = (
                q.shape,
                sk.shape,
                sv.shape,
                weights.shape,
                scale,
                chunk,
                start,
                group_size,
                q.dtype,
                q.device,
            )
            if meta != expected_meta:
                raise RuntimeError(f"Tayra Leaf replay-skip metadata mismatch: {meta} vs {expected_meta}")
            if saved_zpy is not None:
                ctx.save_for_backward(qp, kp, vp, wp, kl, vl, *saved_zpy)
                ctx.has_saved_zpy = True
                _LEAF_REPLAY_SKIP_ZPY_CALLS += 1
            else:
                ctx.save_for_backward(qp, kp, vp, wp, kl, vl)
                ctx.has_saved_zpy = False
            ctx.shape = (batch, t, heads, dk, count, m, dv)
            ctx.options = (scale, chunk, start, group_size, use_p11_cute)
            _LEAF_REPLAY_SKIP_CALLS += 1
            return cached_out

        if use_p11_cute:
            from .ops_cute.p1_1_u245_u240 import candidate_u245_accum

            def state_bmm(a, b, low):
                global _P11_U245_CALLS
                if _can_use_u245(a, b, low):
                    _P11_U245_CALLS += 1
                    return candidate_u245_accum(a, b, low)
                return srd._state_bmm(a, b, low)
        else:
            state_bmm = srd._state_bmm

        out = torch.zeros(bh, t, dv, device=q.device, dtype=q.dtype)

        with torch.autocast(device_type="cuda", enabled=False):
            for a in range(0, t, group_size):
                z = min(a + group_size, t)
                n = min(c_vis, (start + z - 1) // chunk)
                if not n:
                    continue
                qr, kr, vr, wr, klr, vlr = srd._group(qp, kp, vp, wp, kl, vl, a, z, n)
                raw = state_bmm(qr, kr, klr)
                logits = torch.empty_like(raw, dtype=qr.dtype)
                p = torch.empty_like(logits)
                srd._activate[(triton.cdiv(raw.numel(), 512),)](
                    raw,
                    logits,
                    p,
                    N=raw.numel(),
                    M=raw.shape[-1],
                    SCALE=scale,
                    R=z - a,
                    NC=n,
                    OFFSET=a,
                    START=start,
                    CHUNK=chunk,
                    BLOCK=512,
                )
                del raw
                candidate = state_bmm(p, vr, vlr).to(q.dtype)
                srd._reduce_pairs[(triton.cdiv(bh * (z - a) * dv, 128),)](
                    candidate,
                    wr,
                    out,
                    N=bh * (z - a) * dv,
                    R=z - a,
                    WIDTH=dv,
                    T=t,
                    NC=n,
                    OFFSET=a,
                    START=start,
                    CHUNK=chunk,
                    FACTOR=1.0,
                    WEIGHTED=True,
                    BC=triton.next_power_of_2(n),
                    BLOCK=128,
                    num_warps=8,
                )
                del qr, kr, vr, wr, klr, vlr, logits, p, candidate

        ctx.save_for_backward(qp, kp, vp, wp, kl, vl)
        ctx.has_saved_zpy = False
        ctx.shape = (batch, t, heads, dk, count, m, dv)
        ctx.options = (scale, chunk, start, group_size, use_p11_cute)
        return out.view(batch, heads, t, dv).permute(0, 2, 1, 3).contiguous()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        global _P11_U245_CALLS, _P11_U240_CALLS
        from loglinear.gsa2_tayra import staged_reader_dynamic as srd

        q, k, v, w, kl, vl = ctx.saved_tensors[:6]
        saved_zpy = ctx.saved_tensors[6:] if ctx.has_saved_zpy else None
        zpy_idx = 0
        batch, t, heads, dk, count, m, dv = ctx.shape
        scale, chunk, start, group_size, use_p11_cute = ctx.options

        if use_p11_cute:
            from .ops_cute.p1_1_u245_u240 import candidate_u240_reduce, candidate_u245_accum

            def state_bmm(a, b, low):
                global _P11_U245_CALLS
                if _can_use_u245(a, b, low):
                    _P11_U245_CALLS += 1
                    return candidate_u245_accum(a, b, low)
                return srd._state_bmm(a, b, low)
        else:
            state_bmm = srd._state_bmm
            candidate_u240_reduce = None

        bh, c_vis = batch * heads, k.shape[1]
        dop = do.permute(0, 2, 1, 3).reshape(bh, t, dv).contiguous()
        dq = torch.zeros(bh, t, dk, device=q.device, dtype=torch.float32)
        dkp = torch.zeros(bh, count, dk, m, device=q.device, dtype=torch.float32)
        dvp = torch.zeros(bh, count, m, dv, device=q.device, dtype=torch.float32)
        dwp = torch.zeros(bh, count, t, device=q.device, dtype=torch.float32)

        with torch.autocast(device_type="cuda", enabled=False):
            for a in range(0, t, group_size):
                z = min(a + group_size, t)
                n = min(c_vis, (start + z - 1) // chunk)
                if not n:
                    continue
                qr, kr, vr, wr, klr, vlr = srd._group(q, k, v, w, kl, vl, a, z, n)
                if saved_zpy is not None:
                    logits = saved_zpy[zpy_idx]
                    p = saved_zpy[zpy_idx + 1]
                    candidate = saved_zpy[zpy_idx + 2]
                    zpy_idx += 3
                else:
                    raw = state_bmm(qr, kr, klr)
                    logits = torch.empty_like(raw, dtype=qr.dtype)
                    p = torch.empty_like(logits)
                    srd._activate[(triton.cdiv(raw.numel(), 512),)](
                        raw,
                        logits,
                        p,
                        N=raw.numel(),
                        M=raw.shape[-1],
                        SCALE=scale,
                        R=z - a,
                        NC=n,
                        OFFSET=a,
                        START=start,
                        CHUNK=chunk,
                        BLOCK=512,
                    )
                    del raw
                    candidate = state_bmm(p, vr, vlr).to(q.dtype)
                dy = torch.empty_like(candidate)
                dor = dop[:, a:z].contiguous()
                rows = bh * n * (z - a)
                srd._weighted_dy_dw[(triton.cdiv(rows, 4),)](
                    candidate,
                    dor,
                    wr,
                    dy,
                    dwp,
                    ROWS=rows,
                    R=z - a,
                    DV=dv,
                    C=count,
                    NC=n,
                    T=t,
                    OFFSET=a,
                    START=start,
                    CHUNK=chunk,
                    BR=4,
                    BV=triton.next_power_of_2(dv),
                    num_warps=4,
                )
                dp = state_bmm(dy, vr.transpose(1, 2), vlr.transpose(1, 2) if vlr is not None else None)
                dz = torch.empty_like(p)
                srd._activation_vjp[(triton.cdiv(dp.numel(), 512),)](
                    logits,
                    dp,
                    dz,
                    N=dp.numel(),
                    R=z - a,
                    M=m,
                    NC=n,
                    OFFSET=a,
                    START=start,
                    CHUNK=chunk,
                    BLOCK=512,
                )
                dq_pair = state_bmm(dz, kr.transpose(1, 2), klr.transpose(1, 2) if klr is not None else None)
                srd._reduce_pairs[(triton.cdiv(bh * (z - a) * dk, 128),)](
                    dq_pair,
                    wr,
                    dq,
                    N=bh * (z - a) * dk,
                    R=z - a,
                    WIDTH=dk,
                    T=t,
                    NC=n,
                    OFFSET=a,
                    START=start,
                    CHUNK=chunk,
                    FACTOR=scale,
                    WEIGHTED=False,
                    BC=triton.next_power_of_2(n),
                    BLOCK=128,
                    num_warps=8,
                )
                dk_dst = dkp[:, :n]
                if use_p11_cute and scale == 1.0 and _can_use_u240(dk_dst, qr, dz):
                    candidate_u240_reduce(dk_dst, qr, dz)
                    _P11_U240_CALLS += 1
                else:
                    dk_dst.add_(srd._bmm(qr.transpose(1, 2), dz).view(bh, n, dk, m), alpha=scale)

                dv_dst = dvp[:, :n]
                if use_p11_cute and _can_use_u240(dv_dst, p, dy):
                    candidate_u240_reduce(dv_dst, p, dy)
                    _P11_U240_CALLS += 1
                else:
                    dv_dst.add_(srd._bmm(p.transpose(1, 2), dy).view(bh, n, m, dv))

                del qr, kr, vr, wr, klr, vlr, logits, p, candidate, dy, dor, dp, dz, dq_pair

        dq = dq.to(q.dtype).view(batch, heads, t, dk).permute(0, 2, 1, 3).contiguous()
        dsk = dkp.view(batch, heads, count, dk, m).permute(0, 2, 1, 3, 4).contiguous()
        dsv = dvp.view(batch, heads, count, m, dv).permute(0, 2, 1, 3, 4).contiguous()
        dw = dwp.view(batch, heads, count, t).permute(0, 3, 1, 2).contiguous()
        return dq, dsk, dsv, dw, None, None, None, None, None, None


def staged_history_read_p11(
    q: torch.Tensor,
    states_k: torch.Tensor,
    states_v: torch.Tensor,
    weights: torch.Tensor,
    *,
    scale: float,
    chunk_size: int,
    absolute_start: int = 0,
    query_group_size: int = 1024,
    use_p11_cute: bool = True,
    leaf_replay_skip: bool = False,
) -> torch.Tensor:
    """Safin2 v6 staged history reader (read_noscale => internal scale=1.0) with P1-1 CuTe U245/U240."""
    # Upstream Safin2 v6 staged_reader_dynamic unconditionally sets scale=1.0.
    eff_scale = 1.0
    ckpt = _CURRENT_ACTIVATION_CHECKPOINT.get() if leaf_replay_skip else None
    if ckpt is not None:
        frame, is_replay = ckpt
        if not is_replay and not torch.is_grad_enabled():
            return _staged_read_p11_primal_capture(
                q,
                states_k,
                states_v,
                weights,
                eff_scale,
                chunk_size,
                absolute_start,
                query_group_size,
                use_p11_cute,
                frame,
            )
        if is_replay and torch.is_grad_enabled():
            return _StagedReadP11.apply(
                q,
                states_k,
                states_v,
                weights,
                eff_scale,
                chunk_size,
                absolute_start,
                query_group_size,
                use_p11_cute,
                frame,
            )
    return _StagedReadP11.apply(
        q,
        states_k,
        states_v,
        weights,
        eff_scale,
        chunk_size,
        absolute_start,
        query_group_size,
        use_p11_cute,
        None,
    )


# ---------------------------------------------------------------------------
# Part 2: Packed C=1024 K/V snapshot producer (v6 read_noscale + replay reuse)
# ---------------------------------------------------------------------------


def _packed_key_primal_capture(
    q,
    k,
    w,
    g,
    b,
    c,
    cu,
    idx,
    begin,
    ends,
    terminal_rows,
    terminal_docs,
    capture_intermediates: bool,
    dhu_backend: str,
    frame: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-grad first pass for K scan: runs once and caches compact tape on ``frame``."""
    from loglinear.gsa2._upstream.gated_oja_rule2.chunk_fwd import chunk_oja2_fwd
    from loglinear.gsa2_tayra.packed_fused_snapshots import _bank

    result = chunk_oja2_fwd(
        q=q,
        k=k,
        v=w,
        gv=g,
        b=b,
        c=c,
        scale=1.0,
        initial_state=None,
        output_final_state=terminal_rows is not None,
        return_intermediate_states=True,
        cu_seqlens=cu,
        chunk_indices=idx,
        chunk_size=64,
        return_key_intermediates=capture_intermediates,
    )
    gc, raw, inv, final, h = result[:5]
    bank = _bank(h, begin, idx.shape[0], final, terminal_rows, terminal_docs)
    out_k = raw if raw.dtype == q.dtype else raw.to(q.dtype)
    if capture_intermediates:
        wy_w, vg, k_new = result[5]
        inter_k = (
            _compact_tensor(wy_w),
            _compact_tensor(vg),
            _compact_tensor(h),
            _compact_tensor(k_new),
        )
    else:
        inter_k = None
    raw_c = _compact_tensor(raw)
    out_c = raw_c if out_k is raw else _compact_tensor(out_k)
    frame.save(
        _K_SKIP_KEY,
        (
            out_c,
            _compact_tensor(bank),
            _compact_tensor(gc),
            _compact_tensor(inv),
            raw_c,
            inter_k,
            capture_intermediates,
            dhu_backend,
        ),
    )
    return out_k, bank


class _PackedKeyC1024(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        w,
        g,
        b,
        c,
        cu,
        idx,
        begin,
        ends,
        terminal_rows,
        terminal_docs,
        capture_recompute,
        dhu_backend,
        replay_frame,
    ):
        global _KV_REPLAY_SKIP_K_CALLS
        if replay_frame is not None:
            out_k, bank, gc, inv, raw, inter_k, cached_cap, cached_dhu = replay_frame.replay(_K_SKIP_KEY)
            base = (q, k, w, gc, b, c, inv, raw, cu, idx, ends)
            if cached_cap and inter_k is not None:
                from loglinear.gsa2_tayra import key_recompute

                key_recompute.save_key_intermediates(ctx, base, *inter_k)
            else:
                ctx.save_for_backward(*base)
            ctx.capture_recompute = cached_cap
            ctx.dhu_backend = cached_dhu
            ctx.set_materialize_grads(False)
            _KV_REPLAY_SKIP_K_CALLS += 1
            return out_k, bank

        from loglinear.gsa2._upstream.gated_oja_rule2.chunk_fwd import chunk_oja2_fwd
        from loglinear.gsa2_tayra.packed_fused_snapshots import _bank

        result = chunk_oja2_fwd(
            q=q,
            k=k,
            v=w,
            gv=g,
            b=b,
            c=c,
            scale=1.0,
            initial_state=None,
            output_final_state=terminal_rows is not None,
            return_intermediate_states=True,
            cu_seqlens=cu,
            chunk_indices=idx,
            chunk_size=64,
            return_key_intermediates=capture_recompute,
        )
        gc, raw, inv, final, h = result[:5]
        bank = _bank(h, begin, idx.shape[0], final, terminal_rows, terminal_docs)
        base = (q, k, w, gc, b, c, inv, raw, cu, idx, ends)
        if capture_recompute:
            from loglinear.gsa2_tayra import key_recompute

            wy_w, vg, k_new = result[5]
            key_recompute.save_key_intermediates(ctx, base, wy_w, vg, h, k_new)
        else:
            ctx.save_for_backward(*base)
        ctx.capture_recompute = capture_recompute
        ctx.dhu_backend = dhu_backend
        ctx.set_materialize_grads(False)
        return raw.to(q.dtype), bank

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do, ds):
        from loglinear.gsa2._upstream.gated_oja_rule2.chunk_bwd import chunk_oja2_bwd
        from loglinear.gsa2_tayra.packed_fused_snapshots import _external
        from loglinear.gsa2_tayra.zero_history_vjp import set_reset_gate_vjps_

        saved = ctx.saved_tensors
        q, k, w, gc, b, c, inv, raw, cu, idx, ends = saved[:11]
        if ctx.capture_recompute:
            from loglinear.gsa2_tayra import key_recompute

            prepared_key = key_recompute.reuse_key_intermediates(saved[11:])
        else:
            prepared_key = None
        if do is None:
            do = q.new_zeros((*q.shape[:3], w.shape[-1]))
        ext, end_map = _external(ds, ends)
        dq, dk, dw, db, dc, dg, _ = chunk_oja2_bwd(
            q=q,
            k=k,
            v=w,
            gv=gc,
            b=b,
            c=c,
            A=inv,
            o=raw,
            scale=1.0,
            initial_state=None,
            dht=None,
            do=do.contiguous(),
            cu_seqlens=cu,
            chunk_indices=idx,
            chunk_size=64,
            dh_external=ext,
            dh_external_indices=end_map,
            dhu_backend=ctx.dhu_backend,
            owned_wy=True,
            prepared_key=prepared_key,
        )
        set_reset_gate_vjps_(dg, db, None, cu)
        return (dq.to(q), dk.to(k), dw.to(w), dg, db.to(b), dc.to(c), *([None] * 9))


def _packed_value_primal_capture(
    q,
    k,
    v,
    g,
    b,
    c,
    cu,
    idx,
    begin,
    ends,
    offsets,
    capture_intermediates: bool,
    frame: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-grad first pass for V scan: runs once and caches compact tape on ``frame``."""
    from fla.ops.gdn2.chunk import chunk_gdn2_fwd_intra
    from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2
    from loglinear.gsa2_tayra.packed_fused_snapshots import _packed_value_scan_compact

    layout = dict(cu_seqlens=cu, chunk_indices=idx, chunk_size=64)
    gc = chunk_local_cumsum(g, scale=RCP_LN2, **layout)
    wy, u, qg, kg, aqk, inv = chunk_gdn2_fwd_intra(
        q=q, k=k, v=v, gk=gc, b=b, wg=c, scale=1.0, disable_recompute=capture_intermediates, **layout
    )
    h, new_v, bank = _packed_value_scan_compact(kg, wy, u, gc, cu, offsets, ends, begin.numel())
    out = chunk_gla_fwd_o_gk(q=q, v=new_v, g=gc, A=aqk, h=h, scale=1.0, use_exp2=True, **layout).to(q.dtype)
    if capture_intermediates:
        inter_v = (
            _compact_tensor(wy),
            _compact_tensor(qg),
            _compact_tensor(kg),
            _compact_tensor(new_v),
            _compact_tensor(h),
        )
    else:
        inter_v = None
    frame.save(
        _V_SKIP_KEY,
        (
            _compact_tensor(out),
            _compact_tensor(bank),
            _compact_tensor(gc),
            _compact_tensor(aqk),
            _compact_tensor(inv),
            inter_v,
            capture_intermediates,
        ),
    )
    return out, bank


class _PackedValueC1024(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, b, c, cu, idx, begin, ends, offsets, capture_recompute, replay_frame):
        global _KV_REPLAY_SKIP_V_CALLS
        if replay_frame is not None:
            out, bank, gc, aqk, inv, inter_v, cached_cap = replay_frame.replay(_V_SKIP_KEY)
            if cached_cap and inter_v is not None:
                ctx.save_for_backward(q, k, v, gc, b, c, aqk, inv, cu, idx, ends, *inter_v)
            else:
                ctx.save_for_backward(q, k, v, gc, b, c, aqk, inv, cu, idx, ends)
            ctx.capture_recompute = cached_cap
            ctx.set_materialize_grads(False)
            _KV_REPLAY_SKIP_V_CALLS += 1
            return out, bank

        from fla.ops.gdn2.chunk import chunk_gdn2_fwd_intra
        from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
        from fla.ops.utils import chunk_local_cumsum
        from fla.ops.utils.constant import RCP_LN2
        from loglinear.gsa2_tayra.packed_fused_snapshots import _packed_value_scan_compact

        layout = dict(cu_seqlens=cu, chunk_indices=idx, chunk_size=64)
        gc = chunk_local_cumsum(g, scale=RCP_LN2, **layout)
        wy, u, qg, kg, aqk, inv = chunk_gdn2_fwd_intra(
            q=q, k=k, v=v, gk=gc, b=b, wg=c, scale=1.0, disable_recompute=capture_recompute, **layout
        )
        h, new_v, bank = _packed_value_scan_compact(kg, wy, u, gc, cu, offsets, ends, begin.numel())
        out = chunk_gla_fwd_o_gk(q=q, v=new_v, g=gc, A=aqk, h=h, scale=1.0, use_exp2=True, **layout)
        if capture_recompute:
            ctx.save_for_backward(q, k, v, gc, b, c, aqk, inv, cu, idx, ends, wy, qg, kg, new_v, h)
        else:
            ctx.save_for_backward(q, k, v, gc, b, c, aqk, inv, cu, idx, ends)
        ctx.capture_recompute = capture_recompute
        ctx.set_materialize_grads(False)
        return out.to(q.dtype), bank

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do, ds):
        from fla.ops.gdn2.chunk import chunk_gdn2_bwd
        from loglinear.gsa2.value_backward import chunk_gdn2_bwd_intra_compact
        from loglinear.gsa2_tayra.packed_fused_snapshots import _external
        from loglinear.gsa2_tayra.zero_history_vjp import set_reset_gate_vjps_

        saved = ctx.saved_tensors
        q, k, v, gc, b, c, aqk, inv, cu, idx, ends = saved[:11]
        if do is None:
            do = torch.zeros_like(v)
        ext, end_map = _external(ds, ends)
        extra: dict[str, Any] = {"intra_backward": chunk_gdn2_bwd_intra_compact}
        if ctx.capture_recompute:
            wy, qg, kg, new_v, h = saved[11:16]
            extra.update(w_wy=wy, qg=qg, kg=kg, v_new=new_v, h=h, disable_recompute=True)
        dq, dk, dv, db, dc, dg, _, _, _ = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            wg=c,
            Aqk=aqk,
            Akk=inv,
            g=gc,
            scale=1.0,
            initial_state=None,
            dht=None,
            do=do.contiguous(),
            cu_seqlens=cu,
            chunk_indices=idx,
            chunk_size=64,
            dh_external=ext,
            dh_external_indices=end_map,
            dh_external_is_begin_state=False,
            **extra,
        )
        set_reset_gate_vjps_(dg, db, None, cu)
        return (dq.to(q), dk.to(k), dv.to(v), dg, db.to(b), dc.to(c), *([None] * 7))


# ---------------------------------------------------------------------------
# Part 3: Full packed C=1024 formal_tayra_read replacement (opt-in)
# ---------------------------------------------------------------------------


def _read_anchors_batched(
    query: torch.Tensor,
    states_k: torch.Tensor,
    states_v: torch.Tensor,
    *,
    scale: float,
    chunk_size: int,
    use_p11_cute: bool,
    leaf_replay_skip: bool = False,
) -> torch.Tensor:
    _, count, heads, width = query.shape
    queries = query.reshape(count, 1, heads, width)
    keys = states_k.squeeze(0)
    values = states_v.squeeze(0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        weights = torch.ones((count, 1, heads, 1), dtype=torch.float32, device=query.device)
        output = staged_history_read_p11(
            queries,
            keys.unsqueeze(1),
            values.unsqueeze(1),
            weights,
            scale=scale,
            chunk_size=chunk_size,
            absolute_start=chunk_size,
            query_group_size=256,
            use_p11_cute=use_p11_cute,
            leaf_replay_skip=leaf_replay_skip,
        )
    return output.reshape(1, count, heads, values.shape[-1])


def _read_history_group(
    queries: list[torch.Tensor],
    routes: list[torch.Tensor],
    locals_: list[torch.Tensor],
    bases: list[torch.Tensor],
    states_k: torch.Tensor,
    states_v: torch.Tensor,
    keys: torch.Tensor,
    entropy: torch.Tensor,
    *,
    chunk_size: int,
    scale: float,
    branch_norm_eps: float | None,
    use_p11_cute: bool,
    leaf_replay_skip: bool = False,
) -> list[torch.Tensor]:
    from loglinear.safin2.grouped_history import _tail

    q = _tail(queries, chunk_size)
    route = _tail(routes, chunk_size)
    local = _tail(locals_, chunk_size)
    base = _tail(bases, chunk_size)
    count = states_k.shape[1]

    with torch.autocast(device_type=q.device.type, enabled=False):
        visible = 1 + torch.arange(q.shape[1], device=q.device) // chunk_size
        mask = torch.arange(count, device=q.device) < visible[:, None]
        scores = torch.einsum("bthk,bchk->bthc", route.float(), keys.float()) * scale
        log_slots = math.log(states_k.shape[-1])
        scores = scores + entropy.transpose(1, 2).unsqueeze(1) - log_slots
        scores = scores.masked_fill(~mask[None, :, None, :], -torch.inf)
        base_s = (base - log_slots) + visible.float().log()[None, :, None]
        weights = torch.cat((base_s.unsqueeze(-1), scores), dim=-1).softmax(dim=-1)
        base_weight = weights[..., :1]
        history_weight = weights[..., 1:]
        if branch_norm_eps is not None:
            history_mass = history_weight.sum(dim=-1, keepdim=True)
            history_weight = scores.softmax(dim=-1)

        q_group = chunk_size if (use_p11_cute and chunk_size <= 1024) else 256
        history = staged_history_read_p11(
            q,
            states_k,
            states_v,
            history_weight,
            scale=scale,
            chunk_size=chunk_size,
            absolute_start=chunk_size,
            query_group_size=q_group,
            use_p11_cute=use_p11_cute,
            leaf_replay_skip=leaf_replay_skip,
        )
        if branch_norm_eps is not None:
            history = F.rms_norm(history.float(), (history.shape[-1],), eps=branch_norm_eps) * history_mass
        mixed = (local.float() * base_weight + history.float()).to(local.dtype)

    return [
        torch.cat((old[:, :chunk_size], row[None, : old.shape[1] - chunk_size]), dim=1)
        for row, old in zip(mixed.unbind(0), locals_)
    ]


def packed_c1024_formal_tayra_read(
    inputs: tuple[torch.Tensor, ...],
    anchor_query: torch.Tensor,
    route_query: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
    chunk_size: int = 1024,
    backend: str = "auto",
    read_history: bool,
    scale: float | None = None,
    branch_norm_eps: float | None = None,
    history_content_query: torch.Tensor | None = None,
    use_p11_cute: bool = False,
    capture_recompute: bool | None = None,
    kv_replay_skip: bool = False,
    leaf_replay_skip: bool = False,
    kv_replay_capture_intermediates: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed C=1024 formal Tayra read with optional P1-1 CuTe (U245/U240) and K/V + Leaf replay-skip."""
    global _PACKED_C1024_CALLS
    from loglinear.raven_hils.landmark import landmark_state_pool
    from loglinear.safin2.formal_tayra import _with_unused_query_gradients
    from loglinear.safin2.grouped_history import _batch, _split, plan_history_groups
    from loglinear.safin2.tayra import _local_read

    q, k, v, w, gk, gv, bk, bv, ck, cv = inputs
    history_q = q if history_content_query is None else history_content_query
    read_scale = q.shape[-1] ** -0.5 if scale is None else scale

    def normalize_live(x: torch.Tensor) -> torch.Tensor:
        if branch_norm_eps is None:
            return x
        return F.rms_norm(x.float(), (x.shape[-1],), eps=branch_norm_eps).to(x.dtype)

    meta = _get_packed_metadata(cu_seqlens, q.shape[1], chunk_size, cu_seqlens_cpu)
    total_anchors = meta.archive_offsets[-1]
    if total_anchors == 0:
        output = _local_read(inputs, cu_seqlens, cu_seqlens_cpu, backend, scale=scale)
        return _with_unused_query_gradients(normalize_live(output), anchor_query, route_query), output[:, :0]

    offsets = meta.doc_offsets
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    counts = [b - a for a, b in zip(meta.archive_offsets, meta.archive_offsets[1:])]
    visible = [(n - 1) // chunk_size for n in lengths]
    any_visible = read_history and any(v_i > 0 for v_i in visible)

    dk, dv, m = q.shape[-1], v.shape[-1], w.shape[-1]

    def padded(x: torch.Tensor, width: int) -> torch.Tensor:
        return (x if width >= 16 else F.pad(x, (0, 16 - width))).contiguous()

    qp, kp, ckp = (padded(x, dk) for x in (q, k, ck))
    vp, cvp = (padded(x, dv) for x in (v, cv))
    wp, gkp, gvp, bkp, bvp = (padded(x, m) for x in (w, gk, gv, bk, bv))
    bkp, bvp, ckp, cvp = (x.to(qp.dtype).contiguous() for x in (bkp, bvp, ckp, cvp))

    # Per-layer capture_recompute resolution:
    # - Env "0"/"1" overrides explicitly;
    # - Default ("auto") uses per-layer flag (True on checkpointed layers, False on non-recomputed layers)
    #   or falls back to is_checkpoint_replay() when capture_recompute is None.
    env_cap_raw = os.environ.get("XTUNER_SAFIN2_PACKED_CAPTURE_RECOMPUTE", "auto").strip().lower()
    if env_cap_raw == "0":
        do_capture = False
    elif env_cap_raw == "1":
        do_capture = bool(torch.is_grad_enabled())
    else:
        cap_flag = is_checkpoint_replay() if capture_recompute is None else capture_recompute
        do_capture = bool(cap_flag and torch.is_grad_enabled())
    dhu_backend = os.environ.get("XTUNER_SAFIN2_PACKED_DHU_BACKEND", "original")

    cu = meta.cu_seqlens
    idx = meta.chunk_indices
    begin = meta.archive_begin_indices
    ends = meta.external_end_map

    kv_ckpt = _CURRENT_ACTIVATION_CHECKPOINT.get() if kv_replay_skip else None
    if kv_ckpt is not None and not kv_ckpt[1] and not torch.is_grad_enabled():
        kv_frame = kv_ckpt[0]
        logits, sk = _packed_key_primal_capture(
            qp,
            kp,
            wp,
            gkp,
            bkp,
            ckp,
            cu,
            idx,
            begin,
            ends,
            meta.terminal_positions,
            meta.terminal_docs,
            kv_replay_capture_intermediates,
            dhu_backend,
            kv_frame,
        )
        read = F.silu(logits.float()).to(vp.dtype).contiguous()
        text_raw, sv = _packed_value_primal_capture(
            read,
            wp.to(vp.dtype).contiguous(),
            vp,
            gvp,
            bvp,
            cvp,
            cu,
            idx,
            begin,
            ends,
            meta.chunk_offsets,
            kv_replay_capture_intermediates,
            kv_frame,
        )
    else:
        kv_replay_frame = kv_ckpt[0] if (kv_ckpt is not None and kv_ckpt[1] and torch.is_grad_enabled()) else None
        logits, sk = _PackedKeyC1024.apply(
            qp,
            kp,
            wp,
            gkp,
            bkp,
            ckp,
            cu,
            idx,
            begin,
            ends,
            meta.terminal_positions,
            meta.terminal_docs,
            do_capture,
            dhu_backend,
            kv_replay_frame,
        )
        read = F.silu(logits.float()).to(vp.dtype).contiguous()
        text_raw, sv = _PackedValueC1024.apply(
            read,
            wp.to(vp.dtype).contiguous(),
            vp,
            gvp,
            bvp,
            cvp,
            cu,
            idx,
            begin,
            ends,
            meta.chunk_offsets,
            do_capture,
            kv_replay_frame,
        )
    base_lse = (
        torch.logsumexp((logits[..., :m].float() * read_scale).to(qp.dtype).float(), dim=-1)
        if any_visible
        else None
    )

    text = normalize_live(text_raw[..., :dv])
    sk = sk[..., :dk, :m]
    sv = sv[..., :m, :dv]

    anchor_out = _read_anchors_batched(
        anchor_query,
        sk,
        sv,
        scale=read_scale,
        chunk_size=chunk_size,
        use_p11_cute=use_p11_cute,
        leaf_replay_skip=leaf_replay_skip,
    )

    _PACKED_C1024_CALLS += 1

    if not read_history:
        return text, anchor_out
    if not any_visible:
        return _with_unused_query_gradients(text, anchor_query, route_query), anchor_out

    assert route_query is not None and base_lse is not None
    # Pool all completed anchors in one batched call (normalizes over slots only),
    # then slice each document's visible prefix [:visible[d]].
    keys_all, ent_all = landmark_state_pool(anchor_query, sk, scale=read_scale)

    def _split_nonzero(x: torch.Tensor, sizes: list[int]) -> list[torch.Tensor]:
        nz = [s for s in sizes if s > 0]
        parts = iter(_split(x, nz))
        empty = x[:, :0]
        return [next(parts) if s > 0 else empty for s in sizes]

    sk_docs = [x[:, :v_i] for x, v_i in zip(_split_nonzero(sk, counts), visible)]
    sv_docs = [x[:, :v_i] for x, v_i in zip(_split_nonzero(sv, counts), visible)]
    key_docs = [x[:, :v_i] for x, v_i in zip(_split_nonzero(keys_all, counts), visible)]
    ent_docs = [x[:, :v_i] for x, v_i in zip(_split_nonzero(ent_all, counts), visible)]

    q_docs = _split(history_q, lengths)
    route_docs = _split(route_query, lengths)
    local_docs = _split(text, lengths)
    base_docs = _split(base_lse, lengths)

    out_docs = list(local_docs)
    for members in plan_history_groups(lengths, visible, chunk_size, group_short=True):
        def _pick(xs):
            return [xs[j] for j in members]

        mixed = _read_history_group(
            _pick(q_docs),
            _pick(route_docs),
            _pick(local_docs),
            _pick(base_docs),
            _batch(_pick(sk_docs)),
            _batch(_pick(sv_docs)),
            _batch(_pick(key_docs)),
            _batch(_pick(ent_docs)),
            chunk_size=chunk_size,
            scale=read_scale,
            branch_norm_eps=branch_norm_eps,
            use_p11_cute=use_p11_cute,
            leaf_replay_skip=leaf_replay_skip,
        )
        for j, m_doc in zip(members, mixed):
            out_docs[j] = m_doc

    output = out_docs[0] if len(out_docs) == 1 else torch.cat(out_docs, dim=1)
    return output, anchor_out
