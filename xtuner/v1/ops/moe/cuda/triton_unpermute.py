# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-Triton fused MoE token unpermute (forward & backward).

Replaces the PyTorch fallback `cuda_token_unpermute_torch` when `grouped_gemm`
is unavailable, eliminating the transient [N_recv, topk, H] FP32 allocation
(~7 GiB at 40L EP16) and fusing index_put + prob scaling + topk reduction into
single-pass Triton kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _scatter_inv_map_kernel(
    row_id_map_ptr,
    inv_map_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = m_offs < M
    r = tl.load(row_id_map_ptr + m_offs, mask=mask, other=0)
    tl.store(inv_map_ptr + r, m_offs.to(tl.int32), mask=mask)


@triton.jit
def _unpermute_fwd_kernel(
    input_ptr,
    inv_map_ptr,
    probs_ptr,
    out_ptr,
    N,
    H,
    K: tl.constexpr,
    stride_in_m,
    stride_out_n,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    h_pid = tl.program_id(1)
    h_offs = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_nk = t * K
    for k in range(K):
        m = tl.load(inv_map_ptr + base_nk + k)
        if m >= 0:
            p = tl.load(probs_ptr + base_nk + k).to(tl.float32)
            x = tl.load(input_ptr + m.to(tl.int64) * stride_in_m + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            acc += x * p

    tl.store(out_ptr + t.to(tl.int64) * stride_out_n + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit
def _unpermute_bwd_kernel(
    grad_out_ptr,
    input_ptr,
    row_id_map_ptr,
    probs_ptr,
    grad_in_ptr,
    grad_probs_ptr,
    M,
    H,
    K: tl.constexpr,
    stride_go_n,
    stride_in_m,
    stride_gi_m,
    COMPUTE_GRAD_IN: tl.constexpr,
    COMPUTE_GRAD_PROBS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return

    r = tl.load(row_id_map_ptr + m).to(tl.int64)
    t = r // K
    p = tl.load(probs_ptr + r).to(tl.float32)

    go_base = t * stride_go_n
    in_base = m.to(tl.int64) * stride_in_m
    gi_base = m.to(tl.int64) * stride_gi_m

    dp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    h_start = 0
    while h_start < H:
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        dy = tl.load(grad_out_ptr + go_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        if COMPUTE_GRAD_IN:
            gi = dy * p
            tl.store(grad_in_ptr + gi_base + h_offs, gi.to(grad_in_ptr.dtype.element_ty), mask=h_mask)
        if COMPUTE_GRAD_PROBS:
            x = tl.load(input_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dp_acc += dy * x
        h_start += BLOCK_H

    if COMPUTE_GRAD_PROBS:
        dp = tl.sum(dp_acc, axis=0)
        tl.store(grad_probs_ptr + r, dp.to(grad_probs_ptr.dtype.element_ty))


@triton.jit
def _unpermute_no_prob_fwd_kernel(
    input_ptr,
    row_id_map_ptr,
    out_ptr,
    M,
    H,
    stride_in_m,
    stride_out_n,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    h_pid = tl.program_id(1)
    h_offs = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    r = tl.load(row_id_map_ptr + m).to(tl.int64)
    x = tl.load(input_ptr + m.to(tl.int64) * stride_in_m + h_offs, mask=h_mask, other=0.0)
    tl.store(out_ptr + r * stride_out_n + h_offs, x, mask=h_mask)


@triton.jit
def _unpermute_no_prob_bwd_kernel(
    grad_out_ptr,
    row_id_map_ptr,
    grad_in_ptr,
    M,
    H,
    stride_go_n,
    stride_gi_m,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    h_pid = tl.program_id(1)
    h_offs = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    r = tl.load(row_id_map_ptr + m).to(tl.int64)
    dy = tl.load(grad_out_ptr + r * stride_go_n + h_offs, mask=h_mask, other=0.0)
    tl.store(grad_in_ptr + m.to(tl.int64) * stride_gi_m + h_offs, dy, mask=h_mask)


def _choose_block_h(H: int) -> int:
    if H <= 128:
        return 128
    if H <= 256:
        return 256
    if H <= 512:
        return 512
    if H <= 1024:
        return 1024
    return 1024


class _TritonTokenUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_act: Tensor, row_id_map: Tensor, probs: Tensor | None = None) -> Tensor:
        assert row_id_map.numel() == input_act.size(0), (
            f"row_id_map.numel() ({row_id_map.numel()}) != input_act.size(0) ({input_act.size(0)})"
        )
        if not input_act.is_contiguous():
            input_act = input_act.contiguous()
        if not row_id_map.is_contiguous():
            row_id_map = row_id_map.contiguous()
        if probs is not None and not probs.is_contiguous():
            probs = probs.contiguous()

        M, H = input_act.shape
        ctx.has_probs = probs is not None

        if M == 0:
            ctx.save_for_backward(input_act, row_id_map, probs if probs is not None else torch.empty(0, device=input_act.device))
            if probs is not None:
                return torch.zeros((probs.size(0), H), dtype=input_act.dtype, device=input_act.device)
            return input_act.clone()

        block_h = _choose_block_h(H)

        if probs is None:
            out = torch.empty_like(input_act)
            grid = (M, triton.cdiv(H, block_h))
            _unpermute_no_prob_fwd_kernel[grid](
                input_act,
                row_id_map,
                out,
                M,
                H,
                input_act.stride(0),
                out.stride(0),
                BLOCK_H=block_h,
                num_warps=4,
            )
            ctx.save_for_backward(row_id_map)
            return out

        N, K = probs.shape
        inv_map = torch.full((N * K,), -1, dtype=torch.int32, device=input_act.device)
        _scatter_inv_map_kernel[(triton.cdiv(M, 256),)](
            row_id_map,
            inv_map,
            M,
            BLOCK_M=256,
            num_warps=4,
        )

        out = torch.empty((N, H), dtype=input_act.dtype, device=input_act.device)
        grid = (N, triton.cdiv(H, block_h))
        _unpermute_fwd_kernel[grid](
            input_act,
            inv_map,
            probs,
            out,
            N,
            H,
            K=K,
            stride_in_m=input_act.stride(0),
            stride_out_n=out.stride(0),
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(input_act, row_id_map, probs)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # type: ignore[override]
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        if not ctx.has_probs:
            (row_id_map,) = ctx.saved_tensors
            M = row_id_map.numel()
            if M == 0:
                return grad_out.clone() if ctx.needs_input_grad[0] else None, None, None
            H = grad_out.size(1)
            grad_in = None
            if ctx.needs_input_grad[0]:
                grad_in = torch.empty_like(grad_out)
                block_h = _choose_block_h(H)
                grid = (M, triton.cdiv(H, block_h))
                _unpermute_no_prob_bwd_kernel[grid](
                    grad_out,
                    row_id_map,
                    grad_in,
                    M,
                    H,
                    grad_out.stride(0),
                    grad_in.stride(0),
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            return grad_in, None, None

        input_act, row_id_map, probs = ctx.saved_tensors
        M, H = input_act.shape
        N, K = probs.shape
        need_gi = bool(ctx.needs_input_grad[0])
        need_gp = bool(ctx.needs_input_grad[2])

        if M == 0:
            grad_in = torch.empty_like(input_act) if need_gi else None
            grad_probs = torch.zeros_like(probs) if need_gp else None
            return grad_in, None, grad_probs

        grad_in = torch.empty_like(input_act) if need_gi else input_act
        grad_probs = torch.zeros_like(probs) if need_gp else probs

        if need_gi or need_gp:
            block_h = _choose_block_h(H)
            _unpermute_bwd_kernel[(M,)](
                grad_out,
                input_act,
                row_id_map,
                probs,
                grad_in,
                grad_probs,
                M,
                H,
                K=K,
                stride_go_n=grad_out.stride(0),
                stride_in_m=input_act.stride(0),
                stride_gi_m=grad_in.stride(0),
                COMPUTE_GRAD_IN=need_gi,
                COMPUTE_GRAD_PROBS=need_gp,
                BLOCK_H=block_h,
                num_warps=4,
            )

        return (grad_in if need_gi else None), None, (grad_probs if need_gp else None)


def triton_token_unpermute(
    input_act: Tensor,
    row_id_map: Tensor,
    probs: Tensor | None = None,
) -> Tensor:
    return _TritonTokenUnpermute.apply(input_act, row_id_map, probs)  # type: ignore[return-value]
