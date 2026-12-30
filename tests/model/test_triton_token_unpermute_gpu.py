"""Single-GPU parity, memory, and speed test for triton_token_unpermute vs cuda_token_unpermute_torch."""

from __future__ import annotations

import time
import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch
from xtuner.v1.ops.moe.cuda.triton_unpermute import triton_token_unpermute


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    denom = af.norm() * bf.norm()
    if denom == 0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf) / denom)


def _check_case(
    name: str,
    N: int,
    K: int,
    H: int,
    dtype: torch.dtype,
    probs_dtype: torch.dtype | None,
    hit_rate: float = 0.25,
    require_in: bool = True,
    require_p: bool = True,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    device = torch.device("cuda")
    if probs_dtype is None:
        M = N
        row_id_map = torch.randperm(M, device=device, dtype=torch.int64)
        probs_ref = None
        probs_tri = None
    else:
        # Simulate DeepEP recv indices: some slots >= 0 (local experts 0..15), others -1
        indices = torch.randint(0, 16, (N, K), device=device, dtype=torch.int32)
        drop_mask = torch.rand((N, K), device=device) > hit_rate
        indices[drop_mask] = -1
        # Force at least one all-dropped token and one fully-hit token when N >= 4
        if N >= 4 and hit_rate > 0:
            indices[0, :] = -1
            indices[1, :] = torch.arange(K, device=device, dtype=torch.int32) % 16
        num_neg = int((indices == -1).sum().item())
        M = N * K - num_neg
        dummy = torch.empty((N, 1), device=device, dtype=dtype)
        _, row_id_map = cuda_token_permute_torch(dummy, indices, num_out_tokens=M, num_negative_one_in_indices=num_neg)
        probs_base = torch.rand((N, K), device=device, dtype=probs_dtype)
        probs_base[indices == -1] = 0.0
        probs_ref = probs_base.clone().detach().requires_grad_(require_p)
        probs_tri = probs_base.clone().detach().requires_grad_(require_p)

    x_base = torch.randn((M, H), device=device, dtype=dtype)
    x_ref = x_base.clone().detach().requires_grad_(require_in)
    x_tri = x_base.clone().detach().requires_grad_(require_in)

    out_ref = cuda_token_unpermute_torch(x_ref, row_id_map, probs=probs_ref)
    out_tri = triton_token_unpermute(x_tri, row_id_map, probs=probs_tri)

    assert out_ref.shape == out_tri.shape and out_ref.dtype == out_tri.dtype
    out_max = float((out_ref.float() - out_tri.float()).abs().max().item()) if out_ref.numel() > 0 else 0.0
    out_cos = _cos(out_ref, out_tri)

    go = torch.randn_like(out_ref)
    if require_in or (probs_ref is not None and require_p):
        out_ref.backward(go)
        out_tri.backward(go)

    gi_max, gi_cos = 0.0, 1.0
    if require_in:
        assert x_ref.grad is not None and x_tri.grad is not None
        assert x_ref.grad.dtype == x_tri.grad.dtype
        gi_max = float((x_ref.grad.float() - x_tri.grad.float()).abs().max().item()) if M > 0 else 0.0
        gi_cos = _cos(x_ref.grad, x_tri.grad)
    else:
        assert x_tri.grad is None

    gp_max, gp_cos = 0.0, 1.0
    if probs_ref is not None and require_p:
        assert probs_ref.grad is not None and probs_tri.grad is not None
        assert probs_ref.grad.dtype == probs_tri.grad.dtype
        gp_max = float((probs_ref.grad.float() - probs_tri.grad.float()).abs().max().item()) if probs_ref.numel() > 0 else 0.0
        gp_cos = _cos(probs_ref.grad, probs_tri.grad)
    elif probs_ref is not None:
        assert probs_tri.grad is None

    print(
        f"[CASE {name:26s}] N={N:6d} K={K} M={M:6d} H={H:4d} | "
        f"out(max={out_max:.2e}, cos={out_cos:.7f}) "
        f"gi(max={gi_max:.2e}, cos={gi_cos:.7f}) "
        f"gp(max={gp_max:.2e}, cos={gp_cos:.7f})",
        flush=True,
    )
    if probs_dtype == torch.bfloat16:
        tol_out, tol_gp, min_cos = 5e-2, 1.0, 0.99999
    else:
        tol_out = 1e-5 if dtype == torch.float32 else 2e-2
        tol_gp = 1e-3 if probs_dtype == torch.float32 else 2e-1
        min_cos = 0.99999
    assert out_max <= tol_out and out_cos >= min_cos, f"{name} out mismatch: {out_max}, {out_cos}"
    assert gi_max <= tol_out and gi_cos >= min_cos, f"{name} gi mismatch: {gi_max}, {gi_cos}"
    assert gp_max <= tol_gp and gp_cos >= min_cos, f"{name} gp mismatch: {gp_max}, {gp_cos}"


def _bench_ep16_shape() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    N, K, H = 108000, 8, 2048
    # Average ~1.21 local hits per recv token -> M ~ 131072
    indices = torch.randint(0, 16, (N, K), device=device, dtype=torch.int32)
    indices[torch.rand((N, K), device=device) > 0.1517] = -1
    num_neg = int((indices == -1).sum().item())
    M = N * K - num_neg
    dummy = torch.empty((N, 1), device=device, dtype=torch.bfloat16)
    _, row_id_map = cuda_token_permute_torch(dummy, indices, num_out_tokens=M, num_negative_one_in_indices=num_neg)
    x = torch.randn((M, H), device=device, dtype=torch.bfloat16)
    probs = torch.rand((N, K), device=device, dtype=torch.float32)
    go = torch.randn((N, H), device=device, dtype=torch.bfloat16)

    for label, fn in [("torch_fallback", cuda_token_unpermute_torch), ("triton_fused", triton_token_unpermute)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        # Warmup
        for _ in range(3):
            xi = x.detach().requires_grad_(True)
            pi = probs.detach().requires_grad_(True)
            y = fn(xi, row_id_map, probs=pi)
            y.backward(go)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            xi = x.detach().requires_grad_(True)
            pi = probs.detach().requires_grad_(True)
            y = fn(xi, row_id_map, probs=pi)
            y.backward(go)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_delta_gib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024**3)
        print(
            f"[BENCH EP16 N={N} K={K} M={M} H={H}] {label:16s}: fwd+bwd={dt_ms:6.2f} ms, "
            f"peak_alloc_delta={peak_delta_gib:5.2f} GiB",
            flush=True,
        )


def main() -> None:
    _check_case("bf16_fp32_ep16_small", N=512, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.float32, hit_rate=0.2)
    _check_case("bf16_fp32_nonpow2_H", N=256, K=8, H=300, dtype=torch.bfloat16, probs_dtype=torch.float32, hit_rate=0.35)
    _check_case("bf16_fp32_H4096", N=256, K=8, H=4096, dtype=torch.bfloat16, probs_dtype=torch.float32, hit_rate=0.25)
    _check_case("fp32_fp32_exact", N=256, K=8, H=1024, dtype=torch.float32, probs_dtype=torch.float32, hit_rate=0.3)
    _check_case("bf16_bf16_probs", N=256, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.bfloat16, hit_rate=0.3)
    _check_case("no_probs_bf16", N=512, K=1, H=2048, dtype=torch.bfloat16, probs_dtype=None)
    _check_case("empty_M0_with_probs", N=128, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.float32, hit_rate=0.0)
    _check_case("only_grad_in", N=128, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.float32, require_in=True, require_p=False)
    _check_case("only_grad_probs", N=128, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.float32, require_in=False, require_p=True)
    _check_case("ep16_full_scale", N=108000, K=8, H=2048, dtype=torch.bfloat16, probs_dtype=torch.float32, hit_rate=0.152)
    _bench_ep16_shape()
    print("TRITON_TOKEN_UNPERMUTE_GPU_PASS", flush=True)


if __name__ == "__main__":
    main()
