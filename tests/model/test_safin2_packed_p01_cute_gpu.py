"""Single-GPU parity and speed test for packed_c1024 P0-1 CuTe + prepared64 K reverse scan."""

from __future__ import annotations

import os
import time
import torch
import torch.nn.functional as F

from xtuner.v1.model.moe.safin2.config import Safin2OptConfig
from xtuner.v1.model.moe.safin2.opt_bridge import get_p01_cute_calls, install_loglinear_opt
from xtuner.v1.model.moe.safin2.packed_c1024 import packed_c1024_formal_tayra_read


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    denom = af.norm() * bf.norm()
    if denom == 0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf) / denom)


def _make_inputs(doc_lens: list[int], read_history: bool, device: torch.device, seed: int):
    torch.manual_seed(seed)
    T = sum(doc_lens)
    H = 16
    dk = 256 if read_history else 128
    dv = 256
    m = 256
    num_anchors = sum(ln // 1024 for ln in doc_lens)
    q = F.normalize(torch.randn((1, T, H, dk), device=device, dtype=torch.bfloat16), dim=-1)
    k = F.normalize(torch.randn((1, T, H, dk), device=device, dtype=torch.bfloat16), dim=-1)
    v = torch.randn((1, T, H, dv), device=device, dtype=torch.bfloat16) * 0.5
    w = F.normalize(torch.randn((1, T, H, m), device=device, dtype=torch.float32), dim=-1)
    gk = -F.softplus(torch.randn((1, T, H, m), device=device, dtype=torch.float32)) * 0.05
    gv = -F.softplus(torch.randn((1, T, H, m), device=device, dtype=torch.float32)) * 0.05
    bk = torch.sigmoid(torch.randn((1, T, H, m), device=device, dtype=torch.bfloat16))
    bv = torch.sigmoid(torch.randn((1, T, H, m), device=device, dtype=torch.bfloat16))
    ck = torch.sigmoid(torch.randn((1, T, H, dk), device=device, dtype=torch.bfloat16))
    cv = torch.sigmoid(torch.randn((1, T, H, dv), device=device, dtype=torch.bfloat16))
    aq = F.normalize(torch.randn((1, num_anchors, H, dk), device=device, dtype=torch.bfloat16), dim=-1)
    rq = F.normalize(torch.randn((1, T, H, dk), device=device, dtype=torch.bfloat16), dim=-1) if read_history else None
    hq = F.normalize(torch.randn((1, T, H, dk), device=device, dtype=torch.bfloat16), dim=-1) if read_history else None
    return (q, k, v, w, gk, gv, bk, bv, ck, cv), aq, rq, hq


def _run_once(
    base_inputs,
    base_aq,
    base_rq,
    base_hq,
    cu_cpu: torch.Tensor,
    cu_gpu: torch.Tensor,
    read_history: bool,
    dhu_backend: str,
    varlen_dhu: str = "prepared64",
    go: torch.Tensor | None = None,
    gao: torch.Tensor | None = None,
):
    os.environ["XTUNER_SAFIN2_PACKED_DHU_BACKEND"] = dhu_backend
    os.environ["XTUNER_SAFIN2_PACKED_VARLEN_DHU"] = varlen_dhu
    inputs = tuple(x.clone().detach().requires_grad_(True) for x in base_inputs)
    aq = base_aq.clone().detach().requires_grad_(True)
    rq = base_rq.clone().detach().requires_grad_(True) if base_rq is not None else None
    hq = base_hq.clone().detach().requires_grad_(True) if base_hq is not None else None
    kw = dict(
        cu_seqlens=cu_gpu,
        cu_seqlens_cpu=cu_cpu,
        chunk_size=1024,
        backend="auto",
        read_history=read_history,
        use_p11_cute=True,
    )
    if read_history:
        kw["branch_norm_eps"] = 1e-6
        kw["history_content_query"] = hq
    out, aout = packed_c1024_formal_tayra_read(inputs, aq, rq, **kw)
    if go is None:
        go = torch.randn_like(out)
        gao = torch.randn_like(aout)
    (out * go).sum().add((aout * gao).sum()).backward()
    all_t = list(inputs) + [aq] + ([rq, hq] if read_history else [])
    grads = [x.grad for x in all_t]
    return out.detach(), aout.detach(), grads, go, gao


def _bench_case(name: str, doc_lens: list[int], read_history: bool, seed: int):
    device = torch.device("cuda")
    cu_vals = [0]
    for ln in doc_lens:
        cu_vals.append(cu_vals[-1] + ln)
    cu_cpu = torch.tensor(cu_vals, dtype=torch.int32)
    cu_gpu = cu_cpu.to(device)
    base_inputs, base_aq, base_rq, base_hq = _make_inputs(doc_lens, read_history, device, seed)

    out_ref, aout_ref, grads_ref, go, gao = _run_once(
        base_inputs, base_aq, base_rq, base_hq, cu_cpu, cu_gpu, read_history, "original"
    )
    c0 = get_p01_cute_calls()
    out_cand, aout_cand, grads_cand, _, _ = _run_once(
        base_inputs, base_aq, base_rq, base_hq, cu_cpu, cu_gpu, read_history, "prepared64", "prepared64", go, gao
    )
    c1 = get_p01_cute_calls()

    out_cos = min(_cos(out_ref, out_cand), _cos(aout_ref, aout_cand))
    min_gcos = min(_cos(a, b) for a, b in zip(grads_ref, grads_cand) if a is not None and b is not None)
    max_gdiff = max(
        float((a.float() - b.float()).abs().max().item())
        for a, b in zip(grads_ref, grads_cand)
        if a is not None and b is not None
    )

    def _time(dhu_backend: str, varlen_dhu: str = "prepared64") -> float:
        for _ in range(2):
            _run_once(base_inputs, base_aq, base_rq, base_hq, cu_cpu, cu_gpu, read_history, dhu_backend, varlen_dhu, go, gao)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            _run_once(base_inputs, base_aq, base_rq, base_hq, cu_cpu, cu_gpu, read_history, dhu_backend, varlen_dhu, go, gao)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    t_orig = _time("original")
    t_cand = _time("prepared64", "prepared64")
    dk = 256 if read_history else 128
    print(
        f"[CASE {name:22s}] D={dk:3d} docs={len(doc_lens):2d} p01_calls={c1-c0} | "
        f"out_cos={out_cos:.7f} min_gcos={min_gcos:.7f} max_gdiff={max_gdiff:.2e} | "
        f"orig={t_orig:6.2f}ms cand={t_cand:6.2f}ms (delta={t_cand-t_orig:+6.2f}ms, {100*(t_orig-t_cand)/t_orig:+.1f}%)",
        flush=True,
    )
    assert out_cos >= 0.99999 and min_gcos >= 0.9995, f"{name} parity failed: out_cos={out_cos}, min_gcos={min_gcos}"


def main() -> None:
    install_loglinear_opt(Safin2OptConfig(packed_c1024=True, p01_cute=True, p11_cute=True))
    _bench_case("ord_1x16384_D128", [16384], read_history=False, seed=1)
    _bench_case("tayra_1x16384_D256", [16384], read_history=True, seed=2)
    _bench_case("ord_8x2048_D128", [2048] * 8, read_history=False, seed=3)
    _bench_case("tayra_8x2048_D256", [2048] * 8, read_history=True, seed=4)
    _bench_case("tayra_varlen_non64", [500, 1500, 3000, 4096, 7288], read_history=True, seed=5)
    print("PACKED_P01_CUTE_GPU_PASS", flush=True)


if __name__ == "__main__":
    main()
