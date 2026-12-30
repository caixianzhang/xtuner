"""Single-GPU parity & unit test for Safin2 C=1024 packed scheduling + PR #8 P1-1 CuTe (H=16)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.model.moe.safin2.ops_cute.p1_1_u245_u240 import candidate_u240_reduce, candidate_u245_accum
from xtuner.v1.model.moe.safin2.packed_c1024 import (
    get_p11_u240_calls,
    get_p11_u245_calls,
    get_packed_c1024_calls,
    packed_c1024_formal_tayra_read,
    reset_packed_c1024_counters,
)


def _cos_max(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    max_abs = float((af - bf).abs().max().item()) if af.numel() > 0 else 0.0
    if af.numel() == 0 or (af.norm() == 0 and bf.norm() == 0):
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    return cos, max_abs


def test_u245_h16(device: torch.device) -> None:
    from loglinear.gsa2_tayra import staged_reader_dynamic as srd

    gen = torch.Generator(device=device).manual_seed(101)
    for pairs, rows in ((16, 1), (16, 256), (128, 1024), (240, 1024), (16, 513)):
        a = torch.randn((pairs, rows, 256), device=device, dtype=torch.bfloat16, generator=gen)
        st = torch.randn((pairs, 256, 256), device=device, dtype=torch.float32, generator=gen)
        hi, lo = srd._split_state(st, torch.bfloat16)
        for trans in (False, True):
            hb = hi.transpose(1, 2) if trans else hi
            lb = lo.transpose(1, 2) if trans else lo
            ref = srd._state_bmm(a, hb, lb)
            got = candidate_u245_accum(a, hb, lb)
            cos, max_abs = _cos_max(ref, got)
            print(f"[U245] pairs={pairs:3d} rows={rows:4d} trans={int(trans)} cos={cos:.7f} max_abs={max_abs:.2e}", flush=True)
            assert cos > 0.999995, f"U245 cos too low: {cos}"


def test_u240_h16(device: torch.device) -> None:
    from loglinear.gsa2_tayra import staged_reader_dynamic as srd

    gen = torch.Generator(device=device).manual_seed(202)
    for bh, total_n, active_n, rows in ((16, 15, 1, 1024), (16, 15, 7, 1024), (128, 1, 1, 1024), (16, 4, 3, 512)):
        left = torch.randn((bh * active_n, rows, 256), device=device, dtype=torch.bfloat16, generator=gen)
        right = torch.randn((bh * active_n, rows, 256), device=device, dtype=torch.bfloat16, generator=gen)
        dst_ref = torch.randn((bh, total_n, 256, 256), device=device, dtype=torch.float32, generator=gen)
        dst_got = dst_ref.clone()

        for start in range(0, rows, 256):
            stop = min(start + 256, rows)
            part = srd._bmm(left[:, start:stop].transpose(1, 2), right[:, start:stop]).view(bh, active_n, 256, 256)
            dst_ref[:, :active_n].add_(part)

        candidate_u240_reduce(dst_got[:, :active_n], left, right)
        cos, max_abs = _cos_max(dst_ref, dst_got)
        print(
            f"[U240] bh={bh:3d} n={active_n}/{total_n} rows={rows:4d} cos={cos:.7f} max_abs={max_abs:.2e}",
            flush=True,
        )
        assert cos > 0.999995, f"U240 cos too low: {cos}"
        # Verify untouched suffix slices remain identical
        if active_n < total_n:
            assert torch.equal(dst_ref[:, active_n:], dst_got[:, active_n:])


def test_formal_tayra_parity(
    device: torch.device,
    *,
    lengths: list[int],
    read_history: bool,
    use_p11_cute: bool,
    label: str,
) -> None:
    from loglinear.safin2.formal_tayra import formal_tayra_read

    torch.manual_seed(303)
    h = 16
    dk = 256 if read_history else 128
    dv = 256
    m = 256
    chunk_size = 1024
    seqlen = sum(lengths)
    cu_list = [0]
    for ln in lengths:
        cu_list.append(cu_list[-1] + ln)
    cu_cpu = torch.tensor(cu_list, dtype=torch.int32)
    cu = cu_cpu.to(device)
    num_anchors = sum(ln // chunk_size for ln in lengths)

    def make_inputs():
        torch.manual_seed(303)
        q = F.normalize(torch.randn((1, seqlen, h, dk), device=device, dtype=torch.bfloat16), dim=-1)
        k = F.normalize(torch.randn((1, seqlen, h, dk), device=device, dtype=torch.bfloat16), dim=-1)
        v = torch.randn((1, seqlen, h, dv), device=device, dtype=torch.bfloat16) * 0.5
        w = F.normalize(torch.randn((1, seqlen, h, m), device=device, dtype=torch.float32), dim=-1)
        gk = -F.softplus(torch.randn((1, seqlen, h, m), device=device, dtype=torch.float32)) * 0.05
        gv = -F.softplus(torch.randn((1, seqlen, h, m), device=device, dtype=torch.float32)) * 0.05
        bk = torch.sigmoid(torch.randn((1, seqlen, h, m), device=device, dtype=torch.bfloat16))
        bv = torch.sigmoid(torch.randn((1, seqlen, h, m), device=device, dtype=torch.bfloat16))
        ck = torch.sigmoid(torch.randn((1, seqlen, h, dk), device=device, dtype=torch.bfloat16))
        cv = torch.sigmoid(torch.randn((1, seqlen, h, dv), device=device, dtype=torch.bfloat16))
        aq = F.normalize(torch.randn((1, num_anchors, h, dk), device=device, dtype=torch.bfloat16), dim=-1)
        rq = F.normalize(torch.randn((1, seqlen, h, dk), device=device, dtype=torch.bfloat16), dim=-1) if read_history else None
        hq = F.normalize(torch.randn((1, seqlen, h, dk), device=device, dtype=torch.bfloat16), dim=-1) if read_history else None
        tensors = [q, k, v, w, gk, gv, bk, bv, ck, cv, aq]
        if read_history:
            tensors += [rq, hq]
        for t in tensors:
            t.requires_grad_(True)
        return (q, k, v, w, gk, gv, bk, bv, ck, cv), aq, rq, hq, tensors

    # Reference: upstream formal_tayra_read
    ref_inputs, ref_aq, ref_rq, ref_hq, ref_all = make_inputs()
    ref_kw = dict(
        cu_seqlens=cu,
        cu_seqlens_cpu=cu_cpu,
        chunk_size=chunk_size,
        backend="auto",
        read_history=read_history,
    )
    if read_history:
        ref_kw["branch_norm_eps"] = 1e-6
        ref_kw["history_content_query"] = ref_hq
    ref_out, ref_aout = formal_tayra_read(ref_inputs, ref_aq, ref_rq, **ref_kw)

    torch.manual_seed(999)
    go = torch.randn_like(ref_out)
    gao = torch.randn_like(ref_aout)
    (ref_out * go).sum().add((ref_aout * gao).sum()).backward()

    # Candidate: packed_c1024_formal_tayra_read
    reset_packed_c1024_counters()
    cand_inputs, cand_aq, cand_rq, cand_hq, cand_all = make_inputs()
    cand_out, cand_aout = packed_c1024_formal_tayra_read(
        cand_inputs,
        cand_aq,
        cand_rq,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu_cpu,
        chunk_size=chunk_size,
        backend="auto",
        read_history=read_history,
        branch_norm_eps=1e-6 if read_history else None,
        history_content_query=cand_hq,
        use_p11_cute=use_p11_cute,
        capture_recompute=True,
    )
    (cand_out * go).sum().add((cand_aout * gao).sum()).backward()

    out_cos, out_max = _cos_max(ref_out, cand_out)
    aout_cos, aout_max = _cos_max(ref_aout, cand_aout)
    names = ["q", "k", "v", "w", "gk", "gv", "bk", "bv", "ck", "cv", "aq"] + (["rq", "hq"] if read_history else [])
    min_grad_cos = 1.0
    worst_name = ""
    worst_max = 0.0
    for name, rt, ct in zip(names, ref_all, cand_all):
        assert rt.grad is not None and ct.grad is not None, f"Missing grad for {name}"
        gcos, gmax = _cos_max(rt.grad, ct.grad)
        if gcos < min_grad_cos:
            min_grad_cos = gcos
            worst_name = name
            worst_max = gmax

    print(
        f"[PARITY {label}] out_cos={out_cos:.6f} (max={out_max:.2e}) "
        f"anch_cos={aout_cos:.6f} (max={aout_max:.2e}) "
        f"min_grad_cos={min_grad_cos:.6f} ({worst_name}, max={worst_max:.2e}) "
        f"calls=(c1024={get_packed_c1024_calls()}, u245={get_p11_u245_calls()}, u240={get_p11_u240_calls()})",
        flush=True,
    )
    assert out_cos > 0.9999, f"{label}: out_cos={out_cos}"
    assert aout_cos > 0.9999, f"{label}: aout_cos={aout_cos}"
    assert min_grad_cos > 0.999, f"{label}: min_grad_cos={min_grad_cos} ({worst_name})"


def main() -> None:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    print(f"Running Safin2 C=1024 packed + P1-1 CuTe (H=16) parity on {torch.cuda.get_device_name(device)}", flush=True)

    test_u245_h16(device)
    test_u240_h16(device)

    for use_p11 in (False, True):
        tag = "p11" if use_p11 else "packed_only"
        test_formal_tayra_parity(device, lengths=[2048] * 8, read_history=False, use_p11_cute=use_p11, label=f"ord_8x2048_{tag}")
        test_formal_tayra_parity(device, lengths=[2048] * 8, read_history=True, use_p11_cute=use_p11, label=f"tayra_8x2048_{tag}")
        test_formal_tayra_parity(device, lengths=[16384], read_history=True, use_p11_cute=use_p11, label=f"tayra_1x16384_{tag}")
        test_formal_tayra_parity(
            device, lengths=[512, 2048, 3072, 1024], read_history=True, use_p11_cute=use_p11, label=f"tayra_mixed_{tag}"
        )

    print("PACKED_C1024_P11_PARITY_PASS", flush=True)


if __name__ == "__main__":
    main()
