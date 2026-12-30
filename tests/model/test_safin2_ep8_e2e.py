"""8-GPU FSDP2 + EP8 (DeepEP) end-to-end smoke test for full 40L Safin2-35B-A3B in XTuner."""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig, CELossContext
from xtuner.v1.model.moe.safin2 import Safin2_35B_A3BConfig, Safin2OptConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--doc-len", type=int, default=2048)
    p.add_argument(
        "--bench16-pack",
        type=str,
        default="none",
        choices=["none", "256k_short_mix", "256k_long_mix", "256k_mixed_8pack"],
        help="Use exact bench16 256k variable-length pack distributions sliced per rank",
    )
    p.add_argument(
        "--bench16-balance",
        type=str,
        default="none",
        choices=["none", "intra_pack", "cross_pack"],
        help="Safin2 cross-rank load balancing mode for --bench16-pack (default: none = contiguous slicing)",
    )
    p.add_argument(
        "--bench16-data-json",
        type=str,
        default=(
            "/mnt/shared-storage-user/llmit1/user/zhangcaixian/my_xtunner-v1/"
            "experiments/safin2_35b_a3b/bench16_master_b70d6d6/bench16/data.json"
        ),
    )
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--fsdp-no-sync", action="store_true", help="Skip FSDP2 gradient sync on non-final grad-accum microbatches")
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--recompute-ratio", type=float, default=1.0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-hc", action="store_true")
    p.add_argument("--compile-mixer", action="store_true")
    p.add_argument("--loglinear-fast", action="store_true")
    p.add_argument("--packed-c1024", action="store_true")
    p.add_argument("--safin2-opt", action="store_true")
    p.add_argument("--replay-layers", type=int, default=0)
    p.add_argument("--p01-cute", action="store_true")
    p.add_argument("--p01-cute-overlap", action="store_true")
    p.add_argument("--p02-cute", action="store_true")
    p.add_argument("--p11-cute", action="store_true")
    p.add_argument("--p12-cute", action="store_true")
    p.add_argument("--tag", type=str, default="run")
    p.add_argument("--profile-step", type=int, default=-1, help="Run torch.profiler on this 0-indexed step (-1=off)")
    return p.parse_args()


def _classify_cuda_kernel(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("nccl", "allgather", "reducescatter", "allreduce", "all_gather", "reduce_scatter")):
        return "fsdp_nccl_comm"
    if any(k in low for k in ("deep_ep", "intranode", "internode", "dispatch", "combine", "nvshmem", "cached_notify")):
        return "moe_deepep_comm"
    if any(k in low for k in ("tayra", "history_read", "snapshot", "anchor")):
        return "loglinear_tayra"
    if any(
        k in low
        for k in (
            "oja",
            "gdn",
            "gsa2",
            "chunk_bwd",
            "chunk_fwd",
            "bwd_dhu",
            "fwd_h",
            "kkt",
            "wy_",
            "causal_conv1d",
            "l2norm",
            "solve_tril",
            "recompute_w_u",
            "chunk_local_cumsum",
            "prepare_wy",
        )
    ):
        return "loglinear_gsa2"
    if any(k in low for k in ("grouped_gemm", "group_gemm", "gmm", "permute", "unpermute", "topk", "moe")):
        return "moe_compute"
    if any(k in low for k in ("adam", "multi_tensor")):
        return "optimizer"
    if any(k in low for k in ("gemm", "cublas", "cutlass", "nvjet", "triton_poi", "triton_red", "triton_per")):
        return "gemm_and_triton_other"
    return "other"


def _report_profile(prof: torch.profiler.profile, tag: str, step_dt: float) -> None:
    events = prof.key_averages()
    buckets: dict[str, float] = {}
    cuda_rows: list[tuple[float, int, str, str]] = []
    total_cuda_us = 0.0
    for ev in events:
        cuda_us = float(getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "self_cuda_time_total", 0.0))
        if cuda_us <= 0:
            continue
        bucket = _classify_cuda_kernel(ev.key)
        buckets[bucket] = buckets.get(bucket, 0.0) + cuda_us
        total_cuda_us += cuda_us
        cuda_rows.append((cuda_us, int(ev.count), bucket, ev.key))

    cuda_rows.sort(key=lambda x: x[0], reverse=True)
    print(
        f"[PROF_SUMMARY tag={tag}] step_wall={step_dt*1000:.1f}ms, total_self_cuda={total_cuda_us/1000:.1f}ms",
        flush=True,
    )
    for bname, bus in sorted(buckets.items(), key=lambda x: x[1], reverse=True):
        pct = (100.0 * bus / total_cuda_us) if total_cuda_us > 0 else 0.0
        print(f"  [BUCKET] {bname:24s}: {bus/1000:8.2f} ms ({pct:5.2f}%)", flush=True)
    print("  [TOP_25_CUDA_KERNELS]", flush=True)
    for idx, (cus, cnt, bname, kname) in enumerate(cuda_rows[:25], 1):
        pct = (100.0 * cus / total_cuda_us) if total_cuda_us > 0 else 0.0
        short = kname.replace("\n", " ")[:100]
        print(f"    {idx:2d}. {cus/1000:8.2f} ms ({pct:5.2f}%, n={cnt:5d}) [{bname}] {short}", flush=True)


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if rank == 0:
        print(
            f"[START] world={world_size}, layers={args.layers}, seq_len={args.seq_len}, "
            f"doc_len={args.doc_len}, recompute={args.recompute_ratio}, compile={args.compile}, "
            f"compile_hc={args.compile_hc}, safin2_opt={args.safin2_opt}",
            flush=True,
        )

    tayra_layers = [i for i in range(3, args.layers, 4)]
    model_cfg = Safin2_35B_A3BConfig(
        num_hidden_layers=args.layers,
        max_window_layers=args.layers,
        ep_size=world_size,
        expert_tp_size=1,
        dispatcher="deepep",
        safin2_opt=Safin2OptConfig(
            enabled=args.safin2_opt,
            replay_layers=args.replay_layers,
            p01_cute=args.p01_cute,
            p01_cute_overlap=args.p01_cute_overlap,
            p02_cute=args.p02_cute,
            p11_cute=args.p11_cute,
            p12_cute=args.p12_cute,
            compile_hc=args.compile_hc,
            compile_mixer=args.compile_mixer,
            loglinear_fast=args.loglinear_fast,
            packed_c1024=args.packed_c1024,
        ),
    )
    model_cfg.safin2_attn.safin_tayra_layers = tayra_layers

    fsdp_cfg = FSDPConfig(
        tp_size=1,
        ep_size=world_size,
        reshard_after_forward=True,
        recompute_ratio=args.recompute_ratio,
        torch_compile=args.compile,
    )

    t_build = time.perf_counter()
    with torch.device("meta"):
        model = model_cfg.build()
    model = model.fully_shard(fsdp_cfg)
    model.init_weights()
    dist.barrier()
    local_params = sum(
        (p.to_local().numel() if hasattr(p, "to_local") else p.numel()) for p in model.parameters()
    )
    if rank == 0:
        alloc_build = torch.cuda.memory_allocated(local_rank) / (1024**3)
        print(
            f"[BUILD_OK] built+sharded+init in {time.perf_counter() - t_build:.1f}s, "
            f"local_params={local_params / 1e9:.2f}B, alloc_after_build={alloc_build:.2f}GiB",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=5e-5,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    ce_loss_cfg = CELossConfig(mode="chunk")

    device = torch.device("cuda", local_rank)

    bench16_pack_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    if args.bench16_pack != "none":
        import json

        pack_lists = {
            "256k_long_mix": ["256k_long:106026", "256k_long:106043", "256k_long:106046", "256k_long:106047"],
            "256k_short_mix": ["256k_short:395938", "256k_short:395939", "256k_short:395952", "256k_short:395960"],
            "256k_mixed_8pack": [
                "256k_long:106026",
                "256k_short:395938",
                "256k_long:106043",
                "256k_short:395939",
                "256k_long:106046",
                "256k_short:395952",
                "256k_long:106047",
                "256k_short:395960",
            ],
        }
        with open(args.bench16_data_json) as f:
            b16_cases = json.load(f)["cases"]

        from xtuner.v1.model.moe.safin2.pack_balancer import (
            balance_multi_pack_lengths,
            balance_varlen_lengths,
            slice_pack_contiguous,
            summarize_balance,
        )

        raw_packs: list[list[int]] = []
        for pid in pack_lists[args.bench16_pack]:
            entry = b16_cases[pid]
            ns = entry.get("ns") or entry.get("lengths") or entry.get("docs") or entry["doc_lengths"]
            raw_packs.append([int(x) for x in ns])

        if args.bench16_balance == "none":
            step_rank_lens = [slice_pack_contiguous(ns, world_size, args.seq_len) for ns in raw_packs]
        elif args.bench16_balance == "intra_pack":
            step_rank_lens = [balance_varlen_lengths(ns, world_size, args.seq_len) for ns in raw_packs]
        elif args.bench16_balance == "cross_pack":
            step_rank_lens = balance_multi_pack_lengths(raw_packs, world_size, args.seq_len)
        else:
            raise ValueError(f"Unknown --bench16-balance: {args.bench16_balance}")

        for step_idx, per_rank in enumerate(step_rank_lens):
            local_lens = per_rank[rank]
            assert sum(local_lens) == args.seq_len, (
                f"Slice mismatch for step {step_idx} rank {rank}: {sum(local_lens)}"
            )
            cu_vals = [0]
            for ln in local_lens:
                cu_vals.append(cu_vals[-1] + ln)
            c_cpu = torch.tensor(cu_vals, dtype=torch.int32)
            c_gpu = c_cpu.to(device)
            p_ids = torch.cat([torch.arange(ln, device=device) for ln in local_lens]).unsqueeze(0)
            bench16_pack_slices.append((c_cpu, c_gpu, p_ids, max(local_lens)))
        if rank == 0:
            bal_summaries = [summarize_balance(per_rank) for per_rank in step_rank_lens]
            hw_ratios = [round(s["hist_w_max_over_avg"], 2) for s in bal_summaries]
            cost_ratios = [round(s["cost_max_over_avg"], 2) for s in bal_summaries]
            zero_anc = [s["anc_zero_ranks"] for s in bal_summaries]
            print(
                f"[BENCH16_PACK] mode={args.bench16_pack}, balance={args.bench16_balance}, "
                f"packs={len(bench16_pack_slices)}, rank0_docs={[len(x[0]) - 1 for x in bench16_pack_slices]}, "
                f"rank0_max_doc={[x[3] for x in bench16_pack_slices]}, "
                f"hw_max_over_avg={hw_ratios}, cost_max_over_avg={cost_ratios}, zero_anc_ranks={zero_anc}",
                flush=True,
            )
    else:
        assert args.seq_len % args.doc_len == 0
        num_docs = args.seq_len // args.doc_len
        cu_cpu = torch.arange(0, args.seq_len + 1, args.doc_len, dtype=torch.int32)
        cu = cu_cpu.to(device)
        pos_ids = torch.arange(args.doc_len, device=device).repeat(num_docs).unsqueeze(0)

    torch.cuda.reset_peak_memory_stats(device)
    step_times: list[float] = []
    step_losses: list[float] = []

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        use_prof = (step == args.profile_step) and (rank == 0)
        if use_prof:
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            prof.__enter__()
        else:
            prof = None

        loss_accum = 0.0
        try:
            for mb in range(args.grad_accum):
                if args.fsdp_no_sync and args.grad_accum > 1 and hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(mb == args.grad_accum - 1)
                torch.manual_seed(1000 + (step * args.grad_accum + mb) * 17 + rank)
                input_ids = torch.randint(0, model_cfg.vocab_size, (1, args.seq_len), dtype=torch.long, device=device)
                labels = input_ids.clone()

                if bench16_pack_slices:
                    s_cu_cpu, s_cu, s_pos_ids, s_max_len = bench16_pack_slices[
                        (step * args.grad_accum + mb) % len(bench16_pack_slices)
                    ]
                else:
                    s_cu_cpu, s_cu, s_pos_ids, s_max_len = cu_cpu, cu, pos_ids, args.doc_len

                seq_ctx = SequenceContext(
                    input_ids=input_ids,
                    position_ids=s_pos_ids,
                    cu_seq_lens_q=s_cu,
                    cu_seq_lens_k=s_cu,
                    cu_seq_lens_q_cpu=s_cu_cpu,
                    max_length_q=s_max_len,
                    max_length_k=s_max_len,
                    num_padding=0,
                )
                lm_loss_ctx = ce_loss_cfg.build(data={"shifted_labels": labels}, sp_mesh=None)
                assert lm_loss_ctx is not None
                lm_loss_ctx = CELossContext.build_batches([lm_loss_ctx])[0]

                out = model(seq_ctx=seq_ctx, loss_ctx={"lm": lm_loss_ctx})
                loss = out["loss"] / args.grad_accum
                loss_val_mb = float(loss.detach().float().item()) * args.grad_accum
                assert torch.isfinite(loss.detach()), f"Rank {rank} non-finite loss at step {step} mb {mb}: {loss_val_mb}"
                loss_accum += loss_val_mb
                if rank == 0 and step == 0 and mb == 0:
                    print(
                        f"[STEP 0 MEM] after_fwd={torch.cuda.memory_allocated(device)/(1024**3):.2f}GiB",
                        flush=True,
                    )
                loss.backward()
                del out, loss, lm_loss_ctx, seq_ctx
                if rank == 0 and step == 0 and mb == 0:
                    print(
                        f"[STEP 0 MEM] after_bwd={torch.cuda.memory_allocated(device)/(1024**3):.2f}GiB",
                        flush=True,
                    )
            optimizer.step()
            torch.cuda.synchronize()
        finally:
            if prof is not None:
                prof.__exit__(None, None, None)

        loss_val = loss_accum / args.grad_accum
        tokens_per_step = args.seq_len * args.grad_accum
        dt = time.perf_counter() - t0
        tgs = tokens_per_step / dt
        alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
        if step != args.profile_step:
            step_times.append(dt)
            step_losses.append(loss_val)
        if rank == 0:
            tag_prof = " [PROFILED]" if use_prof else ""
            print(
                f"[STEP {step}]{tag_prof} loss={loss_val:.6f}, step_time={dt:.3f}s, "
                f"tgs_per_gpu={tgs:.1f}, alloc_peak={alloc_gib:.2f}GiB, res_peak={res_gib:.2f}GiB",
                flush=True,
            )
            if prof is not None:
                _report_profile(prof, args.tag, dt)

    dist.barrier()
    if rank == 0:
        import statistics

        w = min(args.warmup, max(0, len(step_times) - 1))
        measured = step_times[w:]
        mean_dt = statistics.mean(measured)
        med_dt = statistics.median(measured)
        tokens_per_step = args.seq_len * args.grad_accum
        mean_tgs = tokens_per_step / mean_dt
        med_tgs = tokens_per_step / med_dt
        alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
        from xtuner.v1.model.moe.safin2.opt_bridge import (
            get_loglinear_fast_calls,
            get_p01_cute_calls,
            get_p11_u240_calls,
            get_p11_u245_calls,
            get_packed_c1024_calls,
        )

        print(
            f"[SUMMARY tag={args.tag}] measured_steps={len(measured)} (warmup={w}), "
            f"mean_dt={mean_dt:.3f}s, med_dt={med_dt:.3f}s, "
            f"mean_tgs={mean_tgs:.1f}, med_tgs={med_tgs:.1f}, "
            f"alloc_peak={alloc_gib:.2f}GiB, res_peak={res_gib:.2f}GiB, "
            f"loss_first={step_losses[0]:.6f}, loss_last={step_losses[-1]:.6f}, "
            f"loglinear_fast_calls={get_loglinear_fast_calls()}, p01_cute_calls={get_p01_cute_calls()}, "
            f"packed_c1024_calls={get_packed_c1024_calls()}, p11_u245_calls={get_p11_u245_calls()}, "
            f"p11_u240_calls={get_p11_u240_calls()}",
            flush=True,
        )
        print("EP8_E2E_SMOKE_PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
