"""Single-GPU H200 numerical parity test: XTuner Safin2 modules vs original mcore_bridge modules.

Compares forward outputs, input gradients, and all parameter gradients under identical weights
and identical packed BF16 inputs for:
  1. Qwen4GatedResidual (HC)
  2. Qwen4PLELayer (PLE, packed multi-doc)
  3. Safin2Mixer ordinary GSA2 layer (packed multi-doc + cross-layer anchors)
  4. Safin2Mixer Tayra history layer (packed multi-doc + 3 anchors + full_self_value + branch_norm)
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.safin2 import (
    Qwen4GatedResidual,
    Qwen4HCConfig,
    Qwen4PLEConfig,
    Qwen4PLELayer,
    Safin2AttentionConfig,
    Safin2Mixer,
)
from xtuner.v1.model.moe.safin2.anchor_layout import compute_anchor_layout


def _metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = bf.abs().max().item() if bf.numel() else 1.0
    max_rel = max_abs / max(denom, 1e-8)
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        cos = 1.0
    else:
        cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    return max_abs, max_rel, cos


def _init_megatron_single_gpu() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29699")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    torch.cuda.set_device(0)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
        model_parallel_cuda_manual_seed(42)


def _make_mcore_config(hidden_size: int = 512, num_key_heads: int = 4):
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(
        num_layers=4,
        hidden_size=hidden_size,
        num_attention_heads=num_key_heads,
        kv_channels=256,
        layernorm_epsilon=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        add_bias_linear=False,
        perform_initialization=True,
        init_method_std=0.02,
    )
    extras = dict(
        hf_config=SimpleNamespace(
            qwen4_attention_variant="safin2_v6",
            safin_slot_readout_study="read-noscale",
        ),
        hc_count=4,
        hc_lowrank=64,
        # PLE
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        ple_embed_dim=512,
        ngram_vocab_size_base=1024,
        padded_vocab_size=2048,
        eos_token_id=2,
        split_ngram_parts=1,
        ple_seed=1234,
        make_ngram_vocab_size_divisible_by=1,
        # Safin2 v6
        linear_num_key_heads=num_key_heads,
        linear_num_value_heads=2 * num_key_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        safin_gsa2_layers=[0, 1, 2, 3],
        safin_tayra_layers=[3],
        safin_full_source_layers=[3],
        safin_full_self_value_layers=[3],
        safin_slots=256,
        safin_tayra_chunk_size=1024,
        safin_slot_rank=128,
        safin_gate_rank=32,
        safin_norm_groups=1,
        safin_backend="auto",
        safin_full_qk_norm="rms",
        safin_query_conv=False,
        safin_tayra_query_lora="route_only",
        safin_tayra_anchor_mode="cross_layer",
        safin_tayra_archive_mode="fixed",
        safin_direct_controls=True,
        safin_tayra_gsa2_output=True,
        safin_tayra_branch_norm=True,
        safin_tayra_output_sigmoid=True,
        safin_gsa2_output_sigmoid=True,
        safin_tayra_route_rank=64,
        safin_tayra_history_read_rank=64,
        safin_gsa2_anchor_output=True,
        safin_tayra_anchor_output_rank=16,
    )
    for k, v in extras.items():
        setattr(cfg, k, v)
    return cfg


def _copy_matching_weights(ref_mod: torch.nn.Module, xt_mod: torch.nn.Module) -> list[str]:
    ref_sd = dict(ref_mod.named_parameters())
    xt_sd = dict(xt_mod.named_parameters())
    matched = []
    with torch.no_grad():
        for name, p in xt_sd.items():
            if name in ref_sd:
                p.copy_(ref_sd[name].to(device=p.device, dtype=p.dtype))
                matched.append(name)
            elif name == "ngram_embedding.weight" and "ple_embedding.ngram_embedding.weight" in ref_sd:
                p.copy_(ref_sd["ple_embedding.ngram_embedding.weight"].to(device=p.device, dtype=p.dtype))
                matched.append(name)
    return matched


def test_hc_parity(mcfg: SimpleNamespace) -> None:
    from mcore_bridge.model.modules.hyper_connection_gated import Qwen4ExpTextGatedResidual

    torch.manual_seed(11)
    ref = Qwen4ExpTextGatedResidual(mcfg, use_combine=True).cuda().to(torch.bfloat16)
    xt = Qwen4GatedResidual(
        mcfg.hidden_size,
        Qwen4HCConfig(hc_count=mcfg.hc_count, hc_lowrank=mcfg.hc_lowrank, rms_norm_eps=mcfg.layernorm_epsilon),
        use_combine=True,
    ).cuda().to(torch.bfloat16)
    matched = _copy_matching_weights(ref, xt)
    assert len(matched) == 4, f"Expected 4 HC params matched, got {matched}"

    x_ref = torch.randn(1, 512, mcfg.hc_count * mcfg.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_xt = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(1, 512, mcfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    dw_inj = torch.randn(1, 512, mcfg.hc_count, device="cuda", dtype=torch.bfloat16)

    m_ref, _, inj_ref = ref(x_ref)
    m_xt, _, inj_xt = xt(x_xt)
    (m_ref * dy).sum().add((inj_ref * dw_inj).sum()).backward()
    (m_xt * dy).sum().add((inj_xt * dw_inj).sum()).backward()

    ma_m, mr_m, cos_m = _metrics(m_xt, m_ref)
    ma_i, mr_i, cos_i = _metrics(inj_xt, inj_ref)
    ma_dx, mr_dx, cos_dx = _metrics(x_xt.grad, x_ref.grad)
    max_g_abs, min_g_cos = 0.0, 1.0
    ref_p = dict(ref.named_parameters())
    for k, p in xt.named_parameters():
        ga, _, gc = _metrics(p.grad, ref_p[k].grad)
        max_g_abs = max(max_g_abs, ga)
        min_g_cos = min(min_g_cos, gc)

    print(
        f"[PARITY HC]    mixed: max_abs={ma_m:.2e} cos={cos_m:.6f} | "
        f"inj: max_abs={ma_i:.2e} cos={cos_i:.6f} | "
        f"dx: max_abs={ma_dx:.2e} cos={cos_dx:.6f} | "
        f"dw_worst: max_abs={max_g_abs:.2e} min_cos={min_g_cos:.6f}",
        flush=True,
    )
    assert cos_m > 0.9999 and cos_i > 0.9999 and cos_dx > 0.9999 and min_g_cos > 0.9999


def test_ple_parity(mcfg: SimpleNamespace) -> None:
    from megatron.core.packed_seq_params import PackedSeqParams
    from mcore_bridge.model.modules.ple import Qwen4ExpTextPLELayer

    os.environ["PLE_FUSED_KERNEL"] = "0"  # compare eager torch math first
    os.environ["PLE_CPU_OFFLOAD"] = "0"
    os.environ["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "0"
    torch.manual_seed(22)
    ref = Qwen4ExpTextPLELayer(mcfg, ple_layer_index=0).cuda().to(torch.bfloat16)
    xt = Qwen4PLELayer(
        hidden_size=mcfg.hidden_size,
        hc_cfg=Qwen4HCConfig(hc_count=mcfg.hc_count, hc_lowrank=mcfg.hc_lowrank, rms_norm_eps=mcfg.layernorm_epsilon),
        ple_cfg=Qwen4PLEConfig(
            ple_layer_ids=[2],
            ngram_size=mcfg.ngram_size,
            heads_per_ngram=mcfg.heads_per_ngram,
            ple_conv_kernel_size=mcfg.ple_conv_kernel_size,
            ple_embed_dim=mcfg.ple_embed_dim,
            ngram_vocab_size_base=mcfg.ngram_vocab_size_base,
            ple_seed=mcfg.ple_seed,
        ),
        vocab_size=mcfg.padded_vocab_size,
        eos_token_id=mcfg.eos_token_id,
        ple_layer_index=0,
        rms_norm_eps=mcfg.layernorm_epsilon,
    ).cuda().to(torch.bfloat16)
    matched = _copy_matching_weights(ref, xt)
    assert len(matched) == 7, f"Expected 7 PLE params matched, got {matched}"

    # Packed 2 documents: 128 + 64 = 192 tokens
    T = 192
    input_ids = torch.randint(0, mcfg.padded_vocab_size, (1, T), device="cuda", dtype=torch.long)
    cu = torch.tensor([0, 128, 192], device="cuda", dtype=torch.int32)
    psp = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=128, max_seqlen_kv=128)

    x_bsh = torch.randn(1, T, mcfg.hc_count * mcfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    x_ref = x_bsh.transpose(0, 1).contiguous().detach().requires_grad_(True)  # [T, 1, nH]
    x_xt = x_bsh.detach().clone().requires_grad_(True)  # [1, T, nH]
    dy_bsh = torch.randn_like(x_bsh)

    y_ref = ref(x_ref, input_ids, psp).transpose(0, 1).contiguous()
    y_xt = xt(x_xt, input_ids, offsets=(0, 128, 192))

    (y_ref * dy_bsh).sum().backward()
    (y_xt * dy_bsh).sum().backward()

    ma_y, mr_y, cos_y = _metrics(y_xt, y_ref)
    ma_dx, _, cos_dx = _metrics(x_xt.grad, x_ref.grad.transpose(0, 1))
    max_g_abs, min_g_cos = 0.0, 1.0
    ref_p = dict(ref.named_parameters())
    for k, p in xt.named_parameters():
        ga, _, gc = _metrics(p.grad, ref_p[k].grad)
        max_g_abs = max(max_g_abs, ga)
        min_g_cos = min(min_g_cos, gc)

    print(
        f"[PARITY PLE]   out: max_abs={ma_y:.2e} rel={mr_y:.2e} cos={cos_y:.6f} | "
        f"dx: max_abs={ma_dx:.2e} cos={cos_dx:.6f} | "
        f"dw_worst: max_abs={max_g_abs:.2e} min_cos={min_g_cos:.6f}",
        flush=True,
    )
    assert cos_y > 0.9999 and cos_dx > 0.9999 and min_g_cos > 0.9999


def test_mixer_parity(mcfg: SimpleNamespace, layer_idx: int, label: str) -> None:
    from megatron.core.packed_seq_params import PackedSeqParams
    from mcore_bridge.model.modules.safin2 import MCoreSafin2Mixer

    torch.manual_seed(33 + layer_idx)
    ref = MCoreSafin2Mixer(mcfg, layer_number=layer_idx + 1).cuda().to(torch.bfloat16)
    attn_cfg = Safin2AttentionConfig(
        num_key_heads=mcfg.linear_num_key_heads,
        num_value_heads=mcfg.linear_num_value_heads,
        key_head_dim=mcfg.linear_key_head_dim,
        value_head_dim=mcfg.linear_value_head_dim,
        full_key_head_dim=mcfg.kv_channels,
        conv_kernel_dim=mcfg.linear_conv_kernel_dim,
        rms_norm_eps=mcfg.layernorm_epsilon,
        safin_slots=mcfg.safin_slots,
        safin_tayra_chunk_size=mcfg.safin_tayra_chunk_size,
        safin_slot_rank=mcfg.safin_slot_rank,
        safin_gate_rank=mcfg.safin_gate_rank,
        safin_norm_groups=mcfg.safin_norm_groups,
        safin_backend=mcfg.safin_backend,
        safin_tayra_layers=mcfg.safin_tayra_layers,
    )
    xt = Safin2Mixer(attn_cfg, hidden_size=mcfg.hidden_size, layer_idx=layer_idx).cuda().to(torch.bfloat16)
    matched = _copy_matching_weights(ref, xt)
    ref_names = set(dict(ref.named_parameters()).keys())
    xt_names = set(dict(xt.named_parameters()).keys())
    assert ref_names == xt_names, f"Param name mismatch: only_ref={ref_names - xt_names}, only_xt={xt_names - ref_names}"

    # Packed 2 documents: 2048 + 1024 = 3072 tokens -> 2 + 1 = 3 anchors
    T = 3072
    cu_cpu = torch.tensor([0, 2048, 3072], dtype=torch.int32)
    cu = cu_cpu.cuda()
    psp = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=2048, max_seqlen_kv=2048)
    seq_ctx = SequenceContext(
        input_ids=None,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        cu_seq_lens_q_cpu=cu_cpu,
        max_length_q=2048,
        max_length_k=2048,
        num_padding=0,
    )
    layout = compute_anchor_layout(seq_ctx, T, chunk_size=mcfg.safin_tayra_chunk_size)
    assert layout.anchor_count == 3

    x_bsh = torch.randn(1, T + layout.local_anchor_count, mcfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    x_ref = x_bsh.transpose(0, 1).contiguous().detach().requires_grad_(True)
    x_xt = x_bsh.detach().clone().requires_grad_(True)
    dy_bsh = torch.randn_like(x_bsh)

    y_ref, _ = ref(x_ref, packed_seq_params=psp)
    y_ref = y_ref.transpose(0, 1).contiguous()
    y_xt = xt(x_xt, seq_ctx=seq_ctx, anchor_layout=layout)["projected_output"]

    (y_ref * dy_bsh).sum().backward()
    (y_xt * dy_bsh).sum().backward()

    ma_y, mr_y, cos_y = _metrics(y_xt, y_ref)
    ma_yt, _, cos_yt = _metrics(y_xt[:, :T], y_ref[:, :T])
    ma_ya, _, cos_ya = _metrics(y_xt[:, T:], y_ref[:, T:])
    ma_dx, _, cos_dx = _metrics(x_xt.grad, x_ref.grad.transpose(0, 1))

    max_g_abs, min_g_cos, worst_name = 0.0, 1.0, ""
    ref_p = dict(ref.named_parameters())
    for k, p in xt.named_parameters():
        if p.grad is None and ref_p[k].grad is None:
            continue
        assert p.grad is not None and ref_p[k].grad is not None, f"Grad presence mismatch on {k}"
        ga, _, gc = _metrics(p.grad, ref_p[k].grad)
        if ga > max_g_abs:
            max_g_abs = ga
            worst_name = k
        if gc < min_g_cos:
            min_g_cos = gc
        if gc < 0.9999:
            print(
                f"  [GRAD DIFF {label}] {k:35s} max_abs={ga:.2e} cos={gc:.6f} "
                f"norm_xt={p.grad.float().norm().item():.3e} norm_ref={ref_p[k].grad.float().norm().item():.3e}",
                flush=True,
            )

    print(
        f"[PARITY {label:6s}] params={len(matched)} | out_text: max_abs={ma_yt:.2e} cos={cos_yt:.6f} | "
        f"out_anch: max_abs={ma_ya:.2e} cos={cos_ya:.6f} | dx: max_abs={ma_dx:.2e} cos={cos_dx:.6f} | "
        f"dw_worst({worst_name}): max_abs={max_g_abs:.2e} min_cos={min_g_cos:.6f}",
        flush=True,
    )
    assert cos_y > 0.9995 and cos_dx > 0.9995 and min_g_cos > 0.9990


def main() -> None:
    # Ensure original mcore_bridge source is importable (readonly)
    orig_mcore_bridge = (
        "/mnt/shared-storage-user/llmit1/user/zhangcaixian/safin2_uv_env/overlays/swift_root/third_party/mcore-bridge/src"
    )
    if os.path.isdir(orig_mcore_bridge) and orig_mcore_bridge not in sys.path:
        sys.path.insert(0, orig_mcore_bridge)

    _init_megatron_single_gpu()
    mcfg = _make_mcore_config()

    test_hc_parity(mcfg)
    test_ple_parity(mcfg)
    test_mixer_parity(mcfg, layer_idx=0, label="GSA2")
    test_mixer_parity(mcfg, layer_idx=3, label="TAYRA")
    print("ALL_PARITY_TESTS_PASSED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
