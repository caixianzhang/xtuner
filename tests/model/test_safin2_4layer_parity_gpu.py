"""4-layer full-stack Megatron (Qwen4ExpLayer + MoE + HC + PLE + Safin2Mixer) vs XTuner Safin2MoE parity test.

Compares 4 stacked layers (L0 GSA2, L1 GSA2+PLE, L2 GSA2, L3 Tayra history) with full MoE FFN
(Router + 8 routed experts top-2 + gated shared expert) + hyper_connection_mixer under identical
weights and identical packed BF16 inputs on H200 (TP=1).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.safin2 import (
    Qwen4HCConfig,
    Qwen4PLEConfig,
    Safin2AttentionConfig,
    Safin2MoEConfig,
    Safin2OptConfig,
)
from xtuner.v1.model.moe.safin2.anchor_layout import (
    append_anchor_stream_bsh,
    compute_anchor_layout,
    strip_anchor_stream_bsh,
)
from xtuner.v1.model.moe.safin2.decoder_layer import _CURRENT_ANCHOR_LAYOUT
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def _metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = bf.abs().max().item() if bf.numel() else 1.0
    max_rel = max_abs / max(denom, 1e-8)
    cos = 1.0 if (af.norm().item() == 0.0 and bf.norm().item() == 0.0) else float(
        torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
    )
    return max_abs, max_rel, cos


def _init_megatron_single_gpu() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29701")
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


def _make_mcore_config():
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(
        num_layers=4,
        hidden_size=512,
        ffn_hidden_size=256,
        num_attention_heads=4,
        kv_channels=256,
        layernorm_epsilon=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        add_bias_linear=False,
        perform_initialization=True,
        init_method_std=0.02,
        # MoE settings matching Qwen4/Safin2
        num_moe_experts=8,
        moe_ffn_hidden_size=256,
        moe_router_topk=2,
        moe_router_pre_softmax=False,
        moe_router_score_function="softmax",
        moe_router_dtype="fp32",
        moe_shared_expert_intermediate_size=256,
        moe_shared_expert_gate=True,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_aux_loss_coeff=0.0,
    )
    extras = dict(
        hf_config=SimpleNamespace(
            qwen4_attention_variant="safin2_v6",
            safin_slot_readout_study="read-noscale",
        ),
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[2],
        linear_attention_freq=[True, True, True, False],
        indexer_n_heads=None,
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
        linear_num_key_heads=4,
        linear_num_value_heads=8,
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


def _build_megatron_4layer(mcfg):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.spec_utils import ModuleSpec
    from mcore_bridge.model.gpts.qwen4_exp import Qwen4ExpLayer
    from mcore_bridge.model.modules.hyper_connection_gated import Qwen4ExpTextGatedResidual
    from mcore_bridge.model.modules.safin2 import MCoreSafin2Mixer

    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=mcfg.num_moe_experts,
        moe_grouped_gemm=True,
    )
    spec.submodules.input_layernorm = IdentityOp
    if hasattr(spec.submodules, "pre_mlp_layernorm"):
        spec.submodules.pre_mlp_layernorm = IdentityOp
    spec.submodules.self_attention = ModuleSpec(module=MCoreSafin2Mixer)

    layers = torch.nn.ModuleList(
        [Qwen4ExpLayer(mcfg, spec.submodules, layer_number=i + 1) for i in range(4)]
    ).cuda().to(torch.bfloat16)
    mixer = Qwen4ExpTextGatedResidual(mcfg, use_combine=False).cuda().to(torch.bfloat16)
    return layers, mixer


@torch.no_grad()
def _copy_4layer_weights(mg_layers, mg_mixer, xt_model) -> None:
    # Final HC mixer
    for k, p in xt_model.hyper_connection_mixer.named_parameters():
        p.copy_(dict(mg_mixer.named_parameters())[k].to(device=p.device, dtype=p.dtype))

    for i in range(4):
        ml = mg_layers[i]
        xl = xt_model.layers[str(i)]

        # HC attn & mlp
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            m_hc = dict(getattr(ml, hc_name).named_parameters())
            for k, p in getattr(xl, hc_name).named_parameters():
                p.copy_(m_hc[k].to(device=p.device, dtype=p.dtype))

        # PLE (layer 1)
        if ml.ple is not None:
            m_ple = dict(ml.ple.named_parameters())
            for k, p in xl.ple.named_parameters():
                p.copy_(m_ple[k].to(device=p.device, dtype=p.dtype))

        # Safin2Mixer
        m_attn = dict(ml.self_attention.named_parameters())
        for k, p in xl.self_attn.named_parameters():
            p.copy_(m_attn[k].to(device=p.device, dtype=p.dtype))

        # MoE Router gate
        xl.gate.weight.copy_(ml.mlp.router.weight.to(device=xl.gate.weight.device, dtype=xl.gate.weight.dtype))

        # MoE Routed Experts: Megatron TEGroupedMLP linear_fc1.weight{e} ([2*ffn, H]) & linear_fc2.weight{e} ([H, ffn])
        w1w3_list = []
        w2_list = []
        for e in range(xt_model.config.n_routed_experts):
            w13 = getattr(ml.mlp.experts.linear_fc1, f"weight{e}")
            w2 = getattr(ml.mlp.experts.linear_fc2, f"weight{e}")
            w1w3_list.append(w13)
            w2_list.append(w2)
        xl.experts.fused_w1w3.weight.copy_(torch.cat(w1w3_list, dim=0).to(dtype=xl.experts.fused_w1w3.weight.dtype))
        xl.experts.fused_w2.weight.copy_(torch.cat(w2_list, dim=0).to(dtype=xl.experts.fused_w2.weight.dtype))

        # Shared expert + gate
        sh_fc1 = ml.mlp.shared_experts.linear_fc1.weight  # [2*ffn, H] -> (gate_proj, up_proj)
        g_w, u_w = sh_fc1.chunk(2, dim=0)
        xl.shared_experts.gate_proj.weight.copy_(g_w.to(dtype=xl.shared_experts.gate_proj.weight.dtype))
        xl.shared_experts.up_proj.weight.copy_(u_w.to(dtype=xl.shared_experts.up_proj.weight.dtype))
        xl.shared_experts.down_proj.weight.copy_(
            ml.mlp.shared_experts.linear_fc2.weight.to(dtype=xl.shared_experts.down_proj.weight.dtype)
        )
        xl.shared_expert_gate.weight.copy_(
            ml.mlp.shared_experts.gate_weight.to(dtype=xl.shared_expert_gate.weight.dtype)
        )


def main() -> None:
    os.environ["PLE_FUSED_KERNEL"] = "0"
    os.environ["PLE_CPU_OFFLOAD"] = "0"
    os.environ["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "0"

    orig_mcore_bridge = (
        "/mnt/shared-storage-user/llmit1/user/zhangcaixian/safin2_uv_env/overlays/swift_root/third_party/mcore-bridge/src"
    )
    if os.path.isdir(orig_mcore_bridge) and orig_mcore_bridge not in sys.path:
        sys.path.insert(0, orig_mcore_bridge)

    _init_megatron_single_gpu()
    torch.manual_seed(123)

    mcfg = _make_mcore_config()
    mg_layers, mg_mixer = _build_megatron_4layer(mcfg)

    xt_cfg = Safin2MoEConfig(
        vocab_size=2048,
        max_position_embeddings=8192,
        pad_token_id=None,
        eos_token_id=2,
        num_hidden_layers=4,
        max_window_layers=4,
        hidden_size=512,
        intermediate_size=0,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=0,
        moe_intermediate_size=256,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        safin2_attn=Safin2AttentionConfig(
            num_key_heads=4,
            num_value_heads=8,
            key_head_dim=128,
            value_head_dim=128,
            full_key_head_dim=256,
            conv_kernel_dim=4,
            safin_slots=256,
            safin_tayra_chunk_size=1024,
            safin_slot_rank=128,
            safin_gate_rank=32,
            safin_tayra_route_rank=64,
            safin_tayra_history_read_rank=64,
            safin_tayra_anchor_output_rank=16,
            safin_tayra_layers=[3],
            safin_backend="auto",
        ),
        hc=Qwen4HCConfig(hc_count=4, hc_lowrank=64),
        ple=Qwen4PLEConfig(
            ple_layer_ids=[2],
            ngram_size=3,
            heads_per_ngram=8,
            ple_conv_kernel_size=4,
            ple_embed_dim=512,
            ngram_vocab_size_base=1024,
            ple_seed=1234,
        ),
        safin2_opt=Safin2OptConfig(enabled=False, compile_hc=False),
    )
    xt_model = xt_cfg.build().cuda().to(torch.bfloat16)
    xt_model.init_weights()
    _copy_4layer_weights(mg_layers, mg_mixer, xt_model)

    # Packed 2 documents: 2048 + 1024 = 3072 tokens -> 3 anchors
    from megatron.core.packed_seq_params import PackedSeqParams

    T = 3072
    input_ids = torch.randint(0, 2048, (1, T), device="cuda", dtype=torch.long)
    cu_cpu = torch.tensor([0, 2048, 3072], dtype=torch.int32)
    cu = cu_cpu.cuda()
    psp = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=2048, max_seqlen_kv=2048)
    seq_ctx = SequenceContext(
        input_ids=input_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        cu_seq_lens_q_cpu=cu_cpu,
        max_length_q=2048,
        max_length_k=2048,
        num_padding=0,
    )
    layout = compute_anchor_layout(seq_ctx, T, chunk_size=1024)
    pos_ids = torch.cat((torch.arange(2048, device="cuda"), torch.arange(1024, device="cuda"))).unsqueeze(0)

    x0_bsh = torch.randn(1, T, 512, device="cuda", dtype=torch.bfloat16)
    dy_bsh = torch.randn_like(x0_bsh)

    # ---- Standalone single-layer MoE FFN parity diagnostic (identical input) ----
    x_mlp_bsh = torch.randn(1, 512, 512, device="cuda", dtype=torch.bfloat16)
    ml0 = mg_layers[0]
    xl0 = xt_model.layers["0"]
    # Megatron MLP expects [S, B, H]
    mg_mlp_out = ml0.mlp(x_mlp_bsh.transpose(0, 1).contiguous())
    if isinstance(mg_mlp_out, tuple):
        mg_mlp_out = mg_mlp_out[0]
    mg_mlp_out = mg_mlp_out.transpose(0, 1).contiguous()
    # XTuner MoE: gate + experts + shared_experts
    r_xt = xl0.gate(x_mlp_bsh)
    pre_d = xl0.dispatcher.dispatch_preprocess(
        hidden_states=x_mlp_bsh.view(-1, 512), topk_ids=r_xt["topk_ids"], topk_weights=r_xt["topk_weights"]
    )
    disp = xl0.dispatcher.dispatch(pre_dispatched=pre_d, topk_weights=r_xt["topk_weights"], decoding=False)
    post_d = xl0.dispatcher.dispatch_postprocess(pre_dispatched=pre_d, dispatched=disp)
    exp_out = xl0.experts(post_d["hidden_states"], post_d["tokens_per_expert"], decoding=False)
    pre_c = xl0.dispatcher.combine_preprocess(
        hidden_states=exp_out, pre_dispatched=pre_d, dispatched=disp, post_dispatched=post_d, decoding=False
    )
    comb = xl0.dispatcher.combine(
        pre_dispatched=pre_d, dispatched=disp, post_dispatched=post_d, pre_combined=pre_c, decoding=False
    )
    post_c = xl0.dispatcher.combine_postprocess(
        pre_dispatched=pre_d, dispatched=disp, post_dispatched=post_d, pre_combined=pre_c, combined=comb
    )
    routed_xt = post_c["hidden_states"].view_as(x_mlp_bsh)
    shared_xt = xl0._shared_experts_forward(x_mlp_bsh)
    xt_mlp_out = routed_xt + shared_xt

    # Also compare router topk_ids & shared expert separately
    mg_probs, mg_routing_map = ml0.mlp.router(x_mlp_bsh.transpose(0, 1).contiguous())
    mg_topk_ids = mg_routing_map.nonzero(as_tuple=False)[:, 1].view(512, 2).sort(dim=-1).values
    xt_topk_ids = r_xt["topk_ids"].sort(dim=-1).values
    flipped = int((mg_topk_ids != xt_topk_ids).any(dim=-1).sum().item())
    mg_sh = ml0.mlp.shared_experts(x_mlp_bsh.transpose(0, 1).contiguous()).transpose(0, 1).contiguous()
    ma_sh, _, cos_sh = _metrics(shared_xt, mg_sh)
    ma_mlp, mr_mlp, cos_mlp = _metrics(xt_mlp_out, mg_mlp_out)
    print(
        f"[DIAG MoE L0] router_flipped={flipped}/512 | "
        f"shared: max_abs={ma_sh:.2e} cos={cos_sh:.6f} | "
        f"total_mlp: max_abs={ma_mlp:.2e} rel={mr_mlp:.2e} cos={cos_mlp:.6f}",
        flush=True,
    )

    # ---- Megatron 4-layer stack ----
    x_mg_in = x0_bsh.detach().clone().requires_grad_(True)
    h_mg = x_mg_in.repeat(1, 1, 4)  # [1, T, 4*H]
    h_mg = append_anchor_stream_bsh(h_mg, mg_layers[0].self_attention.tayra_anchor_embedding, layout)
    h_mg = h_mg.transpose(0, 1).contiguous()  # [T+A, 1, 4*H]
    mg_layer_outs = []
    for i in range(4):
        h_mg, _ = mg_layers[i](h_mg, packed_seq_params=psp, input_ids=input_ids)
        mg_layer_outs.append(h_mg.transpose(0, 1).contiguous())
    h_mg_text = h_mg[:T].transpose(0, 1).contiguous()
    y_mg = mg_mixer(h_mg_text)
    loss_mg = (y_mg.float() * dy_bsh.float()).sum()
    loss_mg.backward()

    # ---- XTuner 4-layer stack ----
    x_xt_in = x0_bsh.detach().clone().requires_grad_(True)
    pos_emb = xt_model.rotary_emb(x_xt_in, pos_ids)
    h_xt = xt_model._expand_hc(x_xt_in)
    h_xt = append_anchor_stream_bsh(h_xt, xt_model.layers["0"].self_attn.tayra_anchor_embedding, layout)
    tok = _CURRENT_ANCHOR_LAYOUT.set(layout)
    xt_layer_outs = []
    try:
        for i in range(4):
            h_xt = xt_model.layers[str(i)](
                hidden_states=h_xt, position_embeddings=pos_emb, seq_ctx=seq_ctx
            )["hidden_states"]
            xt_layer_outs.append(h_xt)
    finally:
        _CURRENT_ANCHOR_LAYOUT.reset(tok)
    h_xt_text = strip_anchor_stream_bsh(h_xt, layout)
    y_xt = xt_model._collapse_hc(h_xt_text)
    loss_xt = (y_xt.float() * dy_bsh.float()).sum()
    loss_xt.backward()

    for i in range(4):
        ma, mr, cos = _metrics(xt_layer_outs[i], mg_layer_outs[i])
        # Also print p99 abs diff to distinguish isolated routing flips from systematic drift
        diff_i = (xt_layer_outs[i].float() - mg_layer_outs[i].float()).abs().reshape(-1)
        p99 = float(torch.quantile(diff_i, 0.99).item())
        p999 = float(torch.quantile(diff_i, 0.999).item())
        print(
            f"[LAYER {i}] out: max_abs={ma:.2e} p999={p999:.2e} p99={p99:.2e} rel={mr:.2e} cos={cos:.6f}",
            flush=True,
        )

    ma_y, mr_y, cos_y = _metrics(y_xt, y_mg)
    ma_dx, mr_dx, cos_dx = _metrics(x_xt_in.grad, x_mg_in.grad)
    dx_diff = (x_xt_in.grad.float() - x_mg_in.grad.float()).abs().reshape(-1)
    dx_p99 = float(torch.quantile(dx_diff, 0.99).item())
    print(
        f"[4L STACK] final_out: max_abs={ma_y:.2e} rel={mr_y:.2e} cos={cos_y:.6f} | "
        f"loss_xt={loss_xt.item():.4f} vs loss_mg={loss_mg.item():.4f} | "
        f"dx: max_abs={ma_dx:.2e} p99={dx_p99:.2e} cos={cos_dx:.6f}",
        flush=True,
    )
    assert cos_y > 0.9990 and cos_dx > 0.9990
    print("4LAYER_FULL_STACK_PARITY_PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
