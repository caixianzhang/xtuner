"""CPU smoke test for XTuner Safin2-35B-A3B model, HC, PLE, AnchorLayout, and Mixer."""

from unittest.mock import patch

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.safin2 import (
    Qwen4HCConfig,
    Qwen4PLEConfig,
    Safin2_35B_A3BConfig,
    Safin2AttentionConfig,
    Safin2MoE,
    Safin2MoEConfig,
    Safin2OptConfig,
)
from xtuner.v1.model.moe.safin2.anchor_layout import split_anchor_stream_bsh, strip_anchor_stream_bsh
from xtuner.v1.model.moe.safin2.hc import Qwen4GatedResidual
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def test_safin2_35b_config_geometry() -> None:
    cfg = Safin2_35B_A3BConfig()
    assert cfg.num_hidden_layers == 40
    assert cfg.hidden_size == 2048
    assert cfg.n_routed_experts == 256
    assert cfg.num_experts_per_tok == 8
    assert cfg.layers_type.count("linear_attention") == 30
    assert cfg.layers_type.count("full_attention") == 10
    assert [i for i, t in enumerate(cfg.layers_type) if t == "full_attention"] == list(range(3, 40, 4))
    assert cfg.hc is not None and cfg.hc.hc_count == 4 and cfg.hc.hc_lowrank == 256
    assert cfg.ple is not None and cfg.ple.ple_layer_ids == [2]
    print("PASS: test_safin2_35b_config_geometry")


def test_tiny_safin2_build_and_forward_backward_cpu() -> None:
    torch.manual_seed(42)
    cfg = Safin2MoEConfig(
        vocab_size=256,
        max_position_embeddings=128,
        pad_token_id=None,
        eos_token_id=2,
        num_hidden_layers=4,
        max_window_layers=4,
        hidden_size=64,
        intermediate_size=0,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=0,
        moe_intermediate_size=32,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        safin2_attn=Safin2AttentionConfig(
            num_key_heads=2,
            num_value_heads=4,
            key_head_dim=16,
            value_head_dim=16,
            full_key_head_dim=32,
            conv_kernel_dim=4,
            safin_slots=8,
            safin_tayra_chunk_size=4,
            safin_slot_rank=16,
            safin_gate_rank=8,
            safin_tayra_route_rank=8,
            safin_tayra_history_read_rank=8,
            safin_tayra_anchor_output_rank=4,
            safin_tayra_layers=[3],
            safin_backend="reference",
        ),
        hc=Qwen4HCConfig(hc_count=4, hc_lowrank=16),
        ple=Qwen4PLEConfig(
            ple_layer_ids=[2],
            ngram_size=3,
            heads_per_ngram=2,
            ple_conv_kernel_size=4,
            ple_embed_dim=32,
            ngram_vocab_size_base=64,
            ple_seed=1234,
        ),
        safin2_opt=Safin2OptConfig(enabled=False, compile_hc=False),
    )

    # On CPU-only dev nodes without CUDA driver, mock torch.cuda.Stream used by MoE.__init__
    with patch("torch.cuda.Stream", return_value=None):
        model = cfg.build()

    assert isinstance(model, Safin2MoE)
    assert model.layers["0"].ple is None
    assert model.layers["1"].ple is not None  # 1-based layer 2
    assert model.layers["3"].self_attn.tayra_enabled is True
    assert model.layers["0"].self_attn.tayra_enabled is False

    # Packed 2 documents of length 6 and 6 -> total 12 tokens, chunk_size=4 -> 1 + 1 = 2 anchors
    input_ids = torch.randint(0, 256, (1, 12), dtype=torch.long)
    cu = torch.tensor([0, 6, 12], dtype=torch.int32)
    seq_ctx = SequenceContext(
        input_ids=input_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=6,
        max_length_k=6,
        num_padding=0,
    )

    hidden = model.embed_tokens(input_ids)
    pos_ids = torch.cat((torch.arange(6), torch.arange(6))).unsqueeze(0)
    pos_emb = model.rotary_emb(hidden, pos_ids)

    x = model._expand_hc(hidden)
    x, layout = model._prepare_anchor_layout(x, seq_ctx)
    assert layout is not None and layout.anchor_count == 2
    assert x.shape == (1, 14, 4 * 64)

    # Run all 4 layers' PLE + HC + Safin2Mixer + Router + SharedExpert + HC combine on CPU
    for idx in range(4):
        layer = model.layers[str(idx)]
        if layer.ple is not None:
            text, anchors = split_anchor_stream_bsh(x, layout)
            text = text + layer.ple(text, input_ids)
            x = torch.cat((text, anchors), dim=1)

        attn_in, attn_h, attn_inj = layer.attn_hyper_connection(x)
        attn_out = layer.self_attn(
            hidden_states=layer.input_layernorm(attn_in),
            position_embeddings=pos_emb,
            seq_ctx=seq_ctx,
            anchor_layout=layout,
        )["projected_output"]
        x = Qwen4GatedResidual.combine(attn_out, attn_h, attn_inj)

        ffn_in, ffn_h, ffn_inj = layer.mlp_hyper_connection(x)
        normed_ffn = layer.post_attention_layernorm(ffn_in)
        shared_out = layer._shared_experts_forward(normed_ffn)
        x = Qwen4GatedResidual.combine(shared_out, ffn_h, ffn_inj)

    x = strip_anchor_stream_bsh(x, layout)
    x = model._collapse_hc(x)
    assert x.shape == (1, 12, 64)

    loss = x.float().pow(2).mean()
    loss.backward()

    checks = [
        ("layer0.in_proj_qkv", model.layers["0"].self_attn.in_proj_qkv.weight.grad),
        ("layer0.conv1d", model.layers["0"].self_attn.conv1d.weight.grad),
        ("layer0.hc_down", model.layers["0"].attn_hyper_connection.input_mix_weight_down.weight.grad),
        ("layer1.ple_key", model.layers["1"].ple.key_proj.weight.grad),
        ("layer3.tayra_qkv", model.layers["3"].self_attn.in_proj_qkv.weight.grad),
        ("layer3.out_proj", model.layers["3"].self_attn.out_proj.weight.grad),
        ("layer3.mlp_hc_down", model.layers["3"].mlp_hyper_connection.input_mix_weight_down.weight.grad),
    ]
    assert model.layers["3"].self_attn.anchor_out_proj is not None
    for name, grad in checks:
        assert grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(grad).all(), f"Non-finite gradient on {name}"
        assert grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    print(f"PASS: test_tiny_safin2_build_and_forward_backward_cpu (loss={loss.item():.6f})")


if __name__ == "__main__":
    test_safin2_35b_config_geometry()
    test_tiny_safin2_build_and_forward_backward_cpu()
    print("ALL_SAFIN2_CPU_TESTS_PASSED")
