"""Single-GPU CUDA smoke test for XTuner Safin2Mixer (real loglinear GSA2 + Tayra kernels)."""

import time

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.safin2 import (
    Qwen4HCConfig,
    Qwen4PLEConfig,
    Safin2AttentionConfig,
    Safin2MoEConfig,
    Safin2OptConfig,
)
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def main() -> None:
    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}", flush=True)

    # Verify core CUDA packages import cleanly on H200
    import cutlass
    import deep_ep
    import fla
    import triton
    from loglinear.gsa2_kernels import two_sided_rule2
    from loglinear.safin2.formal_tayra import formal_tayra_read

    print(
        f"STACK_OK: triton={triton.__version__}, fla={fla.__version__}, "
        f"cutlass={cutlass.__version__}, deep_ep={deep_ep.__file__}",
        flush=True,
    )
    assert callable(two_sided_rule2) and callable(formal_tayra_read)

    torch.manual_seed(42)
    # Use real Safin2 head/slot dims (Dk=128/256, Dv=256, M=256, chunk=1024) with 4 layers & small MoE
    cfg = Safin2MoEConfig(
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

    model = cfg.build().to(device=device, dtype=torch.bfloat16)
    model.init_weights()
    print("MODEL_BUILT_AND_INIT_ON_CUDA", flush=True)

    # Packed 2 documents: 2048 + 1024 = 3072 tokens (chunk_size=1024 -> 2 + 1 = 3 anchors, tests real Tayra history!)
    seq_len = 3072
    input_ids = torch.randint(0, 2048, (1, seq_len), dtype=torch.long, device=device)
    cu_cpu = torch.tensor([0, 2048, 3072], dtype=torch.int32)
    cu = cu_cpu.to(device)
    seq_ctx = SequenceContext(
        input_ids=input_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        cu_seq_lens_q_cpu=cu_cpu,
        max_length_q=2048,
        max_length_k=2048,
        num_padding=0,
    )

    t0 = time.perf_counter()
    hidden = model.embed_tokens(input_ids)
    pos_ids = torch.cat((torch.arange(2048, device=device), torch.arange(1024, device=device))).unsqueeze(0)
    pos_emb = model.rotary_emb(hidden, pos_ids)

    x = model._expand_hc(hidden)
    x, layout = model._prepare_anchor_layout(x, seq_ctx)
    assert layout is not None and layout.anchor_count == 3

    from xtuner.v1.model.moe.safin2.anchor_layout import strip_anchor_stream_bsh
    from xtuner.v1.model.moe.safin2.decoder_layer import _CURRENT_ANCHOR_LAYOUT

    tok = _CURRENT_ANCHOR_LAYOUT.set(layout)
    try:
        for idx in range(4):
            out = model.layers[str(idx)](
                hidden_states=x,
                position_embeddings=pos_emb,
                seq_ctx=seq_ctx,
            )
            x = out["hidden_states"]
    finally:
        _CURRENT_ANCHOR_LAYOUT.reset(tok)

    x = strip_anchor_stream_bsh(x, layout)
    x = model._collapse_hc(x)
    x = model.norm(x)
    loss = x.float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    res_gib = torch.cuda.max_memory_reserved() / (1024**3)

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    for name, p in [
        ("layer0.qkv", model.layers["0"].self_attn.in_proj_qkv.weight),
        ("layer1.ple", model.layers["1"].ple.key_proj.weight),
        ("layer3.tayra_qkv", model.layers["3"].self_attn.in_proj_qkv.weight),
        ("layer3.tayra_route", model.layers["3"].self_attn.tayra_route_proj[0].weight),
        ("layer3.tayra_hist_read", model.layers["3"].self_attn.tayra_history_read_proj[0].weight),
        ("layer3.experts_w1w3", model.layers["3"].experts.fused_w1w3.weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, (
            f"Bad grad on {name}"
        )

    print(
        f"CUDA_SMOKE_PASS: loss={loss.item():.6f}, time={dt:.2f}s, "
        f"alloc_peak={alloc_gib:.2f}GiB, res_peak={res_gib:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
