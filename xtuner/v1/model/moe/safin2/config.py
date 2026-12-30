# Copyright (c) OpenMMLab. All rights reserved.
"""Configuration classes for Safin2-35B-A3B (Qwen4-35B-A3B Safin2 v6) in XTuner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, Field, computed_field

from xtuner.v1.float8.config import Float8Config
from xtuner.v1.model.moe.moe import BalancingLossConfig, MoEConfig, ZLossConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig

if TYPE_CHECKING:
    from .mixer import Safin2Mixer
    from .safin2 import Safin2MoE


class Qwen4HCConfig(BaseModel):
    """Low-rank gated Hyper-Connection configuration (Qwen4 style)."""

    model_config = ConfigDict(extra="forbid")

    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6


class Qwen4PLEConfig(BaseModel):
    """Per-Layer Embedding (hashed n-gram) configuration."""

    model_config = ConfigDict(extra="forbid")

    ple_layer_ids: list[int] = Field(default_factory=lambda: [2])
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ple_conv_kernel_size: int = 4
    ple_embed_dim: int = 2048
    ngram_vocab_size_base: int = 65536
    ple_seed: int = 1234


class Safin2OptConfig(BaseModel):
    """Orthogonal opt-in switches for Safin2 system and PR #8 CuTe operator optimizations."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    replay_layers: int = 0
    preset: str = "all_with_p01_p1"
    p01_cute: bool = False
    p01_cute_overlap: bool = False
    p02_cute: bool = False
    p11_cute: bool = False
    p12_cute: bool = False
    compile_hc: bool = False
    compile_mixer: bool = False
    loglinear_fast: bool = False
    packed_c1024: bool = False
    kv_replay_skip: bool = False
    leaf_replay_skip: bool = False
    kv_replay_capture_intermediates: bool = True
    bench16_workspace: str = (
        "/mnt/shared-storage-user/llmit1/user/zhangcaixian/my_xtunner-v1/"
        "experiments/safin2_35b_a3b/bench16_workspace"
    )


class Safin2AttentionConfig(BaseModel):
    """GSA2 + Tayra attention configuration for Safin2 v6."""

    model_config = ConfigDict(title="Safin2 attention config for xtuner", extra="forbid")

    num_key_heads: int = 16
    num_value_heads: int = 32
    key_head_dim: int = 128
    value_head_dim: int = 128
    full_key_head_dim: int = 256
    conv_kernel_dim: int = 4
    rms_norm_eps: float = 1e-6

    safin_slots: int = 256
    safin_tayra_chunk_size: int = 1024
    safin_slot_rank: int = 128
    safin_gate_rank: int = 32
    safin_norm_groups: int = 1
    safin_backend: Literal["auto", "chunk", "reference"] = "auto"
    safin_full_qk_norm: Literal["rms", "unit_l2", "weighted_l2"] = "rms"
    safin_query_conv: bool = False
    safin_tayra_query_lora: Literal["route_only", "shared"] = "route_only"
    safin_tayra_anchor_mode: Literal["cross_layer", "layer_local"] = "cross_layer"
    safin_tayra_archive_mode: Literal["fixed", "turn"] = "fixed"
    safin_direct_controls: bool = True
    safin_tayra_gsa2_output: bool = True
    safin_tayra_branch_norm: bool = True
    safin_tayra_output_sigmoid: bool = True
    safin_gsa2_output_sigmoid: bool = True
    safin_tayra_route_rank: int = 64
    safin_tayra_history_read_rank: int = 64
    safin_gsa2_anchor_output: bool = True
    safin_tayra_anchor_output_rank: int = 16
    safin_tayra_layers: list[int] = Field(default_factory=lambda: list(range(3, 40, 4)))

    def build(
        self,
        hidden_size: int,
        layer_idx: int = 0,
        float8_cfg: Float8Config | None = None,
        **kwargs,
    ) -> "Safin2Mixer":
        from .mixer import Safin2Mixer

        return Safin2Mixer(
            config=self,
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            float8_cfg=float8_cfg,
        )


class Safin2MoEConfig(MoEConfig):
    """XTuner MoE configuration for Safin2-35B-A3B v6."""

    with_shared_expert_gate: bool = True
    rms_norm_type: Literal["default", "zero_centered"] = "zero_centered"
    safin2_attn: Safin2AttentionConfig = Field(default_factory=Safin2AttentionConfig)
    hc: Qwen4HCConfig | None = Field(default_factory=Qwen4HCConfig)
    ple: Qwen4PLEConfig | None = Field(default_factory=Qwen4PLEConfig)
    safin2_opt: Safin2OptConfig = Field(default_factory=Safin2OptConfig)

    # Keep placeholder attention field satisfied for base TransformerConfig validation
    attention: MHAConfig = Field(
        default_factory=lambda: MHAConfig(
            with_gate=True,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            qk_norm=True,
            rms_norm_eps=1e-6,
            rms_norm_type="zero_centered",
        )
    )

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:
        tayra_set = set(self.safin2_attn.safin_tayra_layers)
        return ["full_attention" if i in tayra_set else "linear_attention" for i in range(self.num_hidden_layers)]

    def build(self) -> "Safin2MoE":
        from .safin2 import Safin2MoE

        return Safin2MoE(self)


class Safin2_35B_A3BConfig(Safin2MoEConfig):
    """Production Safin2-35B-A3B v6 architecture configuration (40L, H=2048, 256E top-8)."""

    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    pad_token_id: int | None = None
    eos_token_id: int = 248044
    num_hidden_layers: int = 40
    max_window_layers: int = 40
    hidden_size: int = 2048
    intermediate_size: int = 0
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 0
    hidden_factor: float = 1.0
    moe_intermediate_size: int = 512
    router: GreedyRouterConfig = Field(
        default_factory=lambda: GreedyRouterConfig(
            scoring_func="softmax",
            norm_topk_prob=True,
            router_scaling_factor=1.0,
        )
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="qwen3_vl",
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
        )
    )
    balancing_loss_cfg: BalancingLossConfig | None = Field(default_factory=BalancingLossConfig)
    z_loss_cfg: ZLossConfig | None = None
