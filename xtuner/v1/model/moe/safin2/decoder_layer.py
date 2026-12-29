# Copyright (c) OpenMMLab. All rights reserved.
"""Safin2 MoE decoder layer wrapping Qwen4 low-rank HC, optional PLE, and Safin2Mixer."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Callable, NamedTuple, cast

import torch
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module import AttnOutputs, RouterResults
from xtuner.v1.module.decoder_layer.moe_decoder_layer import (
    MoEDecoderLayer,
    _prepare_rollout_routed_experts_for_router,
)
from xtuner.v1.utils import ForwardState

from .anchor_layout import Safin2AnchorLayout, compute_anchor_layout, split_anchor_stream_bsh
from .config import Qwen4HCConfig, Qwen4PLEConfig
from .hc import Qwen4GatedResidual
from .ple import Qwen4PLELayer

_CURRENT_ANCHOR_LAYOUT: ContextVar[Safin2AnchorLayout | None] = ContextVar(
    "xtuner_safin2_anchor_layout",
    default=None,
)


class _Safin2HCResidual(NamedTuple):
    """Opaque residual payload passed from ``_pre_moe_forward`` to ``_post_moe_forward``."""

    hyper_input: torch.Tensor
    injection_weights: torch.Tensor


class Safin2MoEDecoderLayer(MoEDecoderLayer):
    """MoE decoder layer for Safin2-35B-A3B v6.

    Overrides only ``_pre_moe_forward`` and ``_post_moe_forward`` so the base
    ``MoEDecoderLayer`` EP / DeepEP / Domino-EP / shared-expert-overlap pipeline
    remains completely intact.
    """

    def __init__(
        self,
        *,
        hc_cfg: Qwen4HCConfig | None,
        ple_cfg: Qwen4PLEConfig | None,
        vocab_size: int,
        eos_token_id: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.hc_cfg = hc_cfg
        self.use_hc = hc_cfg is not None
        if self.use_hc:
            assert hc_cfg is not None
            self.attn_hyper_connection = Qwen4GatedResidual(self.hidden_size, hc_cfg, use_combine=True)
            self.mlp_hyper_connection = Qwen4GatedResidual(self.hidden_size, hc_cfg, use_combine=True)
            # Qwen4ExpLayer has no per-layer input_layernorm or post_attention_layernorm
            # (the HC grouped RMSNorms inside attn/mlp_hyper_connection replace them).
            self._rms_norm_eps = self.input_layernorm.variance_epsilon
            self.input_layernorm = torch.nn.Identity()  # type: ignore[assignment]
            self.post_attention_layernorm = torch.nn.Identity()  # type: ignore[assignment]
        else:
            self.attn_hyper_connection = None
            self.mlp_hyper_connection = None
            self._rms_norm_eps = self.input_layernorm.variance_epsilon

        layer_number = self.layer_idx + 1
        if ple_cfg is not None and hc_cfg is not None and layer_number in ple_cfg.ple_layer_ids:
            self.ple: Qwen4PLELayer | None = Qwen4PLELayer(
                hidden_size=self.hidden_size,
                hc_cfg=hc_cfg,
                ple_cfg=ple_cfg,
                vocab_size=vocab_size,
                eos_token_id=eos_token_id,
                ple_layer_index=ple_cfg.ple_layer_ids.index(layer_number),
                rms_norm_eps=self._rms_norm_eps,
            )
        else:
            self.ple = None

    def init_weights(self) -> None:
        if self.attn_hyper_connection is not None:
            self.attn_hyper_connection.init_weights()
        if self.mlp_hyper_connection is not None:
            self.mlp_hyper_connection.init_weights()
        if self.ple is not None:
            self.ple.init_weights()
        if hasattr(self.self_attn, "init_weights"):
            self.self_attn.init_weights()

    @override
    def _pre_moe_forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        state: ForwardState,
        past_key_values: list[list[torch.Tensor]] | None = None,
        attention_kwargs: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor | _Safin2HCResidual, torch.Tensor, RouterResults, AttnOutputs]:
        anchor_layout = _CURRENT_ANCHOR_LAYOUT.get()
        if anchor_layout is None and getattr(self.self_attn, "cross_layer_tayra", False):
            anchor_layout = getattr(seq_ctx, "_safin2_anchor_layout", None)
            if anchor_layout is None:
                cu_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
                text_len = int(cu_cpu[-1].item()) if cu_cpu is not None else int(seq_ctx.cu_seq_lens_q[-1].item())
                anchor_layout = compute_anchor_layout(
                    seq_ctx, text_len, chunk_size=self.self_attn.tayra_chunk_size
                )
                seq_ctx._safin2_anchor_layout = anchor_layout  # type: ignore[attr-defined]

        if self.ple is not None and seq_ctx.input_ids is not None:
            if anchor_layout is not None:
                text, anchors = split_anchor_stream_bsh(hidden_states, anchor_layout)
                text = text + self.ple(text, seq_ctx.input_ids, offsets=anchor_layout.offsets)
                hidden_states = torch.cat((text, anchors), dim=1)
            else:
                hidden_states = hidden_states + self.ple(hidden_states, seq_ctx.input_ids)

        if not self.use_hc:
            residual = hidden_states
            attention_forward = cast(Callable[..., AttnOutputs], self.self_attn)
            attn_outputs = attention_forward(
                hidden_states=self.input_layernorm(hidden_states),
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                anchor_layout=anchor_layout,
                **(attention_kwargs or {}),
            )
            hidden_states = residual + attn_outputs["projected_output"]
            ffn_residual: torch.Tensor | _Safin2HCResidual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        else:
            assert self.attn_hyper_connection is not None
            assert self.mlp_hyper_connection is not None
            attn_in, attn_hyper_input, attn_inj = self.attn_hyper_connection(hidden_states)
            attention_forward = cast(Callable[..., AttnOutputs], self.self_attn)
            attn_outputs = attention_forward(
                hidden_states=attn_in,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                anchor_layout=anchor_layout,
                **(attention_kwargs or {}),
            )
            hidden_states = Qwen4GatedResidual.combine(
                attn_outputs["projected_output"], attn_hyper_input, attn_inj
            )

            ffn_in, ffn_hyper_input, ffn_inj = self.mlp_hyper_connection(hidden_states)
            ffn_residual = _Safin2HCResidual(ffn_hyper_input, ffn_inj)
            hidden_states = ffn_in

        if seq_ctx.rollout_routed_experts is not None and self.layer_idx < seq_ctx.rollout_routed_experts.shape[1]:
            rollout_routed_experts = seq_ctx.rollout_routed_experts[:, self.layer_idx, :]
            rollout_routed_experts = _prepare_rollout_routed_experts_for_router(
                rollout_routed_experts,
                hidden_states,
                offload_rollout_routed_experts=seq_ctx.offload_rollout_routed_experts,
            )
        else:
            rollout_routed_experts = None

        router_results: RouterResults = self.gate(hidden_states, rollout_routed_experts)
        return ffn_residual, hidden_states, router_results, attn_outputs

    @override
    def _post_moe_forward(
        self,
        combined_hidden_states: torch.Tensor,
        residual: torch.Tensor | _Safin2HCResidual,
        shared_experts_out: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.use_hc:
            assert isinstance(residual, torch.Tensor)
            return super()._post_moe_forward(combined_hidden_states, residual, shared_experts_out)
        assert isinstance(residual, _Safin2HCResidual)

        if self.n_shared_experts > 0:
            assert shared_experts_out is not None
            combined_hidden_states = combined_hidden_states + shared_experts_out
        combined_hidden_states = combined_hidden_states * self.hidden_factor
        return Qwen4GatedResidual.combine(
            combined_hidden_states, residual.hyper_input, residual.injection_weights
        )
