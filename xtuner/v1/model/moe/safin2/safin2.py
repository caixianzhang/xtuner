# Copyright (c) OpenMMLab. All rights reserved.
"""Safin2-35B-A3B v6 MoE model built on XTuner's MoE / FSDP2 / DeepEP infrastructure."""

from __future__ import annotations

import re
import types
from typing import cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor
from tqdm import tqdm
from typing_extensions import Self, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.base import DEFAULT_FLOAT8_CFG, TorchCompileOption
from xtuner.v1.model.moe.moe import MoE, use_moe_ep_compile_cfg
from xtuner.v1.model.utils import apply_activation_checkpointing
from xtuner.v1.utils import get_device
from xtuner.v1.utils.dist_utils import get_device_mesh

from .anchor_layout import (
    Safin2AnchorLayout,
    append_anchor_stream_bsh,
    compute_anchor_layout,
    strip_anchor_stream_bsh,
)
from .config import Safin2MoEConfig
from .decoder_layer import _CURRENT_ANCHOR_LAYOUT, Safin2MoEDecoderLayer
from .hc import Qwen4GatedResidual
from .opt_bridge import install_loglinear_opt, safin2_opt_scope

SAFIN2_BASE_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": TorchCompileOption(fullgraph=True),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._shared_experts_forward": TorchCompileOption(
        fullgraph=True
    ),
    **DEFAULT_FLOAT8_CFG,
}

SAFIN2_HC_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.model.moe.safin2.hc._grouped_rmsnorm": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.hc._mix_elementwise": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.hc._mix_and_reduce": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.hc._inject_weights": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.hc._inject_residual": TorchCompileOption(fullgraph=True),
}

SAFIN2_MIXER_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.model.moe.safin2.mixer._prepare_gsa2_controls": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.mixer._gated_rmsnorm": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.mixer._branch_norm_gate": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.mixer._qwen_rmsnorm": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.mixer._qk_l2_norm": TorchCompileOption(fullgraph=True),
    "xtuner.v1.model.moe.safin2.mixer._silu_qk_l2_norm": TorchCompileOption(fullgraph=True),
}


class Safin2MoE(MoE):
    """XTuner MoE model implementing Qwen4-35B-A3B Safin2 v6."""

    moe_decoder_layer_cls = Safin2MoEDecoderLayer  # type: ignore[assignment]
    config: Safin2MoEConfig

    def __init__(self, config: Safin2MoEConfig) -> None:
        super().__init__(config)
        if config.hc is not None:
            # Qwen4Exp has no final layernorm; hyper_connection_mixer (use_combine=False)
            # contracts the 4-stream HC state back to single-stream hidden_size.
            self.hyper_connection_mixer: Qwen4GatedResidual | None = Qwen4GatedResidual(
                config.hidden_size, config.hc, use_combine=False
            )
            self.norm = nn.Identity()  # type: ignore[assignment]
        else:
            self.hyper_connection_mixer = None
        if (
            config.safin2_opt.packed_c1024
            or config.safin2_opt.p11_cute
            or config.safin2_opt.kv_replay_skip
            or config.safin2_opt.leaf_replay_skip
        ):
            n_layers = len(self.layers)
            rl = config.safin2_opt.replay_layers
            kv_start = max(0, n_layers - rl) if rl > 0 else 0
            for layer_idx_str, layer in self.layers.items():
                layer_idx = int(layer_idx_str)
                attn = getattr(layer, "self_attn", None)
                if attn is not None:
                    attn._packed_c1024 = config.safin2_opt.packed_c1024
                    attn._p11_cute = config.safin2_opt.p11_cute
                    attn._leaf_replay_skip = config.safin2_opt.leaf_replay_skip
                    attn._kv_replay_capture_intermediates = config.safin2_opt.kv_replay_capture_intermediates
                    attn._kv_replay_skip = config.safin2_opt.kv_replay_skip and (layer_idx >= kv_start)
        if config.safin2_opt.loglinear_fast or config.safin2_opt.p01_cute or config.safin2_opt.p11_cute:
            install_loglinear_opt(config.safin2_opt)

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        if self.hyper_connection_mixer is not None:
            self.hyper_connection_mixer.init_weights()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        cfg = dict(SAFIN2_BASE_COMPILE_CFG)
        if self.config.safin2_opt.compile_hc:
            cfg.update(SAFIN2_HC_COMPILE_CFG)
        if self.config.safin2_opt.compile_mixer:
            cfg.update(SAFIN2_MIXER_COMPILE_CFG)
        if use_moe_ep_compile_cfg(self.config):
            cfg.pop("xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward", None)
        return cfg

    def _expand_hc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.hc is None:
            return hidden_states
        hc_count = self.config.hc.hc_count
        return hidden_states.repeat(1, 1, hc_count)

    def _collapse_hc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.hc is None:
            return hidden_states
        if self.hyper_connection_mixer is not None:
            return cast(torch.Tensor, self.hyper_connection_mixer(hidden_states))
        hc_count = self.config.hc.hc_count
        return hidden_states.unflatten(-1, (hc_count, self.config.hidden_size)).mean(dim=-2)

    def _prepare_anchor_layout(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, Safin2AnchorLayout | None]:
        attn_cfg = self.config.safin2_attn
        if attn_cfg.safin_tayra_anchor_mode != "cross_layer":
            return hidden_states, None
        first_attn = self.layers["0"].self_attn
        anchor_emb = getattr(first_attn, "tayra_anchor_embedding", None)
        if anchor_emb is None:
            return hidden_states, None

        layout = compute_anchor_layout(seq_ctx, hidden_states.shape[1], chunk_size=attn_cfg.safin_tayra_chunk_size)
        emb = anchor_emb.full_tensor() if isinstance(anchor_emb, DTensor) else anchor_emb
        hidden_states = append_anchor_stream_bsh(hidden_states, emb, layout)
        return hidden_states, layout

    @override
    def _decoder_stack(self, *, hidden_states: torch.Tensor, seq_ctx: SequenceContext, **kwargs) -> torch.Tensor:
        hidden_states = self._expand_hc(hidden_states)
        hidden_states, anchor_layout = self._prepare_anchor_layout(hidden_states, seq_ctx)
        token = _CURRENT_ANCHOR_LAYOUT.set(anchor_layout)
        try:
            with safin2_opt_scope(self.config.safin2_opt):
                hidden_states = super()._decoder_stack(hidden_states=hidden_states, seq_ctx=seq_ctx, **kwargs)
        finally:
            _CURRENT_ANCHOR_LAYOUT.reset(token)
        if anchor_layout is not None:
            hidden_states = strip_anchor_stream_bsh(hidden_states, anchor_layout)
        return self._collapse_hc(hidden_states)

    @override
    def build_layers(self, config: Safin2MoEConfig) -> nn.ModuleDict:  # type: ignore[override]
        from xtuner.v1.model.utils import module_dict_repr

        layers = nn.ModuleDict()
        for layer_idx in range(config.num_hidden_layers):
            layer_type = config.layers_type[layer_idx]
            layers[str(layer_idx)] = self.moe_decoder_layer_cls(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                mlp_bias=config.mlp_bias,
                hidden_act=config.hidden_act,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                attention_config=config.safin2_attn,  # type: ignore[arg-type]
                layer_type=layer_type,
                rope_scaling_cfg=config.rope_scaling_cfg,
                generate_config=config.generate_config,
                float8_cfg=config.float8_cfg,
                layer_idx=layer_idx,
                moe_intermediate_size=config.moe_intermediate_size,
                gate_bias=config.gate_bias,
                moe_bias=config.moe_bias,
                num_experts_per_tok=config.num_experts_per_tok,
                n_routed_experts=config.n_routed_experts,
                n_shared_experts=config.n_shared_experts,
                with_shared_expert_gate=config.with_shared_expert_gate,
                hidden_factor=config.hidden_factor,
                router_config=config.router,
                router_compute_dtype=config.router_compute_dtype,
                moe_act_fn_cfg=config.moe_act_fn_cfg,
                dispatcher=config.dispatcher,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
                hc_cfg=config.hc,
                ple_cfg=config.ple,
                vocab_size=config.vocab_size,
                eos_token_id=config.eos_token_id if config.eos_token_id is not None else 0,
            )
            if self.config.freeze_routers:
                gate = cast(nn.Module, layers[str(layer_idx)].gate)
                gate.requires_grad_(False)
                gate.eval()

        layers.__class__.__repr__ = module_dict_repr  # type: ignore[method-assign]
        return layers

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        """Shard non-expert parameters across the full world mesh even when ``ep_size == world_size``.

        In base ``MoE.fully_shard``, when ``ep_size == world_size`` (e.g. 8-GPU EP8),
        ``experts_fsdp_size == 1`` and all non-expert parameters are replicated across EP ranks,
        leaving ~5.5B Safin2 dense/HC/PLE/embedding weights unsharded per GPU. Here we shard
        all non-expert submodules across the 1D ``world_fsdp_mesh`` (size = ``world_size``)
        while keeping ``MoEBlock`` experts sharded on ``(experts_fsdp_size, ep_size)``.
        """
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if fsdp_config.ep_size <= 1 or fsdp_config.hsdp_sharding_size is not None or self.config.expert_tp_size > 1:
            return super().fully_shard(fsdp_config, materialize_device=materialize_device)

        self.fsdp_config = fsdp_config
        assert self.fsdp_config.ep_size == self.config.ep_size
        if self.config.head_fp32(self.fsdp_config):
            self.precision.pin_unit(self.lm_head)
        self._init_device_mesh(fsdp_config)
        assert self.fsdp_mesh is not None and self.ep_mesh is not None

        world_fsdp_mesh = get_device_mesh(
            get_device(),
            (world_size,),
            mesh_dim_names=(f"{self.config.mesh_prefix}.world_fsdp",),
        )
        self._world_fsdp_mesh = world_fsdp_mesh

        if self.fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        param_fp32 = torch.nn.Parameter(param.to(dtype=torch.float32))
                        setattr(module, p_name, param_fp32)
        else:
            for param in self.parameters():
                param.requires_grad = False

        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.fsdp_config.param_dtype, reduce_dtype=self.fsdp_config.reduce_dtype
        )
        self.precision.set_default_mp_policy(mp_policy)
        offload_policy = CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None
        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state

        recompute_layer_ids = [
            int(idx_str)
            for idx_str in self.layers
            if self._should_recompute(layer_idx=int(idx_str), mtp_idx=None)
        ]
        recompute_set = set(recompute_layer_ids)
        rl = self.config.safin2_opt.replay_layers
        kv_skip_set = (
            set(recompute_layer_ids[-rl:] if rl > 0 else recompute_layer_ids)
            if self.config.safin2_opt.kv_replay_skip
            else set()
        )

        for layer_idx_str, layer in tqdm(self.layers.items(), desc="[Safin2 FSDP Sharding]"):
            layer_idx = int(layer_idx_str)
            reshard = (
                False
                if (layer_idx >= len(self.layers) - 1 and self.mtp_block is None)
                else fsdp_config.reshard_after_forward
            )

            # 1) Shard experts first on self.fsdp_mesh (experts_fsdp_mesh) so the outer
            # layer-level world_fsdp_mesh sharding automatically skips layer.experts params
            # while keeping all non-expert submodules free of inner FSDP hooks (compatible
            # with torch.compile(fullgraph=True) on _shared_experts_forward / _pre_moe_forward).
            self._fully_shard(
                mesh=self.fsdp_mesh,
                reshard_after_forward=reshard,
                offload_policy=offload_policy,
                module=layer.experts,
            )

            should_recompute = layer_idx in recompute_set
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                attn._capture_recompute = should_recompute
                attn._kv_replay_skip = layer_idx in kv_skip_set
                attn._leaf_replay_skip = should_recompute and self.config.safin2_opt.leaf_replay_skip

            if should_recompute:
                layer = apply_activation_checkpointing(
                    layer,
                    preserve_rng_state=checkpoint_preserve_rng_state,
                )
            self.layers[layer_idx_str] = layer

            # 2) Shard the whole decoder layer's remaining (non-expert) parameters across world_fsdp_mesh
            self._fully_shard(
                mesh=world_fsdp_mesh,
                reshard_after_forward=reshard,
                offload_policy=offload_policy,
                module=layer,
            )

        for layer_cur, layer_next in zip(
            list(self.layers.values())[:-1],
            list(self.layers.values())[1:],
        ):
            layer_cur.set_modules_to_forward_prefetch([layer_next])  # type: ignore

        self._fully_shard(
            mesh=world_fsdp_mesh,
            reshard_after_forward=self.config.embed_reshard_after_forward,
            offload_policy=offload_policy,
            module=self.embed_tokens,
        )
        if self.hyper_connection_mixer is not None:
            self._fully_shard(
                mesh=world_fsdp_mesh,
                reshard_after_forward=fsdp_config.reshard_after_forward,
                offload_policy=offload_policy,
                module=self.hyper_connection_mixer,
            )
        self._fully_shard(
            mesh=world_fsdp_mesh,
            reshard_after_forward=False,
            offload_policy=offload_policy,
            module=self.lm_head,
        )
        # Root FSDP wrap ensures FSDPCommContext streams are lazily initialized for
        # all child modules (including layer-to-layer forward prefetch).
        self._fully_shard(
            mesh=world_fsdp_mesh,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=offload_policy,
        )
        self.set_modules_to_forward_prefetch([self.embed_tokens, self.layers["0"]])  # type: ignore

        for _, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                module.forward = types.MethodType(self.patched_emb_forward, module)  # type: ignore

        self._init_load_spec()
        self._to_empty_meta(materialize_device)
        return self

    @override
    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        if getattr(self, "_world_fsdp_mesh", None) is None:
            super().scale_and_reduce_grad()
            return
        # Non-expert parameters are reduced/averaged automatically by world_fsdp_mesh;
        # only EP-sharded expert gradients need division by ep_size.
        expert_parallel_size = (self.ep_mesh.size() if self.ep_mesh is not None else 1) * self.config.expert_tp_size
        if expert_parallel_size > 1:
            for name, param in self.trainable_parameters():
                if param.grad is not None and ".experts" in name:
                    param.grad.div_(expert_parallel_size)

    def _model_hf_keys(self, key: str) -> list[str]:
        if "layers" in key or "embed_tokens" in key:
            key = "model.language_model." + key

        if "layers" in key:
            key = re.sub(r"layers\.(\d+)\.(experts|gate|shared_experts|shared_expert_gate)", r"layers.\1.mlp.\2", key)
            key = key.replace("shared_experts", "shared_expert")

        if "fused_w1w3.weight" in key:
            key = key.replace("fused_w1w3.weight", "gate_up_proj")
        elif "fused_w2.weight" in key:
            key = key.replace("fused_w2.weight", "down_proj")
        if "fused_w1w3.bias" in key:
            key = key.replace("fused_w1w3.bias", "gate_up_proj_bias")
        elif "fused_w2.bias" in key:
            key = key.replace("fused_w2.bias", "down_proj_bias")

        if key.startswith("norm."):
            return [key.replace("norm.", "model.language_model.norm.")]
        return [key]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        if "fused_w1w3.weight" in name:
            loaded_tensor = loaded_tensor.flatten(0, 1)
        elif "fused_w2.weight" in name:
            loaded_tensor = loaded_tensor.flatten(0, 1)
        return loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        if "gate_up_proj" in hf_param_name:
            num_experts = self.config.n_routed_experts
            hidden_size = safetensor.size(1)
            safetensor = safetensor.reshape(num_experts, -1, hidden_size).contiguous()
        elif "down_proj" in hf_param_name and "shared_expert" not in hf_param_name:
            num_experts = self.config.n_routed_experts
            expert_dim = safetensor.size(1)
            safetensor = safetensor.reshape(num_experts, -1, expert_dim).contiguous()
        return safetensor
