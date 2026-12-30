# Copyright (c) OpenMMLab. All rights reserved.
"""Pure PyTorch / XTuner-native Safin2Mixer (GSA2 ordinary + GSA2+Tayra history)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module.attention.attn_outputs import AttnOutputs
from xtuner.v1.module.linear import build_linear
from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.dtensor import materialize_full

from .anchor_layout import Safin2AnchorLayout, extract_cu_seqlens, split_anchor_stream_bsh
from .config import Safin2AttentionConfig


@maybe_compile
def _gated_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    groups: int,
    sigmoid_gate: bool,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    values = hidden_states.float()
    if groups > 1:
        values = values.unflatten(-1, (groups, -1))
    normed = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    if groups > 1:
        normed = normed.flatten(-2)
    gain = gate.float().sigmoid() if sigmoid_gate else F.silu(gate.float())
    return (w * normed.to(dtype) * gain).to(dtype)


@maybe_compile
def _branch_norm_gate(out: torch.Tensor, gate: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    return (norm_w * out * gate.float().sigmoid()).to(out.dtype)


@maybe_compile
def _qwen_rmsnorm(hidden_states: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    values = hidden_states.float()
    normed = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + w.float())).to(hidden_states.dtype)


@maybe_compile
def _qk_l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    values = x.float()
    return (values * torch.rsqrt(values.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@maybe_compile
def _silu_qk_l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    values = F.silu(x).float()
    return (values * torch.rsqrt(values.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


@maybe_compile
def _prepare_gsa2_controls(
    w: torch.Tensor,
    decay_k: torch.Tensor,
    decay_v: torch.Tensor,
    erase_k: torch.Tensor,
    erase_v: torch.Tensor,
    write_k: torch.Tensor,
    write_v: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    dt1: torch.Tensor,
    dt2: torch.Tensor,
    eps: float,
    silu_w: bool,
    gate_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_in = F.silu(w) if silu_w else w
    w_fp32 = w_in.float()
    w_norm = w_fp32 / (w_fp32.norm(dim=-1, keepdim=True) + eps)
    gk = -5.0 * torch.sigmoid(a1.exp()[None, None, :, None] * (decay_k.float() + dt1[None, None]))
    gv = -a2.exp()[None, None, :, None] * F.softplus(decay_v.float() + dt2[None, None])
    bk = erase_k.float().sigmoid().to(gate_dtype)
    bv = erase_v.float().sigmoid().to(gate_dtype)
    ck = write_k.float().sigmoid().to(gate_dtype)
    cv = write_v.float().sigmoid().to(gate_dtype)
    return w_norm, gk, gv, bk, bv, ck, cv


class _GatedRMSNorm(nn.Module):
    """Per-head gated RMSNorm matching MCoreSafin2Mixer._GatedRMSNorm."""

    def __init__(self, hidden_size: int, eps: float, groups: int = 1, *, sigmoid_gate: bool = True) -> None:
        super().__init__()
        if groups not in (1, 2) or hidden_size % groups != 0:
            raise ValueError(f"Safin RMSNorm requires 1 or 2 equal groups, got groups={groups}, dim={hidden_size}")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.groups = groups
        self.sigmoid_gate = sigmoid_gate

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        w = materialize_full(self.weight, name="norm.weight")
        return _gated_rmsnorm(hidden_states, gate, w, self.eps, self.groups, self.sigmoid_gate)


class _QwenRMSNorm(nn.Module):
    """Zero-centered RMSNorm matching MCoreSafin2Mixer._QwenRMSNorm."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = materialize_full(self.weight, name="qk_norm.weight")
        return _qwen_rmsnorm(hidden_states, w, self.eps)


def _reference_two_sided_rule2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    gk: torch.Tensor,
    gv: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure PyTorch reference for GSA2 dual-state recurrence (CPU / fallback)."""
    # q, k: [B, T, H, Dk]; v: [B, T, H, Dv]; w, gk, gv, bk, bv: [B, T, H, M]; ck: [B, T, H, Dk]; cv: [B, T, H, Dv]
    bsz, seqlen, nheads, dk = q.shape
    dv = v.shape[-1]
    slots = w.shape[-1]
    orig_dtype = q.dtype

    q_f, k_f, v_f = q.float(), k.float(), v.float()
    w_f = w.float()
    exp_gk = gk.float().exp()
    exp_gv = gv.float().exp()
    bk_f, bv_f = bk.float(), bv.float()
    ck_f, cv_f = ck.float(), cv.float()

    # Document start mask from cu_seqlens (for packed batch B=1)
    doc_starts = set()
    if cu_seqlens is not None and bsz == 1:
        doc_starts = set(int(x) for x in cu_seqlens[:-1].detach().cpu().tolist())

    sk = torch.zeros((bsz, nheads, slots, dk), dtype=torch.float32, device=q.device)
    sv = torch.zeros((bsz, nheads, slots, dv), dtype=torch.float32, device=q.device)
    outs = []

    for t in range(seqlen):
        if t in doc_starts and t > 0:
            sk = torch.zeros_like(sk)
            sv = torch.zeros_like(sv)

        wt = w_f[:, t, :, :, None]  # [B, H, M, 1]
        # Decay + erase + write on key-state Sk and value-state Sv
        sk = sk * exp_gk[:, t, :, :, None]
        sk = sk * (1.0 - bk_f[:, t, :, :, None] * wt) + wt * (ck_f[:, t, :, None, :] * k_f[:, t, :, None, :])

        sv = sv * exp_gv[:, t, :, :, None]
        sv = sv * (1.0 - bv_f[:, t, :, :, None] * wt) + wt * (cv_f[:, t, :, None, :] * v_f[:, t, :, None, :])

        # Readout: score over slots via q @ Sk^T, then aggregate Sv
        scores = torch.einsum("bhd,bhmd->bhm", q_f[:, t], sk) * (dk**-0.5)
        probs = F.softmax(scores, dim=-1)
        out_t = torch.einsum("bhm,bhmd->bhd", probs, sv)
        outs.append(out_t)

    return torch.stack(outs, dim=1).to(orig_dtype)


class Safin2Mixer(nn.Module):
    """XTuner-native Safin2 v6 attention mixer (TP=1, FSDP2-compatible).

    Covers both the 30 GSA2 ordinary layers and the 10 GSA2+Tayra history layers
    (layer indices 3, 7, ..., 39), preserving exact Safin2 v6 parameter names so
    checkpoints and PR #9/#10 operator plugins can bind cleanly.
    """

    def __init__(
        self,
        config: Safin2AttentionConfig,
        hidden_size: int,
        layer_idx: int = 0,
        float8_cfg: Float8Config | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        self.layer_idx = layer_idx
        self.layer_number = layer_idx + 1
        self.float8_cfg = float8_cfg

        self.heads = config.num_key_heads
        if config.num_value_heads != 2 * self.heads:
            raise ValueError(f"Safin2 expects num_value_heads == 2 * num_key_heads, got {config.num_value_heads}")

        tayra_set = set(config.safin_tayra_layers)
        self.tayra_enabled = layer_idx in tayra_set
        self.full_source = self.tayra_enabled
        self.dk = config.full_key_head_dim if self.full_source else config.key_head_dim
        self.dv = 2 * config.value_head_dim
        self.slots = config.safin_slots
        self.eps = config.rms_norm_eps

        self.cross_layer_tayra = config.safin_tayra_anchor_mode == "cross_layer"
        max_tayra = max(config.safin_tayra_layers, default=-1)
        self.formal_tayra_active = self.cross_layer_tayra and layer_idx <= max_tayra
        self.text_reads_history = self.tayra_enabled
        self.full_self_value = self.full_source
        self.tayra_chunk_size = config.safin_tayra_chunk_size
        self.branch_norm = self.tayra_enabled and config.safin_tayra_branch_norm
        self.gsa2_output = (not self.full_source) or (self.tayra_enabled and config.safin_tayra_gsa2_output)
        self.query_conv = config.safin_query_conv and not self.full_source
        self.direct_controls = config.safin_direct_controls
        self.backend = config.safin_backend
        self._packed_c1024: bool = False
        self._p11_cute: bool = False
        self._kv_replay_skip: bool = False
        self._leaf_replay_skip: bool = False
        self._kv_replay_capture_intermediates: bool = True
        self._capture_recompute: bool | None = None

        d, h, m, dk, dv = hidden_size, self.heads, self.slots, self.dk, self.dv
        self.widths = (dk, dk, dv, m)
        self.conv_widths: tuple[int, ...] = () if self.full_source else (
            (dk, dk, dv, m) if self.query_conv else (dk, dv, m)
        )

        def linear(in_dim: int, out_dim: int) -> nn.Module:
            return build_linear(in_dim, out_dim, bias=False, float8_cfg=float8_cfg)

        def low_rank(rank: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(linear(d, rank), linear(rank, out_dim))

        def control(rank: int, out_dim: int) -> nn.Module:
            return linear(d, out_dim) if self.direct_controls else low_rank(rank, out_dim)

        # Core QKV, slot, and output gate projections
        self.in_proj_qkv = linear(d, h * sum(self.widths[:3]))
        self.slot_proj = control(config.safin_slot_rank, h * m)
        self.in_proj_z = linear(d, h * dv)

        if self.full_source:
            self.q_norm = _QwenRMSNorm(dk, self.eps)
            self.k_norm = _QwenRMSNorm(dk, self.eps)

        if self.conv_widths:
            channels = h * sum(self.conv_widths)
            self.conv1d = nn.Conv1d(
                channels,
                channels,
                kernel_size=config.conv_kernel_dim,
                groups=channels,
                bias=False,
            )

        # Tayra routing & history-read LoRA adapters
        if self.tayra_enabled or self.formal_tayra_active:
            use_route = self.tayra_enabled or config.safin_tayra_query_lora == "shared"
            self.tayra_route_proj = low_rank(config.safin_tayra_route_rank, h * dk) if use_route else None
        else:
            self.tayra_route_proj = None

        self.tayra_history_read_proj = (
            low_rank(config.safin_tayra_history_read_rank, h * dk)
            if self.text_reads_history and config.safin_tayra_history_read_rank > 0
            else None
        )

        if self.formal_tayra_active and layer_idx == 0:
            self.tayra_anchor_embedding = nn.Parameter(torch.empty(d))

        # Dual-state decay/erase/write controls
        self.decay_k = control(dk, h * m)
        self.decay_v = control(dv, h * m)
        self.erase_k = control(config.safin_gate_rank, h * m)
        self.erase_v = control(config.safin_gate_rank, h * m)
        self.write_k = control(config.safin_gate_rank, h * dk)
        self.write_v = control(config.safin_gate_rank, h * dv)
        self.A1_log = nn.Parameter(torch.empty(h))
        self.A2_log = nn.Parameter(torch.empty(h))
        self.dt1_bias = nn.Parameter(torch.empty(h, m))
        self.dt2_bias = nn.Parameter(torch.empty(h, m))

        if self.gsa2_output:
            self.norm = _GatedRMSNorm(dv, self.eps, config.safin_norm_groups, sigmoid_gate=True)
        self.out_proj = linear(h * dv, d)

        anchor_rank = (
            config.safin_tayra_anchor_output_rank
            if (config.safin_gsa2_anchor_output or self.tayra_enabled) and self.formal_tayra_active
            else 0
        )
        self.anchor_out_proj = (
            nn.Sequential(linear(h * dv, anchor_rank), linear(anchor_rank, d)) if anchor_rank > 0 else None
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        from torch.distributed.tensor import DTensor

        for name, param in self.named_parameters():
            if param.is_meta:
                continue
            local_p = param.to_local() if isinstance(param, DTensor) else param
            if name in ("A1_log", "A2_log"):
                local_p.fill_(math.log(0.5))
            elif name in ("dt1_bias", "dt2_bias"):
                local_p.zero_()
            elif name.endswith("norm.weight"):
                if "q_norm" in name or "k_norm" in name:
                    local_p.zero_()
                else:
                    local_p.fill_(1.0)
            else:
                nn.init.normal_(local_p, mean=0.0, std=0.02)

    def _causal_conv1d(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
        lengths: list[int] | None = None,
    ) -> torch.Tensor:
        """x: [B, T, C] -> depthwise causal conv1d + SiLU, isolated per packed document."""
        w = materialize_full(self.conv1d.weight, name="conv1d.weight")
        if x.is_cuda and cu_seqlens is not None:
            try:
                from fla.modules.convolution import causal_conv1d as fla_causal_conv1d

                return fla_causal_conv1d(
                    x=x.contiguous(),
                    weight=w.squeeze(1).contiguous(),
                    activation="silu",
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )[0]
            except Exception:
                pass

        ksize = self.conv1d.kernel_size[0]
        channels = x.shape[-1]

        def _conv(doc: torch.Tensor) -> torch.Tensor:
            x_pad = F.pad(doc.transpose(1, 2), (ksize - 1, 0))
            return F.silu(F.conv1d(x_pad, w, groups=channels).transpose(1, 2))

        if lengths is not None and len(lengths) > 1 and x.shape[0] == 1:
            return torch.cat([_conv(doc) for doc in x.split(lengths, dim=1)], dim=1)
        return _conv(x)

    def _run_gsa2_core(
        self,
        inputs: tuple[torch.Tensor, ...],
        anchor_query: torch.Tensor | None,
        route_query: torch.Tensor | None,
        history_content_query: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q = inputs[0]
        use_cuda_kernel = q.is_cuda and self.backend != "reference"

        if use_cuda_kernel:
            if self.formal_tayra_active and anchor_query is not None:
                if (
                    self._packed_c1024
                    and cu_seqlens is not None
                    and q.shape[0] == 1
                    and self.tayra_chunk_size >= 64
                    and self.tayra_chunk_size % 64 == 0
                ):
                    from .packed_c1024 import packed_c1024_formal_tayra_read

                    return packed_c1024_formal_tayra_read(
                        inputs,
                        anchor_query,
                        route_query,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_cpu=cu_seqlens_cpu,
                        chunk_size=self.tayra_chunk_size,
                        backend=self.backend,
                        read_history=self.text_reads_history,
                        branch_norm_eps=self.eps if self.branch_norm else None,
                        history_content_query=history_content_query,
                        use_p11_cute=self._p11_cute,
                        capture_recompute=self._capture_recompute,
                        kv_replay_skip=self._kv_replay_skip,
                        leaf_replay_skip=self._leaf_replay_skip,
                        kv_replay_capture_intermediates=self._kv_replay_capture_intermediates,
                    )

                from loglinear.safin2.formal_tayra import formal_tayra_read

                kwargs: dict[str, Any] = {
                    "cu_seqlens": cu_seqlens,
                    "cu_seqlens_cpu": cu_seqlens_cpu,
                    "chunk_size": self.tayra_chunk_size,
                    "backend": self.backend,
                    "read_history": self.text_reads_history,
                }
                if history_content_query is not None:
                    kwargs["history_content_query"] = history_content_query
                if self.branch_norm:
                    kwargs["branch_norm_eps"] = self.eps
                return formal_tayra_read(inputs, anchor_query, route_query, **kwargs)
            else:
                from loglinear.gsa2_kernels import two_sided_rule2

                out, _ = two_sided_rule2(
                    *inputs,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    output_final_state=False,
                    backend=self.backend,
                )
                return out, None

        # Pure PyTorch reference path (CPU unit tests or backend="reference")
        out = _reference_two_sided_rule2(*inputs, cu_seqlens=cu_seqlens)
        anchor_out = None
        if anchor_query is not None:
            # Simple reference anchor readout preserving gradient flow on CPU
            bsz, acount, nheads, _ = anchor_query.shape
            mean_v = inputs[2].mean(dim=1, keepdim=True).expand(bsz, acount, nheads, self.dv)
            q_scale = anchor_query.mean(dim=-1, keepdim=True)
            anchor_out = (mean_v * torch.sigmoid(q_scale)).to(out.dtype)
        return out, anchor_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        seq_ctx: SequenceContext | None = None,
        anchor_layout: Safin2AnchorLayout | None = None,
        **kwargs: Any,
    ) -> AttnOutputs:
        """hidden_states: [B, T (+ A), H] -> AttnOutputs(projected_output=[B, T (+ A), H])."""
        anchors: torch.Tensor | None = None
        if self.cross_layer_tayra and anchor_layout is not None:
            text_states, anchors = split_anchor_stream_bsh(hidden_states, anchor_layout)
        else:
            text_states = hidden_states

        bsz, seqlen, _ = text_states.shape
        h, dk, dv, m = self.heads, self.dk, self.dv, self.slots

        cu_seqlens: torch.Tensor | None = None
        cu_seqlens_cpu: torch.Tensor | None = None
        lengths: list[int] | None = None
        if seq_ctx is not None:
            cu_seqlens = extract_cu_seqlens(seq_ctx, seqlen, text_states.device)
            cu_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
            cu_seqlens_cpu = cu_cpu if cu_cpu is not None else cu_seqlens.detach().cpu()
            cu_list = [int(x) for x in cu_seqlens_cpu.tolist()]
            lengths = [b - a for a, b in zip(cu_list[:-1], cu_list[1:])]

        qkv = self.in_proj_qkv(text_states).reshape(bsz, seqlen, h, dk + dk + dv)
        q_raw, k_raw, v_raw = qkv.split((dk, dk, dv), dim=-1)
        w_raw = self.slot_proj(text_states).reshape(bsz, seqlen, h, m)
        gate = self.in_proj_z(text_states).reshape(bsz, seqlen, h, dv)

        decay_k = self.decay_k(text_states).reshape(bsz, seqlen, h, m)
        decay_v = self.decay_v(text_states).reshape(bsz, seqlen, h, m)
        erase_k = self.erase_k(text_states).reshape(bsz, seqlen, h, m)
        erase_v = self.erase_v(text_states).reshape(bsz, seqlen, h, m)
        write_k = self.write_k(text_states).reshape(bsz, seqlen, h, dk)
        write_v = self.write_v(text_states).reshape(bsz, seqlen, h, dv)

        route_query: torch.Tensor | None = None
        history_content_query: torch.Tensor | None = None
        if self.text_reads_history and self.tayra_route_proj is not None:
            route_delta = self.tayra_route_proj(text_states).reshape(bsz, seqlen, h, dk)
            route_raw = q_raw + route_delta
        else:
            route_raw = None

        if self.text_reads_history and self.tayra_history_read_proj is not None:
            hist_delta = self.tayra_history_read_proj(text_states).reshape(bsz, seqlen, h, dk)
            hist_raw = q_raw + hist_delta
        else:
            hist_raw = None

        if self.full_source:
            q = self.q_norm(q_raw)
            k = self.k_norm(k_raw)
            v = v_raw
            w = w_raw
            if route_raw is not None:
                route_query = self.q_norm(route_raw)
            if hist_raw is not None:
                history_content_query = self.q_norm(hist_raw)
        else:
            if self.query_conv:
                conv_in = torch.cat((q_raw, k_raw, v_raw, w_raw), dim=-1).reshape(bsz, seqlen, -1)
                mixed = self._causal_conv1d(conv_in, cu_seqlens, cu_seqlens_cpu, lengths).reshape(bsz, seqlen, h, -1)
                q, k, v, w = mixed.split(self.conv_widths, dim=-1)
                q = _qk_l2_norm(q, self.eps)
            else:
                conv_in = torch.cat((k_raw, v_raw, w_raw), dim=-1).reshape(bsz, seqlen, -1)
                mixed = self._causal_conv1d(conv_in, cu_seqlens, cu_seqlens_cpu, lengths).reshape(bsz, seqlen, h, -1)
                q = _silu_qk_l2_norm(q_raw, self.eps)
                k, v, w = mixed.split(self.conv_widths, dim=-1)
            k = _qk_l2_norm(k, self.eps)
            if route_raw is not None:
                route_query = _silu_qk_l2_norm(route_raw, self.eps)

        a1 = materialize_full(self.A1_log, name="A1_log").float()
        a2 = materialize_full(self.A2_log, name="A2_log").float()
        dt1 = materialize_full(self.dt1_bias, name="dt1_bias").float()
        dt2 = materialize_full(self.dt2_bias, name="dt2_bias").float()

        w, gk, gv, bk, bv, ck, cv = _prepare_gsa2_controls(
            w,
            decay_k,
            decay_v,
            erase_k,
            erase_v,
            write_k,
            write_v,
            a1,
            a2,
            dt1,
            dt2,
            self.eps,
            self.full_source,
            q.dtype,
        )

        anchor_query: torch.Tensor | None = None
        if self.formal_tayra_active and anchors is not None and anchor_layout is not None and anchor_layout.anchor_count > 0:
            active_anchors = anchors[:, : anchor_layout.anchor_count, :]
            a_qkv = self.in_proj_qkv(active_anchors).reshape(bsz, anchor_layout.anchor_count, h, dk + dk + dv)
            a_q_raw = a_qkv[..., :dk]
            anchor_query = self.q_norm(a_q_raw) if self.full_source else _qk_l2_norm(F.silu(a_q_raw), self.eps)

        inputs = (q, k, v, w, gk, gv, bk, bv, ck, cv)
        out, anchor_out = self._run_gsa2_core(
            inputs=inputs,
            anchor_query=anchor_query,
            route_query=route_query,
            history_content_query=history_content_query,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

        # Match MCoreSafin2Mixer._finish_read: full_self_value doc-start override + branch_norm gate
        if self.gsa2_output and self.full_self_value:
            first = torch.zeros((bsz, seqlen), dtype=torch.bool, device=out.device)
            if cu_seqlens is not None and bsz == 1:
                starts = cu_seqlens[:-1].to(dtype=torch.long)
                valid_starts = starts[(starts >= 0) & (starts < seqlen)]
                first[0, valid_starts] = True
            else:
                first[:, 0] = True
            first_value = v.to(out.dtype)
            if self.branch_norm:
                first_value = F.rms_norm(first_value.float(), (self.dv,), eps=self.eps).to(out.dtype)
            out = torch.where(first[..., None, None], first_value, out)

        if self.gsa2_output:
            if self.branch_norm:
                norm_w = materialize_full(self.norm.weight, name="norm.weight")
                out = _branch_norm_gate(out, gate, norm_w)
            else:
                out = self.norm(out, gate)
        else:
            out = (out.float() * torch.sigmoid(gate.float())).to(out.dtype)

        projected = self.out_proj(out.reshape(bsz, seqlen, h * dv))

        if anchors is not None and anchor_layout is not None:
            if anchor_out is not None and anchor_layout.anchor_count > 0:
                active_anchors = anchors[:, : anchor_layout.anchor_count, :]
                a_gate = self.in_proj_z(active_anchors).reshape(bsz, anchor_layout.anchor_count, h, dv)
                if self.gsa2_output:
                    anchor_out = self.norm(anchor_out, a_gate)
                else:
                    anchor_out = (anchor_out.float() * torch.sigmoid(a_gate.float())).to(anchor_out.dtype)
                a_flat = anchor_out.reshape(bsz, anchor_layout.anchor_count, h * dv)
                anchor_proj = self.out_proj(a_flat)
                if self.anchor_out_proj is not None:
                    anchor_proj = anchor_proj + self.anchor_out_proj(a_flat)
                if anchor_layout.local_anchor_count > anchor_layout.anchor_count:
                    pad_a = anchor_proj.new_zeros(
                        (bsz, anchor_layout.local_anchor_count - anchor_layout.anchor_count, self.hidden_size)
                    )
                    anchor_proj = torch.cat((anchor_proj, pad_a), dim=1)
            else:
                anchor_proj = projected.new_zeros((bsz, anchor_layout.local_anchor_count, self.hidden_size))
            projected = torch.cat((projected, anchor_proj), dim=1)

        return AttnOutputs(projected_output=projected)
