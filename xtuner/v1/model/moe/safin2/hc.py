# Copyright (c) OpenMMLab. All rights reserved.
"""Qwen4 low-rank gated Hyper-Connection primitives for XTuner Safin2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.dtensor import materialize_full

from .config import Qwen4HCConfig


@maybe_compile
def _grouped_rmsnorm(x: torch.Tensor, w: torch.Tensor, group_size: int, eps: float) -> torch.Tensor:
    x_fp32 = x.float().reshape(*x.shape[:-1], -1, group_size)
    normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
    out = normed.flatten(-2) * (1.0 + w.float())
    return out.to(x.dtype)


class Qwen4GroupedRMSNorm(nn.Module):
    """Zero-centered grouped RMSNorm matching Qwen4ExpTextGroupedRMSNorm."""

    def __init__(self, dim: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim % group_size != 0:
            raise ValueError(f"dim ({dim}) must be divisible by group_size ({group_size})")
        self.dim = dim
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = materialize_full(self.weight, name="hc_norm.weight")
        return _grouped_rmsnorm(x, w, self.group_size, self.eps)


@maybe_compile
def _mix_elementwise(down_out: torch.Tensor, hc_count: int) -> torch.Tensor:
    return F.silu(down_out / hc_count)


@maybe_compile
def _mix_and_reduce(
    up_out: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    w = torch.sigmoid(up_out).unflatten(-1, (hc_count, hidden_size))
    return (w * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)


@maybe_compile
def _inject_weights(inject_logits: torch.Tensor, hc_count: int) -> torch.Tensor:
    return 2.0 * torch.sigmoid(inject_logits / hc_count)


@maybe_compile
def _inject_residual(
    block_out: torch.Tensor,
    hyper_input: torch.Tensor,
    injection_weights: torch.Tensor,
) -> torch.Tensor:
    injection = block_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


class Qwen4GatedResidual(nn.Module):
    """Pure PyTorch / FSDP2-compatible Qwen4 low-rank gated Hyper-Connection.

    Parameter names match ``Qwen4ExpTextGatedResidual`` in ``hyper_connection_gated.py``:
      - ``hc_norm.weight``
      - ``input_mix_weight_down.weight``
      - ``input_mix_weight_up.weight``
      - ``block_inject_weight.weight``
    """

    def __init__(self, hidden_size: int, hc_cfg: Qwen4HCConfig, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = hc_cfg.hc_count
        self.hidden_size = hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size

        self.hc_norm = Qwen4GroupedRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=hc_cfg.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, hc_cfg.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_cfg.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None

    def init_weights(self) -> None:
        from torch.distributed.tensor import DTensor

        def _local(p: torch.Tensor) -> torch.Tensor:
            return p.to_local() if isinstance(p, DTensor) else p

        nn.init.zeros_(_local(self.hc_norm.weight))
        nn.init.normal_(_local(self.input_mix_weight_down.weight), mean=0.0, std=0.02)
        nn.init.normal_(_local(self.input_mix_weight_up.weight), mean=0.0, std=0.02)
        if self.block_inject_weight is not None:
            nn.init.normal_(_local(self.block_inject_weight.weight), mean=0.0, std=0.02)

    def forward(self, hyper_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        expected_dim = self.hc_count * self.hidden_size
        if hyper_input.shape[-1] != expected_dim:
            raise ValueError(f"Expected {expected_dim} hyper-connection features, got {hyper_input.shape[-1]}")

        hyper_input_normed = self.hc_norm(hyper_input)
        down_w = materialize_full(self.input_mix_weight_down.weight, name="input_mix_weight_down.weight")
        up_w = materialize_full(self.input_mix_weight_up.weight, name="input_mix_weight_up.weight")

        down_out = F.linear(hyper_input_normed, down_w)
        mixed_gate = _mix_elementwise(down_out, self.hc_count)
        up_out = F.linear(mixed_gate, up_w)
        mixed_input = _mix_and_reduce(up_out, hyper_input_normed, self.hc_count, self.hidden_size)

        if self.block_inject_weight is None:
            return mixed_input

        inject_w = materialize_full(self.block_inject_weight.weight, name="block_inject_weight.weight")
        injection_weights = _inject_weights(F.linear(hyper_input_normed, inject_w), self.hc_count)
        return mixed_input, hyper_input, injection_weights

    @staticmethod
    def combine(
        block_out: torch.Tensor,
        hyper_input: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        return _inject_residual(block_out, hyper_input, injection_weights)
