# Copyright (c) OpenMMLab. All rights reserved.
"""Pure PyTorch Per-Layer Embedding (PLE) for XTuner Safin2 (Qwen4-35B-A3B).

Matches ``Qwen4ExpTextNGramEmbedding`` and ``Qwen4ExpTextPLELayer`` in
``mcore_bridge/model/modules/ple.py`` line-by-line (segment-aware EOS shift,
exact prime-modulo n-gram hashing, signed-sqrt gate, pre-conv norm_conv,
causal dilated depthwise conv1d + SiLU + gated_value residual, and per-document
boundary isolation under packed ``cu_seqlens``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.utils.dtensor import materialize_full

from .config import Qwen4HCConfig, Qwen4PLEConfig
from .hc import Qwen4GroupedRMSNorm

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime_64(value: int) -> bool:
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not _is_prime_64(candidate):
            candidate += 2
        prime = candidate
    return prime


class Qwen4NGramEmbedding(nn.Module):
    """Hashed n-gram embedding table matching Qwen4ExpTextNGramEmbedding bitwise."""

    def __init__(
        self,
        ple_cfg: Qwen4PLEConfig,
        vocab_size: int,
        eos_token_id: int,
        ple_layer_index: int,
    ) -> None:
        super().__init__()
        self.ngram_size = ple_cfg.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = ple_cfg.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.eos_token_id = int(eos_token_id)
        self.head_dim = ple_cfg.ple_embed_dim // self.ngram_heads

        multipliers = _build_layer_multipliers(vocab_size, self.ngram_size, ple_layer_index, ple_cfg.ple_seed)
        self._multipliers_list = multipliers
        self.register_buffer("layer_multipliers", torch.tensor(multipliers, dtype=torch.long), persistent=True)

        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _nth_prime_after(ple_cfg.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.total_vocab_size = total_vocab_size
        self._head_vocab_sizes_list = head_vocab_sizes
        self._head_offsets_list = head_offsets
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.long), persistent=True
        )
        self.register_buffer("ngram_heads_offsets", torch.tensor(head_offsets, dtype=torch.long), persistent=True)
        self.ngram_embedding = nn.Embedding(total_vocab_size, self.head_dim)

    @torch.no_grad()
    def init_weights(self) -> None:
        from torch.distributed.tensor import DTensor

        if not self.layer_multipliers.is_meta:
            self.layer_multipliers.copy_(
                torch.tensor(self._multipliers_list, dtype=torch.long, device=self.layer_multipliers.device)
            )
            self.ngram_heads_vocab_sizes.copy_(
                torch.tensor(self._head_vocab_sizes_list, dtype=torch.long, device=self.ngram_heads_vocab_sizes.device)
            )
            self.ngram_heads_offsets.copy_(
                torch.tensor(self._head_offsets_list, dtype=torch.long, device=self.ngram_heads_offsets.device)
            )
        w = self.ngram_embedding.weight
        if not w.is_meta:
            nn.init.normal_(w.to_local() if isinstance(w, DTensor) else w, mean=0.0, std=0.02)

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        """Segment-aware right shift matching transformers/mcore_bridge."""
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [B, S] -> returns [B, S, ple_embed_dim]."""
        input_ids = input_ids.long()
        previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)
        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]

        mults = self.layer_multipliers.to(device=input_ids.device)
        vocab_sizes = self.ngram_heads_vocab_sizes.to(device=input_ids.device)
        offsets = self.ngram_heads_offsets.to(device=input_ids.device)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * mults[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * mults[position])
            head_vocab_sizes = vocab_sizes[start_idx:end_idx]
            head_offsets = offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        emb_w = materialize_full(self.ngram_embedding.weight, name="ple.ngram_embedding.weight")
        return F.embedding(ngram_ids, emb_w).flatten(-2)


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding residual increment over the 4-stream HC hidden state."""

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_cfg: Qwen4HCConfig,
        ple_cfg: Qwen4PLEConfig,
        vocab_size: int,
        eos_token_id: int,
        ple_layer_index: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_cfg.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ngram_size = ple_cfg.ngram_size
        self.conv_kernel_size = ple_cfg.ple_conv_kernel_size
        self.conv_dilation = ple_cfg.ngram_size

        self.ple_embedding = Qwen4NGramEmbedding(ple_cfg, vocab_size, eos_token_id, ple_layer_index)
        self.key_proj = nn.Linear(ple_cfg.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_cfg.ple_embed_dim, hidden_size, bias=False)
        self.norm_key = Qwen4GroupedRMSNorm(hc_hidden_size, group_size=hidden_size, eps=rms_norm_eps)
        self.norm_query = Qwen4GroupedRMSNorm(hc_hidden_size, group_size=hidden_size, eps=rms_norm_eps)
        self.norm_conv = Qwen4GroupedRMSNorm(hc_hidden_size, group_size=hidden_size, eps=rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=self.conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def init_weights(self) -> None:
        from torch.distributed.tensor import DTensor

        def _local(p: torch.Tensor) -> torch.Tensor:
            return p.to_local() if isinstance(p, DTensor) else p

        self.ple_embedding.init_weights()
        nn.init.normal_(_local(self.key_proj.weight), mean=0.0, std=0.02)
        nn.init.normal_(_local(self.value_proj.weight), mean=0.0, std=0.02)
        nn.init.zeros_(_local(self.norm_key.weight))
        nn.init.zeros_(_local(self.norm_query.weight))
        nn.init.zeros_(_local(self.norm_conv.weight))
        nn.init.normal_(_local(self.conv1d.weight), mean=0.0, std=0.02)

    def _short_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Causal dilated depthwise conv1d + SiLU matching Qwen4ExpTextPLELayer._short_conv."""
        width = x.shape[-1]
        pad_len = (self.conv_kernel_size - 1) * self.conv_dilation
        x_pad = F.pad(x.transpose(1, 2), (pad_len, 0))
        conv_w = materialize_full(self.conv1d.weight, name="ple.conv1d.weight")
        conv_out = F.conv1d(x_pad, conv_w, dilation=self.conv_dilation, groups=width).transpose(1, 2)
        return F.silu(conv_out)

    def _compute_dense(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Dense [B, S, nH] + [B, S] matching Qwen4ExpTextPLELayer.compute / _mix."""
        embeddings = self.ple_embedding(input_ids).to(hidden_states.dtype)
        key_w = materialize_full(self.key_proj.weight, name="ple.key_proj.weight")
        val_w = materialize_full(self.value_proj.weight, name="ple.value_proj.weight")

        key_normed = self.norm_key(F.linear(embeddings, key_w)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = F.linear(embeddings, val_w)  # [B, S, H]
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_value_normed = self.norm_conv(gated_value)
        return gated_value + self._short_conv(gated_value_normed)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        offsets: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """hidden_states: [B, S, hc_count * H], input_ids: [B, S] -> increment [B, S, hc_count * H].

        When ``offsets`` (packed document boundaries) has more than 1 document and ``B == 1``,
        each document is computed independently so neither the n-gram shift nor the short
        convolution leaks across document boundaries.
        """
        if offsets is not None and len(offsets) > 2 and hidden_states.shape[0] == 1:
            chunks = []
            for start, end in zip(offsets[:-1], offsets[1:]):
                chunks.append(self._compute_dense(hidden_states[:, start:end, :], input_ids[:, start:end]))
            return torch.cat(chunks, dim=1)
        return self._compute_dense(hidden_states, input_ids)
