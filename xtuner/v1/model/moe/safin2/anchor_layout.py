# Copyright (c) OpenMMLab. All rights reserved.
"""Pure PyTorch cross-layer anchor stream layout for Safin2 Tayra in XTuner."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from xtuner.v1.data_proto import SequenceContext


@dataclass(frozen=True)
class Safin2AnchorLayout:
    """Packed document offsets and archive anchor counts (TP=1, CP=1)."""

    offsets: tuple[int, ...]
    anchor_offsets: tuple[int, ...]
    padded_anchor_count: int
    local_anchor_count: int
    local_text_length: int
    sequence_parallel: bool = False
    context_parallel_size: int = 1
    turn_end_positions: tuple[tuple[int, ...], ...] | None = None

    @property
    def anchor_count(self) -> int:
        return self.anchor_offsets[-1]

    @property
    def cp_padded_anchor_count(self) -> int:
        return self.padded_anchor_count // self.context_parallel_size


def extract_cu_seqlens(seq_ctx: SequenceContext, seq_len: int, device: torch.device) -> torch.Tensor:
    """Return 1D int32 ``cu_seqlens`` from XTuner ``SequenceContext``."""
    cu = getattr(seq_ctx, "cu_seq_lens_q", None)
    if cu is not None:
        return cu.to(device=device, dtype=torch.int32)
    return torch.tensor([0, seq_len], device=device, dtype=torch.int32)


def compute_anchor_layout(
    seq_ctx: SequenceContext,
    seq_len: int,
    *,
    chunk_size: int,
) -> Safin2AnchorLayout:
    """Compute fixed-interval archive anchor layout from XTuner ``SequenceContext``."""
    cu_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
    cu = cu_cpu if cu_cpu is not None else getattr(seq_ctx, "cu_seq_lens_q", None)
    if cu is not None:
        offsets = tuple(int(x) for x in cu.detach().cpu().tolist())
    else:
        offsets = (0, seq_len)

    if len(offsets) < 2 or offsets[0] != 0 or any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"Invalid document offsets for Safin2 anchor layout: {offsets}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    anchors = [0]
    for start, end in zip(offsets, offsets[1:]):
        anchors.append(anchors[-1] + (end - start) // chunk_size)

    local_count = max(1, anchors[-1])
    return Safin2AnchorLayout(
        offsets=offsets,
        anchor_offsets=tuple(anchors),
        padded_anchor_count=local_count,
        local_anchor_count=local_count,
        local_text_length=offsets[-1],
    )


def split_anchor_stream_bsh(
    hidden_states: torch.Tensor,
    layout: Safin2AnchorLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``[B, T + A, D]`` into ``text [B, T, D]`` and ``anchors [B, A, D]``."""
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected 3D hidden_states [B, S, D], got {tuple(hidden_states.shape)}")
    text, anchors = hidden_states.split((layout.local_text_length, layout.local_anchor_count), dim=1)
    return text, anchors


def append_anchor_stream_bsh(
    hidden_states: torch.Tensor,
    anchor_embedding: torch.Tensor,
    layout: Safin2AnchorLayout,
) -> torch.Tensor:
    """Append ``layout.local_anchor_count`` initialized anchor tokens along dim=1."""
    bsz = hidden_states.shape[0]
    width = hidden_states.shape[-1]
    emb = anchor_embedding.to(device=hidden_states.device, dtype=hidden_states.dtype)
    if emb.shape[-1] == width:
        anchor_rows = emb.view(1, 1, width).expand(bsz, layout.local_anchor_count, width)
    elif width % emb.shape[-1] == 0:
        hc_count = width // emb.shape[-1]
        anchor_rows = emb.view(1, 1, 1, emb.shape[-1]).expand(bsz, layout.local_anchor_count, hc_count, emb.shape[-1])
        anchor_rows = anchor_rows.reshape(bsz, layout.local_anchor_count, width)
    else:
        raise ValueError(f"anchor_embedding dim {emb.shape[-1]} incompatible with hidden width {width}")
    return torch.cat((hidden_states, anchor_rows.contiguous()), dim=1)


def strip_anchor_stream_bsh(
    hidden_states: torch.Tensor,
    layout: Safin2AnchorLayout,
) -> torch.Tensor:
    """Remove appended anchor tokens before LM head."""
    return hidden_states[:, : layout.local_text_length, :]
