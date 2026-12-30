# Copyright (c) OpenMMLab. All rights reserved.
"""Safin2-aware variable-length cross-rank load balancer (zero-VRAM, zero-kernel intrusion).

For Safin2 (GSA2 + Tayra with anchor interval ``C=1024``), contiguous slicing of packed
variable-length batches across DP/EP ranks causes severe straggler imbalance: some ranks
receive only tiny documents (0 anchors, local-only path) while other ranks receive long
documents (13-15 anchors and quadratic-in-chunks Tayra history reads).

This module provides:
  1. ``safin2_doc_cost``: Safin2-specific proxy cost combining anchor count, Tayra
     history-read pair-token work, and per-document fixed overhead;
  2. ``balance_varlen_lengths``: LPT (Longest Processing Time first) greedy assignment
     with exact ``seq_len`` token conservation across ``world_size`` ranks;
  3. ``balance_multi_pack_lengths``: multi-step pool balancing across ``P * world_size``
     rank slots so extreme single-pack outliers (e.g. 3585 tiny docs + 1 7008-token doc)
     are smoothed across steps, reducing both straggler latency and CUDA allocator
     fragmentation;
  4. ``summarize_balance``: structured per-rank imbalance diagnostics.
"""

from __future__ import annotations

from typing import Any, Sequence


def safin2_history_work(length: int, chunk_size: int = 1024) -> int:
    """Exact Tayra history-read pair-token work for a document of ``length`` tokens.

    Tokens in the first chunk ``[0, C)`` have 0 visible completed anchors.
    Tokens in chunk ``g >= 1`` (``[g*C, min((g+1)*C, length))``) attend to ``g``
    completed anchors, contributing ``tokens_in_g * g`` pair-token reads.
    """
    if length <= chunk_size:
        return 0
    rem = length - chunk_size
    full_groups, tail = divmod(rem, chunk_size)
    # sum_{g=1}^{full_groups} g * C + (full_groups + 1) * tail
    return chunk_size * (full_groups * (full_groups + 1) // 2) + (full_groups + 1) * tail


def safin2_doc_cost(
    length: int,
    chunk_size: int = 1024,
    *,
    alpha: float = 0.0,
    beta: float = 256.0,
    gamma: float = 1.0,
    delta: float = 64.0,
) -> float:
    """Safin2-specific proxy compute cost for a single document of ``length`` tokens.

    Components:
      - ``alpha * length``: linear token cost (cancels when every rank has equal tokens);
      - ``beta * (length // chunk_size)``: anchor readout & landmark pooling cost;
      - ``gamma * safin2_history_work(length, chunk_size)``: Tayra history-read U245/U240 work;
      - ``delta``: fixed per-document scheduling/grouping overhead.
    """
    if length <= 0:
        return 0.0
    anchors = length // chunk_size
    hist_w = safin2_history_work(length, chunk_size)
    return alpha * length + beta * anchors + gamma * hist_w + delta


def slice_pack_contiguous(
    doc_lengths: Sequence[int],
    world_size: int,
    seq_len: int,
) -> list[list[int]]:
    """Baseline contiguous slicing of a packed document sequence across ``world_size`` ranks."""
    total = sum(doc_lengths)
    expected = world_size * seq_len
    if total != expected:
        raise ValueError(f"Total tokens {total} != world_size * seq_len ({expected})")
    per_rank: list[list[int]] = []
    for r in range(world_size):
        r_start = r * seq_len
        r_end = r_start + seq_len
        pos = 0
        local_lens: list[int] = []
        for dlen in doc_lengths:
            d_start = pos
            d_end = pos + dlen
            pos = d_end
            ov_s = max(d_start, r_start)
            ov_e = min(d_end, r_end)
            if ov_e > ov_s:
                local_lens.append(ov_e - ov_s)
        per_rank.append(local_lens)
    return per_rank


def _split_oversized_docs(doc_lengths: Sequence[int], seq_len: int) -> list[int]:
    """Split documents longer than ``seq_len`` into ``seq_len``-sized chunks plus remainder."""
    segs: list[int] = []
    for d in doc_lengths:
        if d <= 0:
            continue
        rem = int(d)
        while rem > seq_len:
            segs.append(seq_len)
            rem -= seq_len
        if rem > 0:
            segs.append(rem)
    return segs


def balance_varlen_lengths(
    doc_lengths: Sequence[int],
    world_size: int,
    seq_len: int,
    *,
    chunk_size: int = 1024,
    beta: float = 256.0,
    gamma: float = 1.0,
    delta: float = 64.0,
) -> list[list[int]]:
    """Balance variable-length documents across ``world_size`` ranks with exact ``seq_len`` per rank.

    Uses LPT (Longest Processing Time first) greedy bin-packing keyed by ``safin2_doc_cost``.
    Documents strictly longer than ``seq_len`` are first split into ``seq_len``-sized chunks
    (matching CP=1 semantics). If a tail document cannot fit intact into any single rank's
    remaining capacity, only that tail document is split across the remaining capacity so
    every rank receives exactly ``seq_len`` tokens with zero padding and exact token conservation.
    """
    total = sum(int(x) for x in doc_lengths)
    expected = world_size * seq_len
    if total != expected:
        raise ValueError(f"Total tokens {total} != world_size * seq_len ({expected})")
    if world_size <= 1:
        return [[int(x) for x in doc_lengths if int(x) > 0]]

    segs = _split_oversized_docs(doc_lengths, seq_len)
    # Sort descending by (Safin2 cost, length) so high-history-work docs are placed first.
    segs.sort(
        key=lambda ln: (safin2_doc_cost(ln, chunk_size, beta=beta, gamma=gamma, delta=delta), ln),
        reverse=True,
    )

    bins: list[list[int]] = [[] for _ in range(world_size)]
    rem_cap = [seq_len] * world_size
    bin_cost = [0.0] * world_size

    overflow: list[int] = []
    for ln in segs:
        best_r = -1
        best_key: tuple[float, int, int] | None = None
        for r in range(world_size):
            if rem_cap[r] >= ln:
                # Prefer lowest cost, then largest remaining capacity, then lowest rank index.
                key = (bin_cost[r], -rem_cap[r], r)
                if best_key is None or key < best_key:
                    best_key = key
                    best_r = r
        if best_r >= 0:
            bins[best_r].append(ln)
            rem_cap[best_r] -= ln
            bin_cost[best_r] += safin2_doc_cost(ln, chunk_size, beta=beta, gamma=gamma, delta=delta)
        else:
            overflow.append(ln)

    # Place any remaining overflow segments by splitting across ranks with remaining capacity,
    # prioritizing lowest-cost ranks first.
    for ln in overflow:
        rem = ln
        while rem > 0:
            candidates = [r for r in range(world_size) if rem_cap[r] > 0]
            if not candidates:
                raise RuntimeError("Internal error: no remaining capacity during overflow placement")
            # Pick rank with largest remaining capacity (ties broken by lowest cost) to minimize splits.
            r = min(candidates, key=lambda idx: (-rem_cap[idx], bin_cost[idx], idx))
            take = min(rem, rem_cap[r])
            bins[r].append(take)
            rem_cap[r] -= take
            bin_cost[r] += safin2_doc_cost(take, chunk_size, beta=beta, gamma=gamma, delta=delta)
            rem -= take

    # Verify exact token conservation
    for r in range(world_size):
        if rem_cap[r] != 0 or sum(bins[r]) != seq_len:
            raise RuntimeError(f"Rank {r} token sum mismatch: {sum(bins[r])} != {seq_len}")
    return bins


def balance_multi_pack_lengths(
    packs: Sequence[Sequence[int]],
    world_size: int,
    seq_len: int,
    *,
    chunk_size: int = 1024,
    beta: float = 256.0,
    gamma: float = 1.0,
    delta: float = 64.0,
) -> list[list[list[int]]]:
    """Length-bucketed multi-pack balancing across ``P`` steps x ``world_size`` ranks.

    Pools all documents across ``P`` packs, splits oversized docs (> ``seq_len``), sorts
    segments descending by length, partitions them into ``P`` equal-token (``world_size * seq_len``)
    buckets so documents of similar length land in the same synchronous step, and finally
    runs Safin2-cost LPT balancing across the ``world_size`` ranks inside each bucket.
    """
    num_packs = len(packs)
    if num_packs == 0:
        return []
    pooled: list[int] = []
    for p in packs:
        pooled.extend(int(x) for x in p)

    step_tokens = world_size * seq_len
    if sum(pooled) != num_packs * step_tokens:
        raise ValueError(f"Total tokens {sum(pooled)} != num_packs * world_size * seq_len ({num_packs * step_tokens})")

    segs = _split_oversized_docs(pooled, seq_len)
    segs.sort(reverse=True)

    # Partition sorted segments into P contiguous equal-token buckets (splitting at most 1 boundary doc/bucket).
    buckets: list[list[int]] = [[] for _ in range(num_packs)]
    b_idx = 0
    b_rem = step_tokens
    for ln in segs:
        rem = ln
        while rem > 0:
            take = min(rem, b_rem)
            buckets[b_idx].append(take)
            b_rem -= take
            rem -= take
            if b_rem == 0 and b_idx + 1 < num_packs:
                b_idx += 1
                b_rem = step_tokens

    return [
        balance_varlen_lengths(
            bucket,
            world_size=world_size,
            seq_len=seq_len,
            chunk_size=chunk_size,
            beta=beta,
            gamma=gamma,
            delta=delta,
        )
        for bucket in buckets
    ]


def summarize_balance(
    per_rank_lens: Sequence[Sequence[int]],
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Compute per-rank balance metrics (docs, anchors, history work, proxy cost)."""
    w = len(per_rank_lens)
    docs = [len(r) for r in per_rank_lens]
    ancs = [sum(x // chunk_size for x in r) for r in per_rank_lens]
    hws = [sum(safin2_history_work(x, chunk_size) for x in r) for r in per_rank_lens]
    costs = [sum(safin2_doc_cost(x, chunk_size) for x in r) for r in per_rank_lens]

    avg_hw = sum(hws) / max(1, w)
    avg_cost = sum(costs) / max(1, w)
    return {
        "world_size": w,
        "docs_min": min(docs),
        "docs_max": max(docs),
        "docs_ratio": max(docs) / max(1, min(docs)),
        "anc_min": min(ancs),
        "anc_max": max(ancs),
        "anc_zero_ranks": sum(1 for a in ancs if a == 0),
        "hist_w_min": min(hws),
        "hist_w_avg": avg_hw,
        "hist_w_max": max(hws),
        "hist_w_max_over_avg": (max(hws) / avg_hw) if avg_hw > 0 else 1.0,
        "cost_min": min(costs),
        "cost_avg": avg_cost,
        "cost_max": max(costs),
        "cost_max_over_avg": (max(costs) / avg_cost) if avg_cost > 0 else 1.0,
    }
