"""Offline CPU unit tests & bench16 imbalance analysis for Safin2 cross-rank pack balancer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

try:
    from xtuner.v1.model.moe.safin2.pack_balancer import (
        balance_multi_pack_lengths,
        balance_varlen_lengths,
        safin2_doc_cost,
        safin2_history_work,
        slice_pack_contiguous,
        summarize_balance,
    )
except ModuleNotFoundError:
    _pb_path = Path(__file__).resolve().parents[2] / "xtuner/v1/model/moe/safin2/pack_balancer.py"
    _spec = importlib.util.spec_from_file_location("pack_balancer", _pb_path)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    balance_multi_pack_lengths = _mod.balance_multi_pack_lengths
    balance_varlen_lengths = _mod.balance_varlen_lengths
    safin2_doc_cost = _mod.safin2_doc_cost
    safin2_history_work = _mod.safin2_history_work
    slice_pack_contiguous = _mod.slice_pack_contiguous
    summarize_balance = _mod.summarize_balance


def test_history_work_and_cost() -> None:
    assert safin2_history_work(512, 1024) == 0
    assert safin2_history_work(1024, 1024) == 0
    assert safin2_history_work(2048, 1024) == 1024
    assert safin2_history_work(3072, 1024) == 1024 + 2 * 1024
    assert safin2_history_work(16384, 1024) == 1024 * (15 * 16 // 2)
    assert safin2_doc_cost(16384) > safin2_doc_cost(2048) > safin2_doc_cost(512) > 0


def test_conservation_and_edge_cases() -> None:
    # Edge 1: oversized single document (> seq_len) + tiny docs
    docs = [40000] + [256] * 36 + [144]  # sum = 40000 + 9216 + 144 = 49360 -> pad to 65536
    docs.append(65536 - sum(docs))
    bins = balance_varlen_lengths(docs, world_size=4, seq_len=16384)
    assert len(bins) == 4
    assert all(sum(b) == 16384 for b in bins)
    assert sum(sum(b) for b in bins) == 65536

    # Edge 2: regular 8x2048 across 16 ranks
    reg = [2048] * 128
    bins_reg = balance_varlen_lengths(reg, world_size=16, seq_len=16384)
    st = summarize_balance(bins_reg)
    assert st["docs_min"] == st["docs_max"] == 8
    assert st["anc_min"] == st["anc_max"] == 16
    assert st["hist_w_max_over_avg"] == 1.0

    # Edge 3: determinism
    bins_reg2 = balance_varlen_lengths(reg, world_size=16, seq_len=16384)
    assert bins_reg == bins_reg2


def test_bench16_real_packs_offline() -> None:
    data_candidates = [
        Path("/mnt/hgfs/nfs_share/ailab/my_xtunner-v1/experiments/safin2_35b_a3b/bench16_workspace/bench16/data.json"),
        Path(
            "/mnt/shared-storage-user/llmit1/user/zhangcaixian/my_xtunner-v1/"
            "experiments/safin2_35b_a3b/bench16_master_b70d6d6/bench16/data.json"
        ),
    ]
    data_path = next((p for p in data_candidates if p.is_file()), None)
    if data_path is None:
        print("[SKIP] bench16 data.json not found locally", flush=True)
        return

    with open(data_path) as f:
        cases = json.load(f)["cases"]

    pack_groups = {
        "256k_short_mix": [
            "256k_short:395938",
            "256k_short:395939",
            "256k_short:395952",
            "256k_short:395960",
        ],
        "256k_long_mix": [
            "256k_long:106026",
            "256k_long:106043",
            "256k_long:106046",
            "256k_long:106047",
        ],
        "256k_mixed_8pack": [
            "256k_long:106026",
            "256k_short:395938",
            "256k_long:106043",
            "256k_short:395939",
            "256k_long:106046",
            "256k_short:395952",
            "256k_long:106047",
            "256k_short:395960",
        ],
    }

    world_size = 16
    seq_len = 16384

    for gname, pids in pack_groups.items():
        packs = []
        for pid in pids:
            e = cases[pid]
            ns = e.get("ns") or e.get("lengths") or e.get("docs") or e["doc_lengths"]
            packs.append(ns)

        print(f"\n=== {gname} (world={world_size}, seq_len={seq_len}) ===", flush=True)

        # 1. Contiguous (none) vs intra_pack
        none_hw_ratios, intra_hw_ratios = [], []
        none_cost_ratios, intra_cost_ratios = [], []
        for pid, ns in zip(pids, packs):
            b_none = slice_pack_contiguous(ns, world_size, seq_len)
            b_intra = balance_varlen_lengths(ns, world_size, seq_len)
            assert sum(sum(r) for r in b_intra) == world_size * seq_len
            assert all(sum(r) == seq_len for r in b_intra)
            s_none = summarize_balance(b_none)
            s_intra = summarize_balance(b_intra)
            none_hw_ratios.append(s_none["hist_w_max_over_avg"])
            intra_hw_ratios.append(s_intra["hist_w_max_over_avg"])
            none_cost_ratios.append(s_none["cost_max_over_avg"])
            intra_cost_ratios.append(s_intra["cost_max_over_avg"])
            print(
                f"  {pid:18s} | none:  docs={s_none['docs_min']:3d}-{s_none['docs_max']:3d}, "
                f"anc={s_none['anc_min']:2d}-{s_none['anc_max']:2d} (zero={s_none['anc_zero_ranks']:2d}), "
                f"hw_max/avg={s_none['hist_w_max_over_avg']:5.2f}x, cost_max/avg={s_none['cost_max_over_avg']:5.2f}x",
                flush=True,
            )
            print(
                f"  {'':18s} | intra: docs={s_intra['docs_min']:3d}-{s_intra['docs_max']:3d}, "
                f"anc={s_intra['anc_min']:2d}-{s_intra['anc_max']:2d} (zero={s_intra['anc_zero_ranks']:2d}), "
                f"hw_max/avg={s_intra['hist_w_max_over_avg']:5.2f}x, cost_max/avg={s_intra['cost_max_over_avg']:5.2f}x",
                flush=True,
            )

        # 2. cross_pack
        steps_cross = balance_multi_pack_lengths(packs, world_size, seq_len)
        assert len(steps_cross) == len(packs)
        cross_hw_ratios, cross_cost_ratios = [], []
        for si, step_bins in enumerate(steps_cross):
            assert len(step_bins) == world_size
            assert all(sum(r) == seq_len for r in step_bins)
            s_c = summarize_balance(step_bins)
            cross_hw_ratios.append(s_c["hist_w_max_over_avg"])
            cross_cost_ratios.append(s_c["cost_max_over_avg"])
            print(
                f"  cross_step[{si}]     | cross: docs={s_c['docs_min']:3d}-{s_c['docs_max']:3d}, "
                f"anc={s_c['anc_min']:2d}-{s_c['anc_max']:2d} (zero={s_c['anc_zero_ranks']:2d}), "
                f"hw_max/avg={s_c['hist_w_max_over_avg']:5.2f}x, cost_max/avg={s_c['cost_max_over_avg']:5.2f}x",
                flush=True,
            )

        print(
            f"  [AVG {gname}] hw_max/avg: none={sum(none_hw_ratios)/len(none_hw_ratios):.2f}x -> "
            f"intra={sum(intra_hw_ratios)/len(intra_hw_ratios):.2f}x -> "
            f"cross={sum(cross_hw_ratios)/len(cross_hw_ratios):.2f}x | "
            f"cost_max/avg: none={sum(none_cost_ratios)/len(none_cost_ratios):.2f}x -> "
            f"intra={sum(intra_cost_ratios)/len(intra_cost_ratios):.2f}x -> "
            f"cross={sum(cross_cost_ratios)/len(cross_cost_ratios):.2f}x",
            flush=True,
        )

        # Invariant: cross_pack must substantially reduce average imbalance on short/mixed packs
        if gname in ("256k_short_mix", "256k_mixed_8pack"):
            avg_none_hw = sum(none_hw_ratios) / len(none_hw_ratios)
            avg_cross_hw = sum(cross_hw_ratios) / len(cross_hw_ratios)
            avg_cross_cost = sum(cross_cost_ratios) / len(cross_cost_ratios)
            assert avg_cross_hw < avg_none_hw * 0.5, f"{gname}: hw imbalance not reduced enough: {avg_none_hw} -> {avg_cross_hw}"
            assert avg_cross_cost < 1.50, f"{gname}: avg cross_pack cost imbalance too high: {avg_cross_cost}"


def main() -> None:
    test_history_work_and_cost()
    test_conservation_and_edge_cases()
    test_bench16_real_packs_offline()
    print("\nSAFIN2_PACK_BALANCER_CPU_PASS", flush=True)


if __name__ == "__main__":
    main()
