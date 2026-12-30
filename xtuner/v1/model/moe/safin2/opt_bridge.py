# Copyright (c) OpenMMLab. All rights reserved.
"""Orthogonal opt-in bridge for Safin2 PR #10 (system/replay-skip) & PR #9 (CuTe ops)."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Iterator

from .config import Safin2OptConfig


def _ensure_bench16_candidates_on_path(workspace: str) -> Path:
    cand_dir = Path(workspace) / "candidates"
    if not cand_dir.is_dir():
        raise FileNotFoundError(f"Safin2 candidates directory not found: {cand_dir}")
    cand_str = str(cand_dir)
    if cand_str not in sys.path:
        sys.path.insert(0, cand_str)
    return cand_dir


def _apply_opt_env(opt_cfg: Safin2OptConfig) -> dict[str, str | None]:
    updates = {
        "SAFIN2_OPT_PRESET": opt_cfg.preset,
        "SAFIN2_P0_1_CUTE": "1" if opt_cfg.p01_cute else "0",
        "SAFIN2_P0_1_CUTE_OVERLAP": "1" if opt_cfg.p01_cute_overlap else "0",
        "SAFIN2_P0_2_CUTE": "1" if opt_cfg.p02_cute else "0",
        "SAFIN2_P1_1_CUTE": "1" if opt_cfg.p11_cute else "0",
        "SAFIN2_P1_2_CUTE": "1" if opt_cfg.p12_cute else "0",
    }
    saved: dict[str, str | None] = {}
    for k, v in updates.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    return saved


def _restore_env(saved: dict[str, str | None]) -> None:
    for k, old in saved.items():
        if old is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = old


_ORIG_FUSED_SNAPSHOTS = None
_ORIG_DHU_JOINT = None
_ORIG_DHU_PACKED = None
_ORIG_STAGED_READ = None
_LOGLINEAR_FAST_CALLS = 0
_P01_CUTE_CALLS = 0
_P01_CUTE_INSTALLED = False


def install_loglinear_opt(opt_cfg: Safin2OptConfig | None) -> bool:
    """Install in-memory runtime optimizations onto upstream ``loglinear`` kernels.

    Does NOT modify any files on disk (preserves readonly ``safin2_uv_env`` and SHA checks).
    - When ``opt_cfg.loglinear_fast`` (or ``opt_cfg.p01_cute``) is True, enables
      ``compact_gradients=True``, ``key_adjoint_backend='prepared64'``, and
      ``optimized_core=True`` in ``loglinear.gsa2_tayra.fused_snapshots.fused_snapshots``.
    - When ``opt_cfg.p01_cute`` is True, also hooks ``loglinear.gsa2.dhu_joint.chunk_oja_bwd_dhu_joint``
      to dispatch qualified BF16 ``M=256, D in (128, 256)`` reverse scans to XTuner's
      head-generalized PR #8 P0-1 CuTe kernel (``ops_cute.p0_1_k_scan.candidate_k_reverse_scan``).
    """
    global _ORIG_FUSED_SNAPSHOTS, _ORIG_DHU_JOINT, _ORIG_DHU_PACKED, _ORIG_STAGED_READ, _P01_CUTE_INSTALLED
    if opt_cfg is None or not (opt_cfg.loglinear_fast or opt_cfg.p01_cute or opt_cfg.p11_cute):
        return False

    try:
        import loglinear.gsa2_tayra.fused_snapshots as fs_mod
    except ImportError:
        return False

    if opt_cfg.loglinear_fast or opt_cfg.p01_cute:
        if _ORIG_FUSED_SNAPSHOTS is None:
            _ORIG_FUSED_SNAPSHOTS = fs_mod.fused_snapshots

        orig_fn = _ORIG_FUSED_SNAPSHOTS

        def _fast_fused_snapshots(*inputs, **kwargs):
            global _LOGLINEAR_FAST_CALLS
            kwargs.setdefault("compact_gradients", True)
            kwargs.setdefault("key_adjoint_backend", "prepared64")
            kwargs.setdefault("optimized_core", True)
            _LOGLINEAR_FAST_CALLS += 1
            return orig_fn(*inputs, **kwargs)

        fs_mod.fused_snapshots = _fast_fused_snapshots

    if opt_cfg.p01_cute:
        import torch
        import triton
        import loglinear.gsa2.dhu_joint as dhu_joint_mod
        from .ops_cute.p0_1_k_scan import candidate_k_reverse_scan

        if _ORIG_DHU_JOINT is None:
            _ORIG_DHU_JOINT = dhu_joint_mod.chunk_oja_bwd_dhu_joint
        orig_dhu = _ORIG_DHU_JOINT
        prep_kernel = dhu_joint_mod._prepare_read_adjoint

        def _p01_cute_dhu_joint(
            q,
            vg,
            w,
            do,
            dk,
            gv=None,
            h0=None,
            dht=None,
            scale=None,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_size=64,
            states_in_fp32=False,
            dh_external=None,
            dh_external_indices=None,
            *,
            precision="legacy",
            prepared=False,
        ):
            global _P01_CUTE_CALLS
            # Only intercept qualified B=1, BF16, M=256, D in (128, 256), T%64==0, compact ext cases
            if (
                not prepared
                or states_in_fp32
                or cu_seqlens is not None
                or chunk_size != 64
                or h0 is not None
                or q.ndim != 4
                or q.shape[0] != 1
                or q.dtype != torch.bfloat16
                or not q.is_cuda
                or q.shape[1] % 64 != 0
                or q.shape[-1] not in (128, 256)
                or vg.shape[-1] != 256
                or (dh_external is not None and dh_external_indices is None)
            ):
                return orig_dhu(
                    q, vg, w, do, dk, gv=gv, h0=h0, dht=dht, scale=scale,
                    cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=chunk_size,
                    states_in_fp32=states_in_fp32, dh_external=dh_external,
                    dh_external_indices=dh_external_indices, precision=precision, prepared=prepared,
                )

            _, t, h, d = q.shape
            nt = t // 64
            dop = torch.empty_like(do)
            decay = torch.empty((1, nt, h, 256), device=q.device, dtype=torch.float32)
            prep_kernel[(triton.cdiv(do.numel(), 512),)](
                do, gv, dop, decay, t, H=h, M=256, N=do.numel(), BLOCK=512, num_warps=4
            )

            # Build per-page [nt, H, D, 256] FP32 read = (q_page.T @ dop_page) * scale
            q_pages = q.view(nt, 64, h, d).permute(0, 2, 3, 1).contiguous().view(nt * h, d, 64)
            dop_pages = dop.view(nt, 64, h, 256).permute(0, 2, 1, 3).contiguous().view(nt * h, 64, 256)
            read = (torch.bmm(q_pages, dop_pages).float() * float(scale)).view(nt, h, d, 256).contiguous()

            pv = vg.view(nt, 64, h, 256).permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            pw = w.view(nt, 64, h, 256).permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
            dk_3d = dk.view(t, h, d)
            dht_3d = (
                dht.view(h, d, 256)
                if dht is not None
                else torch.zeros((h, d, 256), device=q.device, dtype=torch.float32)
            )
            if dh_external is not None and dh_external.shape[0] > 0:
                ext_4d = dh_external.view(-1, h, d, 256)
                page_map = dh_external_indices.to(torch.int32).contiguous()
                ext_count = int(ext_4d.shape[0])
            else:
                ext_4d = torch.empty((0, h, d, 256), device=q.device, dtype=torch.float32)
                page_map = torch.full((nt,), -1, device=q.device, dtype=torch.int32)
                ext_count = 0

            dh, dk2_3d, _ = candidate_k_reverse_scan(
                read, pv, pw, dk_3d, dht_3d, ext_4d, page_map, decay.view(nt, h, 256),
                t, 0, nt, ext_count,
            )
            _P01_CUTE_CALLS += 1
            return dh, None, dk2_3d.view(1, t, h, d)

        dhu_joint_mod.chunk_oja_bwd_dhu_joint = _p01_cute_dhu_joint

        import loglinear.gsa2.dhu_packed as dhu_packed_mod

        if _ORIG_DHU_PACKED is None:
            _ORIG_DHU_PACKED = dhu_packed_mod.chunk_oja_bwd_dhu_packed
        orig_dhu_packed = _ORIG_DHU_PACKED

        def _p01_cute_dhu_packed(
            q,
            vg,
            w,
            do,
            dk,
            gv=None,
            h0=None,
            dht=None,
            scale=None,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_size=64,
            states_in_fp32=False,
            dh_external=None,
            dh_external_indices=None,
            *,
            precision="legacy",
        ):
            # Single-document packed path (cu_seqlens == [0, T], T % 64 == 0):
            # dispatch directly to P0-1 CuTe reverse scan.
            if (
                precision == "legacy"
                and not states_in_fp32
                and cu_seqlens is not None
                and cu_seqlens.ndim == 1
                and cu_seqlens.numel() == 2
                and chunk_size == 64
                and h0 is None
                and q.ndim == 4
                and q.shape[0] == 1
                and q.dtype == torch.bfloat16
                and q.is_cuda
                and q.shape[1] % 64 == 0
                and q.shape[-1] in (128, 256)
                and vg.shape[-1] == 256
                and (dh_external is None or dh_external_indices is not None)
            ):
                return _p01_cute_dhu_joint(
                    q,
                    vg,
                    w,
                    do,
                    dk,
                    gv=gv,
                    h0=None,
                    dht=dht,
                    scale=scale,
                    cu_seqlens=None,
                    chunk_indices=None,
                    chunk_size=chunk_size,
                    states_in_fp32=False,
                    dh_external=dh_external,
                    dh_external_indices=dh_external_indices,
                    precision="legacy",
                    prepared=True,
                )
            if os.environ.get("XTUNER_SAFIN2_PACKED_VARLEN_DHU", "original") == "original":
                from loglinear.gsa2._upstream.gated_oja_rule2.chunk_bwd import chunk_oja_bwd_dhu

                return chunk_oja_bwd_dhu(
                    q=q,
                    vg=vg,
                    w=w,
                    do=do,
                    dk=dk,
                    gv=gv,
                    h0=h0,
                    dht=dht,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    chunk_size=chunk_size,
                    states_in_fp32=states_in_fp32,
                    dh_external=dh_external,
                    dh_external_indices=dh_external_indices,
                )
            return orig_dhu_packed(
                q,
                vg,
                w,
                do,
                dk,
                gv=gv,
                h0=h0,
                dht=dht,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
                states_in_fp32=states_in_fp32,
                dh_external=dh_external,
                dh_external_indices=dh_external_indices,
                precision=precision,
            )

        dhu_packed_mod.chunk_oja_bwd_dhu_packed = _p01_cute_dhu_packed
        _P01_CUTE_INSTALLED = True

    if opt_cfg.p11_cute and not opt_cfg.packed_c1024:
        import loglinear.gsa2_tayra.staged_reader_dynamic as srd_mod
        from .packed_c1024 import staged_history_read_p11

        if _ORIG_STAGED_READ is None:
            _ORIG_STAGED_READ = srd_mod.staged_history_read

        def _p11_staged_read(
            q,
            states_k,
            states_v,
            weights,
            *,
            scale,
            chunk_size,
            absolute_start=0,
            query_group_size=256,
            reader_backend="original",
        ):
            if reader_backend != "original" or not q.is_cuda:
                return _ORIG_STAGED_READ(
                    q,
                    states_k,
                    states_v,
                    weights,
                    scale=scale,
                    chunk_size=chunk_size,
                    absolute_start=absolute_start,
                    query_group_size=query_group_size,
                    reader_backend=reader_backend,
                )
            q_group = chunk_size if (chunk_size <= 1024 and q.shape[1] > 256) else query_group_size
            return staged_history_read_p11(
                q,
                states_k,
                states_v,
                weights,
                scale=scale,
                chunk_size=chunk_size,
                absolute_start=absolute_start,
                query_group_size=q_group,
                use_p11_cute=True,
            )

        srd_mod.staged_history_read = _p11_staged_read

    return True


def get_loglinear_fast_calls() -> int:
    return _LOGLINEAR_FAST_CALLS


def get_p01_cute_calls() -> int:
    return _P01_CUTE_CALLS


def is_p01_cute_installed() -> bool:
    return _P01_CUTE_INSTALLED


def get_packed_c1024_calls() -> int:
    from .packed_c1024 import get_packed_c1024_calls as _fn

    return _fn()


def get_p11_u245_calls() -> int:
    from .packed_c1024 import get_p11_u245_calls as _fn

    return _fn()


def get_p11_u240_calls() -> int:
    from .packed_c1024 import get_p11_u240_calls as _fn

    return _fn()


@contextlib.contextmanager
def safin2_opt_scope(opt_cfg: Safin2OptConfig | None) -> Iterator[None]:
    """Activate Safin2 replay-skip / Triton / PR #8 CuTe operator hooks within scope.

    When ``opt_cfg`` is ``None`` or ``opt_cfg.enabled`` is ``False``, this is a zero-overhead
    no-op and does not import any external candidate modules.
    """
    if opt_cfg is None or not opt_cfg.enabled:
        yield
        return

    _ensure_bench16_candidates_on_path(opt_cfg.bench16_workspace)
    saved_env = _apply_opt_env(opt_cfg)
    try:
        from safin2_opt import compose  # type: ignore[import-not-found]

        with contextlib.ExitStack() as stack:
            if hasattr(compose, "bound"):
                stack.enter_context(compose.bound(replay_layers=opt_cfg.replay_layers))
            if any((opt_cfg.p01_cute, opt_cfg.p02_cute, opt_cfg.p11_cute, opt_cfg.p12_cute)):
                from safin2_opt import ops_cute_plugins  # type: ignore[import-not-found]

                if hasattr(ops_cute_plugins, "ops_cute_bound_scope"):
                    stack.enter_context(
                        ops_cute_plugins.ops_cute_bound_scope(
                            p01_cute=opt_cfg.p01_cute,
                            p02_cute=opt_cfg.p02_cute,
                            p11_cute=opt_cfg.p11_cute,
                            p12_cute=opt_cfg.p12_cute,
                        )
                    )
            yield
    finally:
        _restore_env(saved_env)
