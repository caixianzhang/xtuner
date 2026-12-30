# Copyright (c) OpenMMLab. All rights reserved.
"""XTuner-native PR #8 CuTe operator kernels for Safin2-35B-A3B (generalized for TP=1 H=16)."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _ensure_cutlass_dsl_on_path() -> None:
    try:
        import cutlass.cute  # noqa: F401
        return
    except ImportError:
        pass
    uv_root = os.environ.get(
        "SAFIN2_UV_ROOT",
        "/mnt/shared-storage-user/llmit1/user/zhangcaixian/safin2_uv_env",
    )
    sp = Path(uv_root) / "overlays" / "cute_gemm_overlay" / "site-packages"
    for p in (sp, sp / "nvidia_cutlass_dsl" / "dsl_packages"):
        if p.is_dir():
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)


_ensure_cutlass_dsl_on_path()
