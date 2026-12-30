# Copyright (c) OpenMMLab. All rights reserved.
"""Safin2-35B-A3B v6 model package for XTuner."""

from .config import (
    Qwen4HCConfig,
    Qwen4PLEConfig,
    Safin2_35B_A3BConfig,
    Safin2AttentionConfig,
    Safin2MoEConfig,
    Safin2OptConfig,
)
from .decoder_layer import Safin2MoEDecoderLayer
from .hc import Qwen4GatedResidual, Qwen4GroupedRMSNorm
from .mixer import Safin2Mixer
from .opt_bridge import safin2_opt_scope
from .ple import Qwen4NGramEmbedding, Qwen4PLELayer
from .safin2 import Safin2MoE

__all__ = [
    "Qwen4GatedResidual",
    "Qwen4GroupedRMSNorm",
    "Qwen4HCConfig",
    "Qwen4NGramEmbedding",
    "Qwen4PLEConfig",
    "Qwen4PLELayer",
    "Safin2AttentionConfig",
    "Safin2Mixer",
    "Safin2MoE",
    "Safin2MoEConfig",
    "Safin2MoEDecoderLayer",
    "Safin2OptConfig",
    "Safin2_35B_A3BConfig",
    "safin2_opt_scope",
]
