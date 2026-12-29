"""XTuner v1 SFT/CPT template config for Safin2-35B-A3B v6.

Recommended environment variables for cross-node 16x H200 (EP16):
    export CUDA_DEVICE_MAX_CONNECTIONS=8
    export XTUNER_DEEPEP_NUM_SMS=32
    export XTUNER_DEEPEP_NUM_QPS_PER_RANK=32
    export XTUNER_MOE_SHARED_EXPERT_OVERLAP=1

For single-node 8x H200 (EP8):
    export CUDA_DEVICE_MAX_CONNECTIONS=8
    export XTUNER_DEEPEP_NUM_SMS=28
    export XTUNER_MOE_SHARED_EXPERT_OVERLAP=1
"""

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.model.moe.safin2 import Safin2_35B_A3BConfig, Safin2OptConfig

# Model configuration (opt-in optimizations default to off; flip flags below for A/B)
model_cfg = Safin2_35B_A3BConfig(
    ep_size=16,
    expert_tp_size=1,
    dispatcher="deepep",
    safin2_opt=Safin2OptConfig(
        enabled=False,
        replay_layers=0,
        p01_cute=False,
        p01_cute_overlap=False,
        p02_cute=False,
        p11_cute=False,
        p12_cute=False,
        compile_hc=True,
    ),
)

fsdp_cfg = FSDPConfig(
    tp_size=1,
    ep_size=16,
    reshard_after_forward=True,
    recompute_ratio=1.0,
    torch_compile=True,
)

optim_cfg = AdamWConfig(
    lr=5e-5,
    betas=(0.9, 0.95),
    weight_decay=0.01,
    foreach=False,
)

lr_cfg = LRConfig(
    lr_type="cosine",
    warmup_ratio=0.03,
)
