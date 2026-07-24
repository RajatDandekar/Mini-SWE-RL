"""GRPO++ trainer integration for the Isomorphic Perturbation Reward.

This module wires ``ipr.reward.grade`` in as the RL reward for a DeepSWE-style
GRPO++ loop. Two entry points:

    reward.py-free public surface:
        ipr_reward_fn        -> reward callable in the trainer's expected shape
        grpo_advantages      -> group-relative advantage (DeepSWE recipe)
        GRPOppConfig         -> the loaded, typed training config
        register_ipr_estimator -> register IPR-LOO adv estimator with SkyRL

The heavy path (``grpo.py``) targets the real SkyRL / rLLM GRPO API (7-14B
policy, H100 pod, async vLLM rollouts) and only imports torch/skyrl lazily, so
importing this package never requires a GPU. The offline proof lives in
``smoke_train.py``, which closes the whole loop on ``ipr.localgym`` with a stub
policy on CPU using nothing but the standard library.
"""

from __future__ import annotations

from .grpo import (
    GRPOppConfig,
    grpo_advantages,
    ipr_reward_fn,
    load_config,
    register_ipr_estimator,
)

__all__ = [
    "GRPOppConfig",
    "grpo_advantages",
    "ipr_reward_fn",
    "load_config",
    "register_ipr_estimator",
]
