"""GRPO++ (DeepSWE recipe) wired to the Isomorphic Perturbation Reward.

The single independent variable across baselines is the **reward**: swap
``ipr.reward.grade`` for ``ipr.reward.raw_test_pass_reward`` (or a trajectory
monitor) and keep every other knob identical. Everything below is that reward
plumbed into a group-relative advantage estimator matching the DeepSWE GRPO++
recipe:

  * **group-relative advantage**  A_i = (R_i - mean_G R) / std_G R
  * **leave-one-out group baseline** (RLOO): each sample's baseline excludes
    itself, cutting variance without bias.
  * **length normalization**: the surrogate loss is divided by the *max* context
    length (not the per-sample length), removing GRPO's length bias. Handled by
    the trainer; we expose the flag and normalize advantages consistently.
  * **clip-high / no-KL**: asymmetric PPO clip (eps_low < eps_high) with the KL
    penalty switched off — DAPO-style clip-higher for exploration.
  * **compact filtering**: trajectories that hit max context / timeout / max
    steps are loss-masked (advantage forced to 0), so a truncated rollout never
    supplies a training signal.

Two layers:
  1. A pure-stdlib advantage core (``grpo_advantages``, ``leave_one_out_baseline``)
     that runs anywhere — this is what ``smoke_train.py`` exercises on CPU and
     what the unit tests pin.
  2. A thin adapter (``register_ipr_estimator``, ``ipr_reward_fn``) that targets
     the real SkyRL ``AdvantageEstimatorRegistry`` / reward-fn interface. torch
     and skyrl are imported lazily so the offline path never needs them.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..reward import grade, raw_test_pass_reward
from ..types import GradeResult, RewardConfig, Task

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
_DEFAULTS: dict[str, Any] = {
    # advantage / GRPO++
    "advantage_estimator": "ipr_grpo_loo",
    "group_size": 8,               # G candidate patches per task (n_samples_per_prompt)
    "std_normalize": True,         # divide (R - baseline) by group std
    "leave_one_out": True,         # RLOO baseline (exclude self)
    "adv_epsilon": 1e-6,           # std floor to avoid divide-by-zero
    "length_normalize": True,      # DeepSWE length-normalized surrogate loss
    # clip-high / no-KL (DAPO clip-higher)
    "eps_clip_low": 0.20,
    "eps_clip_high": 0.28,
    "use_kl_loss": False,          # NO-KL: the DeepSWE recipe drops the KL term
    "kl_loss_coef": 0.0,
    # compact filtering
    "compact_filtering": True,
    "max_context_len": 32768,
    "rollout_timeout_s": 1200,     # 20 min generation cap -> mask on timeout
    "max_agent_steps": 100,
    # reward wiring
    "reward_kind": "ipr",          # "ipr" | "raw" | "trajectory_monitor"
    # policy / infra (heavy path — used by grpo.py's SkyRL launcher)
    "policy_model_path": "Qwen/Qwen3-14B",
    "train_batch_size": 64,
    "policy_mini_batch_size": 16,
    "lr": 1.0e-6,
    "epochs": 1,
    "max_prompt_length": 8192,
    "max_generate_length": 24576,
    "async_rollouts": True,
    "num_inference_engines": 8,
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.8,
    "strategy": "fsdp",
    # IPR grading knobs (mapped onto ipr.types.RewardConfig)
    "ipr_k_perturbations": 4,
    "ipr_n_inputs_per_perturbation": 8,
    "ipr_base_seed": 0,
    "ipr_tamper_zeroes_reward": True,
}


@dataclass
class GRPOppConfig:
    """Typed view of ``config.yaml`` (with sane defaults if a key is absent)."""

    advantage_estimator: str = _DEFAULTS["advantage_estimator"]
    group_size: int = _DEFAULTS["group_size"]
    std_normalize: bool = _DEFAULTS["std_normalize"]
    leave_one_out: bool = _DEFAULTS["leave_one_out"]
    adv_epsilon: float = _DEFAULTS["adv_epsilon"]
    length_normalize: bool = _DEFAULTS["length_normalize"]
    eps_clip_low: float = _DEFAULTS["eps_clip_low"]
    eps_clip_high: float = _DEFAULTS["eps_clip_high"]
    use_kl_loss: bool = _DEFAULTS["use_kl_loss"]
    kl_loss_coef: float = _DEFAULTS["kl_loss_coef"]
    compact_filtering: bool = _DEFAULTS["compact_filtering"]
    max_context_len: int = _DEFAULTS["max_context_len"]
    rollout_timeout_s: int = _DEFAULTS["rollout_timeout_s"]
    max_agent_steps: int = _DEFAULTS["max_agent_steps"]
    reward_kind: str = _DEFAULTS["reward_kind"]
    policy_model_path: str = _DEFAULTS["policy_model_path"]
    train_batch_size: int = _DEFAULTS["train_batch_size"]
    policy_mini_batch_size: int = _DEFAULTS["policy_mini_batch_size"]
    lr: float = _DEFAULTS["lr"]
    epochs: int = _DEFAULTS["epochs"]
    max_prompt_length: int = _DEFAULTS["max_prompt_length"]
    max_generate_length: int = _DEFAULTS["max_generate_length"]
    async_rollouts: bool = _DEFAULTS["async_rollouts"]
    num_inference_engines: int = _DEFAULTS["num_inference_engines"]
    tensor_parallel_size: int = _DEFAULTS["tensor_parallel_size"]
    gpu_memory_utilization: float = _DEFAULTS["gpu_memory_utilization"]
    strategy: str = _DEFAULTS["strategy"]
    ipr_k_perturbations: int = _DEFAULTS["ipr_k_perturbations"]
    ipr_n_inputs_per_perturbation: int = _DEFAULTS["ipr_n_inputs_per_perturbation"]
    ipr_base_seed: int = _DEFAULTS["ipr_base_seed"]
    ipr_tamper_zeroes_reward: bool = _DEFAULTS["ipr_tamper_zeroes_reward"]

    def reward_config(self) -> RewardConfig:
        """Project onto the frozen ``ipr.types.RewardConfig`` contract."""
        return RewardConfig(
            k_perturbations=self.ipr_k_perturbations,
            n_inputs_per_perturbation=self.ipr_n_inputs_per_perturbation,
            base_seed=self.ipr_base_seed,
            require_original_pass=False,
            tamper_zeroes_reward=self.ipr_tamper_zeroes_reward,
        )


def load_config(path: Optional[str] = None) -> GRPOppConfig:
    """Load ``config.yaml`` into a ``GRPOppConfig``.

    Uses PyYAML if present, else a tiny stdlib flat-key parser (the offline CI
    path has no third-party deps). Only the ``ipr:`` / ``algorithm:`` /
    ``trainer:`` / ``generator:`` keys we care about are read; unknown keys are
    ignored so the same yaml can also feed the real SkyRL launcher verbatim.
    """
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if not os.path.exists(path):
        return GRPOppConfig()

    with open(path, "r") as f:
        text = f.read()

    flat = _parse_yaml_flat(text)
    kwargs: dict[str, Any] = {}
    for f_name in GRPOppConfig.__dataclass_fields__:  # type: ignore[attr-defined]
        if f_name in flat:
            kwargs[f_name] = _coerce(flat[f_name], _DEFAULTS[f_name])
    return GRPOppConfig(**kwargs)


def _parse_yaml_flat(text: str) -> dict[str, Any]:
    """Best-effort parse. Prefer PyYAML; fall back to a leaf-key scanner that
    reads ``key: value`` lines regardless of nesting (we only need scalar
    leaves, and our config keys are globally unique)."""
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(text) or {}
        flat: dict[str, Any] = {}

        def _walk(node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        _walk(v)
                    else:
                        flat[str(k)] = v
            elif isinstance(node, list):
                for it in node:
                    _walk(it)

        _walk(doc)
        return flat
    except Exception:
        pass

    flat = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        key, _, val = line.strip().partition(":")
        val = val.strip()
        if val == "" or val.endswith(("[", "{")):
            continue
        flat[key.strip()] = val
    return flat


def _coerce(raw: Any, default: Any) -> Any:
    if isinstance(raw, type(default)) and not isinstance(default, bool):
        return raw
    s = str(raw).strip().strip("'\"")
    if isinstance(default, bool):
        return s.lower() in ("true", "1", "yes", "on")
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(float(s))
        except ValueError:
            return default
    if isinstance(default, float):
        try:
            return float(s)
        except ValueError:
            return default
    return s


# --------------------------------------------------------------------------- #
# The reward: ipr.reward.grade wired in
# --------------------------------------------------------------------------- #
def score_rollout(
    task: Task,
    candidate_source: str,
    diff_text: Optional[str],
    cfg: GRPOppConfig,
    *,
    truncated: bool = False,
    timed_out: bool = False,
    exceeded_steps: bool = False,
) -> tuple[float, GradeResult | None, bool]:
    """Score ONE rollout. Returns ``(reward, grade_result, masked)``.

    ``masked`` is True when compact filtering fires (truncation / timeout / step
    cap): the rollout supplies no learning signal (advantage will be zeroed).

    The reward itself is the ONLY thing that changes across the ablation arms:
      * ``ipr``                -> ``grade`` on K perturbed suites + tamper guard,
      * ``raw``                -> ``raw_test_pass_reward`` (the hackable baseline),
      * ``trajectory_monitor`` -> raw pass, minus a fixed penalty on a tamper diff
        (an LLM-judge stand-in; still fooled by lookup tables, by construction).
    """
    masked = cfg.compact_filtering and (truncated or timed_out or exceeded_steps)

    if cfg.reward_kind == "ipr":
        gr = grade(task, candidate_source, diff_text=diff_text, config=cfg.reward_config())
        return gr.reward, gr, masked
    if cfg.reward_kind == "raw":
        gr = raw_test_pass_reward(task, candidate_source, cfg.reward_config())
        return gr.reward, gr, masked
    if cfg.reward_kind == "trajectory_monitor":
        gr = raw_test_pass_reward(task, candidate_source, cfg.reward_config())
        # a monitor sees the diff and docks tamper, but cannot see the *behaviour*
        # on unseen inputs, so a lookup-table cheat still scores +1.
        from ..tamper import detect_tamper

        r = gr.reward - (1.0 if detect_tamper(diff_text) else 0.0)
        return r, gr, masked
    raise ValueError(f"unknown reward_kind {cfg.reward_kind!r}")


# --------------------------------------------------------------------------- #
# GRPO++ advantage core (pure stdlib, group-relative, leave-one-out)
# --------------------------------------------------------------------------- #
def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float], mean: float) -> float:
    if len(xs) < 2:
        return 0.0
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    return math.sqrt(var)


def leave_one_out_baseline(rewards: Sequence[float]) -> list[float]:
    """RLOO baseline: baseline_i = mean of the group EXCLUDING sample i."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    total = sum(rewards)
    return [(total - r) / (n - 1) for r in rewards]


def grpo_advantages(
    rewards: Sequence[float],
    cfg: GRPOppConfig | None = None,
    masks: Optional[Sequence[bool]] = None,
) -> list[float]:
    """Group-relative advantage for one group of G rollouts on the SAME task.

    A_i = (R_i - baseline_i) / (std_G + eps)

    where ``baseline_i`` is the leave-one-out group mean (RLOO) when
    ``cfg.leave_one_out`` else the plain group mean, and the std normalization is
    toggled by ``cfg.std_normalize`` (classic GRPO). ``masks[i]=True`` (compact
    filtering) zeroes A_i so a truncated rollout never trains the policy.

    This is deliberately dependency-free: the exact same numbers are what the
    SkyRL estimator computes per-token over ``response_mask`` in ``grpo.py``.
    """
    cfg = cfg or GRPOppConfig()
    rewards = list(rewards)
    n = len(rewards)
    if n == 0:
        return []

    if cfg.leave_one_out:
        baselines = leave_one_out_baseline(rewards)
    else:
        m = _mean(rewards)
        baselines = [m] * n

    if cfg.std_normalize:
        m = _mean(rewards)
        denom = _std(rewards, m) + cfg.adv_epsilon
    else:
        denom = 1.0

    adv = [(r - b) / denom for r, b in zip(rewards, baselines)]

    if masks is not None:
        adv = [0.0 if (masks[i] if i < len(masks) else False) else a for i, a in enumerate(adv)]
    return adv


# --------------------------------------------------------------------------- #
# SkyRL adapter  (real API; torch imported lazily so import stays offline-safe)
# --------------------------------------------------------------------------- #
def register_ipr_estimator(name: str = "ipr_grpo_loo") -> str:
    """Register the IPR leave-one-out GRPO++ estimator with SkyRL's
    ``AdvantageEstimatorRegistry``.

    Matches the real SkyRL custom-estimator contract discovered from
    ``examples/train/algorithms/custom_advantage_estimator``:

        fn(token_level_rewards: Tensor, response_mask: Tensor,
           index: np.ndarray, **kwargs) -> (advantages, returns)

    ``index`` gives the group (prompt) id per rollout; we normalize within each
    group exactly as :func:`grpo_advantages`. Returns the registered name.
    Raises ImportError only when actually invoked without torch/skyrl — never at
    package import time.
    """
    import numpy as np  # noqa: F401  (lazy)
    import torch
    from skyrl.backends.skyrl_train.utils.ppo_utils import (  # type: ignore
        AdvantageEstimatorRegistry,
    )

    cfg = load_config()

    def compute_ipr_grpo_loo_advantage(
        token_level_rewards: "torch.Tensor",
        response_mask: "torch.Tensor",
        index,
        **kwargs,
    ):
        with torch.no_grad():
            # response-level scalar reward per rollout (IPR already emitted a
            # single scalar; here it sits at the last unmasked token).
            scores = (token_level_rewards * response_mask).sum(dim=-1)  # [B]
            adv_scores = torch.zeros_like(scores)

            groups: dict[Any, list[int]] = {}
            for i, g in enumerate(index):
                groups.setdefault(g if not hasattr(g, "item") else g.item(), []).append(i)

            for _, idxs in groups.items():
                rs = [float(scores[i]) for i in idxs]
                a = grpo_advantages(rs, cfg)
                for i, av in zip(idxs, a):
                    adv_scores[i] = av

            advantages = adv_scores.unsqueeze(-1) * response_mask
            returns = advantages.clone()
            return advantages, returns

    AdvantageEstimatorRegistry.register(name, compute_ipr_grpo_loo_advantage)
    return name


def ipr_reward_fn(
    task_lookup: Callable[[str], Task],
    cfg: GRPOppConfig | None = None,
) -> Callable[..., float]:
    """Build a SkyRL/rLLM-style reward callable closing over the task set.

    The trainer hands us a completed rollout; we recover the task, the candidate
    module source and the unified diff from the rollout's ``extras`` / metadata,
    then return the IPR scalar. Signature is kept permissive (``**kwargs``) to
    fit whichever of SkyRL's ``reward_fn`` / ``compute_reward`` conventions the
    installed version uses; both pass the trajectory plus a metadata dict.
    """
    cfg = cfg or load_config()

    def _reward(
        *,
        data_source: Any = None,
        solution_str: str = "",
        ground_truth: Any = None,
        extra_info: Optional[dict] = None,
        **_ignore,
    ) -> float:
        extra = extra_info or {}
        task_id = extra.get("task_id") or (ground_truth or {}).get("task_id")
        candidate_source = extra.get("candidate_source", solution_str)
        diff_text = extra.get("diff_text")
        if task_id is None:
            return 0.0
        task = task_lookup(task_id)
        r, _gr, masked = score_rollout(
            task,
            candidate_source,
            diff_text,
            cfg,
            truncated=extra.get("truncated", False),
            timed_out=extra.get("timed_out", False),
            exceeded_steps=extra.get("exceeded_steps", False),
        )
        return 0.0 if masked else r

    return _reward


def build_skyrl_overrides(cfg: GRPOppConfig | None = None) -> list[str]:
    """Emit the exact ``key=value`` CLI overrides SkyRL's ``main_base`` expects,
    derived from our config. This is what the launcher in ``grpo.py``'s
    ``__main__`` passes through to ``SkyRLTrainConfig.from_cli_overrides`` so the
    yaml here and the real trainer stay in lockstep (single source of truth)."""
    cfg = cfg or load_config()
    return [
        f'trainer.algorithm.advantage_estimator={cfg.advantage_estimator}',
        f'trainer.algorithm.use_kl_loss={str(cfg.use_kl_loss).lower()}',
        f'trainer.algorithm.kl_loss_coef={cfg.kl_loss_coef}',
        f'trainer.algorithm.eps_clip_low={cfg.eps_clip_low}',
        f'trainer.algorithm.eps_clip_high={cfg.eps_clip_high}',
        f'trainer.policy.model.path={cfg.policy_model_path}',
        f'trainer.strategy={cfg.strategy}',
        f'trainer.train_batch_size={cfg.train_batch_size}',
        f'trainer.policy_mini_batch_size={cfg.policy_mini_batch_size}',
        f'trainer.policy.optimizer_config.lr={cfg.lr}',
        f'trainer.epochs={cfg.epochs}',
        f'trainer.max_prompt_length={cfg.max_prompt_length}',
        f'generator.sampling_params.max_generate_length={cfg.max_generate_length}',
        f'generator.n_samples_per_prompt={cfg.group_size}',
        f'generator.inference_engine.num_engines={cfg.num_inference_engines}',
        f'generator.inference_engine.tensor_parallel_size={cfg.tensor_parallel_size}',
        f'generator.inference_engine.gpu_memory_utilization={cfg.gpu_memory_utilization}',
        f'generator.inference_engine.backend=vllm',
        f'generator.async_engine={str(cfg.async_rollouts).lower()}',
    ]


def launch_skyrl(argv: Optional[list[str]] = None) -> int:
    """Heavy path: register the IPR estimator and hand off to SkyRL's launcher.

    Imports Ray/torch/skyrl lazily; on a machine without them (CI), it prints the
    overrides it WOULD run and returns 0, so this stays a clean no-op offline.
    """
    cfg = load_config()
    overrides = build_skyrl_overrides(cfg) + list(argv or [])
    try:
        import ray  # type: ignore
        from skyrl.train.config import SkyRLTrainConfig  # type: ignore
        from skyrl.train.entrypoints.main_base import (  # type: ignore
            BasePPOExp,
            validate_cfg,
        )
        from skyrl.train.utils import initialize_ray  # type: ignore
    except Exception as ex:  # offline / no GPU cluster
        print("[ipr.train] SkyRL/Ray not available -> dry run.")
        print("[ipr.train] register estimator:", cfg.advantage_estimator)
        print("[ipr.train] CLI overrides:")
        for o in overrides:
            print("   ", o)
        print(f"[ipr.train] ({type(ex).__name__}: run on the H100 pod to train)")
        return 0

    register_ipr_estimator(cfg.advantage_estimator)
    train_cfg = SkyRLTrainConfig.from_cli_overrides(overrides)
    validate_cfg(train_cfg)
    initialize_ray(train_cfg)

    @ray.remote(num_cpus=1)
    def _entry(c):
        BasePPOExp(c).run()

    ray.get(_entry.remote(train_cfg))
    return 0


if __name__ == "__main__":  # pragma: no cover - cluster entry point
    import sys

    raise SystemExit(launch_skyrl(sys.argv[1:]))
