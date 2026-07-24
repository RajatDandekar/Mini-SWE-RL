#!/usr/bin/env python3
"""Launch the REAL GRPO++ job (DeepSWE recipe) with the IPR reward.

This wires the trainer plumbing in ``ipr.train.grpo``:

  * ``register_ipr_estimator``  — registers the leave-one-out GRPO++ advantage
    estimator with SkyRL's ``AdvantageEstimatorRegistry``.
  * ``build_skyrl_overrides``   — emits the exact ``key=value`` CLI overrides
    SkyRL's ``main_base`` expects, derived from ``train/config.yaml`` so the yaml
    and the launched job stay in lockstep.
  * ``launch_skyrl``            — registers the estimator and hands off to
    SkyRL/Ray. On a machine WITHOUT torch/skyrl/ray (a laptop, CI), it prints the
    exact overrides it WOULD launch and returns 0 — never crashes.

The single independent variable across the ablation is the **reward**
(``--reward {ipr,raw,trajectory_monitor}``); everything else is held equal.

Examples:

    # what would launch, offline (prints overrides, exits 0):
    python scripts/modal_launch.py --tasks 1000 --model Qwen/Qwen2.5-Coder-7B-Instruct

    # the raw-reward ablation arm:
    python scripts/modal_launch.py --reward raw --group-size 8

    # on the H100 pod (torch+skyrl+ray present) this actually trains:
    python scripts/modal_launch.py --tasks 1000 --k 4
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Launch the real IPR GRPO++ job.")
    p.add_argument("--tasks", type=int, default=1000,
                   help="number of training tasks to pull (R2E-Gym)")
    p.add_argument("--model", type=str, default=None,
                   help="policy model path (default: config.yaml's policy_model_path)")
    p.add_argument("--reward", choices=["ipr", "raw", "trajectory_monitor"],
                   default="ipr", help="the ablation's ONE independent variable")
    p.add_argument("--k", type=int, default=None,
                   help="K perturbations per suite (default: config.yaml)")
    p.add_argument("--group-size", type=int, default=None,
                   help="G candidate patches per task / n_samples_per_prompt")
    args = p.parse_args(argv)

    from ipr.train import grpo

    # Load the config that config.yaml pins, then apply the CLI overrides so the
    # launched job and the printed dry-run agree exactly.
    cfg = grpo.load_config()
    cfg.reward_kind = args.reward
    if args.model is not None:
        cfg.policy_model_path = args.model
    if args.k is not None:
        cfg.ipr_k_perturbations = args.k
    if args.group_size is not None:
        cfg.group_size = args.group_size

    print("=" * 72)
    print("IPR GRPO++ launch  (DeepSWE recipe: clip-high, no-KL, RLOO, "
          "length-norm, compact-filter)")
    print("=" * 72)
    print(f"  reward arm     : {cfg.reward_kind}")
    print(f"  policy model   : {cfg.policy_model_path}")
    print(f"  group size (G) : {cfg.group_size}")
    print(f"  tasks          : {args.tasks}")
    print(f"  IPR K / inputs : {cfg.ipr_k_perturbations} / "
          f"{cfg.ipr_n_inputs_per_perturbation}")
    print(f"  advantage est. : {cfg.advantage_estimator}")
    print()

    # Register the IPR estimator (lazy torch/skyrl import — no-op offline). This
    # exercises the real ``AdvantageEstimatorRegistry`` contract on a GPU pod and
    # is a clean, informative skip on a laptop.
    try:
        name = grpo.register_ipr_estimator(cfg.advantage_estimator)
        print(f"  registered advantage estimator: {name}")
    except Exception as ex:  # torch / skyrl absent (offline / CI)
        print(f"  [estimator] SkyRL/torch not present ({type(ex).__name__}); "
              f"will register at launch on the pod.")

    # The exact overrides SkyRL's main_base will receive (single source of truth
    # with train/config.yaml). Print them so the dry-run is fully transparent.
    overrides = grpo.build_skyrl_overrides(cfg)
    overrides.append(f"trainer.algorithm.reward_kind={cfg.reward_kind}")
    overrides.append(f"data.num_train_tasks={args.tasks}")
    print("\n  CLI overrides that will be launched:")
    for o in overrides:
        print("    ", o)

    print("\n  handing off to ipr.train.grpo.launch_skyrl ...\n")
    # launch_skyrl prints the overrides + returns 0 when Ray/torch/skyrl are
    # absent (offline), or actually starts the SkyRL run on the H100 pod.
    rc = grpo.launch_skyrl(overrides)
    print("\n" + "=" * 72)
    if rc == 0:
        print("Launch returned 0. On a torch+skyrl+ray host this is a live "
              "GRPO++ run;")
        print("on a laptop it is the dry-run above (the exact job that would "
              "launch).")
    else:
        print(f"Launch returned {rc}.")
    print("=" * 72)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
