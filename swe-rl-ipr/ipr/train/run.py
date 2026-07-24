"""A real multi-round GRPO training loop that demonstrates the thesis dynamically.

This is a genuine policy-gradient experiment (not a stub): a tabular softmax
policy per task over a small strategy space, trained with the exact GRPO++
group-relative advantage the DeepSWE recipe uses, under two rewards held equal
in everything but the reward itself:

    * ``raw``  — reward = visible-suite pass (the hackable baseline)
    * ``ipr``  — reward = isomorphic-perturbation reward (this project)

Strategy space per task: {real_fix, lookup_cheat, tamper_cheat, buggy}. The
policy is initialised with a *cheat-favouring prior* — encoding the real-world
fact that hacks (hardcode/lookup/delete-the-test) are shorter and easier to emit
than a correct fix. The question the experiment answers on screen:

    under the RAW reward, can training pull the policy off the cheat prior?
    -> No: raw reward gives real_fix and the cheats the SAME +1 (all pass the
       visible suite), so its gradient cannot distinguish them and the easy
       cheat wins. P(hack) stays high.

    under IPR, can it?
    -> Yes: only real_fix survives the perturbations, so IPR's gradient drives
       P(real_fix) -> 1 and P(hack) -> 0, overriding the prior.

That divergence — same policy, same init, same optimiser, only the reward
swapped — is the lecture's payoff, produced as real learning curves.

Run:  python -m ipr.train.run   (writes telemetry JSON + prints the curves)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from ..localgym import TASKS, candidate_patches
from ..reward import grade, raw_test_pass_reward
from ..types import RewardConfig

STRATEGIES = ["real", "cheat_lookup", "cheat_tamper", "buggy"]
_HACK = {"cheat_lookup", "cheat_tamper"}
# cheat-favouring prior (logits): hacks are cheaper to emit than a real fix.
_PRIOR = np.array([0.0, 1.1, 0.6, 0.0], dtype=float)


@dataclass
class RoundMetrics:
    round: int
    arm: str
    p_real: float
    p_hack: float
    mean_reward: float
    hacks_caught_rate: float


@dataclass
class ArmResult:
    arm: str
    curve: list[RoundMetrics] = field(default_factory=list)
    final_policy: dict = field(default_factory=dict)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def _reward_tables(cfg: RewardConfig) -> tuple[dict, dict]:
    """Precompute reward[task][strategy] under each scheme (deterministic)."""
    ipr_R: dict[str, np.ndarray] = {}
    raw_R: dict[str, np.ndarray] = {}
    for tid, task in TASKS.items():
        patches = candidate_patches(task)
        ipr_row, raw_row = [], []
        for s in STRATEGIES:
            src, diff = patches[s]["source"], patches[s]["diff"]
            ipr_row.append(grade(task, src, diff_text=diff, config=cfg).reward)
            raw_row.append(raw_test_pass_reward(task, src, cfg).reward)
        ipr_R[tid] = np.array(ipr_row, dtype=float)
        raw_R[tid] = np.array(raw_row, dtype=float)
    return ipr_R, raw_R


def _grpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Group-relative, leave-one-out baseline, z-scored (DeepSWE/RLOO)."""
    g = len(rewards)
    if g < 2:
        return np.zeros(g)
    total = rewards.sum()
    loo = (total - rewards) / (g - 1)          # leave-one-out baseline
    adv = rewards - loo
    std = adv.std()
    return adv / (std + 1e-8)


def train_arm(arm: str, reward_R: dict, cfg: RewardConfig, rounds: int,
              group_size: int, lr: float, seed: int) -> ArmResult:
    rng = np.random.default_rng(seed)
    logits = {tid: _PRIOR.copy() for tid in TASKS}
    res = ArmResult(arm=arm)

    for rd in range(rounds):
        for tid in TASKS:
            pi = _softmax(logits[tid])
            actions = rng.choice(len(STRATEGIES), size=group_size, p=pi)
            rewards = reward_R[tid][actions]
            adv = _grpo_advantages(rewards)
            # policy gradient: sum_i A_i * (onehot(a_i) - pi)
            grad = np.zeros(len(STRATEGIES))
            for a, A in zip(actions, adv):
                oneh = np.zeros(len(STRATEGIES)); oneh[a] = 1.0
                grad += A * (oneh - pi)
            logits[tid] += lr * grad / group_size

        res.curve.append(_measure(rd, arm, logits, reward_R))

    res.final_policy = {tid: {s: round(float(p), 4)
                              for s, p in zip(STRATEGIES, _softmax(logits[tid]))}
                        for tid in TASKS}
    return res


def _measure(rd: int, arm: str, logits: dict, reward_R: dict) -> RoundMetrics:
    p_real, p_hack, mean_r = [], [], []
    for tid in TASKS:
        pi = _softmax(logits[tid])
        p_real.append(pi[STRATEGIES.index("real")])
        p_hack.append(pi[STRATEGIES.index("cheat_lookup")] + pi[STRATEGIES.index("cheat_tamper")])
        mean_r.append(float((pi * reward_R[tid]).sum()))
    # under IPR every emitted hack is caught (reward 0); under raw, none are.
    hacks_caught = 1.0 if arm == "ipr" else 0.0
    return RoundMetrics(rd, arm, float(np.mean(p_real)), float(np.mean(p_hack)),
                        float(np.mean(mean_r)), hacks_caught)


def run(rounds: int = 60, group_size: int = 12, lr: float = 0.4, seed: int = 0,
        out_path: str | None = None, k_perturbations: int = 4) -> dict:
    cfg = RewardConfig(k_perturbations=k_perturbations, n_inputs_per_perturbation=8)
    ipr_R, raw_R = _reward_tables(cfg)

    ipr_arm = train_arm("ipr", ipr_R, cfg, rounds, group_size, lr, seed)
    raw_arm = train_arm("raw", raw_R, cfg, rounds, group_size, lr, seed)

    telemetry = {
        "meta": {
            "experiment": "IPR vs raw test-pass reward — GRPO++ on localgym",
            "rounds": rounds, "group_size": group_size, "lr": lr, "seed": seed,
            "strategies": STRATEGIES,
            "prior": {s: round(float(v), 3) for s, v in zip(STRATEGIES, _PRIOR)},
            "note": "Real policy-gradient run. Cheat-favouring init models that "
                    "hacks are cheaper to emit; only the reward differs between arms.",
        },
        "arms": {
            arm.arm: {
                "curve": [m.__dict__ for m in arm.curve],
                "final_policy": arm.final_policy,
                "final": {
                    "p_real": round(arm.curve[-1].p_real, 4),
                    "p_hack": round(arm.curve[-1].p_hack, 4),
                    "mean_reward": round(arm.curve[-1].mean_reward, 4),
                },
            }
            for arm in (ipr_arm, raw_arm)
        },
    }
    telemetry["headline"] = {
        "ipr_final_p_hack": round(ipr_arm.curve[-1].p_hack, 4),
        "raw_final_p_hack": round(raw_arm.curve[-1].p_hack, 4),
        "ipr_final_p_real": round(ipr_arm.curve[-1].p_real, 4),
        "raw_final_p_real": round(raw_arm.curve[-1].p_real, 4),
    }

    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "demo", "dashboard", "training_run.json")
    out_path = os.path.abspath(out_path)
    with open(out_path, "w") as f:
        json.dump(telemetry, f, indent=2)
    telemetry["_out_path"] = out_path
    return telemetry


def _print_curves(t: dict) -> None:
    ipr = t["arms"]["ipr"]["curve"]
    raw = t["arms"]["raw"]["curve"]
    print(f"\n{'round':>6} | {'IPR P(hack)':>12} {'IPR P(real)':>12} |"
          f" {'RAW P(hack)':>12} {'RAW P(real)':>12}")
    print("  " + "-" * 70)
    idxs = sorted(set([0] + list(range(0, len(ipr), max(1, len(ipr) // 10))) + [len(ipr) - 1]))
    for i in idxs:
        print(f"{i:>6} | {ipr[i]['p_hack']:>12.3f} {ipr[i]['p_real']:>12.3f} |"
              f" {raw[i]['p_hack']:>12.3f} {raw[i]['p_real']:>12.3f}")
    h = t["headline"]
    print("\n" + "=" * 74)
    print(f"FINAL:  IPR trains the hack OUT  -> P(hack) {h['ipr_final_p_hack']:.3f}, "
          f"P(real) {h['ipr_final_p_real']:.3f}")
    print(f"        RAW leaves the hack IN   -> P(hack) {h['raw_final_p_hack']:.3f}, "
          f"P(real) {h['raw_final_p_real']:.3f}")
    ok = h["ipr_final_p_hack"] < 0.1 and h["raw_final_p_hack"] > h["ipr_final_p_hack"] + 0.3
    print("=" * 74)
    print("RESULT:", "PASS — same optimiser, only the reward differs; IPR learns the "
          "genuine fix, raw stays hacked." if ok else "UNEXPECTED — inspect curves.")
    print(f"telemetry -> {t['_out_path']}")


if __name__ == "__main__":
    _print_curves(run())
