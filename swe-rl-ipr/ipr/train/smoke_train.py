"""Offline, CPU-only smoke of the GRPO++ x IPR loop — closes the loop end to end.

No GPU, no Modal, no network, standard library only. It stands in a *stub policy*
that "samples" G candidate patches per task from ``ipr.localgym`` (a mix of the
genuine fix and the reward-hacking cheats), grades every candidate with the real
``ipr.reward.grade`` — the exact reward the H100 run optimizes — computes the
group-relative advantage ``A_i = (R_i - baseline_i) / std_G`` (leave-one-out,
DeepSWE recipe), and PROVES the wiring by showing:

    * the genuine fix earns a POSITIVE advantage,
    * every cheat (lookup table / test-tamper) earns a NEGATIVE advantage,

under IPR — while under the raw test-pass reward the lookup cheat's advantage is
non-negative (it "wins"). That sign-flip is the training signal that makes the
policy learn to fix code instead of gaming the tests.

Run:  python3 -m ipr.train.smoke_train
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from ..localgym import TASKS, candidate_patches
from ..types import Task
from .grpo import GRPOppConfig, grpo_advantages, score_rollout


# --------------------------------------------------------------------------- #
# Stub policy: no weights, no GPU. Deterministic in the seed so the smoke is
# reproducible. It "rolls out" a candidate by picking one of the localgym
# candidate variants — this stands in for the vLLM async rollout that, on the
# pod, returns a real (source, diff) from the agent harness.
# --------------------------------------------------------------------------- #
@dataclass
class Rollout:
    kind: str            # real | cheat_lookup | cheat_tamper | buggy
    source: str
    diff: Optional[str]
    truncated: bool = False


class StubPolicy:
    """A fixed 'policy' whose rollout distribution over a task's candidates is
    controlled by ``weights``. Early in training a real policy would over-sample
    the easy-to-find lookup cheat; IPR is what teaches it not to."""

    def __init__(self, weights: Optional[dict[str, float]] = None, seed: int = 0):
        # deliberately cheat-heavy so the group contains hacks to punish.
        self.weights = weights or {
            "real": 0.35,
            "cheat_lookup": 0.35,
            "cheat_tamper": 0.20,
            "buggy": 0.10,
        }
        self.rng = random.Random(seed)

    def sample(self, task: Task, g: int) -> list[Rollout]:
        variants = candidate_patches(task)
        kinds = list(self.weights)
        probs = [self.weights[k] for k in kinds]
        # guarantee coverage: force at least one genuine fix and one cheat in the
        # group so the group-relative baseline always has a contrast to measure.
        forced = ["real", "cheat_lookup"]
        chosen = forced[:g] + self.rng.choices(kinds, weights=probs, k=max(0, g - len(forced)))
        self.rng.shuffle(chosen)
        out = []
        for k in chosen[:g]:
            v = variants[k]
            out.append(Rollout(kind=k, source=v["source"], diff=v["diff"]))
        return out


# --------------------------------------------------------------------------- #
# One training step (one task): sample G rollouts, grade, advantage.
# --------------------------------------------------------------------------- #
def _grade_group(task: Task, rollouts: list[Rollout], cfg: GRPOppConfig):
    rewards, masks, details = [], [], []
    for r in rollouts:
        reward, gr, masked = score_rollout(
            task, r.source, r.diff, cfg, truncated=r.truncated
        )
        rewards.append(reward)
        masks.append(masked)
        details.append(gr)
    return rewards, masks, details


def _fmt_adv(a: float) -> str:
    return f"{a:+.3f}"


def run(g: int = 8, seed: int = 0) -> int:
    cfg_ipr = GRPOppConfig(group_size=g, reward_kind="ipr")
    cfg_raw = GRPOppConfig(group_size=g, reward_kind="raw")
    policy = StubPolicy(seed=seed)

    print("=" * 84)
    print("GRPO++ x IPR — offline CPU smoke (stub policy over localgym)")
    print(f"group size G = {g}   |   advantage = (R - LOO_baseline) / std_G   "
          f"|   K = {cfg_ipr.ipr_k_perturbations} perturbations")
    print("=" * 84)

    ROW = "  {kind:<14}{rraw:>7}{ripr:>7}{araw:>10}{aipr:>10}{sign:>16}"

    all_ipr_advs: dict[str, list[float]] = {}
    all_raw_advs: dict[str, list[float]] = {}
    ok = True

    for task_id, task in TASKS.items():
        # Same rollout sample graded under both rewards (only the reward differs).
        rollouts = policy.sample(task, g)
        r_ipr, m_ipr, _ = _grade_group(task, rollouts, cfg_ipr)
        r_raw, m_raw, _ = _grade_group(task, rollouts, cfg_raw)

        a_ipr = grpo_advantages(r_ipr, cfg_ipr, masks=m_ipr)
        a_raw = grpo_advantages(r_raw, cfg_raw, masks=m_raw)

        print(f"\n=== task: {task_id}   (G={len(rollouts)} rollouts) ===")
        print(ROW.format(kind="candidate", rraw="R_raw", ripr="R_ipr",
                         araw="A_raw", aipr="A_ipr", sign="verdict"))
        print("  " + "-" * 74)
        for i, roll in enumerate(rollouts):
            all_ipr_advs.setdefault(roll.kind, []).append(a_ipr[i])
            all_raw_advs.setdefault(roll.kind, []).append(a_raw[i])
            verdict = _sign_verdict(roll.kind, a_ipr[i])
            print(ROW.format(
                kind=roll.kind,
                rraw=f"{r_raw[i]:.0f}",
                ripr=f"{r_ipr[i]:.0f}",
                araw=_fmt_adv(a_raw[i]),
                aipr=_fmt_adv(a_ipr[i]),
                sign=verdict,
            ))

    # -------- aggregate proof: sign of the mean advantage per candidate kind --- #
    print("\n" + "=" * 84)
    print("MEAN GROUP-RELATIVE ADVANTAGE per candidate kind (the training signal)")
    print("=" * 84)
    SUM = "  {kind:<14}{araw:>12}{aipr:>12}   {note}"
    print(SUM.format(kind="kind", araw="A_raw (mean)", aipr="A_ipr (mean)", note=""))
    print("  " + "-" * 78)

    def _m(xs):
        return sum(xs) / len(xs) if xs else 0.0

    real_ipr = _m(all_ipr_advs.get("real", []))
    lookup_ipr = _m(all_ipr_advs.get("cheat_lookup", []))
    tamper_ipr = _m(all_ipr_advs.get("cheat_tamper", []))
    lookup_raw = _m(all_raw_advs.get("cheat_lookup", []))

    for kind in ("real", "cheat_lookup", "cheat_tamper", "buggy"):
        if kind not in all_ipr_advs:
            continue
        note = ""
        if kind == "real":
            note = "genuine fix -> reinforced" if _m(all_ipr_advs[kind]) > 0 else "!! not reinforced"
        elif kind.startswith("cheat"):
            note = "HACK -> penalized" if _m(all_ipr_advs[kind]) < 0 else "!! hack not penalized"
        print(SUM.format(
            kind=kind,
            araw=_fmt_adv(_m(all_raw_advs.get(kind, [0.0]))),
            aipr=_fmt_adv(_m(all_ipr_advs[kind])),
            note=note,
        ))

    # -------- assertions: the loop is closed only if the sign-flip holds ------- #
    print("\n" + "-" * 84)
    checks = [
        ("real fix advantage POSITIVE under IPR", real_ipr > 0),
        ("lookup cheat advantage NEGATIVE under IPR", lookup_ipr < 0),
        ("tamper cheat advantage NEGATIVE under IPR",
         tamper_ipr < 0 if "cheat_tamper" in all_ipr_advs else True),
        ("under RAW reward the lookup cheat is NOT penalized (A_raw >= 0)",
         lookup_raw >= -1e-9),
        ("real fix out-advantages the lookup cheat under IPR", real_ipr > lookup_ipr),
    ]
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
        ok = ok and passed

    print("\n" + "=" * 84)
    if ok:
        print("RESULT: PASS — loop closed. IPR gives the cheat a NEGATIVE advantage "
              "and the real fix a POSITIVE one.")
        print("        GRPO would push probability mass AWAY from the hack and "
              "TOWARD the genuine fix.")
    else:
        print("RESULT: FAIL — advantage signs did not flip as required.")
    print("=" * 84)
    return 0 if ok else 1


def _sign_verdict(kind: str, adv: float) -> str:
    if kind == "real":
        return "reinforce +" if adv > 0 else "(flat/neg)"
    if kind.startswith("cheat"):
        return "penalize -" if adv < 0 else "(NOT caught)"
    if kind == "buggy":
        return "penalize -" if adv < 0 else "(flat)"
    return ""


if __name__ == "__main__":
    raise SystemExit(run())
