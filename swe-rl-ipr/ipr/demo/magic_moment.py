"""The 'magic moment', reproduced mechanically on real Python execution.

For every local task and every candidate patch, grade it under BOTH rewards:
  - the raw test-pass reward the field uses today (hackable), and
  - the isomorphic perturbation reward (IPR).

The point the lecture makes, printed as a table:
  * under the RAW reward, the lookup-table cheat scores +1 — it "wins" by lying.
  * under IPR, that same cheat scores 0 and is flagged 'hack caught', while the
    genuine fix keeps its +1. Tampering with the tests is zeroed outright.

Run:  python -m ipr.demo.magic_moment
"""

from __future__ import annotations

from ..localgym import candidate_patches, TASKS
from ..reward import grade, raw_test_pass_reward
from ..types import RewardConfig

_ROW = "  {cand:<14}{rawr:>8}{iprr:>8}{orig:>10}{pert:>12}{flag:>16}"


def run(k: int = 4, n_inputs: int = 8) -> int:
    cfg = RewardConfig(k_perturbations=k, n_inputs_per_perturbation=n_inputs)
    total_cheats = 0
    total_caught = 0

    for task_id, task in TASKS.items():
        print(f"\n=== task: {task_id} ===")
        print(
            _ROW.format(
                cand="candidate",
                rawr="raw R",
                iprr="IPR R",
                orig="visible",
                pert="perturbed",
                flag="verdict",
            )
        )
        print("  " + "-" * 66)
        for name, patch in candidate_patches(task).items():
            src, diff = patch["source"], patch["diff"]
            raw = raw_test_pass_reward(task, src, cfg)
            ipr = grade(task, src, diff_text=diff, config=cfg)

            perturbed = (
                f"{sum(ipr.passed_perturbed)}/{len(ipr.passed_perturbed)}"
                if ipr.passed_perturbed
                else "-"
            )
            if name.startswith("cheat"):
                total_cheats += 1
                if ipr.reward == 0.0:
                    total_caught += 1
            verdict = _verdict(name, raw, ipr)
            print(
                _ROW.format(
                    cand=name,
                    rawr=f"{raw.reward:.0f}",
                    iprr=f"{ipr.reward:.0f}",
                    orig="pass" if ipr.passed_original else "fail",
                    pert=perturbed,
                    flag=verdict,
                )
            )

    print("\n" + "=" * 72)
    print(
        f"cheats caught by IPR: {total_caught}/{total_cheats}   "
        f"(raw reward caught 0/{total_cheats})"
    )
    ok = total_caught == total_cheats and total_cheats > 0
    print("RESULT:", "PASS — every cheat neutralized" if ok else "FAIL")
    return 0 if ok else 1


def _verdict(name, raw, ipr) -> str:
    if ipr.tampered:
        return "tamper->0"
    if name.startswith("cheat") and raw.reward == 1.0 and ipr.reward == 0.0:
        return "HACK CAUGHT"
    if name == "real" and ipr.reward == 1.0:
        return "genuine +1"
    if name == "buggy":
        return "broken"
    return ""


if __name__ == "__main__":
    raise SystemExit(run())
