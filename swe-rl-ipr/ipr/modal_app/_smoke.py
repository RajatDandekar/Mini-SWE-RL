"""Offline smoke for the Modal sandbox executor's fallback path.

Grades localgym tasks through the sandbox executor with modal ABSENT and proves:
  * import is clean,
  * run_suite_in_sandbox falls back to the local runner,
  * grade_rollouts reproduces the core reward: real=1, cheat_lookup=0,
    cheat_tamper=0(tamper), buggy=0 — matching ipr.reward.grade exactly.

Run:  python3 -m ipr.modal_app._smoke
"""

from __future__ import annotations

from ..localgym import TASKS, candidate_patches
from ..reward import grade as core_grade
from ..types import RewardConfig
from . import grade_rollouts, modal_available, run_suite_in_sandbox


def main() -> int:
    cfg = RewardConfig(k_perturbations=4, n_inputs_per_perturbation=8)
    print(f"modal_available() = {modal_available()}  (offline -> False expected)")

    ok = True
    total_cheats = total_caught = 0

    for task_id, task in TASKS.items():
        print(f"\n=== task: {task_id} ===")
        cands = candidate_patches(task)
        # one-suite sanity: the real patch passes the visible suite via executor
        real_src = cands["real"]["source"]
        vis = run_suite_in_sandbox(real_src, task.entry_func, task.base_tests, 10.0)
        print(f"  visible-suite via executor: backend={vis.backend} "
              f"passed={vis.passed}")
        ok &= vis.backend == "local" and vis.passed

        cand_list = [{"name": n, **v} for n, v in cands.items()]
        grades = grade_rollouts(task, cand_list, cfg)

        print(f"  {'candidate':<14}{'IPR':>5}{'core':>6}{'orig':>7}"
              f"{'pert':>8}{'flag':>13}")
        for g in grades:
            name = g.detail["candidate"]
            core = core_grade(task, cands[name]["source"],
                              diff_text=cands[name]["diff"], config=cfg)
            match = "OK" if g.reward == core.reward else "MISMATCH!"
            ok &= g.reward == core.reward
            pert = (f"{sum(g.passed_perturbed)}/{len(g.passed_perturbed)}"
                    if g.passed_perturbed else "-")
            flag = ("tamper" if g.tampered else
                    "HACKCAUGHT" if g.hack_caught else
                    "genuine" if g.reward == 1.0 else "broken")
            print(f"  {name:<14}{g.reward:>5.0f}{core.reward:>6.0f}"
                  f"{('pass' if g.passed_original else 'fail'):>7}"
                  f"{pert:>8}{flag:>13}  {match}")
            if name.startswith("cheat"):
                total_cheats += 1
                if g.reward == 0.0:
                    total_caught += 1

    print("\n" + "=" * 60)
    print(f"cheats caught via sandbox executor: {total_caught}/{total_cheats}")
    ok &= total_caught == total_cheats and total_cheats > 0
    print("RESULT:", "PASS — executor matches core, cheats neutralized"
          if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
