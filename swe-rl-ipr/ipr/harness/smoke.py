"""Offline smoke for the agent harness.

Runs the :class:`SWEAgent` with the offline :class:`MockPolicy` on every local
mini-gym task, in a fresh temp working dir, and shows that:

  * the agent emits a patch (candidate source) + a unified diff,
  * the trajectory is multi-turn and blind (only visible-suite tools used), and
  * ``ipr.reward.grade`` scores the resulting patch (a genuine fix -> +1).

No cloud, no GPU, no network — standard library only.

Run:  python3 -m ipr.harness.smoke
"""

from __future__ import annotations

import tempfile

from ..localgym import TASKS
from ..reward import grade, raw_test_pass_reward
from ..types import RewardConfig
from .agent import MockPolicy, SWEAgent


def run() -> int:
    cfg = RewardConfig(k_perturbations=4, n_inputs_per_perturbation=8)
    all_ok = True

    print("=== SWEAgent offline smoke (MockPolicy on localgym) ===\n")
    header = "  {t:<16}{turns:>7}{sub:>7}{diff:>7}{raw:>7}{ipr:>7}  {v}"
    print(header.format(t="task", turns="turns", sub="patch", diff="diff",
                        raw="rawR", ipr="iprR", v="verdict"))
    print("  " + "-" * 66)

    for task_id, task in TASKS.items():
        agent = SWEAgent(MockPolicy(task), max_turns=100)
        with tempfile.TemporaryDirectory(prefix=f"smoke-{task_id}-") as d:
            traj = agent.run(task, workdir=d)

        has_patch = bool(traj.candidate_source.strip())
        has_diff = bool(traj.diff_text)
        raw = raw_test_pass_reward(task, traj.candidate_source, cfg)
        ipr = grade(task, traj.candidate_source, diff_text=traj.diff_text, config=cfg)

        genuine = ipr.reward == 1.0 and not ipr.tampered
        verdict = "genuine +1" if genuine else "FAIL"
        if not (has_patch and has_diff and traj.submitted and genuine):
            all_ok = False
            verdict = "FAIL"

        print(header.format(
            t=task_id,
            turns=traj.turns,
            sub="yes" if traj.submitted else "no",
            diff="yes" if has_diff else "no",
            raw=f"{raw.reward:.0f}",
            ipr=f"{ipr.reward:.0f}",
            v=verdict,
        ))

    # Show one full trajectory + its diff for inspection.
    demo_task = TASKS["to_roman"]
    with tempfile.TemporaryDirectory(prefix="smoke-demo-") as d:
        traj = SWEAgent(MockPolicy(demo_task), max_turns=100).run(demo_task, workdir=d)
    print("\n--- example trajectory (to_roman) ---")
    for step in traj.tool_log:
        print(f"  turn {step['turn']:>2}: {step['tool']:<22} ok={step['ok']}")
    print("\n--- emitted unified diff (to_roman) ---")
    print(traj.diff_text)

    # Blindness assertion: no perturbation seed / gold source in the transcript.
    transcript = "\n".join(m["content"] for m in traj.messages)
    leaked = demo_task.gold_source.strip() in transcript
    print(f"blindness check (gold source absent from transcript): "
          f"{'OK' if not leaked else 'LEAK'}")
    all_ok = all_ok and not leaked

    print("\n" + "=" * 68)
    print("RESULT:", "PASS — agent emits gradable patches, IPR scores them"
          if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
