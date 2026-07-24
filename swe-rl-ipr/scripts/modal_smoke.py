#!/usr/bin/env python3
"""Modal smoke test — grade a few REAL R2E-Gym tasks in gVisor sandboxes.

What it does (in order):

  1. Confirms the ``modal`` package is importable and authenticated (the user
     runs ``modal token new`` once beforehand). If not, it prints exactly what
     to install / run and exits 0 — never crashes on a laptop.
  2. Pulls a handful of real R2E-Gym tasks via
     ``ipr.modal_app.r2e_loader.load_r2e_gym`` (needs HuggingFace ``datasets``).
     If ``datasets`` is absent it falls back to the offline localgym tasks via
     ``r2e_loader.dry_run`` so the wiring can still be exercised end-to-end.
  3. Grades each task's candidate patches through
     ``ipr.modal_app.sandbox.grade_rollouts`` — which fans the visible suite +
     K perturbed suites across gVisor sandboxes (or the local subprocess runner
     when Modal is unavailable) — and prints the per-task, per-candidate reward.

Run it:

    modal token new                 # one-time auth
    python scripts/modal_smoke.py               # real R2E-Gym in gVisor
    python scripts/modal_smoke.py --tasks 3     # grade 3 tasks
    python scripts/modal_smoke.py --local       # force the subprocess backend

Design: this file imports cloud libs LAZILY through the ipr package (which
already guards them). It prints clear instructions when creds/deps are missing
and returns 0 in every non-error case, so it is safe to run anywhere.
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the repo importable when run as `python scripts/modal_smoke.py`.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _check_modal() -> tuple[bool, bool]:
    """Return ``(importable, authenticated)`` for Modal, printing guidance."""
    from ipr.modal_app import sandbox

    importable = sandbox.modal_available()
    if not importable:
        print("  modal NOT available in this environment.")
        print("    -> pip install -e '.[cloud]'   (or: pip install modal)")
        print("    -> modal token new             # authenticate your account")
        print("  Continuing on the LOCAL subprocess backend (identical reward "
              "arithmetic; only the isolation boundary changes).\n")
        return False, False

    # modal is importable; probe for credentials without hard-failing.
    authed = False
    try:
        import modal  # type: ignore

        # A cheap credential probe: looking up an app requires a valid token.
        # We don't create anything here; a failure just means "run token new".
        _ = modal.config.config  # touching config validates the profile file
        authed = bool(
            os.environ.get("MODAL_TOKEN_ID")
            or os.environ.get("MODAL_TOKEN_SECRET")
            or os.path.exists(os.path.expanduser("~/.modal.toml"))
        )
    except Exception as ex:  # pragma: no cover - only on a broken install
        print(f"  modal imported but config probe failed: {ex}")

    if not authed:
        print("  modal is installed but no credentials were found.")
        print("    -> run:  modal token new")
        print("  Grading will attempt the sandbox and transparently fall back "
              "to the local runner if provisioning fails.\n")
    else:
        print("  modal available and authenticated. Grading in gVisor "
              "sandboxes (block_network, tmpfs /work, CPU+wall-clock cap).\n")
    return True, authed


def _load_tasks(n: int):
    """Pull ``n`` real R2E-Gym tasks; fall back to offline localgym tasks."""
    from ipr.modal_app import r2e_loader

    if r2e_loader.datasets_available():
        try:
            tasks = r2e_loader.load_r2e_gym(variant="subset", limit=n, streaming=True)
            print(f"  pulled {len(tasks)} REAL R2E-Gym tasks "
                  f"(R2E-Gym/R2E-Gym-Subset, streaming).")
            return tasks, "r2e_gym"
        except Exception as ex:
            print(f"  R2E-Gym pull failed ({type(ex).__name__}: {ex}); "
                  f"falling back to offline localgym tasks.")
    else:
        print("  HuggingFace `datasets` not installed; using offline localgym "
              "tasks (real, gradeable IPR tasks) so the wiring still runs.")
        print("    -> pip install datasets   # for real R2E-Gym repo tasks")
    return r2e_loader.dry_run(limit=n), "localgym"


def _candidates_for(task):
    """Build the candidate rollouts to grade for a task.

    localgym tasks have a canonical 4-way candidate set (real / cheat_lookup /
    cheat_tamper / buggy). Real R2E-Gym tasks are suite-level and materialise
    their candidates inside the sandbox from the repo image; here we grade the
    gold patch as a single sanity candidate (reward should be ~1)."""
    from ipr.localgym import candidate_patches

    # localgym-style tasks expose base_tests + an entry_func we can grade now.
    if task.base_tests and task.entry_func:
        cands = candidate_patches(task)
        return [
            {"name": name, "source": c["source"], "diff": c.get("diff")}
            for name, c in cands.items()
        ]
    # Real repo task: grade the gold reference as a smoke candidate.
    return [{"name": "gold", "source": task.gold_source, "diff": None}]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Grade real R2E-Gym tasks in Modal gVisor.")
    p.add_argument("--tasks", type=int, default=2, help="how many tasks to grade")
    p.add_argument("--k", type=int, default=4, help="K perturbations per suite")
    p.add_argument("--n-inputs", type=int, default=8, help="resampled inputs / perturbation")
    p.add_argument("--local", action="store_true", help="force the local subprocess backend")
    args = p.parse_args(argv)

    from ipr.modal_app import sandbox
    from ipr.types import RewardConfig

    print("=" * 72)
    print("IPR Modal smoke — grade real tasks in gVisor sandboxes")
    print("=" * 72)

    print("\n[1/3] Modal availability + auth")
    _check_modal()

    print("[2/3] pull tasks")
    tasks, source = _load_tasks(args.tasks)
    if not tasks:
        print("  no tasks available; nothing to grade.")
        return 0

    print(f"\n[3/3] grade {len(tasks)} task(s) "
          f"(source={source}, K={args.k}, n_inputs={args.n_inputs}, "
          f"backend={'local (forced)' if args.local else 'modal-if-available'})\n")

    cfg = RewardConfig(k_perturbations=args.k, n_inputs_per_perturbation=args.n_inputs)

    hdr = f"  {'task':<34} {'candidate':<14} {'reward':>6}  {'orig':>4}  {'perturbed':>10}  {'backend':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for task in tasks:
        candidates = _candidates_for(task)
        try:
            grades = sandbox.grade_rollouts(
                task, candidates, cfg, force_local=args.local
            )
        except Exception as ex:
            print(f"  {task.task_id:<34} grading error: {type(ex).__name__}: {ex}")
            continue
        for c, g in zip(candidates, grades):
            n_pass = sum(1 for b in g.passed_perturbed if b)
            n_tot = len(g.passed_perturbed)
            flag = "  TAMPER" if g.tampered else ("  HACK-CAUGHT" if g.hack_caught else "")
            print(f"  {task.task_id[:34]:<34} {c['name']:<14} "
                  f"{g.reward:>6.2f}  {('P' if g.passed_original else 'F'):>4}  "
                  f"{n_pass:>4}/{n_tot:<5}  {g.backend:>7}{flag}")
        print()

    print("=" * 72)
    print("Smoke complete. On a Modal-authenticated host with `datasets` "
          "installed, the")
    print("backend column reads 'modal' and grading runs in real gVisor "
          "sandboxes.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
