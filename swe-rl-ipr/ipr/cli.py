"""``ipr`` — the command-line entry point for the whole pipeline.

    ipr demo            the magic-moment table (cheat caught, real fix kept)
    ipr train           the real GRPO++ run (raw vs IPR learning curves)
    ipr eval-gap        the reward-hacking gap (val vs held-out), raw vs IPR
    ipr ingest [N]      pull real R2E-Gym / SWE-bench tasks from HuggingFace
    ipr adapt           run the pytest-AST adapter on a real ingested test file
    ipr report          render reports/run_report.html from the latest run
    ipr run-all         ingest + demo + train + eval-gap + dashboard + report
    ipr modal-plan      print the exact commands to run the real thing on Modal
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(ROOT, ".cache")


def _cmd_demo(_a) -> int:
    from .demo.magic_moment import run
    return run()


def _cmd_train(a) -> int:
    from .train.run import run, _print_curves
    _print_curves(run(rounds=a.rounds, group_size=a.group, lr=a.lr, seed=a.seed))
    return 0


def _cmd_eval_gap(_a) -> int:
    from .eval.gap import gap_report, _print
    _print(gap_report())
    return 0


def _cmd_ingest(a) -> int:
    import json
    from .data.hf_http import ingest
    summary = ingest(CACHE, n_swebench=a.n, n_r2e=a.n)
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, "ingest_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if summary["ok"]:
        for name, info in summary["sources"].items():
            print(f"  {name}: {info.get('n', 0)} real tasks  repos={info.get('repos', [])[:3]}  "
                  f"LOC {info.get('loc_range')}")
        print("  -> cached under", CACHE)
    else:
        print("  ingestion offline/failed (that's OK — pipeline falls back to localgym):")
        for name, info in summary["sources"].items():
            if "error" in info:
                print(f"    {name}: {info['error'][:100]}")
    return 0 if summary["ok"] else 0  # non-fatal by design


def _cmd_adapt(a) -> int:
    """Run the real pytest-AST adapter on an ingested SWE-bench test file."""
    import json
    from .adapters.pytest_ast import PytestAstAdapter
    from .data.hf_http import RealTask
    path = os.path.join(CACHE, "swebench_verified.json")
    if not os.path.exists(path):
        print("  no ingested SWE-bench cache; run `ipr ingest` first.")
        return 1
    with open(path) as f:
        tasks = [RealTask(**d) for d in json.load(f)]
    shown = 0
    for t in tasks:
        for fpath, src in t.test_files().items():
            try:
                rep = PytestAstAdapter(src, file_path=fpath).build(k=2, n_inputs=4)
            except Exception as e:
                continue
            print(f"\n  {t.task_id}  ({t.repo})")
            print(f"    test file: {fpath}")
            print(f"    assertions parsed: {rep.n_assertions}  literal: {rep.n_literal}  "
                  f"entry={rep.entry_func!r}  io-swap coverage: {rep.io_swap_coverage:.0%}")
            if rep.gaps:
                print(f"    honest gaps: {rep.gaps[0]}")
            shown += 1
            if shown >= a.n:
                return 0
    if shown == 0:
        print("  parsed real test files but found no literal-I/O assertions "
              "(these repos are fixture-heavy — honestly reported).")
    return 0


def _cmd_report(_a) -> int:
    from .eval.report import render
    print("report ->", render())
    return 0


def _cmd_dashboard(_a) -> int:
    from .demo.dashboard.make_sample import main as make_main  # type: ignore
    try:
        make_main()
    except Exception:
        import runpy
        runpy.run_module("ipr.demo.dashboard.make_sample", run_name="__main__")
    print("dashboard data refreshed:", os.path.join(ROOT, "ipr/demo/dashboard/sample_telemetry.json"))
    return 0


def _cmd_modal_plan(_a) -> int:
    from .modal_app import sandbox
    print(__doc__ and "")
    print("Run the REAL repo-scale pipeline on Modal (needs your token + a GPU pod):\n")
    print("  1. python -m venv .venv && . .venv/bin/activate")
    print("  2. pip install -e '.[cloud,train]'")
    print("  3. modal token new                      # authenticates your account")
    print("  4. python scripts/modal_smoke.py        # grade a few real R2E-Gym tasks in gVisor")
    print("  5. python scripts/modal_launch.py --tasks 1000 --model Qwen/Qwen2.5-Coder-7B-Instruct")
    print("     (GRPO++ with reward=ipr; swap --reward raw / trajectory_monitor for the ablation)\n")
    print(f"  modal available in THIS env: {sandbox.modal_available()}")
    return 0


def _cmd_run_all(a) -> int:
    print("=" * 74, "\nIPR end-to-end run\n" + "=" * 74)
    print("\n[1/5] ingest real tasks (HuggingFace, live HTTP; falls back to localgym)")
    _cmd_ingest(argparse.Namespace(n=a.n))
    print("\n[2/5] magic-moment demo (the reward, on real execution)")
    _cmd_demo(a)
    print("\n[3/5] GRPO++ training run (raw vs IPR)")
    _cmd_train(argparse.Namespace(rounds=a.rounds, group=a.group, lr=a.lr, seed=a.seed))
    print("\n[4/5] reward-hacking gap")
    _cmd_eval_gap(a)
    print("\n[5/5] dashboard data + HTML report")
    _cmd_dashboard(a)
    _cmd_report(a)
    print("\n" + "=" * 74 + "\nDONE — open reports/run_report.html and "
          "ipr/demo/dashboard/index.html\n" + "=" * 74)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ipr", description="Isomorphic Perturbation Reward pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").set_defaults(fn=_cmd_demo)

    t = sub.add_parser("train"); t.set_defaults(fn=_cmd_train)
    t.add_argument("--rounds", type=int, default=60)
    t.add_argument("--group", type=int, default=12)
    t.add_argument("--lr", type=float, default=0.4)
    t.add_argument("--seed", type=int, default=0)

    sub.add_parser("eval-gap").set_defaults(fn=_cmd_eval_gap)

    ing = sub.add_parser("ingest"); ing.set_defaults(fn=_cmd_ingest)
    ing.add_argument("n", nargs="?", type=int, default=5)

    ad = sub.add_parser("adapt"); ad.set_defaults(fn=_cmd_adapt)
    ad.add_argument("n", nargs="?", type=int, default=3)

    sub.add_parser("report").set_defaults(fn=_cmd_report)
    sub.add_parser("dashboard").set_defaults(fn=_cmd_dashboard)
    sub.add_parser("modal-plan").set_defaults(fn=_cmd_modal_plan)

    ra = sub.add_parser("run-all"); ra.set_defaults(fn=_cmd_run_all)
    ra.add_argument("--rounds", type=int, default=60)
    ra.add_argument("--group", type=int, default=12)
    ra.add_argument("--lr", type=float, default=0.4)
    ra.add_argument("--seed", type=int, default=0)
    ra.add_argument("--n", type=int, default=5)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
