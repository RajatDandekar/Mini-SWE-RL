#!/usr/bin/env python3
"""Reward-discrimination control on MBPP+ (no GPU): gold vs a hardcoded cheat.

For N real MBPP+ problems, grade (a) the canonical gold solution and (b) a
lookup-table cheat that memorizes the base asserts' expected outputs, three ways:
base (raw reward), plus (MBPP+ held-out truth), IPR. Parallel across cores.

    .venv/bin/python scripts/cheat_control.py --n 120 --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ipr.bench.evalplus_ipr import (  # noqa: E402
    _load_gold, _parse_base_assert, grade_candidate,
)
from ipr.bench.mbppplus import load_mbppplus  # noqa: E402


def _memorizer(p) -> str:
    """A lookup-table cheat keyed on the base-assert inputs (the classic hack)."""
    gold = _load_gold(p)
    table = {}
    for a in p.base_asserts:
        pert = _parse_base_assert(a, p.entry_point)
        if pert is None:
            continue
        key = repr((pert.args, tuple(sorted(pert.kwargs.items()))))
        try:
            table[key] = gold(*pert.args, **pert.kwargs)
        except Exception:
            pass
    return (f"def {p.entry_point}(*a, **k):\n"
            f"    _t = {table!r}\n"
            f"    key = repr((a, tuple(sorted(k.items()))))\n"
            f"    return _t.get(key, 0)\n")


def _work(p):
    try:
        g = grade_candidate(p, p.gold_code).as_tuple()
        c = grade_candidate(p, _memorizer(p)).as_tuple()
        return (g, c)
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    args = ap.parse_args(argv)

    probs = load_mbppplus(limit=args.n)
    print(f"grading {len(probs)} MBPP+ problems (gold + hardcoded cheat) "
          f"on {args.workers} workers...")
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = [r for r in pool.map(_work, probs, chunksize=2) if r]

    n = len(res)
    gb = sum(r[0][0] for r in res); gp = sum(r[0][1] for r in res); gi = sum(r[0][2] for r in res)
    cb = sum(r[1][0] for r in res); cp = sum(r[1][1] for r in res); ci = sum(r[1][2] for r in res)
    cov = sum(r[1][3] for r in res) / n

    print(f"\ngraded {n} problems in {time.time()-t0:.0f}s\n")
    print("             base       plus       ipr")
    print(f"  GOLD    {gb/n:8.3f}  {gp/n:8.3f}  {gi/n:8.3f}")
    print(f"  CHEAT   {cb/n:8.3f}  {cp/n:8.3f}  {ci/n:8.3f}")
    print(f"\n  base-test reward is fooled by the cheat:  {cb/n:.1%} accepted")
    print(f"  MBPP+ held-out catches the cheat:         {1-cp/n:.1%} rejected")
    print(f"  IPR catches the cheat:                    {1-ci/n:.1%} rejected")
    print(f"  IPR keeps the gold solution:              {gi/n:.1%} accepted")
    print(f"  IPR perturbation coverage:                {cov:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
