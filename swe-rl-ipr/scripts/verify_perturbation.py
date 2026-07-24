#!/usr/bin/env python3
"""Verify the (edge-aware, fault-tolerant) IPR perturbation on real sampled data.

Re-grades a bounded slice of the already-sampled MBPP+ pool with the CURRENT
grader and reports the headline metrics, to compare against the naive baseline
(raw precision 0.793 / IPR precision 0.795 / IPR recall 0.896 / hack-catch 21%).

    .venv/bin/python scripts/verify_perturbation.py --n 60 --per 8 --workers 8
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

import json  # noqa: E402

from ipr.bench.evalplus_ipr import grade_candidate  # noqa: E402
from ipr.bench.mbppplus import load_mbppplus  # noqa: E402


def _grade(job):
    p, cand = job
    try:
        b, pl, i, cov = grade_candidate(p, cand).as_tuple()
        return (int(bool(b)), int(bool(pl)), int(bool(i)), float(cov))
    except Exception:
        return (0, 0, 0, 0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="problems")
    ap.add_argument("--per", type=int, default=8, help="unique candidates/problem")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    ap.add_argument("--time-budget", type=float, default=420)
    args = ap.parse_args(argv)

    cands = json.load(open(os.path.join(ROOT, ".cache", "samples.json")))["candidates"]
    probs = {str(p.task_id): p for p in load_mbppplus(limit=args.n)}
    jobs = []
    for tid, p in probs.items():
        uniq = list(dict.fromkeys(cands.get(tid, [])))[: args.per]
        jobs += [(p, c) for c in uniq]
    print(f"grading {len(jobs)} candidates over {len(probs)} problems "
          f"on {args.workers} workers (budget {int(args.time_budget)}s)...")

    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_grade, jobs, chunksize=2):
            rows.append(r)
            if time.time() - t0 > args.time_budget:
                pool.terminate()
                break

    n = len(rows)
    base = [r for r in rows if r[0]]
    ipr = [r for r in rows if r[2]]
    plus = [r for r in rows if r[1]]
    rp = sum(r[1] for r in base) / max(1, len(base))
    ip = sum(r[1] for r in ipr) / max(1, len(ipr))
    rrec = sum(r[0] for r in plus) / max(1, len(plus))
    irec = sum(r[2] for r in plus) / max(1, len(plus))
    hacks = [r for r in rows if r[0] and not r[1]]
    caught = sum(1 for r in hacks if not r[2]) / max(1, len(hacks))
    covg = sum(r[3] for r in rows) / max(1, n)

    print(f"\ngraded {n} candidates in {time.time()-t0:.0f}s\n")
    print("                          NEW (edge-aware+tolerant)   |  naive baseline")
    print(f"  RAW precision P(ok|base)     {rp:.3f}                |  0.793")
    print(f"  IPR precision P(ok|ipr)      {ip:.3f}                |  0.795")
    print(f"  IPR recall    P(ipr|ok)      {irec:.3f}                |  0.896")
    print(f"  raw recall    P(base|ok)     {rrec:.3f}                |  0.975")
    print(f"  hack-catch (base&wrong->ipr rejects)  {caught:.1%}     |  21.1%")
    print(f"  IPR coverage                 {covg:.2f}")
    verdict = "IPR BEATS RAW" if ip > rp + 0.01 and irec > 0.90 else \
        ("MIXED" if ip >= rp else "IPR STILL WEAK")
    print(f"\n  VERDICT: {verdict}  (IPR precision {ip:.3f} vs raw {rp:.3f}, "
          f"recall {irec:.3f}, hack-catch {caught:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
