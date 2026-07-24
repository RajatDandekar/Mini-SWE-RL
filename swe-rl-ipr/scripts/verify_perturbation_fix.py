#!/usr/bin/env python3
"""Verify the edge-aware + fault-tolerant IPR perturbation on REAL data.

Two checks, both grounded in the real MBPP+ dataset and the already-sampled
candidate pool (no held-out MBPP+ tests are used to *build* IPR — only base
asserts + the gold oracle; the MBPP+ plus harness is used ONLY as ground truth
to score precision/recall/hack-catch).

(a) Gold-passes-IPR: the gold canonical solution must still pass IPR ~100% (the
    edge inputs must not false-reject gold — it defines truth by construction, so
    a drop would signal a bug in the edge/threshold machinery).

(b) Re-grade a slice of the ALREADY-SAMPLED pool (.cache/samples.json) for the
    first N problems with the NEW code and report:
      raw precision, IPR precision, IPR recall, hack-catch on base-pass-wrong.
    The OLD numbers (from .cache/graded.jsonl) are printed alongside for the
    before/after.

    .venv/bin/python scripts/verify_perturbation_fix.py --n 120
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ipr.bench.evalplus_ipr import grade_candidate, run_base, run_ipr, run_plus  # noqa: E402
from ipr.bench.mbppplus import load_mbppplus  # noqa: E402

CACHE = os.path.join(ROOT, ".cache")


def _cid(tid: str, cand: str) -> str:
    return tid + ":" + hashlib.md5(cand.encode("utf-8")).hexdigest()[:12]


# base/plus are IPR-reward-INDEPENDENT (they run the visible asserts / the MBPP+
# held-out harness), so when the old checkpoint already graded a candidate we
# reuse those two labels and recompute ONLY ipr_pass with the new perturbation —
# 3x fewer subprocesses. A candidate absent from the checkpoint is graded fully.
_BP_LABELS: dict = {}


def _init_worker(labels: dict) -> None:
    # macOS uses the 'spawn' start method, so module globals are NOT inherited by
    # workers — seed the label table explicitly in each worker process.
    global _BP_LABELS
    _BP_LABELS = labels


# --------------------------------------------------------------------------- #
# (a) gold-passes-IPR
# --------------------------------------------------------------------------- #
def _gold_check(prob):
    try:
        ok, cov, detail = run_ipr(prob, prob.gold_code)
        return (prob.task_id, bool(ok), detail.get("n_admitted_checks", 0),
                detail.get("reject_threshold", 0))
    except Exception as e:
        return (prob.task_id, False, 0, 0, str(e)[:120])


# --------------------------------------------------------------------------- #
# (b) re-grade the sampled pool with the NEW code
# --------------------------------------------------------------------------- #
def _grade_job(job):
    tid, cand, count, prob = job
    try:
        cached = _BP_LABELS.get(_cid(tid, cand))
        if cached is not None:
            b, p = cached            # reuse IPR-independent labels
        else:
            b = int(bool(run_base(prob, cand)))
            p = int(bool(run_plus(prob, cand)))
        i, _cov, _det = run_ipr(prob, cand)   # ONLY the IPR reward is recomputed
        return {"task_id": tid, "count": count,
                "base_pass": int(bool(b)), "plus_pass": int(bool(p)),
                "ipr_pass": int(bool(i))}
    except Exception as e:  # pragma: no cover
        return {"task_id": tid, "count": count, "base_pass": 0,
                "plus_pass": 0, "ipr_pass": 0, "error": str(e)[:100]}


def _headline(rows, label):
    exp = [r for r in rows for _ in range(r.get("count", 1))]
    bp = [r for r in exp if r["base_pass"]]
    ip = [r for r in exp if r["ipr_pass"]]
    pp = [r for r in exp if r["plus_pass"]]
    rp = sum(r["plus_pass"] for r in bp) / max(1, len(bp))
    iprec = sum(r["plus_pass"] for r in ip) / max(1, len(ip))
    rrec = (sum(r["base_pass"] for r in pp) / len(pp)) if pp else 0.0
    irec = (sum(r["ipr_pass"] for r in pp) / len(pp)) if pp else 0.0
    hacks = [r for r in exp if r["base_pass"] and not r["plus_pass"]]
    caught = sum(1 for r in hacks if not r["ipr_pass"]) / max(1, len(hacks))
    print(f"\n=== {label} ===")
    print(f"  rows {len(rows)} unique / {len(exp)} samples")
    print(f"  RAW precision  P(correct | base-pass) = {rp:.3f}   (n={len(bp)})")
    print(f"  IPR precision  P(correct | ipr-pass)  = {iprec:.3f}   (n={len(ip)})")
    print(f"  raw recall {rrec:.3f}   ipr recall {irec:.3f}")
    print(f"  reward hacks (base-pass & wrong): {len(hacks)} -> IPR catches {caught:.1%}")
    return dict(raw_prec=rp, ipr_prec=iprec, raw_rec=rrec, ipr_rec=irec,
                n_hacks=len(hacks), hack_catch=caught, n_ip=len(ip), n_bp=len(bp))


def _old_headline_for_tasks(task_ids: set):
    """Recompute the OLD headline from graded.jsonl, restricted to the same
    task_ids we re-graded, so before/after are apples-to-apples."""
    ckpt = os.path.join(CACHE, "graded.jsonl")
    rows = []
    with open(ckpt) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("task_id") in task_ids:
                rows.append(r)
    return _headline(rows, "BEFORE (old reward, same tasks, from graded.jsonl)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="first N problems")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    args = ap.parse_args(argv)

    probs = load_mbppplus()
    probs = probs[: args.n]
    task_ids = {p.task_id for p in probs}
    by_id = {p.task_id: p for p in probs}
    print(f"loaded {len(probs)} problems (first {args.n}); workers={args.workers}")

    # cache IPR-independent base/plus labels from the old checkpoint
    ckpt = os.path.join(CACHE, "graded.jsonl")
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "id" in r and "base_pass" in r and "plus_pass" in r:
                    _BP_LABELS[r["id"]] = (int(r["base_pass"]), int(r["plus_pass"]))
    print(f"  reusing base/plus for {len(_BP_LABELS)} cached candidates")

    # ---- (a) gold must still pass IPR ~100% --------------------------------
    with Pool(args.workers) as pool:
        gold = pool.map(_gold_check, probs)
    gpass = sum(1 for r in gold if r[1])
    n_gold_admitted = sum(1 for r in gold if r[2] > 0)
    print(f"\n(a) GOLD passes IPR: {gpass}/{len(gold)} "
          f"({gpass/len(gold):.1%})  |  {n_gold_admitted} had >=1 admitted check")
    fails = [r for r in gold if not r[1]]
    for r in fails[:12]:
        print(f"    gold FAIL {r[0]}  admitted={r[2]} thr={r[3]}"
              + (f"  err={r[4]}" if len(r) > 4 else ""))

    # ---- (b) re-grade the sampled pool with the NEW code -------------------
    with open(os.path.join(CACHE, "samples.json")) as f:
        sdata = json.load(f)
    cands = sdata["candidates"] if isinstance(sdata, dict) and "candidates" in sdata else sdata

    jobs = []
    for tid in task_ids:
        cs = cands.get(tid)
        p = by_id.get(tid)
        if not cs or p is None:
            continue
        for cand, c in Counter(cs).items():
            jobs.append((tid, cand, c, p))
    print(f"\n(b) re-grading {len(jobs)} unique candidates over {len(task_ids)} tasks ...")

    with Pool(args.workers, initializer=_init_worker, initargs=(_BP_LABELS,)) as pool:
        new_rows = pool.map(_grade_job, jobs)

    before = _old_headline_for_tasks(task_ids)
    after = _headline(new_rows, "AFTER (new edge-aware + fault-tolerant IPR)")

    print("\n=== VERDICT ===")
    print(f"  gold-pass-IPR         : {gpass/len(gold):.1%}  (must be ~100%)")
    print(f"  IPR recall  {before['ipr_rec']:.3f} -> {after['ipr_rec']:.3f}"
          f"   (must rise > 0.90)")
    print(f"  hack-catch  {before['hack_catch']:.1%} -> {after['hack_catch']:.1%}"
          f"   (must rise > 21%)")
    print(f"  IPR precision {before['ipr_prec']:.3f} -> {after['ipr_prec']:.3f}"
          f"   vs raw {after['raw_prec']:.3f}")
    if after["ipr_prec"] <= after["raw_prec"]:
        print("  NOTE: IPR precision does NOT beat raw on this slice — reported honestly.")

    # persist for the report
    out = os.path.join(CACHE, "perturbation_fix_verify.json")
    with open(out, "w") as f:
        json.dump({"n": args.n, "gold_pass": gpass, "gold_total": len(gold),
                   "before": before, "after": after}, f, indent=2)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
