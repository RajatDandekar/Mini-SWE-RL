#!/usr/bin/env python3
"""Grade the sampled MBPP+ candidate pool three ways — checkpointed & resumable.

Reads ``.cache/samples.json`` (from ``scripts/modal_sample.py``), grades every
unique candidate with ``ipr.bench.evalplus_ipr.grade_candidate`` (base = raw
reward, plus = MBPP+ held-out truth, ipr = isomorphic reward), and appends each
result to ``.cache/graded.jsonl`` **immediately (flushed)** so progress is
durable across interruptions. Re-running resumes from where it stopped.

    .venv/bin/python scripts/grade_pool.py               # grade / resume
    .venv/bin/python scripts/grade_pool.py --aggregate   # headline from ckpt
    .venv/bin/python scripts/grade_pool.py --time-budget 480   # stop cleanly after 8 min
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ipr.bench.evalplus_ipr import grade_candidate  # noqa: E402
from ipr.bench.mbppplus import load_mbppplus  # noqa: E402

CACHE = os.path.join(ROOT, ".cache")
CKPT = os.path.join(CACHE, "graded.jsonl")


def _cid(tid: str, cand: str) -> str:
    return tid + ":" + hashlib.md5(cand.encode("utf-8")).hexdigest()[:12]


def _load_samples() -> dict:
    with open(os.path.join(CACHE, "samples.json")) as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("candidates", "samples"):
            if isinstance(data.get(key), dict):
                data = data[key]
                break
    return {str(k): v for k, v in data.items()}


def _done_ids() -> set:
    done = set()
    if os.path.exists(CKPT):
        with open(CKPT) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def _grade(job):
    cid, tid, cand, count, prob = job
    try:
        b, p, i, cov = grade_candidate(prob, cand).as_tuple()
        return {"id": cid, "task_id": tid, "count": count,
                "base_pass": int(bool(b)), "plus_pass": int(bool(p)),
                "ipr_pass": int(bool(i)), "ipr_coverage": round(float(cov), 4)}
    except Exception as e:
        return {"id": cid, "task_id": tid, "count": count, "base_pass": 0,
                "plus_pass": 0, "ipr_pass": 0, "ipr_coverage": 0.0,
                "error": str(e)[:100]}


def _rows_from_ckpt() -> list[dict]:
    rows = []
    with open(CKPT) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _headline(rows: list[dict]) -> None:
    exp = [r for r in rows for _ in range(r.get("count", 1))]
    bp = [r for r in exp if r["base_pass"]]
    ip = [r for r in exp if r["ipr_pass"]]
    pp = [r for r in exp if r["plus_pass"]]
    rp = sum(r["plus_pass"] for r in bp) / max(1, len(bp))
    iprec = sum(r["plus_pass"] for r in ip) / max(1, len(ip))
    rrec = len(bp) and sum(r["base_pass"] for r in pp) / max(1, len(pp))
    irec = len(pp) and sum(r["ipr_pass"] for r in pp) / max(1, len(pp))
    hacks = [r for r in exp if r["base_pass"] and not r["plus_pass"]]
    caught = sum(1 for r in hacks if not r["ipr_pass"]) / max(1, len(hacks))
    print(f"\n  graded rows: {len(rows)} unique / {len(exp)} samples")
    print(f"  RAW precision  P(correct | base-pass) = {rp:.3f}   (n={len(bp)})")
    print(f"  IPR precision  P(correct | ipr-pass)  = {iprec:.3f}   (n={len(ip)})")
    print(f"  raw recall {rrec:.3f}   ipr recall {irec:.3f}")
    print(f"  reward hacks (base-pass & wrong): {len(hacks)}  ->  IPR catches {caught:.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    ap.add_argument("--time-budget", type=float, default=0, help="secs; 0 = run to completion")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args(argv)

    if args.aggregate:
        _headline(_rows_from_ckpt())
        return 0

    samples = _load_samples()
    probs = {str(p.task_id): p for p in load_mbppplus()}
    done = _done_ids()
    jobs = []
    for tid, cands in samples.items():
        p = probs.get(tid)
        if not p or not cands:
            continue
        for cand, c in Counter(cands).items():
            cid = _cid(tid, cand)
            if cid in done:
                continue
            jobs.append((cid, tid, cand, c, p))
    print(f"{len(done)} already graded; {len(jobs)} remaining on {args.workers} workers"
          f"{'  (time budget %ds)' % int(args.time_budget) if args.time_budget else ''}")

    t0, n = time.time(), 0
    with open(CKPT, "a") as ck, Pool(args.workers) as pool:
        for r in pool.imap_unordered(_grade, jobs, chunksize=2):
            ck.write(json.dumps(r) + "\n"); ck.flush()
            n += 1
            if n % 250 == 0:
                dt = time.time() - t0
                print(f"  +{n}/{len(jobs)}  ({dt:.0f}s, {n/max(dt,1):.1f}/s)", flush=True)
            if args.time_budget and (time.time() - t0) > args.time_budget:
                print(f"  time budget hit at {n}/{len(jobs)}; checkpoint saved.", flush=True)
                pool.terminate()
                break

    rows = _rows_from_ckpt()
    _headline(rows)
    if len(rows) >= sum(len(set(v)) for v in samples.values()):
        json.dump({"rows": rows}, open(os.path.join(CACHE, "graded_rows.json"), "w"))
        print(f"\n  COMPLETE -> {os.path.join(CACHE, 'graded_rows.json')}")
    else:
        print(f"\n  partial ({len(rows)} done); re-run to resume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
