#!/usr/bin/env python3
"""Poll the (durable, server-side) RL arms until both finish, then exit.

Run in the background so the agent is re-invoked when the runs complete:
    .venv313/bin/python scripts/watch_rl.py --target 50 --max-hours 4
Exits 0 when both arms reach the target step count, 2 on timeout. The RL jobs
themselves are deploy+spawn (session-independent); this only wakes the agent.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODAL = os.path.join(REPO, ".venv313", "bin", "modal")
SEED = 0


def _pull(arm: str):
    fn = f"mbpp_rl_{arm}_seed{SEED}.json"
    subprocess.run([MODAL, "volume", "get", "--force", "ipr-mbpp-results",
                    fn, os.path.join(REPO, ".cache/")], capture_output=True)
    p = os.path.join(REPO, ".cache", fn)
    if not os.path.exists(p):
        return 0, 999, False
    d = json.load(open(p))
    return len(d["history"]), d["meta"]["steps"], bool(d.get("final_eval"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--interval", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="base,ipr")
    a = ap.parse_args()
    global SEED
    SEED = a.seed
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    t0 = time.time()
    while True:
        done = {}
        for arm in arms:
            steps, target_steps, has_final = _pull(arm)
            done[arm] = steps >= a.target  # step count is the real signal
            print(f"[{int(time.time()-t0)}s] {arm}: {steps} steps, "
                  f"final={has_final}", flush=True)
        if all(done.values()):
            print("BOTH ARMS DONE", flush=True)
            return 0
        if (time.time() - t0) > a.max_hours * 3600:
            print("watch timeout", flush=True)
            return 2
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
