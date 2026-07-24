#!/usr/bin/env python3
"""Session-proof launcher for the MBPP RL arms via Modal ``.spawn()``.

The problem with ``modal run [--detach]`` is that it keeps a local client
process alive; when the Claude Code session is torn down mid-run the client is
SIGKILLed and the ephemeral app can get reaped. The fix: DEPLOY the app once
(persistent), then fire each arm with ``Function.spawn()`` — a server-side,
fire-and-forget call that runs entirely on Modal's infra with ZERO client
dependency. This launcher enqueues the jobs and exits in seconds; the jobs run
to completion on Modal no matter what happens locally, snapshotting telemetry to
the ``ipr-mbpp-results`` volume every step.

Usage (deploy first, then spawn):
    .venv313/bin/modal deploy scripts/modal_train_mbpp.py
    .venv313/bin/python scripts/spawn_mbpp_rl.py \
        --model Qwen/Qwen2.5-Coder-7B-Instruct --steps 100 --lr 1e-4 \
        --temperature 1.0 --eval-every 15 --n-eval 50 --max-new-tokens 256

Retrieve results anytime (session-independent):
    .venv313/bin/modal volume get ipr-mbpp-results mbpp_rl_base_seed0.json .cache/
    .venv313/bin/python scripts/spawn_mbpp_rl.py --status
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

APP_NAME = "ipr-grpo-train-mbpp"
CALLS_PATH = os.path.join(REPO, ".cache", "mbpp_rl_calls.json")


def _build_problems(n_train: int, n_eval: int, seed: int) -> list[dict]:
    from ipr.bench.mbppplus import load_mbppplus

    loaded = load_mbppplus()
    want = n_train + n_eval
    if len(loaded) < want:
        raise SystemExit(f"MBPP+ has {len(loaded)}; need {want}. Lower --n-train/--n-eval.")
    order = list(range(len(loaded)))
    random.Random(seed).shuffle(order)
    split = [loaded[i] for i in order[:want]]
    return [{
        "task_id": p.task_id, "entry_point": p.entry_point, "prompt": p.prompt,
        "gold_code": p.gold_code, "base_asserts": list(p.base_asserts),
        "plus_test": p.plus_test, "plus_test_imports": list(p.plus_test_imports),
    } for p in split]


def _status() -> int:
    import modal
    if not os.path.exists(CALLS_PATH):
        print("no spawned calls recorded yet."); return 0
    calls = json.load(open(CALLS_PATH))
    for reward, cid in calls.items():
        try:
            fc = modal.FunctionCall.from_id(cid)
            try:
                fc.get(timeout=0)          # non-blocking poll
                state = "FINISHED"
            except modal.exception.OutputExpiredError:
                state = "finished (output expired)"
            except TimeoutError:
                state = "RUNNING"
            except Exception as e:
                state = f"pending/err: {type(e).__name__}"
        except Exception as e:
            state = f"lookup failed: {e}"
        print(f"  {reward:5} call {cid}: {state}")
    print("\n  pull telemetry:  .venv313/bin/modal volume get ipr-mbpp-results "
          "mbpp_rl_<reward>_seed0.json .cache/")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="poll spawned calls & exit")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--rewards", default="base,ipr")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-problems", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--ipr-k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.status:
        return _status()

    import modal
    try:
        train = modal.Function.from_name(APP_NAME, "train")
    except Exception as e:
        raise SystemExit(
            f"could not find deployed function {APP_NAME}/train ({e}).\n"
            f"Deploy first:  .venv313/bin/modal deploy scripts/modal_train_mbpp.py")

    problems = _build_problems(args.n_train, args.n_eval, args.seed)
    print(f"loaded {len(problems)} problems (split {args.n_train}/{args.n_eval}, "
          f"seed {args.seed}); model={args.model}")

    calls = {}
    for reward in [r.strip() for r in args.rewards.split(",") if r.strip()]:
        fc = train.spawn(
            problems=problems, n_train=args.n_train, model_id=args.model,
            steps=args.steps, group_size=args.group_size, reward_kind=reward,
            lr=args.lr, batch_problems=args.batch_problems,
            eval_every=args.eval_every, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, ipr_k=args.ipr_k, seed=args.seed,
        )
        calls[reward] = fc.object_id
        print(f"  spawned {reward:5} arm -> call {fc.object_id} (running server-side)")

    os.makedirs(os.path.dirname(CALLS_PATH), exist_ok=True)
    json.dump(calls, open(CALLS_PATH, "w"), indent=2)
    print(f"\nsaved call ids -> {CALLS_PATH}")
    print("These run on Modal independent of this session. Poll:  "
          "python scripts/spawn_mbpp_rl.py --status")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
