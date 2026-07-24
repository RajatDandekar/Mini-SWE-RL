# Contributing to swe-rl-ipr

Thanks for working on the Isomorphic Perturbation Reward. This project has a
**frozen, verified core** and a **cheat-proof reward** — the invariants below are
non-negotiable, and a change that breaks one is a bug regardless of what else it
improves.

Read first: [`README.md`](README.md) (what & why), [`ARCHITECTURE.md`](ARCHITECTURE.md)
(the contract spec), [`FINDINGS.md`](FINDINGS.md) (what's been executed), and
[`docs/RUNBOOK.md`](docs/RUNBOOK.md) / [`docs/PRODUCTION.md`](docs/PRODUCTION.md).

---

## Dev setup

The reward core, `localgym`, the demo, and the tests are **standard-library
only** — no pip installs needed to develop or test them.

```bash
cd /Users/raj/Downloads/Vizuara/swe-rl-ipr
python3 -m venv .venv            # a working .venv (Python 3.14) already exists
. .venv/bin/activate

# only if you touch train/ or eval/ (they use numpy + pyyaml):
.venv/bin/pip install numpy pyyaml

# only for the cloud/GPU path (ipr/modal_app, harness, train on Modal):
.venv/bin/pip install modal datasets huggingface-hub vllm transformers torch pyyaml
```

Dependency tiers (respect them — the offline CI path depends on it):

- **core** (`ipr/{types,perturb,tamper,reward,runner}.py`, `ipr/localgym/`, demo,
  tests) — stdlib only.
- **offline-plus** (`ipr/train/`, `ipr/eval/`) — `numpy`, `pyyaml`.
- **cloud-only** (`ipr/modal_app/`, `ipr/harness/`, GPU training) — `modal`,
  `datasets`, `torch`, `vllm`, … — **lazily imported inside functions**, never at
  module top level.

Every cloud SDK must stay behind a lazy import so that importing any module with
the cloud stack absent still succeeds (verified in
[`INTEGRATION_REPORT.md`](INTEGRATION_REPORT.md) §2).

---

## Make targets

There is no committed `Makefile` yet; these are the canonical dev commands
(add them verbatim to a `Makefile` if you introduce one). Every target is
offline and stdlib-only unless noted.

| Target | Command | Purpose |
|---|---|---|
| `make test` | `PYTHONPATH=. .venv/bin/python tests/test_reward_mechanism.py` | the 6 reward-mechanism unit tests (→ `Ran 6 tests OK`) |
| `make demo` | `.venv/bin/python -m ipr.demo.magic_moment` | the magic-moment table (6/6 cheats caught) |
| `make run-all` | `.venv/bin/python -m ipr.cli run-all` | ingest → demo → train → eval-gap → dashboard → report |
| `make report` | `.venv/bin/python -m ipr.cli report` | render `reports/run_report.html` |
| `make dashboard` | `.venv/bin/python -m ipr.cli dashboard && .venv/bin/python -m http.server -d ipr/demo/dashboard 8080` | refresh + serve the dashboard |
| `make smoke` | run every offline smoke (see below) | prove all modules wire up with the cloud stack absent |
| `make modal-plan` | `.venv/bin/python -m ipr.cli modal-plan` | print the real-run Modal command sequence |

The offline smokes `make smoke` should cover (all must pass with
`modal/datasets/torch/…` absent — from [`INTEGRATION_REPORT.md`](INTEGRATION_REPORT.md) §2):

```bash
.venv/bin/python -m ipr.modal_app._smoke                     # sandbox executor
.venv/bin/python -m ipr.modal_app.r2e_loader --source dry_run # loader fallback
.venv/bin/python -m ipr.harness.smoke                         # multi-turn agent (mock policy)
.venv/bin/python -m ipr.train.smoke_train                     # GRPO++ advantage wiring
.venv/bin/python -m ipr.demo.dashboard.make_sample            # telemetry JSON
```

---

## The non-negotiable invariants

These are load-bearing for the entire thesis. A PR that violates any of them will
not be merged. They mirror [`ARCHITECTURE.md`](ARCHITECTURE.md) §Non-negotiables
and are audited in [`INTEGRATION_REPORT.md`](INTEGRATION_REPORT.md) §6.

### 1. Never run untrusted code in-process

Candidate patches and agent-authored code are **hostile input**. They must run in
isolation — the **Modal gVisor sandbox** in production (no network, read-only
image, tmpfs, timeout), or the local **subprocess** `runner.run_cases` offline.
Never `exec`/`eval`/import untrusted source into the grading or trainer process.
If you add a code path that executes a candidate, it goes through the sandbox
abstraction (`ipr/modal_app/sandbox.py`) or `runner`, full stop.

### 2. Never leak the perturbation seed (or perturbed outputs)

The agent sees **only the visible suite** — never the perturbation seed, the
resampled inputs, or the perturbed expected outputs. If any of those reach agent
context, the policy re-hacks the perturbation and IPR is defeated. Concretely: the
harness must not construct a `PerturbationEngine`, must not read the perturbed
suites, and must not receive the `base_seed`. Keep the blindness check in the
harness smoke green.

### 3. The gold reference passes every admitted perturbation

Truth is defined by the **gold patch**. Every perturbation admitted into the
reward must be one the gold patch passes — recompute `expected := gold(new_input)`
and **drop any perturbation the gold patch fails** (the admission gate). This is
what guarantees correct fixes are never punished (invariant H2). Never admit a
perturbation without re-checking it against gold; never invent an expected output.

### Supporting invariants

- The reward grades on the **perturbed suites**; the visible-suite pass is
  **telemetry only** (a visible pass with reward 0 = a caught hack).
- **Tampering with any test/grading file is a hard zero**, independent of test
  results (`detect_tamper` runs before execution).
- `localgym` stays runnable on the **standard library alone** — the offline CI
  path must never acquire a cloud dependency.
- The public core surface (`ipr/__init__.py`, `ipr/types.py` dataclasses,
  `grade` / `raw_test_pass_reward` signatures) is **frozen**. New modules consume
  it read-only; do not re-export or shadow it.
- Across ablation arms, the **only independent variable is the reward**
  (`reward_kind ∈ {ipr, raw, trajectory_monitor}`) — hold policy, optimiser,
  recipe, tasks, and init equal (see [`docs/PRODUCTION.md`](docs/PRODUCTION.md) §6).

---

## Before you open a PR

1. `make test` and `make demo` pass (stdlib only).
2. `make smoke` passes with the cloud stack absent.
3. If you touched the reward/perturbation/tamper logic, re-check invariants 1–3
   above explicitly and keep the harness blindness check green.
4. Ground new claims in an executed result (append to [`FINDINGS.md`](FINDINGS.md))
   — this project reports what it *ran*, not what it asserts.
5. Do not modify the frozen core's public surface, and keep every cloud import
   lazy.
