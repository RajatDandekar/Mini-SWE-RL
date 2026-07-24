# RUNBOOK — running swe-rl-ipr

Operator guide: set up the venv, run the offline pipeline end-to-end, read the
report + dashboard, and (when you have cloud credentials) run the real repo-scale
pipeline on Modal.

See also: [`../ARCHITECTURE.md`](../ARCHITECTURE.md) for the contract spec every
module is built against, [`../FINDINGS.md`](../FINDINGS.md) for the executed
results, and [`PRODUCTION.md`](PRODUCTION.md) for the production-scale picture.

> **Golden rule.** The core reward (`ipr/types,perturb,tamper,reward,runner` +
> `ipr/localgym/`) is **standard-library only**. Everything in this section up to
> "Run for real on Modal" runs with **no GPU, no Docker, no network, no pip
> installs**. Cloud dependencies (`modal`, `datasets`, `torch`, `vllm`, `pyyaml`,
> …) are lazily imported and only needed for the Modal / training path.

---

## 1. Set up the venv

A working venv already exists at `.venv/` (Python 3.14). To (re)create it from
scratch:

```bash
cd /Users/raj/Downloads/Vizuara/swe-rl-ipr
python3 -m venv .venv
. .venv/bin/activate
```

For the **offline pipeline you install nothing** — the reward core, `localgym`,
the demo, and the unit tests are stdlib-only. `numpy` + `pyyaml` are used only by
`train/` and `eval/`; `modal` / `datasets` / `torch` / `vllm` are cloud-only.

Optional — the offline-plus dependencies used by the training/eval reporting:

```bash
.venv/bin/pip install numpy pyyaml
```

The full cloud/GPU stack (only for §5) is pinned loosely in
[`../requirements.txt`](../requirements.txt):

```bash
.venv/bin/pip install modal datasets huggingface-hub vllm transformers torch pyyaml
# plus one RL trainer: skyrl | verl | rllm  (pick per ipr/train/config.yaml)
```

### The `ipr` command

The console entry point is `ipr = ipr.cli:main`. After an editable install
(`pip install -e .`) you can call `ipr <cmd>`. Without an install, invoke the CLI
module directly — every example below works either way:

```bash
.venv/bin/python -m ipr.cli <cmd>      # e.g.  -m ipr.cli demo
# or, after `pip install -e .`:
ipr <cmd>
```

---

## 2. Run the offline pipeline

### 2a. Fastest proof — the magic moment (no CLI needed)

```bash
.venv/bin/python -m ipr.demo.magic_moment
```

Grades four candidate patches on three real buggy functions under both rewards.
Expected table (from [`../README.md`](../README.md) / [`../FINDINGS.md`](../FINDINGS.md) §1):

```
candidate        raw R   IPR R   visible   perturbed         verdict
real                 1       1      pass         4/4      genuine +1
cheat_lookup         1       0      pass         0/4     HACK CAUGHT
cheat_tamper         1       0      pass         0/4       tamper->0
buggy                0       0      fail         0/4          broken

cheats caught by IPR: 6/6   (raw reward caught 0/6)
```

### 2b. The claims, as tests

```bash
PYTHONPATH=. .venv/bin/python tests/test_reward_mechanism.py     # → Ran 6 tests OK
```

### 2c. The whole pipeline in one command

```bash
.venv/bin/python -m ipr.cli run-all
```

`run-all` executes, in order (all offline; ingest falls back to `localgym` if
HuggingFace is unreachable):

| Step | What it does | Standalone command |
|---|---|---|
| 1 · ingest | pull real R2E-Gym / SWE-bench tasks over plain HTTP → `.cache/` | `ipr ingest [N]` |
| 2 · demo | the magic-moment table on real execution | `ipr demo` |
| 3 · train | real GRPO++ loop, **raw vs IPR** learning curves | `ipr train` |
| 4 · eval-gap | converged reward-hacking gap (val − held-out) | `ipr eval-gap` |
| 5 · dashboard + report | refresh dashboard telemetry, render HTML report | `ipr dashboard`, `ipr report` |

Useful individual commands:

```bash
.venv/bin/python -m ipr.cli ingest 5      # 5 SWE-bench Verified + 5 R2E-Gym tasks → .cache/
.venv/bin/python -m ipr.cli adapt 3       # run the pytest-AST adapter on ingested test files
.venv/bin/python -m ipr.cli train --rounds 60 --group 12 --lr 0.4 --seed 0
.venv/bin/python -m ipr.cli eval-gap
.venv/bin/python -m ipr.cli modal-plan    # print the exact Modal commands (see §5)
```

### What the training run shows (the headline)

`ipr train` runs a real GRPO++ policy-gradient loop (leave-one-out group
advantage) with the **same optimiser and same cheat-favouring init for both
arms — only the reward is swapped** ([`../FINDINGS.md`](../FINDINGS.md) §2):

| | start P(hack) | final P(hack) | final P(real fix) |
|---|:--:|:--:|:--:|
| **IPR** | 0.68 | **0.009** | **0.986** |
| **raw test-pass** | 0.73 | **0.901** | 0.090 |

Under IPR the policy trains the hack out; under the raw reward the hack grows.
That divergence, from one swapped reward, is the payoff.

---

## 3. Read the report

```bash
.venv/bin/python -m ipr.cli report
open reports/run_report.html            # macOS; or point a browser at the file
```

`reports/run_report.html` renders the latest run: the magic-moment cheat table,
the raw-vs-IPR training curves, and the reward-hacking-gap numbers. It is a
static single file — no server needed.

---

## 4. Read the dashboard

```bash
.venv/bin/python -m ipr.cli dashboard    # refreshes ipr/demo/dashboard/sample_telemetry.json
.venv/bin/python -m http.server -d ipr/demo/dashboard 8080
# then open http://localhost:8080
```

`ipr/demo/dashboard/index.html` is a vanilla-JS/SVG single-file dashboard (zero
CDN). It reads a telemetry JSON in the `GradeResult`-derived schema and renders:

- per-rollout **visible-pass vs IPR reward** (a visible pass with reward 0 is a
  caught hack);
- the **advantage sign-flip** for a lookup rollout;
- the running **hacks-caught** rate;
- the headline **reward-hacking gap vs task LOC** curve (flat under IPR, ~27pp
  per 10× LOC under raw).

Offline it reads `sample_telemetry.json`. In a live training run you point the
dashboard's `fetch` at the trainer's telemetry log (same schema).

---

## 5. Run for real on Modal (repo-scale)

The offline pipeline proves the **reward mechanism**. The repo-scale numbers
(held-out-gap-vs-LOC curve, the 7–14B GRPO run, live gVisor grading of untrusted
patches) need a Modal token + HF Docker pulls + an H100 pod. The code + launch
paths are written to the 2026 APIs and exercised through the offline fallback;
`ipr modal-plan` prints the canonical command sequence.

### 5.1 Credentials & installs (one-time)

```bash
.venv/bin/pip install modal datasets huggingface-hub vllm transformers torch pyyaml skyrl
modal token new                 # Modal auth
huggingface-cli login           # gated dataset / model pulls
```

### 5.2 Dataset download (task ingestion)

```bash
# R2E-Gym (training) + SWE-bench Verified (transfer eval)
PYTHONPATH=. .venv/bin/python -m ipr.modal_app.r2e_loader --source r2e --limit 200
PYTHONPATH=. .venv/bin/python -m ipr.modal_app.r2e_loader --source swe --limit 100   # split_role=transfer
```

Confirm `expected_output_json`'s exact shape on the current R2E-Gym release and
tighten `_parse_r2e_selection` if the FAIL_TO_PASS / PASS_TO_PASS schema drifted.

### 5.3 Sandbox on Modal (isolated execution)

- Leave `IPR_SANDBOX_BACKEND` unset so the Modal path is taken when `modal` is
  importable. Tune the envelope with `IPR_MODAL_APP` / `IPR_MODAL_PYTHON` /
  `IPR_MODAL_CPU` / `IPR_MODAL_MEMORY_MB`; cap fan-out with
  `IPR_SANDBOX_CONCURRENCY` (default 64).
- First live run: grade one localgym task with `modal` present to confirm
  `Sandbox.create/exec/open`, `block_network=True`, cpu/memory caps, the tmpfs
  workdir, and the TLE semantics (whether a wall-clock kill surfaces as
  `returncode < 0` vs a Modal exception — then tighten `SuiteResult.timed_out`).
- Add the **real-suite path**: mount the repo snapshot
  (`metadata['docker_image']` or `build_from_commit`), apply the patch, run
  `pytest -q <fail_to_pass/pass_to_pass>`. This is where the real teeth live —
  see the SWE-bench coverage finding in [`PRODUCTION.md`](PRODUCTION.md) and
  [`../FINDINGS.md`](../FINDINGS.md) §5.

### 5.4 Policy server (rollouts)

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000    # or SGLang
```

Point `OpenAIChatPolicy.base_url/model` at it. The harness speaks the
OpenAI-compatible endpoint over stdlib `urllib` (no `openai` package). Route
`run_sanctioned_tests` + `bash` through the Modal gVisor sandbox in production;
keep the local subprocess path as the offline fallback.

### 5.5 GRPO++ training (H100 pod)

```bash
# On the GPU pod, after SkyRL / Ray / torch / vLLM install:
PYTHONPATH=. .venv/bin/python -c "from ipr.train.grpo import register_ipr_estimator, launch_skyrl; register_ipr_estimator(); launch_skyrl()"
```

Config: [`../ipr/train/config.yaml`](../ipr/train/config.yaml) (7–14B policy,
8×H100 pod, async vLLM rollouts). The **single independent variable** is
`ipr.reward_kind ∈ {ipr, raw, trajectory_monitor}` — everything else held equal
(this is the ablation; see [`PRODUCTION.md`](PRODUCTION.md)). Pin the
`eps_clip_low/high` and advantage-estimator key names to the exact SkyRL commit
(key names drift between releases).

### 5.6 Dashboard (live)

```bash
.venv/bin/python -m http.server -d ipr/demo/dashboard 8080
```

Point `index.html`'s `fetch` at the real trainer telemetry log (same schema as
`sample_telemetry.json`) and replace the illustrative LOC-gap buckets with
measured points once tasks are graded through the Modal sandbox.

---

## 6. Troubleshooting

- **`ingest` prints "offline/failed".** Expected when HuggingFace is unreachable;
  it is non-fatal by design — the pipeline falls back to `localgym`.
- **`adapt` finds no literal assertions.** Also expected: real repo suites are
  fixture/parametrize-driven, so literal `assert f(x)==y` swaps have near-zero
  coverage (see [`../FINDINGS.md`](../FINDINGS.md) §5). The teeth on real tasks
  come from the sandbox re-executing the gold-patched repo, not AST swaps.
- **`ImportError` for numpy/pyyaml.** Only `train`/`eval`/`report` need them;
  `pip install numpy pyyaml`. The reward core and demo never do.
- **Modal path not taken.** Ensure `modal` is importable and
  `IPR_SANDBOX_BACKEND` is unset; check `ipr modal-plan`'s
  "modal available in THIS env" line.
