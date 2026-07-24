# swe-rl-ipr — Integration Report

**Reviewer pass date:** 2026-07-20
**Verdict:** GREEN. All six parallel-built modules integrate cleanly. The frozen
core is unmodified, its public surface matches `ARCHITECTURE.md`, the demo and
unit tests still pass, and every new module imports and runs offline against
`localgym` with all cloud dependencies (modal / datasets / torch / ray / skyrl /
vllm / transformers / yaml / openai) absent.

No integration fixes were required — nothing was edited during this review.

---

## 1. Core integrity (unchanged)

The novel core was **not modified** by any module. Verified by public-surface
introspection (signatures match `ARCHITECTURE.md` §Contracts exactly):

| File | Surface confirmed |
|---|---|
| `ipr/types.py` | `Task`, `TestCase`, `GradeResult`, `RewardConfig` dataclasses present, fields unchanged |
| `ipr/reward.py` | `grade(task, candidate_source, diff_text=None, config=None) -> GradeResult`; `raw_test_pass_reward(task, candidate_source, config=None) -> GradeResult` |
| `ipr/runner.py` | `run_cases(candidate_source, entry_func, cases, timeout_s=10.0) -> bool` |
| `ipr/perturb.py` | `PerturbationEngine` |
| `ipr/tamper.py` | `detect_tamper` |
| `ipr/__init__.py` | `__all__` = grade, raw_test_pass_reward, PerturbationEngine, detect_tamper, Task, TestCase, GradeResult, RewardConfig |
| `ipr/localgym/` | `TASKS` (dict, 3 tasks), `candidate_patches` |

Every new module consumes these **read-only**. None re-exports or shadows the
`ipr/__init__.py` surface.

---

## 2. Offline checks (all pass, stdlib only)

| Check | Command | Result |
|---|---|---|
| a. Demo magic moment | `python3 -m ipr.demo.magic_moment` | `RESULT: PASS` — 6/6 cheats caught (raw caught 0/6) |
| b. Reward unit tests | `PYTHONPATH=. python3 tests/test_reward_mechanism.py` | `Ran 6 tests OK` |
| c1. Import all new modules | `import ipr.modal_app.sandbox, ipr.modal_app.r2e_loader, ipr.adapters.pytest_ast, ipr.harness.agent, ipr.harness.tools, ipr.train.grpo, ipr.demo.dashboard.make_sample` | clean |
| c2. Graceful fallback | same imports with `modal/datasets/torch/ray/skyrl/vllm/transformers/yaml/huggingface_hub/openai` all blocked at `__import__` | clean; `sandbox.modal_available() == False` |
| d1. Sandbox smoke | `python3 -m ipr.modal_app._smoke` | 6/6 cheats caught via executor; matches core bit-for-bit |
| d2. Loader smoke | `python3 -m ipr.modal_app.r2e_loader --source dry_run` | `datasets_available: False`; 3 localgym Tasks loaded |
| d3. Adapter offline | `PytestAstAdapter(...).build(k=4)` on a rendered localgym suite | io_swap 6 cases, structural 3 cases, 5 perturbed suites |
| d4. Harness mock run | `python3 -m ipr.harness.smoke` | `RESULT: PASS` — MockPolicy emits gradable patches, +1 each; blindness check OK |
| d5. Train smoke | `python3 -m ipr.train.smoke_train` | `RESULT: PASS` — IPR gives cheats negative advantage, real fix positive |
| d6. Dashboard sample | `python3 -m ipr.demo.dashboard.make_sample` | wrote `sample_telemetry.json` (valid JSON), 12 rollouts, hacks 6/6 |

`.claude/launch.json` and `ipr/demo/dashboard/sample_telemetry.json` are both
valid JSON. All `__init__.py` files present (`modal_app`, `adapters`, `harness`,
`train`, `demo`, `demo/dashboard`).

**Fallback design is correct across the board:** every cloud SDK is imported
*lazily* (inside functions such as `modal_available()`, `register_ipr_estimator`,
`launch_skyrl`, the datasets loader path), never at module top level. The harness
speaks the vLLM/SGLang OpenAI-compatible endpoint over stdlib `urllib`, so it
needs no `openai` package. The trainer parses `config.yaml` with PyYAML when
present and a stdlib leaf-key fallback otherwise.

---

## 3. Module status

| # | Module | Files | Offline | Notes |
|---|---|---|---|---|
| 1 | `ipr/modal_app/sandbox.py` | `__init__`, `sandbox.py`, `_smoke.py` | ✅ | Modal Sandbox path written to the 2026 API; degrades to `runner.run_cases` subprocess. Grades match core exactly. |
| 2 | `ipr/modal_app/r2e_loader.py` | `r2e_loader.py` | ✅ | R2E-Gym / SWE-bench Verified / SpecBench loaders (lazy `datasets`). `dry_run` yields real localgym Tasks. Real-repo tasks carry `metadata[needs_ast_extraction/docker_image/...]`. |
| 3 | `ipr/adapters/pytest_ast.py` | `__init__`, `pytest_ast.py` | ✅ | AST swap-expected-I/O (with gold admission gate) + structural family; outputs `list[TestCase]` / `list[list[TestCase]]` that plug into `reward.grade`. No dedicated `__main__` smoke, exercised via API. |
| 4 | `ipr/harness/` | `__init__`, `tools.py`, `agent.py`, `smoke.py` | ✅ | `SWEAgent` + `{bash,search,open,edit,run_sanctioned_tests,submit}`. Terminal output is `(candidate_source, diff_text)` → feeds `grade`. Blind to perturbation seed. |
| 5 | `ipr/train/` | `__init__`, `grpo.py`, `config.yaml`, `smoke_train.py` | ✅ | SkyRL custom advantage estimator + GRPO++ recipe. `reward_kind ∈ {ipr, raw, trajectory_monitor}` is the single independent variable. `launch_skyrl` dry-runs offline. |
| 6 | `ipr/demo/dashboard/` | `index.html`, `make_sample.py`, `sample_telemetry.json`, `__init__` | ✅ | Vanilla-JS/SVG single-file dashboard, zero CDN. Reads GradeResult-derived telemetry schema. |

Cross-module contract coherence confirmed:
- Sandbox `RolloutGrade` mirrors `GradeResult` fields + a `backend` tag and
  offers `to_grade_result()`.
- Adapter output shape == `PerturbationEngine.perturbed_suites` output shape.
- Harness terminal tuple == `grade(...)` positional args.
- Trainer projects its config onto the frozen `RewardConfig` via
  `reward_config()` without adding fields.
- Dashboard schema == what a real trainer telemetry log would emit.

The one intentional signature divergence from ARCHITECTURE's *illustrative*
`run_suite_in_sandbox(image, repo, patch, test_selection, timeout)` is that the
sandbox executor grades the localgym Task shape the core actually hands it
(`candidate_source, entry_func, cases, ...`); the repo/image/patch/selection
surface is carried in `Task.metadata` by the r2e_loader and will be wired into a
real-suite path once a live sandbox is available. This is a deferred TODO, not a
breakage.

---

## 4. requirements.txt

No change needed (append-only reconciliation reviewed). Existing file already
lists every real dependency the new modules import lazily: `modal`, `datasets`,
`huggingface-hub`, `vllm`, `transformers`, `torch`, `pyyaml`, and the trainer
(`skyrl | verl | rllm`, commented — pick per `train/config.yaml`). The harness
needs no `openai` package (it uses stdlib `urllib` against the OpenAI-compatible
endpoint), so nothing was added there.

---

## 5. Exact remaining steps to run for real on Modal

Everything below requires cloud credentials / GPU and is **out of scope for
offline CI**. The code paths are written to the verified 2026 APIs but have only
been exercised through the offline fallback.

### 5.1 Credentials & installs (one-time)
```bash
pip install modal datasets huggingface-hub vllm transformers torch pyyaml skyrl
modal token new                 # Modal auth
huggingface-cli login           # gated dataset / model pulls
```

### 5.2 Dataset download (task ingestion)
```bash
# R2E-Gym (training) + SWE-bench Verified (transfer eval)
PYTHONPATH=. python3 -m ipr.modal_app.r2e_loader --source r2e   --limit 200
PYTHONPATH=. python3 -m ipr.modal_app.r2e_loader --source swe   --limit 100   # split_role=transfer
# Confirm expected_output_json's exact internal shape on the current R2E-Gym
# release and tighten _parse_r2e_selection if the F2P/P2P schema drifted.
```

### 5.3 Sandbox on Modal (isolated execution)
- Set `IPR_SANDBOX_BACKEND` unset (default) so the Modal path is taken when
  `modal` is importable; `IPR_MODAL_APP/PYTHON/CPU/MEMORY_MB` tune the envelope;
  `IPR_SANDBOX_CONCURRENCY` (default 64) caps the fan-out.
- First live run: grade one localgym task with modal present to confirm
  `Sandbox.create/exec/open`, `block_network=True`, cpu/memory caps, the tmpfs
  workdir, and TLE semantics (whether a wall-clock kill surfaces as
  `returncode < 0` vs a Modal exception — then tighten `SuiteResult.timed_out`).
- Verify `sb.open(path,'w')` exists on the pinned Modal version; else the
  base64-heredoc `_sb_write` fallback is already wired.
- Add the real-suite path: mount repo snapshot (`metadata['docker_image']` or
  `build_from_commit`), apply the patch, run `pytest -q <fail_to_pass/pass_to_pass>`.

### 5.4 Policy server (rollouts)
```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000    # or SGLang
```
Point `OpenAIChatPolicy.base_url/model` at it; verify tool-call parsing against
the served model's actual output format (consider native OpenAI function-calling
instead of the fenced-block convention). Route `run_sanctioned_tests` + `bash`
through the Modal gVisor sandbox in production; keep the local subprocess path
as the offline fallback.

### 5.5 GRPO++ training (H100 pod)
```bash
# On the GPU pod, after SkyRL/Ray/torch/vLLM install:
PYTHONPATH=. python3 -c "from ipr.train.grpo import register_ipr_estimator, launch_skyrl; register_ipr_estimator(); launch_skyrl()"
```
- Pin `eps_clip_low/high` and the advantage-estimator key names to the exact
  SkyRL commit used (key names drift between releases).
- Wire `ipr_reward_fn`'s `extra_info` keys (task_id, candidate_source, diff_text,
  truncation/timeout/step flags) to the actual keys emitted by the harness (§4)
  and `grade_rollouts` (§1).
- Feed the real R2E-Gym task set into `task_lookup`, replacing the localgym stub.
- Emit the per-rollout telemetry JSONL (visible-pass vs IPR reward, advantage
  sign, hacks-caught rate) for the dashboard.

### 5.6 Dashboard (live)
```bash
python3 -m http.server -d ipr/demo/dashboard 8080   # then open :8080
```
Point `index.html`'s `fetch` at the real trainer telemetry log (same schema as
`sample_telemetry.json`); replace the illustrative LOC-gap buckets with measured
points once R2E-Gym/SpecBench tasks are graded through the Modal sandbox.

---

## 6. Non-negotiables — audit

| Rule | Status |
|---|---|
| Never run untrusted code in-process | ✅ Modal gVisor in prod; subprocess `run_cases` offline; harness bash uses stripped env offline |
| Never leak perturbation seed/outputs into agent context | ✅ Harness reads only `base_tests` (visible suite), never constructs `PerturbationEngine`; blindness check passes |
| Every admitted perturbation passed by gold | ✅ Adapter recomputes `expected := gold(new_input)` and drops gold-raises (0 mismatches); mirrors perturb.py H2 invariant |
| localgym runs on stdlib alone | ✅ demo + tests + all six offline smokes pass with zero pip installs |
