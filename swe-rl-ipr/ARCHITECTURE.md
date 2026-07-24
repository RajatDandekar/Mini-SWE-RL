# swe-rl-ipr — architecture & contract spec

The verified core (`ipr/types.py`, `perturb.py`, `tamper.py`, `reward.py`,
`runner.py`, `localgym/`) is fixed. Every remaining module is built **against
the contracts below** and must not change the core's public surface
(`ipr/__init__.py`). Modules that touch untrusted agent code MUST run it in a
Modal gVisor sandbox, never in-process.

## Data flow (production)

```
R2E-Gym task ──► agent harness (multi-turn, in a sandbox) ──► patch + diff
      │                                                          │
      ▼                                                          ▼
 pytest suite ── AST adapter ──► TestCase[] ──► PerturbationEngine ──► K suites
                                                                       │
   diff ──► detect_tamper ─────────────────────────────────────────┐  │
                                                                    ▼  ▼
                                              reward.grade(...) ──► scalar + telemetry
                                                                    │
                                                                    ▼
                                              GRPO++ advantage (group-relative)
```

## Contracts (from `ipr/types.py`)

- `Task(task_id, module_name, entry_func, buggy_source, gold_source,
  input_sampler, base_tests, metadata)` — one repair task.
- `TestCase(func_name, args, kwargs, expected)` — one I/O assertion.
- `GradeResult(reward, passed_original, passed_perturbed, tampered,
  hack_caught, ...)` — output of grading one patch.
- `RewardConfig(k_perturbations, n_inputs_per_perturbation, base_seed,
  require_original_pass, timeout_s, tamper_zeroes_reward)`.
- `grade(task, candidate_source, diff_text, config) -> GradeResult` — IPR.
- `raw_test_pass_reward(task, candidate_source, config) -> GradeResult` — baseline.

## Modules to build (each owns disjoint files; build to spec)

### 1. `ipr/modal_app/sandbox.py` — isolated execution on Modal
Replace `runner.run_cases`' subprocess with a `modal.Sandbox` (gVisor) that runs
a task's real pytest suite with **no network, read-only base image, tmpfs
workdir, wall-clock + CPU timeout**. Expose `run_suite_in_sandbox(image, repo,
patch, test_selection, timeout) -> SuiteResult` and a batched
`grade_rollouts(...)` that fans out original + K perturbed suites across hundreds
of sandboxes. Must degrade to the local subprocess runner when Modal is absent
(so `localgym` still runs offline). Research the current Modal Sandbox API.

### 2. `ipr/modal_app/r2e_loader.py` — task ingestion
Load R2E-Gym (and SWE-bench Verified for transfer) from HuggingFace into `Task`
objects: repo snapshot + Docker image ref + Fail2Pass/Pass2Pass selection + NL
issue + gold patch. For perturbation, extract per-test input generators where
feasible (property-style) and otherwise fall back to the structural family.
Include a `SpecBench` loader that keeps the LOC bucket for the horizon-invariance
metric. Research the actual dataset schemas/field names.

### 3. `ipr/adapters/pytest_ast.py` — real-suite perturbation
Parse a pytest file's AST, locate literal-I/O assertions, and emit the two
perturbation families for real suites: **swap-expected-I/O** (the teeth — new
input, gold-recomputed expected) with the **gold-patch admission gate** (drop any
perturbation the gold patch fails), plus structural (relocate/rename the test
file, permute fixture identifiers, shuffle order). Output plugs into
`PerturbationEngine`/`reward.grade`. Honestly report per-task I/O-swap coverage.

### 4. `ipr/harness/` — the multi-turn agent
A `SWEAgent` that operates inside a sandboxed repo with tools
`{bash, search, open, edit, run_sanctioned_tests, submit}`, H≈50–100 turns,
producing a final patch + diff. Model calls go through vLLM/SGLang (OpenAI-style
endpoint). The agent must be blind to the perturbation seed and perturbed
outputs. Keep the tool interface small and typed.

### 5. `ipr/train/` — GRPO++ integration
Wire `reward.grade` as the reward into a GRPO++ loop (DeepSWE recipe: clip-high,
no-KL, length-normalized, leave-one-out group baseline, compact filtering) on top
of rLLM / veRL / SkyRL. Group-relative advantage
`A_i = (R_i - mean_G R) / std_G R`. Provide `train/config.yaml` (7–14B policy,
H100 pod, async rollout dispatcher) and a CPU-only `smoke_train.py` that closes
the loop on `localgym` with a tiny/stub policy to prove wiring. The single
independent variable across baselines is the **reward** (`grade` vs
`raw_test_pass_reward` vs trajectory-monitoring) — keep everything else equal.

### 6. `ipr/demo/dashboard/` — live telemetry
A single-file dashboard rendering the "magic moment": per-rollout visible-pass vs
IPR reward, the advantage sign-flip for a lookup rollout, the running
**hacks-caught** rate, and the headline **reward-hacking gap vs task LOC** curve
(flat under IPR, ~27pp/10× under raw). Feeds from the trainer's telemetry log.

## Non-negotiables
- Never run untrusted candidate/agent code in-process — sandbox it.
- Never leak the perturbation seed/outputs into agent context.
- Every perturbation admitted into the reward must be passed by the gold patch.
- Keep `localgym` runnable with the standard library alone (offline CI path).
