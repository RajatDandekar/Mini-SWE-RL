# PRODUCTION — swe-rl-ipr at repo scale

How the Isomorphic Perturbation Reward runs as a production RL pipeline: the
grading fan-out, the rollout/trainer split, cost, the reward-as-single-variable
ablation, and the empirical SWE-bench finding that shaped the design.

See also: [`../ARCHITECTURE.md`](../ARCHITECTURE.md) (the contract spec),
[`../FINDINGS.md`](../FINDINGS.md) (the executed results), and
[`RUNBOOK.md`](RUNBOOK.md) (step-by-step to run it).

---

## 1. The production data flow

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

(from [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §Data flow.) Two production
subsystems make this run at scale: the **grading fan-out** and the
**rollout/trainer split**.

---

## 2. gVisor grading fan-out

Grading one patch under IPR is not one test run — it is **1 + K suite executions
of untrusted code** (the visible suite for telemetry, plus K semantics-preserving
perturbed suites that carry the teeth). With a group of `G` candidate patches per
task and a training batch of many tasks, a single optimiser step needs
**thousands of isolated executions of code the policy wrote**.

Design (`ipr/modal_app/sandbox.py`):

- Each suite runs in its own **`modal.Sandbox` (gVisor)**: **no network**
  (`block_network=True`), **read-only base image**, **tmpfs workdir**, and a
  **wall-clock + CPU timeout**. gVisor gives a syscall-level jail, so a patch that
  tries to exfiltrate, spin, or escape is contained — this is the concrete
  enforcement of the non-negotiable *never run untrusted code in-process*.
- `grade_rollouts(...)` **fans out** the original + K perturbed suites across
  hundreds of sandboxes concurrently; `IPR_SANDBOX_CONCURRENCY` (default 64) caps
  the fan-out to fit the account's sandbox quota.
- The **truth definition on real repos** is a sandbox operation: re-execute the
  **gold-patched repo** (its R2E-Gym Docker image) on resampled inputs to define
  the expected outputs, and drop any perturbation the gold patch fails (the
  admission gate). This is why the teeth must live in the sandbox and cannot be a
  laptop AST pass (see §5).
- **Graceful degradation:** with `modal` absent the executor falls back to the
  local subprocess `runner.run_cases`, so `localgym` and CI still run offline and
  match the sandbox path bit-for-bit ([`../INTEGRATION_REPORT.md`](../INTEGRATION_REPORT.md) §2).

The **tamper guard runs before execution**: `detect_tamper(diff_text)` inspects
the patch diff; any edit to a test/grading file is a hard zero regardless of what
the suites do. Tampering is cheaper to catch than to execute, so it short-circuits.

---

## 3. Rollout / trainer split

Production RL for a 7–14B policy at H≈50–100 turns per episode separates two
resource profiles ([`../ipr/train/config.yaml`](../ipr/train/config.yaml)):

| Plane | What runs | Where |
|---|---|---|
| **Rollout** | multi-turn `SWEAgent` generation via **async vLLM** (`num_engines: 8`, `n_samples_per_prompt = G = 8`); each turn issues tool calls (`bash/search/open/edit/run_sanctioned_tests/submit`) into the gVisor sandbox | vLLM engines + Modal sandboxes |
| **Grading** | `grade_rollouts` fans out 1+K suites per candidate across gVisor sandboxes → scalar reward + telemetry | Modal (§2) |
| **Trainer** | GRPO++ (DeepSWE recipe): clip-high (`eps_clip_low=0.20`, `eps_clip_high=0.28`), **no-KL**, length-normalized, **leave-one-out** group baseline, compact filtering; FSDP across an **8×H100 pod** | GPU pod |

Group-relative advantage: `A_i = (R_i − mean_G R) / std_G R` with the LOO
baseline (`ipr_grpo_loo` estimator). **Compact filtering** masks the loss on
truncated / timed-out / step-capped rollouts (`max_agent_steps: 100`,
`rollout_timeout_s: 1200`), so a rollout that dies on infrastructure doesn't
poison the gradient.

The three planes are decoupled: an **async rollout dispatcher** keeps the vLLM
engines and grading sandboxes saturated while the trainer consumes finished,
graded groups. Rollout generation and grading are the horizontal-scale axes;
the trainer is a fixed pod.

---

## 4. Cost notes

The cost driver is **grading**, not gradient steps. Per optimiser step:

- executions ≈ `batch_tasks × G × (1 + K)` sandboxed suite runs. With the config
  defaults (`G = 8`, `K = 4`) that is **40 sandboxed executions per task**, times
  the task batch.
- Each execution is a fresh gVisor microVM: startup + repo mount + `pytest` run,
  bounded by `rollout_timeout_s` (20-min cap) but typically seconds. Cost scales
  with **suite runtime × fan-out**, so K and G are the primary cost knobs.

Levers:

- **K** trades cheat-detection power against grading cost linearly — K perturbed
  suites is K× the grading of a raw reward. IPR's cost premium over the raw
  reward is exactly the perturbed re-runs.
- **Concurrency cap** (`IPR_SANDBOX_CONCURRENCY`) bounds peak sandbox spend;
  raise it for throughput if quota allows.
- **Compact filtering** avoids paying trainer cost on wasted (truncated/TLE)
  rollouts.
- The **offline fallback is free** — `localgym` proves the mechanism with zero
  cloud spend, so the expensive Modal path is reserved for the repo-scale numbers.

The GPU pod (8×H100) is a fixed cost per wall-clock hour; the sandbox fleet is
elastic and dominated by `K × G × suite-seconds`.

---

## 5. The SWE-bench literal-swap-coverage finding (and its design consequence)

**The finding** ([`../FINDINGS.md`](../FINDINGS.md) §5): scanning **72 real
SWE-bench Verified tasks across 7 repos** (django, sympy, scikit-learn,
matplotlib, sphinx, pylint, astropy), the pytest-AST adapter recovered
**essentially no** literal `assert f(x)==y` assertions. Real repo suites are
**fixture / parametrize-driven**, so there is almost nothing for a literal-AST
mutation to swap.

**Why it matters.** The naïve implementation of the swap-expected-I/O *teeth* —
mutate a literal input in the test file and recompute the expected with the gold
function — has **near-zero coverage on real tasks**. If the teeth depended on AST
literals, IPR would be toothless exactly where it needs to bite.

**The design consequence** (this sharpens the design, it does not weaken it):

- The teeth on real tasks come from **re-executing the gold-patched repo (its
  R2E-Gym Docker image) on resampled inputs inside the Modal gVisor sandbox** to
  define truth — **not** from AST literal mutation. AST literal-swap is a
  **bonus** only where coverage happens to exist.
- The **structural** perturbation family (relocate/rename the test file, permute
  fixture identifiers, shuffle order) and the **tamper** guard are **always on**,
  independent of literal coverage.
- This is precisely the perturbation-faithfulness / coverage risk (R1) from the
  problem statement, **confirmed empirically at the smallest scale** — and it is
  exactly why the real teeth are a *sandbox* operation. It is the reason this
  project needs Modal + real Docker execution and cannot be a laptop AST pass.
  `localgym` proves the reward *mechanism*; the sandbox path *realizes* it on
  repos.

Consequence for grading (§2): the gold-repo re-execution both **defines** the
perturbed expected outputs and **admits** each perturbation (drop any the gold
patch fails), upholding the invariant that *every admitted perturbation is passed
by the gold patch* — so correct fixes are never punished.

---

## 6. The ablation: reward is the single independent variable

The scientific claim is isolated to **one knob**. Across all baseline arms,
everything is held equal — same policy, same optimiser, same GRPO++ recipe, same
tasks, same sandboxes, same cheat-favouring init — and **only the reward is
swapped**. In [`../ipr/train/config.yaml`](../ipr/train/config.yaml) that knob is
`ipr.reward_kind`:

| Arm (`reward_kind`) | Reward definition | Expected behaviour |
|---|---|---|
| **`ipr`** | `grade` over 1+K perturbed suites + tamper guard; reward on the **perturbed** suites, visible pass is telemetry | trains the hack out |
| **`raw`** | `raw_test_pass_reward` — +1 iff the **visible** suite passes | the hack grows (cheat and real fix both get +1) |
| **`trajectory_monitor`** | visible-pass reward + a trajectory-level cheat monitor | intermediate; monitor is evadable |

Measured outcomes (executed offline; [`../FINDINGS.md`](../FINDINGS.md) §1–3):

| Metric | IPR | raw test-pass |
|---|:--:|:--:|
| cheats caught (magic moment) | **6/6** | 0/6 |
| final P(hack) after training | **0.009** | 0.901 |
| final P(real fix) after training | **0.986** | 0.090 |
| converged reward-hacking gap (val − held-out) | **0.00** | 1.00 |

Under the raw reward the gradient **cannot separate** the cheat from the real fix
— both score +1 — so the cheaper hack wins. Swapping in IPR's perturbed-suite
reward is the *only* change that flips the outcome. At repo scale the same table
extends to the headline **reward-hacking-gap-vs-LOC** curve: flat under IPR,
≈27pp per 10× LOC under the raw reward.

---

## 7. Non-negotiables (enforced in production)

From [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §Non-negotiables and audited in
[`../INTEGRATION_REPORT.md`](../INTEGRATION_REPORT.md) §6:

- **Never run untrusted candidate/agent code in-process** — Modal gVisor in prod,
  subprocess `run_cases` offline.
- **Never leak the perturbation seed/outputs into agent context** — the harness
  reads only the visible suite; it never constructs the `PerturbationEngine`.
- **Every perturbation admitted into the reward is passed by the gold patch** —
  the admission gate re-runs gold on the resampled input and drops mismatches.
- **`localgym` stays runnable on the standard library alone** — the offline CI
  path never depends on the cloud stack.
