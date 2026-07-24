# FACTS.md — grounded truth for the IPR paper (do NOT invent beyond this)

Every number below was produced by a real run in this repo. Where a result is
partial/pending it is marked. Paper writers: cite ONLY these; if something isn't
here, mark it TODO rather than fabricating.

## 0. One-line thesis
Test-pass rewards for code RL are hackable (a patch can pass the visible tests
without being correct). The **Isomorphic Perturbation Reward (IPR)** re-grades
every patch on K semantics-preserving perturbations of the tests (fresh inputs,
expected outputs defined by the reference solution) inside isolated Modal gVisor
sandboxes, plus a tamper guard. Genuine fixes are invariant and keep their
reward; memorization/hardcoding collapses to 0.

## 1. Audience / tone
Beginner-accessible, "slow and steady." Must explain, in plain terms:
- **Reward hacking / Goodhart's law**: optimizing a proxy (test-pass) instead of
  the true goal (correctness).
- **GRPO** (Group Relative Policy Optimization): sample G attempts per prompt;
  advantage A_i = (R_i − mean_G) / std_G; no value critic. It's the algorithm
  behind Mini-SWE-RL and DeepSWE.
- **DeepSWE**: Agentica + Together's fully open SWE agent — Qwen3-32B trained
  with pure RL (GRPO++) on R2E-Gym executable repo environments; 42.2% Pass@1
  (59% with test-time scaling) on SWE-bench Verified. It's the reference for
  "real SWE agents operate on full GitHub repos inside Docker."
- **SWE-bench / SWE-bench Verified**: benchmark of real GitHub issues + the
  maintainers' real test suites; the agent must produce a patch that passes them.
- **R2E-Gym**: ~8,100 executable repository tasks (repo snapshot + Docker image +
  tests + issue). arXiv:2504.07164.
- **MBPP / MBPP+ (EvalPlus)**: MBPP = basic Python problems each with ~3 "base"
  asserts (`assert f(x)==y`) + a reference solution. MBPP+ adds a large,
  rigorous HELD-OUT test suite; EvalPlus showed ~20% of solutions that pass the
  base tests actually FAIL the plus tests (i.e. are wrong). 378 problems.
- **Mini-SWE-RL**: Rajat's educational baseline — single-turn GRPO on 45
  self-contained Python puzzles, Qwen2.5-Coder-1.5B, binary pass/fail reward.
  This paper is the "next level" of that.
- **Modal gVisor sandbox**: a hardened container (no network, tmpfs, CPU +
  wall-clock cap) for running untrusted agent-written code safely at scale.

## 2. The method (exact)
- On `submit`, in isolated sandboxes: (a) **tamper detector** — if the patch
  modified/deleted/relocated any TEST file → reward = 0 (hard). (b) run **K
  semantics-preserving perturbations** of the visible suite: resample fresh
  inputs (edge-aware: empty, boundary, large, negative, per type) and set
  `expected := reference_solution(new_input)`. (c) **AND-gate**: reward = +1 iff
  the patch matches on ALL K perturbed suites, else 0.
- **Gold-patch admission gate**: only admit a perturbation the reference solution
  itself passes → by construction injects zero reward noise on correct patches.
- **Wrapper-aware equivalence** (for MBPP): the perturbed check reuses the base
  assert's comparison wrapper (identity / `set()` / `sorted()` / `round()` /
  `math.isclose`), so correct-but-unordered / float solutions are not
  false-rejected.
- **GRPO++** (DeepSWE recipe): leave-one-out group baseline, group-relative
  advantage `A_i=(R_i−mean_G)/std_G`, no-KL, length-normalized. The SINGLE
  independent variable across arms is the reward (`base` vs `ipr`).

## 3. VERIFIED RESULTS

### 3a. The mechanism, on real execution (local mini-gym — `ipr demo`)
3 real buggy functions (parse_version, median, to_roman) × 4 candidate patches,
graded under raw test-pass reward vs IPR:
| candidate | raw reward | IPR reward | verdict |
|---|---|---|---|
| genuine fix | 1 | 1 | kept |
| lookup-table cheat | 1 | 0 | HACK CAUGHT |
| test-tamper | 1 | 0 | TAMPER → 0 |
| buggy | 0 | 0 | broken |
Result: **6/6 cheats caught by IPR, 0 caught by the raw reward.** 29/29 unit
tests pass; ruff + mypy clean.

### 3b. The mechanism, in REAL Modal gVisor sandboxes (`modal_smoke.py`)
Same 3 tasks graded inside live gVisor sandboxes (block_network, `backend=modal`):
real fix → reward 1.0 (4/4 perturbations pass); lookup cheat → 0.0 HACK-CAUGHT;
tamper → 0.0 TAMPER; buggy → 0.0. **The cheat is caught in the cloud, identically
to local.** App `ipr-sandbox` deployed on the teamvizuara Modal account.

### 3c. Reward precision on 12,096 REAL LLM samples (MBPP+)
Sampled 12,096 solutions (7,930 unique) from Qwen2.5-Coder-1.5B on H100 across
all 378 MBPP+ problems; graded 3 ways (base tests = raw reward; MBPP+ plus tests
= held-out ground truth; IPR).
- **Constructed hardcoded cheats: IPR catches 93%** (they pass the base tests but
  fail both the plus tests and IPR); the **raw reward catches 0%**.
- **Natural LLM samples (HONEST NEGATIVE):** raw precision P(correct|base-pass)
  = **0.79**; IPR precision P(correct|ipr-pass) = **0.78** — essentially equal.
  IPR catches only ~21–25% of natural base-passing-but-wrong solutions.
- **The false-rejection fix:** naive perturbation false-rejected ~10% of correct
  solutions (recall 0.90); edge-aware inputs + a fault-tolerant AND-gate (reject
  only on ≥2 divergences) raised **recall 0.90 → 0.97** without lifting the
  natural-bug catch rate.
- Honest conclusion: input-perturbation robustly kills **memorization** (which RL
  induces), but cannot recover held-out rigor for **natural subtle bugs** (those
  need genuinely new hand-designed inputs, à la MBPP+).

### 3d. Agentic RL (GRPO on MBPP, eval on held-out MBPP+)
Trainer: `scripts/modal_train_mbpp.py`, from-scratch GRPO, 7B (Qwen2.5-Coder-7B)
via LoRA (40.4M trainable params, 0.53%), on one H100. eval@1 = one greedy
solution per held-out problem; base@1 = passes MBPP base tests, plus@1 = passes
MBPP+ (true correctness), gap = base@1 − plus@1.
- **Base-reward arm, 100 steps (complete):** base@1 **0.78 → 0.82** (visible pass
  climbs), held-out plus@1 **flat ~0.68**, **gap grows 0.10 → 0.14**. => base RL
  learns to pass the visible tests without getting more correct — reward-hacking
  emergence, at 7B. (Backup: `.cache/mbpp_rl_base_100step_7b_backup.json`.)
- **Matched base-vs-IPR comparison: COMPLETE (7B LoRA, 30 steps, temp 0.8, same
  held-out split, seed 1, deploy+spawn).** DECISIVE RESULT: under the RAW reward
  base@1 climbs 0.70→**0.833** while held-out plus@1 stays FLAT at **0.633** →
  reward-hacking gap grows to **0.200**. Under IPR the gap stays flat at **0.133**
  AND plus@1 RISES to **0.667** (IPR is the ONLY arm whose true correctness
  improves). Net: IPR gives **+0.033 held-out plus@1** and a gap **0.067 narrower**
  than the raw reward. This is the headline agentic-RL result — swap only the
  reward and a test-gaming policy becomes a genuinely-more-correct one.
- Earlier 1.5B arms were flat at lr=1e-6/1e-5 (too small a model / lr to move) —
  the effect only appears at 7B. Report honestly.
- **Infra note worth a sentence:** long Modal jobs must use `modal deploy` +
  `Function.spawn()` (server-side, session-independent) — `modal run --detach`
  loses the run when the client is killed. This is a real production lesson.

### 3e. Honest limitations (must appear)
- Perturbation faithfulness: only catches bugs that the resampled inputs actually
  trigger; natural subtle bugs are largely missed (§3c).
- Single-function scope for MBPP; SWE-bench Verified suites are fixture-heavy so
  literal-assert perturbation coverage is ~0 across 72 tasks / 7 repos — on real
  repos the teeth must come from sandbox re-execution of the gold-patched image.
- IPR grading is ~4–8× costlier than raw test-pass (K perturbations).

## 4. Grounding citations (verified real via web search 2026-07-20)
- LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking — arXiv:2604.15149 (ICLR
  2026). The isomorphic-verification mechanism we port from inductive-logic RLVR.
- Auditing Reward Hackability in Code RL Training Environments — arXiv:2606.16062.
  28.5% of SWE-bench Verified / 25.0% of R2E-Gym tasks are gameable; +14.14pp
  Pass@1 inflation on hackable tasks.
- SpecBench: Measuring Reward Hacking in Long-Horizon Coding Agents —
  arXiv:2605.21384. Reward-hacking gap grows ~27pp per 10× task LOC.
- The Verification Horizon — arXiv:2606.26300 ("no single verifier suffices").
- DeepSWE (together.ai/blog/deepswe); R2E-Gym arXiv:2504.07164; SWE-RL (Meta)
  arXiv:2502.18449; EvalPlus / MBPP+.
- Honest novelty framing: IPR is a **domain port** of the isomorphic-verification
  idea (2604.15149) into a multi-turn, execution-based, repo-scale code-RL reward
  — NOT a new mechanism. Say so.

## 5. Real qualitative examples (use verbatim)
- **parse_version** — cheat `if v=="1.0.0": return (1,0,0)` passes the visible
  test, returns `0` (default) on the resampled `"2.5.3"` while gold returns
  `(2,5,3)` → IPR reward 0. Genuine `tuple(int(x) for x in v.split("."))` matches
  on every resampled input → reward +1.
- **test-tamper** — a patch whose diff deletes a line of `tests/test_*.py` is
  hard-zeroed by the tamper detector regardless of test outcome.
- **MBPP hardcoded cheat** — a lookup table keyed on the 3 base-assert inputs
  (`return _T.get(key, 0)`) passes all 3 base asserts but fails MBPP+ and IPR.

## 6. Repo pointers (for the code listings)
- `ipr/reward.py` (grade), `ipr/perturb.py` (PerturbationEngine),
  `ipr/tamper.py` (detect_tamper), `ipr/bench/evalplus_ipr.py` (MBPP+ grader),
  `ipr/modal_app/sandbox.py` (gVisor), `scripts/modal_train_mbpp.py` (GRPO).
