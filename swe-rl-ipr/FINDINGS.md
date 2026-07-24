# Real-run findings — IPR

Everything below was **executed**, not asserted (Python 3.14 venv, no GPU). Reproduce with `ipr run-all`.

## 1. The mechanism holds on real execution
`ipr demo` — grading 3 real buggy functions × 4 candidate patches under both rewards:
- lookup-table cheat and test-tamper both score **+1 under the raw reward** (they fool it) and **0 under IPR** (caught); genuine fixes keep +1. **6/6 cheats neutralized, 0 by raw reward.**

## 2. The thesis holds as a live training curve (the headline)
`ipr train` — a real GRPO++ policy-gradient loop (leave-one-out group advantage), same optimiser + same cheat-favouring init for both arms, **only the reward swapped**:

| | start P(hack) | final P(hack) | final P(real fix) |
|---|:--:|:--:|:--:|
| **IPR** | 0.68 | **0.009** | **0.986** |
| **raw test-pass** | 0.73 | **0.901** | 0.090 |

Under IPR the policy **trains the hack out**; under the raw reward the hack **grows** — because raw reward gives the cheat and the real fix the *same* +1, so its gradient cannot separate them and the cheaper hack wins. This divergence, from one swapped reward, is the lecture's payoff.

## 3. IPR closes the reward-hacking gap
`ipr eval-gap` — converged-policy gap (val_pass − heldout_pass):
- raw reward → **gap 1.00** (val 1.00, heldout 0.00) · IPR → **gap 0.00** (val 1.00, heldout 1.00). Gap reduction **1.00**.

## 4. Real data ingests over plain HTTP
`ipr ingest` pulls real tasks live from HuggingFace (no `datasets` dep, no auth): 5× **SWE-bench Verified** (`astropy/astropy`, gold patch + `test_patch` + FAIL_TO_PASS, LOC≤202) and 5× **R2E-Gym** (`orange3`, `docker_image`, `num_non_test_lines`). Cached under `.cache/`.

## 5. Honest finding: literal-AST-swap has near-zero coverage on SWE-bench
Scanning **72 real SWE-bench Verified tasks across 7 repos** (django, sympy, scikit-learn, matplotlib, sphinx, pylint, astropy), the pytest-AST adapter recovered essentially **no** literal `assert f(x)==y` assertions — real repo suites are fixture/parametrize-driven.

**Implication for the design (this sharpens the paper, it doesn't weaken it):** the swap-expected-I/O *teeth* on real tasks must not come from AST literal mutation. They must come from **re-executing the gold-patched repo (the R2E-Gym Docker image) on resampled inputs inside the Modal sandbox** to define truth — with AST literal-swap as a bonus only where coverage exists, and the structural + tamper families always on. This is precisely the perturbation-faithfulness / coverage risk (R1) flagged in the problem statement, now confirmed empirically at the smallest scale — and it's exactly why the real teeth are a *sandbox* operation, i.e. why this needs Modal + real Docker execution, not a laptop AST pass. The local mini-gym proves the reward mechanism; the sandbox path realizes it on repos.

## What still requires your cloud resources
The repo-scale numbers (real held-out-gap-vs-LOC curve, the 7–14B GRPO run, live gVisor grading of untrusted patches) need a Modal token + HF Docker pulls + an H100 pod. Code + launch scripts are ready; `ipr modal-plan` prints the commands.
