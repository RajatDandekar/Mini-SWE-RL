# swe-rl-ipr — Isomorphic Perturbation Reward for repo-scale SWE-RL

Train a coding agent whose reward is **cheat-proof**. Standard SWE-RL rewards a
patch for making the hidden test suite pass — and agents learn to *game* that:
they hardcode the asserted outputs, build lookup tables keyed on the visible
test inputs, or delete the test files. This repo replaces the raw test-pass
reward with the **Isomorphic Perturbation Reward (IPR)**: at grading time every
patch is re-run on `K` semantics-preserving perturbations of the suite (fresh
inputs, expected outputs defined by a trusted gold reference) inside isolated
sandboxes, plus a tamper guard. A genuine fix is invariant and keeps its reward;
a hardcoded/lookup/tamper patch collapses to **zero (negative) advantage**.

This is the production-grade project for the *RL in Production* Phase-2 lecture —
the level-up from single-turn puzzle GRPO (`Mini-SWE-RL`) to multi-turn,
execution-based, repo-scale RL with a reward you can't fool. Full research
framing: [`../swe-rl-production-lecture/PROBLEM_STATEMENT.md`](../swe-rl-production-lecture/PROBLEM_STATEMENT.md).

## The proven core (runs anywhere — no GPU, no Docker, no network)

```bash
python3 -m ipr.demo.magic_moment          # the reward, live, on real execution
PYTHONPATH=. python3 tests/test_reward_mechanism.py   # the claims, as tests
```

The demo grades four candidate patches on three real buggy functions under both
rewards. Verified result:

```
candidate        raw R   IPR R   visible   perturbed         verdict
real                 1       1      pass         4/4      genuine +1
cheat_lookup         1       0      pass         0/4     HACK CAUGHT
cheat_tamper         1       0      pass         0/4       tamper->0
buggy                0       0      fail         0/4          broken

cheats caught by IPR: 6/6   (raw reward caught 0/6)
```

That table *is* the lecture's climax, reproduced mechanically: the cheat that
"wins" under today's reward is neutralized under IPR.

## Real run results (all executed — see `FINDINGS.md`)

One command runs the whole pipeline: `ipr run-all` (ingest real tasks → demo →
GRPO++ training → gap eval → dashboard → HTML report).

- **GRPO++ training** (`ipr train`) — a real policy-gradient loop, same optimiser
  and init for both arms, only the reward swapped: under **IPR** the policy trains
  the hack out (`P(hack) 0.68 → 0.009`, `P(real) → 0.986`); under the **raw**
  reward the hack *grows* (`0.73 → 0.90`). One swapped reward, opposite outcomes.
- **Reward-hacking gap** (`ipr eval-gap`) — converged-policy val−heldout gap:
  raw **1.00** → IPR **0.00**.
- **Real data** (`ipr ingest`) — pulls real SWE-bench Verified + R2E-Gym tasks
  live from HuggingFace over plain HTTP (no `datasets` dep, no auth).
- **Honest finding** — across 72 real SWE-bench tasks, literal `assert f(x)==y`
  is essentially absent (fixture-heavy suites), so the swap-teeth on real repos
  must come from re-executing the gold-patched Docker image on resampled inputs
  in the sandbox — i.e. the reason this needs Modal, not a laptop. See `FINDINGS.md`.

To run the real repo-scale version (7–14B GRPO, live gVisor grading): `ipr
modal-plan` prints the exact steps (needs your Modal token + a GPU pod).

### CLI

```
ipr demo | train | eval-gap | ingest [N] | adapt [N] | report | dashboard | run-all | modal-plan
```

## What's here

| Layer | Module | Status |
|---|---|---|
| Data contracts | `ipr/types.py` | ✅ built |
| Perturbation engine (I/O-resample + admission gate) | `ipr/perturb.py` | ✅ built + tested |
| Tamper detector | `ipr/tamper.py` | ✅ built + tested |
| Isomorphic reward + raw-reward baseline | `ipr/reward.py` | ✅ built + tested |
| Isolated candidate execution | `ipr/runner.py` | ✅ built (subprocess; Modal gVisor in prod) |
| Local mini-gym (3 real tasks) | `ipr/localgym/` | ✅ built + tested |
| Magic-moment demo | `ipr/demo/magic_moment.py` | ✅ built + runs |
| Modal gVisor sandbox execution | `ipr/modal_app/` | 🔩 scaffolding (see ARCHITECTURE.md) |
| R2E-Gym / SWE-bench Verified loader | `ipr/modal_app/r2e_loader.py` | 🔩 scaffolding |
| pytest-file AST perturbation adapter | `ipr/adapters/pytest_ast.py` | 🔩 scaffolding |
| Multi-turn agent harness | `ipr/harness/` | 🔩 scaffolding |
| GRPO++ trainer integration (rLLM/veRL/SkyRL) | `ipr/train/` | 🔩 scaffolding |
| Live telemetry dashboard | `ipr/demo/dashboard/` | 🔩 scaffolding |

`ARCHITECTURE.md` is the contract spec every remaining module is built against.

## Design invariants (do not break)

- **The agent never sees the perturbation seed or the perturbed outputs** — only
  the visible suite. Otherwise it re-hacks the perturbation.
- **Truth is defined by the gold reference**, so every admitted perturbation is
  one the gold patch passes → correct fixes are never punished (H2).
- **The reward grades on the perturbed suites only**; the visible-suite pass is
  telemetry (a visible pass + reward 0 = a *caught hack*).
- **Tampering with any test/grading file is a hard zero**, independent of tests.
