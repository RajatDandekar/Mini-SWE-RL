"""The perturbation engine — the core intellectual property of IPR.

Given a task, it produces K *semantics-preserving* perturbations of the visible
test suite. A genuine fix is invariant to every perturbation; a hardcoded /
lookup-table patch passes the original suite but fails the perturbations.

Two families of perturbation:

1. I/O-RESAMPLE (the teeth).  Draw fresh inputs from the task's input sampler
   and recompute the *expected* output by running the trusted gold reference.
   This is the only perturbation with real anti-hardcoding power, and it comes
   with the admission gate for free: the expected value is *defined* by the gold
   patch, so the gold patch passes by construction (H2 / no reward noise).

2. STRUCTURAL (defense-in-depth).  Order-shuffle here; file relocation and
   fixture renaming live in the pytest-file adapter used on real R2E-Gym tasks
   (``ipr/adapters/pytest_ast.py``). These defend against path/name-based hacks
   and complement, but do not replace, the I/O teeth.
"""

from __future__ import annotations

import random

from .runner import _ORACLE_ERROR, eval_oracle
from .types import Task, TestCase


class PerturbationEngine:
    def __init__(self, task: Task):
        self.task = task

    # -- family 1: I/O resample (admission-gated by construction) -------------
    def resample_suite(self, seed: int, n_inputs: int = 8) -> list[TestCase]:
        """One perturbed suite: fresh inputs, gold-defined expected outputs.

        Inputs whose gold output *differs from the original suite's coverage* are
        fine; inputs on which the gold reference raises are dropped (the
        admission gate) so a perturbation can never punish a correct patch for a
        case the reference itself cannot handle."""
        task = self.task
        sampled = task.input_sampler(seed)[:n_inputs]
        outputs = eval_oracle(task.gold_source, task.entry_func, sampled)

        cases: list[TestCase] = []
        for (args, kwargs), expected in zip(sampled, outputs):
            if expected is _ORACLE_ERROR:
                continue  # admission gate: gold could not define truth here
            cases.append(
                TestCase(
                    func_name=task.entry_func,
                    args=tuple(args),
                    kwargs=dict(kwargs),
                    expected=expected,
                )
            )

        # structural perturbation: deterministic order shuffle
        random.Random(seed ^ 0x5EED).shuffle(cases)
        return cases

    def perturbed_suites(
        self, k: int, base_seed: int = 0, n_inputs: int = 8
    ) -> list[list[TestCase]]:
        """K independent perturbed suites (one per perturbation)."""
        return [
            self.resample_suite(seed=base_seed + 1 + i, n_inputs=n_inputs)
            for i in range(k)
        ]

    # -- admission diagnostics -------------------------------------------------
    def gold_passes_all(self, suites: list[list[TestCase]]) -> bool:
        """Sanity invariant: the gold reference must pass every admitted case.

        True by construction of ``resample_suite`` (expected == gold(input));
        exposed so the trainer/data-build can assert it and fail loudly if a
        future non-oracle perturbation family violates it."""
        from .runner import load_callable

        gold = load_callable(self.task.gold_source, self.task.entry_func)
        for suite in suites:
            for tc in suite:
                try:
                    if gold(*tc.args, **tc.kwargs) != tc.expected:
                        return False
                except Exception:
                    return False
        return True
