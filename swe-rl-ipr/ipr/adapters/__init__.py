"""Real-suite adapters: turn a *pytest file* into IPR perturbations.

The local mini-gym hands the reward pre-built :class:`~ipr.types.TestCase`
objects with a synthetic ``input_sampler``.  Real R2E-Gym / SWE-bench tasks
instead ship a **pytest file** whose assertions are the ground truth.  This
package parses such a file's AST, recovers the literal I/O assertions, and emits
the same two perturbation families the engine uses on the gym:

* **swap-expected-I/O** (the teeth) — a *new* input with the *gold-recomputed*
  expected output, admission-gated so the gold patch always passes it; and
* **structural** — relocate/rename the test file, permute fixture identifiers,
  and shuffle assertion order.

Everything here is pure standard-library Python (``ast`` only), so it runs in
CI with no network, no GPU and no Modal.  The public surface:

    parse_pytest_source     -> list[ParsedAssertion]
    parsed_to_testcases     -> list[TestCase]  (plug straight into reward.grade)
    PytestAstAdapter        -> the full adapter (families + coverage)
    IOSwapResult / StructuralResult / AdapterReport  -> typed outputs
"""

from .pytest_ast import (
    AdapterReport,
    IOSwapResult,
    ParsedAssertion,
    PytestAstAdapter,
    StructuralResult,
    parse_pytest_source,
    parsed_to_testcases,
)

__all__ = [
    "AdapterReport",
    "IOSwapResult",
    "ParsedAssertion",
    "PytestAstAdapter",
    "StructuralResult",
    "parse_pytest_source",
    "parsed_to_testcases",
]
