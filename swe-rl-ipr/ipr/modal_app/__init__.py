"""The Modal application layer for IPR.

Everything that must execute *untrusted* agent code — candidate patches, real
pytest suites, perturbed suites — runs here, inside a Modal gVisor Sandbox with
no network, a tmpfs workdir, and a wall-clock + CPU timeout. The core reward
pipeline (``ipr.reward.grade``) is served identically whether the executor is a
Modal sandbox (production) or the local subprocess runner (offline CI).

Public surface:
    run_suite_in_sandbox  -> run one TestCase suite in isolation, get a SuiteResult
    grade_rollouts        -> fan original + K perturbed suites across many sandboxes
    SuiteResult           -> the per-suite execution outcome
    RolloutGrade          -> the graded outcome of one candidate (mirrors GradeResult)
    modal_available       -> True iff the modal package + credentials are importable

Import is always safe: if the ``modal`` package is absent this module imports
cleanly and every entry point transparently uses the local subprocess runner so
``ipr/localgym`` still grades offline.
"""

from .sandbox import (
    RolloutGrade,
    SuiteResult,
    grade_rollouts,
    modal_available,
    run_suite_in_sandbox,
)

__all__ = [
    "run_suite_in_sandbox",
    "grade_rollouts",
    "SuiteResult",
    "RolloutGrade",
    "modal_available",
]
