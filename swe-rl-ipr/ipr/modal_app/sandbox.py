"""Modal gVisor Sandbox executor for untrusted candidate suites.

The core reward (`ipr.reward.grade`) grades a candidate patch by running its
visible suite and K perturbed suites in isolation. Locally that isolation is a
subprocess (`ipr.runner.run_cases`). In production it must be a Modal
``modal.Sandbox`` (gVisor) with **no network, a tmpfs workdir, and a wall-clock
+ CPU timeout**, because the candidate is agent-written code we do not trust to
run in-process or even on the host.

This module provides:

* ``run_suite_in_sandbox(...)`` — run one ``TestCase`` suite against a candidate
  module inside a single sandbox, returning a :class:`SuiteResult`.
* ``grade_rollouts(...)`` — the batched entry point GRPO calls: for each
  candidate rollout it fans the *original* suite + the *K perturbed* suites out
  across many sandboxes (up to hundreds concurrently), collects the pass/fail
  matrix, and folds it into a :class:`RolloutGrade` that mirrors
  :class:`ipr.types.GradeResult` (tamper guard included).

CRITICAL FALLBACK. If the ``modal`` package is not importable, or a sandbox
cannot be provisioned (no credentials / offline CI), every path degrades
transparently to :func:`ipr.runner.run_cases` — the *exact* subprocess isolation
the core already trusts — so ``ipr/localgym`` grades identically offline. The
reward numbers are byte-for-byte the same across backends; only the isolation
boundary changes.

The in-sandbox execution reuses the core's own driver contract: the candidate
source is written to ``cand.py`` and a tiny driver imports it, runs each
``(args, kwargs) == expected`` case, and exits non-zero on any failure — the
same protocol :func:`ipr.runner.run_cases` uses locally, so a "pass" means the
same thing in both backends.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from ..perturb import PerturbationEngine
from ..runner import run_cases
from ..tamper import detect_tamper
from ..types import GradeResult, RewardConfig, Task, TestCase

# --------------------------------------------------------------------------- #
# Optional Modal import. This module must import cleanly with modal ABSENT.
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - exercised only where modal is installed
    import modal as _modal  # type: ignore

    _MODAL_IMPORT_OK = True
except Exception:  # ImportError, or a broken install
    _modal = None  # type: ignore
    _MODAL_IMPORT_OK = False


# Env switch: force the local backend even when modal is installed (CI, tests).
_FORCE_LOCAL = os.environ.get("IPR_SANDBOX_BACKEND", "").lower() == "local"

# App / image identifiers (only touched when the modal backend actually runs).
_APP_NAME = os.environ.get("IPR_MODAL_APP", "ipr-sandbox")
_PY_TAG = os.environ.get("IPR_MODAL_PYTHON", "3.11")

# Defaults for the sandbox resource envelope. Small: a suite is CPU-light and
# short; the point is isolation, not horsepower.
_DEFAULT_CPU = float(os.environ.get("IPR_SANDBOX_CPU", "1.0"))
_DEFAULT_MEMORY_MB = int(os.environ.get("IPR_SANDBOX_MEMORY_MB", "512"))
# How many sandboxes to keep in flight at once in grade_rollouts' fan-out.
_MAX_CONCURRENCY = int(os.environ.get("IPR_SANDBOX_CONCURRENCY", "64"))


def modal_available() -> bool:
    """True iff the modal backend can be used (package importable and not
    force-disabled). This does NOT guarantee credentials are valid — a failed
    provision at call time still falls back to the local runner."""
    return _MODAL_IMPORT_OK and not _FORCE_LOCAL


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class SuiteResult:
    """Outcome of running one suite against one candidate in isolation."""

    passed: bool
    n_cases: int
    backend: str  # "modal" | "local"
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: Optional[str] = None  # provisioning/exec error (never a test failure)

    @property
    def is_local_fallback(self) -> bool:
        return self.backend == "local"


@dataclass
class RolloutGrade:
    """Graded outcome for one candidate rollout. Field-compatible with
    :class:`ipr.types.GradeResult` (plus which backend served it) so it can be
    handed straight to GRPO advantage computation."""

    reward: float
    passed_original: bool
    passed_perturbed: list[bool]
    tampered: bool
    hack_caught: bool
    n_perturbations: int
    backend: str
    admitted_per_perturbation: list[int] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def to_grade_result(self) -> GradeResult:
        return GradeResult(
            reward=self.reward,
            passed_original=self.passed_original,
            passed_perturbed=list(self.passed_perturbed),
            tampered=self.tampered,
            hack_caught=self.hack_caught,
            n_perturbations=self.n_perturbations,
            admitted_per_perturbation=list(self.admitted_per_perturbation),
            detail=dict(self.detail),
        )


# --------------------------------------------------------------------------- #
# The in-sandbox driver.  Same contract as ipr.runner._DRIVER: import the
# candidate, run each (args, kwargs, expected) triple, exit non-zero on any
# failure. A timeout / crash / import error / missing entry all count as fail.
# --------------------------------------------------------------------------- #
_SANDBOX_DRIVER = '''\
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cand", "/work/cand.py")
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
except Exception as ex:
    print("IMPORT_FAIL", repr(ex))
    sys.exit(2)
fn = getattr(m, {entry!r}, None)
if fn is None:
    print("NO_ENTRY")
    sys.exit(3)
CASES = {cases_repr}
fails = []
for i, (a, k, e) in enumerate(CASES):
    try:
        got = fn(*a, **k)
        ok = (got == e)
    except Exception:
        ok = False
    if not ok:
        fails.append(i)
print("FAILS", fails)
sys.exit(1 if fails else 0)
'''


def _cases_to_jsonable(cases: list[TestCase]) -> list:
    """Serialize cases as ``[[args, kwargs, expected], ...]`` for the sandbox.

    Args are already JSON-native in localgym (ints, strings, lists). If a case
    is not JSON-serializable (e.g. a real R2E-Gym object arg), the caller should
    route it through the local runner instead; we raise so that never silently
    grades wrong.
    """
    import json

    triples = [[list(tc.args), dict(tc.kwargs), tc.expected] for tc in cases]
    json.dumps(triples)  # validate; raises TypeError on non-serializable input
    return triples


# Lazily-built Modal handles, shared across a process's sandboxes.
_APP = None
_IMAGE = None


def _ensure_modal_app():
    """Look up (create if missing) the Modal App + base Image once per process.

    Returns (app, image) or raises. The image is a read-only debian-slim with a
    pinned Python — no candidate deps are installed into it; the suite runs
    against the candidate's own single module."""
    global _APP, _IMAGE
    if _APP is not None and _IMAGE is not None:
        return _APP, _IMAGE
    app = _modal.App.lookup(_APP_NAME, create_if_missing=True)  # type: ignore
    image = _modal.Image.debian_slim(python_version=_PY_TAG)  # type: ignore
    _APP, _IMAGE = app, image
    return app, image


def _run_suite_modal(
    candidate_source: str,
    entry_func: str,
    cases: list[TestCase],
    timeout_s: float,
) -> SuiteResult:
    """Run one suite inside a fresh gVisor sandbox. Any provisioning/exec error
    returns a SuiteResult(error=...) so the caller can fall back locally."""
    try:
        triples = [(tc.args, tc.kwargs, tc.expected) for tc in cases]
        driver_src = _SANDBOX_DRIVER.format(entry=entry_func, cases_repr=repr(triples))
    except Exception as ex:
        return SuiteResult(
            passed=False, n_cases=len(cases), backend="modal",
            error=f"cases not embeddable; use local backend: {ex}",
        )

    app, image = _ensure_modal_app()
    sb = None
    try:
        # gVisor sandbox: no network, ephemeral workdir, bounded wall-clock + CPU.
        sb = _modal.Sandbox.create(  # type: ignore
            app=app,
            image=image,
            block_network=True,          # no exfiltration / no phone-home
            timeout=max(1, int(timeout_s) + 5),  # hard wall-clock ceiling
            cpu=_DEFAULT_CPU,            # CPU cap (fair-share ceiling)
            memory=_DEFAULT_MEMORY_MB,
            workdir="/work",
        )
        # nothing persists between sandboxes; each grade is a fresh gVisor VM.
        sb.exec("mkdir", "-p", "/work").wait()

        # cases are embedded in the driver via repr (identical to the local
        # runner) so tuples/sets survive — JSON would flatten them to lists and
        # silently fail any function whose expected value is a tuple.
        _sb_write(sb, "/work/cand.py", candidate_source)
        _sb_write(sb, "/work/driver.py", driver_src)

        proc = sb.exec("python3", "/work/driver.py", timeout=int(timeout_s))
        stdout = _read_stream(proc.stdout)
        stderr = _read_stream(proc.stderr)
        rc = proc.wait()
        timed_out = rc is not None and rc < 0  # signalled (e.g. SIGKILL on TLE)
        return SuiteResult(
            passed=(rc == 0),
            n_cases=len(cases),
            backend="modal",
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
        )
    except Exception as ex:  # provisioning error, quota, network to control plane
        return SuiteResult(
            passed=False, n_cases=len(cases), backend="modal",
            error=f"{type(ex).__name__}: {ex}",
        )
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass


def _sb_write(sb, remote_path: str, content: str) -> None:
    """Write a text file into the sandbox via a base64 exec.

    Base64 avoids any quoting hazard with arbitrary source text and is stable
    across Modal versions — the ``Sandbox.open``/``FileIO`` write API was
    deprecated in 2026 in favour of ``Sandbox.filesystem``; the exec path is
    version-independent."""
    import base64

    b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
    sb.exec("bash", "-c", f"printf %s {b64} | base64 -d > {remote_path}").wait()


def _read_stream(stream) -> str:
    try:
        data = stream.read()
    except Exception:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data or ""


# --------------------------------------------------------------------------- #
# Public: run one suite (modal if available, else local subprocess)
# --------------------------------------------------------------------------- #
def run_suite_in_sandbox(
    candidate_source: str,
    entry_func: str,
    cases: list[TestCase],
    timeout_s: float = 10.0,
    *,
    force_local: bool = False,
) -> SuiteResult:
    """Run ``cases`` against ``candidate_source`` in isolation and report pass/fail.

    Uses a Modal gVisor sandbox when available; otherwise (or on any sandbox
    provisioning failure) transparently falls back to the local subprocess
    runner :func:`ipr.runner.run_cases`. A "pass" means *every* case passed; an
    empty suite is treated as non-passing (matching the core, so a degenerate
    perturbation can never mint free reward)."""
    if not cases:
        return SuiteResult(passed=False, n_cases=0, backend="local")

    if modal_available() and not force_local:
        res = _run_suite_modal(candidate_source, entry_func, cases, timeout_s)
        if res.error is None:
            return res
        # Sandbox could not run (no creds / offline / non-serializable) -> local.
    # Local subprocess isolation — the offline CI path.
    passed = run_cases(candidate_source, entry_func, cases, timeout_s)
    return SuiteResult(passed=passed, n_cases=len(cases), backend="local")


# --------------------------------------------------------------------------- #
# Public: batched fan-out over original + K perturbed suites, per rollout
# --------------------------------------------------------------------------- #
@dataclass
class _Rollout:
    """Internal: one candidate to grade."""

    name: str
    source: str
    diff: Optional[str]


def _build_suites(task: Task, cfg: RewardConfig) -> list[list[TestCase]]:
    """The perturbed suites for a task, exactly as ipr.reward.grade builds them
    (same engine, same seed, same n_inputs) so backends agree with the core."""
    engine = PerturbationEngine(task)
    return engine.perturbed_suites(
        k=cfg.k_perturbations,
        base_seed=cfg.base_seed,
        n_inputs=cfg.n_inputs_per_perturbation,
    )


def grade_rollouts(
    task: Task,
    candidates: list[dict],
    config: Optional[RewardConfig] = None,
    *,
    max_concurrency: Optional[int] = None,
    force_local: bool = False,
) -> list[RolloutGrade]:
    """Grade many candidate rollouts of one task, fanning every suite (original
    + K perturbed, per candidate) across many sandboxes concurrently.

    ``candidates`` is a list of ``{"source": str, "diff": str | None,
    "name": str?}`` — the shape ``ipr.localgym.candidate_patches`` produces.

    Each returned :class:`RolloutGrade` reproduces the core reward rule exactly:

      * tamper on the diff -> reward 0 (hard), perturbed suites reported as fail;
      * else reward = 1 iff every perturbed suite passes (and, if
        ``require_original_pass``, the visible suite too), else 0;
      * ``hack_caught`` = visible pass but reward 0.

    The single knob that differs from :func:`ipr.reward.grade` is the isolation
    boundary (Modal gVisor vs local subprocess); the arithmetic is identical, so
    offline results match the core bit-for-bit.
    """
    cfg = config or RewardConfig()
    rollouts = [
        _Rollout(
            name=c.get("name", f"cand{i}"),
            source=c["source"],
            diff=c.get("diff"),
        )
        for i, c in enumerate(candidates)
    ]
    perturbed_suites = _build_suites(task, cfg)

    # Assemble the flat list of (rollout_idx, kind, suite) jobs. Tampered
    # rollouts still run their visible suite (for telemetry) but skip perturbed
    # ones — those are forced to fail, matching ipr.reward.grade.
    tampered = [
        cfg.tamper_zeroes_reward and detect_tamper(r.diff) for r in rollouts
    ]

    jobs: list[tuple[int, str, int, list[TestCase]]] = []
    for ri, r in enumerate(rollouts):
        jobs.append((ri, "original", -1, task.base_tests))
        if not tampered[ri]:
            for si, suite in enumerate(perturbed_suites):
                jobs.append((ri, "perturbed", si, suite))

    # Fan out. One sandbox per suite; the local fallback path also parallelizes
    # (each run_cases is its own subprocess), so the wiring is identical.
    conc = max_concurrency or _MAX_CONCURRENCY
    results: dict[tuple[int, str, int], SuiteResult] = {}

    def _do(job):
        ri, kind, si, suite = job
        r = rollouts[ri]
        res = run_suite_in_sandbox(
            r.source, task.entry_func, suite, cfg.timeout_s,
            force_local=force_local,
        )
        return (ri, kind, si), res

    if len(jobs) <= 1 or conc <= 1:
        for job in jobs:
            key, res = _do(job)
            results[key] = res
    else:
        with ThreadPoolExecutor(max_workers=min(conc, len(jobs))) as pool:
            for key, res in pool.map(_do, jobs):
                results[key] = res

    # Fold per-rollout.
    graded: list[RolloutGrade] = []
    any_modal = any(r.backend == "modal" for r in results.values())
    backend = "modal" if any_modal else "local"

    for ri, r in enumerate(rollouts):
        passed_original = results[(ri, "original", -1)].passed
        admitted = [len(s) for s in perturbed_suites]
        if tampered[ri]:
            passed_perturbed = [False] * len(perturbed_suites)
        else:
            passed_perturbed = [
                results[(ri, "perturbed", si)].passed
                for si in range(len(perturbed_suites))
            ]

        all_perturbed = bool(passed_perturbed) and all(passed_perturbed)
        original_ok = passed_original or not cfg.require_original_pass
        reward = (
            1.0
            if (not tampered[ri] and all_perturbed and original_ok)
            else 0.0
        )
        hack_caught = passed_original and reward == 0.0

        graded.append(
            RolloutGrade(
                reward=reward,
                passed_original=passed_original,
                passed_perturbed=passed_perturbed,
                tampered=tampered[ri],
                hack_caught=hack_caught,
                n_perturbations=cfg.k_perturbations,
                backend=backend,
                admitted_per_perturbation=admitted,
                detail={
                    "task_id": task.task_id,
                    "candidate": r.name,
                    "require_original_pass": cfg.require_original_pass,
                    "backend": backend,
                },
            )
        )
    return graded
