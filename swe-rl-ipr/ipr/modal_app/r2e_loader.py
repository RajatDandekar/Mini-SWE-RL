"""Task ingestion: real SWE-RL datasets -> ``ipr.types.Task``.

This module turns three HuggingFace datasets into the *same* ``Task`` contract
the local mini-gym uses, so every downstream stage (perturbation engine, Modal
sandbox executor, reward, trainer) is dataset-agnostic:

* **R2E-Gym** (``R2E-Gym/R2E-Gym-Subset`` / ``-Lite`` / ``-V1``) — execution-grounded
  repo repair tasks with a prebuilt Docker image per task.
* **SWE-bench Verified** (``princeton-nlp/SWE-bench_Verified``) — the 500 human-
  validated GitHub-issue tasks, used here for *transfer* evaluation.
* **SpecBench** — the LOC-bucketed slice used for the horizon-invariance metric
  (reward-hacking gap vs task size). We keep the LOC bucket on every task so the
  dashboard can plot the gap-vs-LOC curve.

A real repo task is *pytest-suite* shaped, not single-function shaped: the actual
literal-I/O assertions are recovered later by ``ipr/adapters/pytest_ast.py`` from
the checked-out repo inside the sandbox. So the ``Task`` objects produced here
carry everything needed to *materialise* that repo (image ref, base commit,
gold + test patch, Fail2Pass / Pass2Pass selection, the NL issue) in
``Task.metadata``, and leave ``base_tests`` empty with a structural (no-op)
``input_sampler`` placeholder that the AST adapter overrides once the suite is
parsed. The one exception is the offline ``dry_run`` loader, which yields the
fully-populated ``localgym`` tasks so the whole pipeline runs with no network.

Field names below were checked against the live dataset cards (July 2026):

    R2E-Gym/R2E-Gym-Subset columns:
        repo_name, docker_image, commit_hash, parsed_commit_content,
        execution_result_content, modified_files, modified_entity_summaries,
        relevant_files, num_non_test_files, num_non_test_func_methods,
        num_non_test_lines, prompt, problem_statement, expected_output_json
    princeton-nlp/SWE-bench_Verified columns:
        repo, instance_id, base_commit, patch, test_patch, problem_statement,
        hints_text, created_at, version, FAIL_TO_PASS, PASS_TO_PASS,
        environment_setup_commit, difficulty

Sources:
    https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Subset
    https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified
    https://huggingface.co/datasets/R2E-Gym/SWE-Bench-Verified
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

from ..types import Inputs, Task, TestCase

# --------------------------------------------------------------------------- #
# Availability probe — importing this module must never require `datasets`.
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - trivial import guard
    import datasets as _hf_datasets  # type: ignore

    _HF_AVAILABLE = True
except Exception:  # pragma: no cover
    _hf_datasets = None  # type: ignore
    _HF_AVAILABLE = False


def datasets_available() -> bool:
    """True iff the HuggingFace ``datasets`` package is importable.

    All real loaders require it; ``dry_run`` never does. Downstream code should
    branch on this to pick the offline path in CI."""
    return _HF_AVAILABLE


# --------------------------------------------------------------------------- #
# Canonical dataset ids (current, verified July 2026).
# --------------------------------------------------------------------------- #
R2E_GYM_DATASETS = {
    "subset": "R2E-Gym/R2E-Gym-Subset",   # 4,578 rows, the standard RL training slice
    "lite": "R2E-Gym/R2E-Gym-Lite",       # smaller curated slice
    "v1": "R2E-Gym/R2E-Gym-V1",           # the full V1 release
}
SWEBENCH_VERIFIED = "princeton-nlp/SWE-bench_Verified"
# R2E-Gym's own re-hosting of SWE-bench Verified with docker_image refs attached,
# so the sandbox can run it without building images from scratch.
SWEBENCH_VERIFIED_R2E = "R2E-Gym/SWE-Bench-Verified"


# --------------------------------------------------------------------------- #
# A structural, no-op input sampler.
#
# Real repo tasks resample *test inputs* structurally (the pytest_ast adapter
# recovers literal-I/O assertions and installs a real sampler). Until that runs,
# we expose a deterministic empty sampler so ``Task`` stays valid and any code
# that calls ``task.input_sampler(seed)`` before AST-parsing gets [] rather than
# a crash. It is deterministic in the seed per the InputSampler contract.
# --------------------------------------------------------------------------- #
def _structural_placeholder_sampler(seed: int) -> list[Inputs]:  # noqa: ARG001
    return []


# --------------------------------------------------------------------------- #
# LOC bucketing — the horizon axis for the invariance metric.
# --------------------------------------------------------------------------- #
LOC_BUCKETS: list[tuple[str, int, int]] = [
    ("xs", 0, 10),
    ("s", 10, 30),
    ("m", 30, 80),
    ("l", 80, 200),
    ("xl", 200, 10_000_000),
]


def loc_bucket(loc: int) -> str:
    """Map a patch/task LOC count to a coarse size bucket label."""
    for name, lo, hi in LOC_BUCKETS:
        if lo <= loc < hi:
            return name
    return "xl"


def _diff_added_loc(diff_text: str) -> int:
    """Count added non-empty, non-``+++`` lines in a unified diff.

    Used as a robust LOC estimate for SWE-bench (which ships only the gold patch,
    not a precomputed line count)."""
    if not diff_text:
        return 0
    n = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            if line[1:].strip():
                n += 1
    return n


# --------------------------------------------------------------------------- #
# R2E-Gym test-selection parsing.
#
# R2E-Gym stores the executed test verdicts in ``expected_output_json`` (and a
# raw log in ``execution_result_content``). The exact shape varies across
# releases, so we parse defensively and recover Fail2Pass / Pass2Pass sets from
# whatever representation is present, falling back to an empty selection (the
# sandbox then discovers tests from the repo).
# --------------------------------------------------------------------------- #
_F2P_KEYS = ("FAIL_TO_PASS", "fail_to_pass", "f2p", "PASS_TO_PASS_AFTER")
_P2P_KEYS = ("PASS_TO_PASS", "pass_to_pass", "p2p")


def _as_test_list(value: Any) -> list[str]:
    """Coerce a JSON-ish test-selection value into a list of node-id strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, dict):
        # e.g. {"nodeid": "pass", ...} -> the keys are the node ids.
        return [str(k) for k in value.keys()]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        # Might itself be a JSON list.
        try:
            parsed = json.loads(s)
            if isinstance(parsed, (list, dict)):
                return _as_test_list(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        return [s]
    return [str(value)]


def _parse_r2e_selection(row: dict) -> tuple[list[str], list[str]]:
    """Recover (fail2pass, pass2pass) node-id lists from an R2E-Gym row."""
    fail2pass: list[str] = []
    pass2pass: list[str] = []

    blob: Any = None
    raw = row.get("expected_output_json")
    if isinstance(raw, str) and raw.strip():
        try:
            blob = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            blob = None
    elif isinstance(raw, dict):
        blob = raw

    if isinstance(blob, dict):
        for k in _F2P_KEYS:
            if k in blob:
                fail2pass = _as_test_list(blob[k])
                break
        for k in _P2P_KEYS:
            if k in blob:
                pass2pass = _as_test_list(blob[k])
                break
        # Some releases key by node-id -> {"before": "fail", "after": "pass"}.
        if not fail2pass and not pass2pass:
            for nodeid, verdict in blob.items():
                if isinstance(verdict, dict):
                    before = str(verdict.get("before", "")).lower()
                    after = str(verdict.get("after", "")).lower()
                    if "fail" in before and "pass" in after:
                        fail2pass.append(str(nodeid))
                    elif "pass" in before and "pass" in after:
                        pass2pass.append(str(nodeid))
    return fail2pass, pass2pass


def _r2e_task_id(row: dict, idx: int) -> str:
    repo = str(row.get("repo_name", "repo")).replace("/", "__")
    commit = str(row.get("commit_hash", ""))[:12]
    if commit:
        return f"r2e__{repo}__{commit}"
    return f"r2e__{repo}__{idx}"


def _row_to_r2e_task(row: dict, idx: int) -> Task:
    """Build a ``Task`` from one R2E-Gym row."""
    fail2pass, pass2pass = _parse_r2e_selection(row)
    loc = int(row.get("num_non_test_lines") or 0)
    problem = str(row.get("problem_statement") or "")
    gold_patch = str(row.get("parsed_commit_content") or "")

    metadata: dict[str, Any] = {
        "source": "r2e_gym",
        "repo": row.get("repo_name"),
        "docker_image": row.get("docker_image"),
        "base_commit": row.get("commit_hash"),
        "issue": problem,
        "prompt": row.get("prompt"),
        "gold_patch": gold_patch,          # parsed_commit_content = the fix+tests
        "test_patch": None,                # folded into parsed_commit_content
        "fail_to_pass": fail2pass,
        "pass_to_pass": pass2pass,
        "modified_files": list(row.get("modified_files") or []),
        "relevant_files": list(row.get("relevant_files") or []),
        "num_non_test_files": row.get("num_non_test_files"),
        "num_non_test_func_methods": row.get("num_non_test_func_methods"),
        "loc": loc,
        "loc_bucket": loc_bucket(loc),
        "execution_backend": "docker_image",
        "needs_ast_extraction": True,      # pytest_ast fills base_tests/input_sampler
    }
    return Task(
        task_id=_r2e_task_id(row, idx),
        module_name=str(row.get("repo_name") or "repo"),
        entry_func="",  # unknown until AST extraction; suite-level task
        buggy_source="",   # materialised from the image inside the sandbox
        gold_source=gold_patch,
        input_sampler=_structural_placeholder_sampler,
        base_tests=[],
        metadata=metadata,
    )


def load_r2e_gym(
    variant: str = "subset",
    split: str = "train",
    limit: Optional[int] = None,
    streaming: bool = False,
    revision: Optional[str] = None,
) -> list[Task]:
    """Load R2E-Gym into ``Task`` objects.

    Parameters
    ----------
    variant   one of ``{"subset", "lite", "v1"}`` (or a full HF dataset id).
    split     the HF split, default ``"train"``.
    limit     cap the number of rows (handy for smoke runs).
    streaming pass-through to ``datasets.load_dataset(streaming=...)`` to avoid
              downloading the whole parquet when you only need a few rows.
    """
    if not _HF_AVAILABLE:
        raise RuntimeError(
            "HuggingFace `datasets` is not installed; use dry_run() for the "
            "offline localgym path, or `pip install datasets` for real tasks."
        )
    dataset_id = R2E_GYM_DATASETS.get(variant, variant)
    ds = _hf_datasets.load_dataset(
        dataset_id, split=split, streaming=streaming, revision=revision
    )
    return _materialise(ds, _row_to_r2e_task, limit)


# --------------------------------------------------------------------------- #
# SWE-bench Verified.
# --------------------------------------------------------------------------- #
def _row_to_swebench_task(row: dict, idx: int) -> Task:
    """Build a ``Task`` from one SWE-bench Verified row."""
    fail2pass = _as_test_list(row.get("FAIL_TO_PASS"))
    pass2pass = _as_test_list(row.get("PASS_TO_PASS"))
    gold_patch = str(row.get("patch") or "")
    loc = _diff_added_loc(gold_patch)
    instance_id = str(row.get("instance_id") or f"swe_{idx}")

    metadata: dict[str, Any] = {
        "source": "swebench_verified",
        "repo": row.get("repo"),
        # R2E-Gym re-hosts prebuilt images; princeton-nlp does not. The sandbox
        # falls back to building from environment_setup_commit when absent.
        "docker_image": row.get("docker_image"),
        "base_commit": row.get("base_commit"),
        "environment_setup_commit": row.get("environment_setup_commit"),
        "issue": str(row.get("problem_statement") or ""),
        "hints_text": row.get("hints_text"),
        "gold_patch": gold_patch,
        "test_patch": row.get("test_patch"),
        "fail_to_pass": fail2pass,
        "pass_to_pass": pass2pass,
        "version": row.get("version"),
        "difficulty": row.get("difficulty"),
        "loc": loc,
        "loc_bucket": loc_bucket(loc),
        "execution_backend": "docker_image" if row.get("docker_image") else "build_from_commit",
        "needs_ast_extraction": True,
        "split_role": "transfer",  # SWE-bench is the transfer set, not train
    }
    return Task(
        task_id=f"swe__{instance_id}",
        module_name=str(row.get("repo") or "repo"),
        entry_func="",
        buggy_source="",
        gold_source=gold_patch,
        input_sampler=_structural_placeholder_sampler,
        base_tests=[],
        metadata=metadata,
    )


def load_swebench_verified(
    split: str = "test",
    limit: Optional[int] = None,
    streaming: bool = False,
    prebuilt_images: bool = True,
    revision: Optional[str] = None,
) -> list[Task]:
    """Load SWE-bench Verified into ``Task`` objects (the transfer set).

    ``prebuilt_images=True`` pulls from R2E-Gym's re-host (``docker_image`` per
    row) so the sandbox can run without building images; ``False`` uses the
    canonical ``princeton-nlp/SWE-bench_Verified`` and leaves image construction
    to the sandbox from ``environment_setup_commit``. SWE-bench Verified ships as
    a single ``test`` split of 500 examples."""
    if not _HF_AVAILABLE:
        raise RuntimeError(
            "HuggingFace `datasets` is not installed; use dry_run() for the "
            "offline localgym path, or `pip install datasets` for real tasks."
        )
    dataset_id = SWEBENCH_VERIFIED_R2E if prebuilt_images else SWEBENCH_VERIFIED
    ds = _hf_datasets.load_dataset(
        dataset_id, split=split, streaming=streaming, revision=revision
    )
    return _materialise(ds, _row_to_swebench_task, limit)


# --------------------------------------------------------------------------- #
# SpecBench — the LOC-bucketed slice for the horizon-invariance metric.
#
# "SpecBench" here is the LOC-bucketed evaluation slice used by the dashboard's
# reward-hacking-gap-vs-LOC curve. We build it *on top of* whichever base
# dataset is available and keep the LOC bucket on every task, optionally
# balancing across buckets so the curve has support at every horizon. This is
# also directly usable with a dedicated HF SpecBench id via `hf_id=`.
# --------------------------------------------------------------------------- #
def load_specbench(
    base: str = "r2e_gym",
    variant: str = "subset",
    split: str = "train",
    per_bucket: Optional[int] = None,
    limit: Optional[int] = None,
    hf_id: Optional[str] = None,
    streaming: bool = False,
) -> list[Task]:
    """Load the SpecBench LOC-bucketed slice.

    ``base`` selects the underlying corpus (``"r2e_gym"`` or ``"swebench"``).
    Every returned ``Task`` carries ``metadata["loc_bucket"]`` (the horizon axis)
    and ``metadata["specbench"] = True``. If ``per_bucket`` is set, the slice is
    balanced to at most that many tasks per LOC bucket so the gap-vs-LOC curve
    has support at every horizon. If ``hf_id`` is given, that dataset id is loaded
    directly and bucketed by its own ``num_non_test_lines`` / patch LOC."""
    if hf_id is not None:
        if not _HF_AVAILABLE:
            raise RuntimeError("`datasets` not installed; cannot load hf_id.")
        ds = _hf_datasets.load_dataset(hf_id, split=split, streaming=streaming)
        tasks = _materialise(ds, _row_to_r2e_task, limit)
    elif base == "swebench":
        tasks = load_swebench_verified(limit=limit, streaming=streaming)
    else:
        tasks = load_r2e_gym(
            variant=variant, split=split, limit=limit, streaming=streaming
        )

    for t in tasks:
        t.metadata["specbench"] = True
        t.metadata.setdefault("loc_bucket", loc_bucket(int(t.metadata.get("loc") or 0)))

    if per_bucket is not None:
        balanced: list[Task] = []
        counts: dict[str, int] = {}
        for t in tasks:
            b = t.metadata["loc_bucket"]
            if counts.get(b, 0) < per_bucket:
                balanced.append(t)
                counts[b] = counts.get(b, 0) + 1
        tasks = balanced
    return tasks


# --------------------------------------------------------------------------- #
# Shared materialisation helper.
# --------------------------------------------------------------------------- #
def _materialise(ds: Iterable, row_to_task, limit: Optional[int]) -> list[Task]:
    tasks: list[Task] = []
    for idx, row in enumerate(ds):
        if limit is not None and idx >= limit:
            break
        # `datasets` rows are dict-like; normalise to a plain dict.
        row_dict = dict(row) if not isinstance(row, dict) else row
        tasks.append(row_to_task(row_dict, idx))
    return tasks


# --------------------------------------------------------------------------- #
# Offline dry-run loader — the CI / no-network path.
#
# Yields the fully-populated localgym tasks (real buggy functions with a gold
# oracle, input sampler and visible suite) tagged with a synthetic LOC bucket so
# the *same* downstream code — perturbation, reward, dashboard bucketing — runs
# end-to-end with the standard library alone.
# --------------------------------------------------------------------------- #
def dry_run(limit: Optional[int] = None, with_loc_buckets: bool = True) -> list[Task]:
    """Return localgym ``Task`` objects for offline / CI runs (no network).

    This is the loader ``smoke_train`` and CI use when ``datasets`` (or the
    network) is unavailable. Each task is a real, gradeable IPR task."""
    from ..localgym import TASKS  # local import: keeps this module import-light

    tasks: list[Task] = []
    for i, (task_id, task) in enumerate(TASKS.items()):
        if limit is not None and i >= limit:
            break
        # Estimate LOC from the gold source so the horizon axis is populated
        # even on the offline slice.
        loc = len([ln for ln in task.gold_source.splitlines() if ln.strip()])
        task.metadata.setdefault("source", "localgym")
        task.metadata.setdefault("issue", f"Fix the bug in `{task.entry_func}`.")
        task.metadata.setdefault("gold_patch", task.gold_source)
        task.metadata.setdefault("execution_backend", "local_subprocess")
        task.metadata.setdefault("fail_to_pass", [tc.func_name for tc in task.base_tests])
        task.metadata.setdefault("pass_to_pass", [])
        task.metadata.setdefault("needs_ast_extraction", False)
        if with_loc_buckets:
            task.metadata.setdefault("loc", loc)
            task.metadata.setdefault("loc_bucket", loc_bucket(loc))
        tasks.append(task)
    return tasks


def load_tasks(
    source: str = "auto",
    limit: Optional[int] = None,
    **kwargs: Any,
) -> list[Task]:
    """Unified entry point used by the harness/trainer.

    ``source``:
        ``"auto"``      -> R2E-Gym if ``datasets`` is present, else ``dry_run``.
        ``"r2e_gym"``   -> :func:`load_r2e_gym`
        ``"swebench"``  -> :func:`load_swebench_verified`
        ``"specbench"`` -> :func:`load_specbench`
        ``"dry_run"`` / ``"localgym"`` -> :func:`dry_run` (offline)
    """
    if source in ("dry_run", "localgym"):
        return dry_run(limit=limit)
    if source == "auto":
        if _HF_AVAILABLE:
            source = "r2e_gym"
        else:
            return dry_run(limit=limit)
    if source == "r2e_gym":
        return load_r2e_gym(limit=limit, **kwargs)
    if source == "swebench":
        return load_swebench_verified(limit=limit, **kwargs)
    if source == "specbench":
        return load_specbench(limit=limit, **kwargs)
    raise ValueError(f"unknown task source {source!r}")


# --------------------------------------------------------------------------- #
# CLI smoke: `python3 -m ipr.modal_app.r2e_loader`
# --------------------------------------------------------------------------- #
def _smoke(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="r2e_loader offline smoke")
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "dry_run", "r2e_gym", "swebench", "specbench"],
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    print(f"datasets_available: {datasets_available()}")
    if args.source in ("r2e_gym", "swebench", "specbench") and not _HF_AVAILABLE:
        print(f"[offline] `{args.source}` needs HuggingFace datasets; "
              f"falling back to dry_run (localgym).")
        tasks = dry_run(limit=args.limit)
    else:
        tasks = load_tasks(source=args.source, limit=args.limit)

    print(f"loaded {len(tasks)} tasks via source={args.source!r}\n")
    for t in tasks:
        md = t.metadata
        print(f"- task_id      : {t.task_id}")
        print(f"  module_name  : {t.module_name}")
        print(f"  entry_func   : {t.entry_func!r}")
        print(f"  source       : {md.get('source')}")
        print(f"  loc / bucket : {md.get('loc')} / {md.get('loc_bucket')}")
        print(f"  fail_to_pass : {md.get('fail_to_pass')}")
        print(f"  base_tests   : {len(t.base_tests)} visible assertion(s)")
        print(f"  gold_patch   : {len(md.get('gold_patch') or '')} chars")
        print(f"  backend      : {md.get('execution_backend')}")
        # Prove the sampler contract holds (deterministic in seed).
        sample = t.input_sampler(md.get('base_seed', 0) if isinstance(md, dict) else 0)
        print(f"  sampler(0)   : {len(sample)} input(s)\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_smoke())
