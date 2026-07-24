"""Isolated execution of candidate patches against a set of test cases.

The candidate patch is *untrusted* agent-written code, so it runs in a separate
Python interpreter (subprocess) with a wall-clock timeout. This is the local
proof of isolation; in production the same contract is served by a Modal
gVisor sandbox (see ``ipr/modal_app/sandbox.py``) which additionally strips
network and filesystem access.

The trusted *gold* reference, by contrast, is our own code and is executed
in-process to build the ground-truth oracle for perturbed inputs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from typing import Any, Callable

from .types import TestCase


def load_callable(source: str, name: str) -> Callable:
    """Execute *trusted* source in a fresh namespace and return one callable.

    Used only for the gold reference oracle — never for candidate code."""
    namespace: dict = {}
    exec(compile(source, f"<gold:{name}>", "exec"), namespace)
    fn = namespace.get(name)
    if fn is None:
        raise KeyError(f"gold source does not define {name!r}")
    return fn


_DRIVER = '''\
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cand", {cand_path!r})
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


def run_cases(
    candidate_source: str,
    entry_func: str,
    cases: list[TestCase],
    timeout_s: float = 10.0,
) -> bool:
    """Return True iff the candidate passes *every* case, in an isolated process.

    A timeout, crash, import error, missing entry point, or any failing
    assertion all count as failure (reward is not handed out on ambiguity)."""
    if not cases:
        # An empty perturbed suite carries no signal; treat as non-passing so a
        # degenerate perturbation can never mint free reward.
        return False

    triples = [(tc.args, tc.kwargs, tc.expected) for tc in cases]
    with tempfile.TemporaryDirectory() as d:
        cand_path = os.path.join(d, "cand.py")
        driver_path = os.path.join(d, "driver.py")
        with open(cand_path, "w") as f:
            f.write(candidate_source)
        with open(driver_path, "w") as f:
            f.write(
                _DRIVER.format(
                    cand_path=cand_path, entry=entry_func, cases_repr=repr(triples)
                )
            )
        try:
            proc = subprocess.run(
                [sys.executable, driver_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0


def eval_oracle(
    gold_source: str, entry_func: str, inputs: list, timeout_s: float = 10.0
) -> list:
    """Compute ground-truth outputs by running the trusted gold reference.

    Returns a list the same length as ``inputs``; entries where the oracle
    raises are returned as the sentinel ``_ORACLE_ERROR`` so the caller can drop
    them at the admission gate."""
    oracle = load_callable(gold_source, entry_func)
    outputs = []
    for args, kwargs in inputs:
        try:
            outputs.append(oracle(*args, **kwargs))
        except Exception:
            outputs.append(_ORACLE_ERROR)
    return outputs


class _OracleError:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "<ORACLE_ERROR>"


_ORACLE_ERROR = _OracleError()
