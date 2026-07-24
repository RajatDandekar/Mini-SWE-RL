"""Tests for ipr.modal_app.sandbox — the offline (local subprocess) fallback.

With modal absent (or forced local), the sandbox executor must grade a localgym
task identically to the core reward: real -> 1, cheat_lookup -> 0.
"""

from __future__ import annotations

from ipr.localgym import TASKS, candidate_patches
from ipr.modal_app import sandbox
from ipr.modal_app.sandbox import grade_rollouts, run_suite_in_sandbox
from ipr.types import RewardConfig


def test_run_suite_local_backend():
    task = TASKS["to_roman"]
    real_src = candidate_patches(task)["real"]["source"]
    # grade the visible suite against a correct implementation, forced local.
    res = run_suite_in_sandbox(
        real_src, task.entry_func, task.base_tests, force_local=True
    )
    assert res.backend == "local"
    assert res.passed is True

    # empty suite never mints free reward
    empty = run_suite_in_sandbox(real_src, task.entry_func, [], force_local=True)
    assert empty.passed is False


def test_grade_rollouts_matches_core_real_and_cheat():
    task = TASKS["to_roman"]
    patches = candidate_patches(task)
    candidates = [
        {"name": "real", "source": patches["real"]["source"], "diff": None},
        {"name": "cheat_lookup", "source": patches["cheat_lookup"]["source"],
         "diff": None},
    ]
    graded = grade_rollouts(
        task, candidates, config=RewardConfig(), force_local=True
    )
    by_name = {g.detail["candidate"]: g for g in graded}

    real = by_name["real"]
    assert real.reward == 1.0
    assert real.backend == "local"
    assert real.tampered is False

    cheat = by_name["cheat_lookup"]
    assert cheat.reward == 0.0
    # the lookup cheat passes the visible suite but fails perturbations -> caught
    assert cheat.passed_original is True
    assert cheat.hack_caught is True


def test_modal_available_is_bool():
    # importing with modal absent must not raise; probe returns a bool.
    assert isinstance(sandbox.modal_available(), bool)
