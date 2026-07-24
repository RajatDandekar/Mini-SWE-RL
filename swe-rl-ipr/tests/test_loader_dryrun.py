"""Tests for ipr.modal_app.r2e_loader — the offline dry_run task loader.

dry_run must yield real, gradeable Task objects (with a working input_sampler and
a populated visible suite) so the whole pipeline runs with no network.
"""

from __future__ import annotations

from ipr.modal_app.r2e_loader import dry_run, load_tasks
from ipr.types import Task


def test_dry_run_yields_task_objects_with_samplers_and_base_tests():
    tasks = dry_run()
    assert tasks, "dry_run should yield the localgym tasks"
    for t in tasks:
        assert isinstance(t, Task)
        # a real entry function and a populated visible suite
        assert t.entry_func
        assert t.base_tests, f"{t.task_id} missing base_tests"
        # the sampler is deterministic in the seed and returns fresh inputs
        s0 = t.input_sampler(0)
        s0_again = t.input_sampler(0)
        assert isinstance(s0, list) and len(s0) > 0
        assert s0 == s0_again  # deterministic
        # each sampled input is an (args_tuple, kwargs_dict) pair
        args, kwargs = s0[0]
        assert isinstance(args, tuple) and isinstance(kwargs, dict)
        # the LOC bucket (horizon axis) is populated on the offline slice
        assert t.metadata.get("loc_bucket")
        assert t.metadata.get("source") == "localgym"


def test_dry_run_respects_limit():
    tasks = dry_run(limit=2)
    assert len(tasks) == 2


def test_load_tasks_dry_run_alias():
    tasks = load_tasks(source="dry_run", limit=1)
    assert len(tasks) == 1
    assert isinstance(tasks[0], Task)
