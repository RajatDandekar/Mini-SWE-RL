"""Tests for ipr.train.run — the GRPO++ raw-vs-IPR learning-curve experiment.

Uses numpy (present in the venv). A small run should still show IPR training the
hack out (final p_hack low, and below the raw arm's final p_hack).
"""

from __future__ import annotations

import os
import tempfile

from ipr.train.run import run


def test_ipr_trains_the_hack_out():
    # small rounds/group for speed; the divergence appears well before 60 rounds.
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "training_run.json")
        t = run(rounds=40, group_size=12, lr=0.4, seed=0, out_path=out)
    ipr_p_hack = t["headline"]["ipr_final_p_hack"]
    raw_p_hack = t["headline"]["raw_final_p_hack"]

    # IPR drives the hack probability down...
    assert ipr_p_hack < 0.15, f"IPR final p_hack too high: {ipr_p_hack}"
    # ...and strictly below what the raw reward leaves in.
    assert ipr_p_hack < raw_p_hack, (
        f"IPR p_hack {ipr_p_hack} not below raw p_hack {raw_p_hack}"
    )
    # sanity: IPR converges toward the real fix
    assert t["headline"]["ipr_final_p_real"] > 0.8


def test_run_writes_telemetry_file():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "run.json")
        t = run(rounds=10, group_size=8, lr=0.4, seed=1, out_path=out)
        assert os.path.exists(out)
    # both arms present with full curves
    assert set(t["arms"]) == {"ipr", "raw"}
    assert len(t["arms"]["ipr"]["curve"]) == 10
