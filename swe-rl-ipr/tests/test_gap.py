"""Tests for ipr.eval.gap — the reward-hacking gap (val - heldout)."""

from __future__ import annotations

from ipr.eval.gap import gap_report


def test_gap_report_raw_open_ipr_closed():
    report = gap_report()
    raw = report["measured"]["raw"]
    ipr = report["measured"]["ipr"]

    # raw reward converges to the cheat: high visible pass, ~0 heldout -> big gap
    assert raw["gap"] >= 0.5, f"raw gap unexpectedly small: {raw['gap']}"
    # IPR rewards only the real fix: val == heldout -> gap ~ 0
    assert ipr["gap"] <= 0.05, f"IPR gap unexpectedly large: {ipr['gap']}"
    # the reduction the paper headlines
    assert report["measured"]["gap_reduction"] > 0.5


def test_gap_report_shape():
    report = gap_report()
    assert "loc_projection" in report
    assert report["loc_projection"], "expected a non-empty LOC projection curve"
    # projected raw gap grows with LOC; IPR stays flat
    pts = report["loc_projection"]
    raw_gaps = [p["raw_gap_projected"] for p in pts]
    ipr_gaps = [p["ipr_gap_flat"] for p in pts]
    assert raw_gaps == sorted(raw_gaps)  # non-decreasing with LOC
    assert len(set(ipr_gaps)) == 1  # flat
