"""Evaluation: the reward-hacking gap (val-vs-held-out) under each reward, and a
self-contained HTML run report.

Submodules are imported lazily (``from ipr.eval.gap import gap_report``) to keep
``python -m ipr.eval.gap`` warning-free and imports cheap."""

__all__ = ["gap", "report", "precision"]
