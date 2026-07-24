"""EvalPlus benchmark integration for IPR.

This package loads the real **evalplus/mbppplus** benchmark (378 MBPP+ tasks)
over plain HTTP — no ``datasets`` package, no auth, stdlib ``urllib`` only,
copying the pattern in :mod:`ipr.data.hf_http` — and exposes each task as a
shared :class:`Problem`. The loader (:mod:`ipr.bench.mbppplus`) produces the
``Problem`` list; the grader (:mod:`ipr.bench.evalplus_ipr`) consumes it.

The ``Problem`` dataclass is the contract both halves depend on:

    Problem(task_id, entry_point, prompt, gold_code, base_asserts,
            plus_test, plus_test_imports)

``gold_code`` is EvalPlus's canonical solution (a full ``def ...``); it defines
ground truth for perturbed inputs. ``base_asserts`` are the visible MBPP base
asserts (``assert f(x) == y``). ``plus_test`` is the MBPP+ augmented harness
(defines helpers + drives many inputs), run against an untrusted candidate in a
subprocess by the grader.
"""

from __future__ import annotations

from .mbppplus import Problem, get_entry_point, load_mbppplus

__all__ = ["Problem", "load_mbppplus", "get_entry_point"]
