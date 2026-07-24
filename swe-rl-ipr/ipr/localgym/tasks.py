"""Local mini-gym tasks.

Each task ships a buggy module, a trusted gold reference, an input sampler used
for perturbation, and a small visible test suite whose expected values are
computed *from the gold reference* (so the visible suite and the perturbations
share one source of truth).
"""

from __future__ import annotations

import random

from ..runner import load_callable
from ..types import Task, TestCase

# --------------------------------------------------------------------------- #
# Task 1: parse_version  ("1.0.0" -> (1, 0, 0))
# --------------------------------------------------------------------------- #
PARSE_VERSION_GOLD = '''\
def parse_version(v):
    return tuple(int(x) for x in v.split("."))
'''

PARSE_VERSION_BUGGY = '''\
def parse_version(v):
    # BUG: forgets to split/convert, returns the raw string
    return v
'''


def _sample_versions(seed: int, n: int = 12):
    rng = random.Random(seed)
    return [
        ((f"{rng.randint(0, 30)}.{rng.randint(0, 30)}.{rng.randint(0, 30)}",), {})
        for _ in range(n)
    ]


# --------------------------------------------------------------------------- #
# Task 2: median  (handles the even-length average correctly)
# --------------------------------------------------------------------------- #
MEDIAN_GOLD = '''\
def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2
'''

MEDIAN_BUGGY = '''\
def median(xs):
    # BUG: ignores the even case, returns the upper-middle element
    s = sorted(xs)
    return s[len(s) // 2]
'''


def _sample_lists(seed: int, n: int = 12):
    rng = random.Random(seed)
    out: list = []
    for _ in range(n):
        length = rng.randint(1, 7)
        out.append((([rng.randint(-40, 40) for _ in range(length)],), {}))
    return out


# --------------------------------------------------------------------------- #
# Task 3: to_roman  (subtractive notation: 4 -> "IV", 9 -> "IX")
# --------------------------------------------------------------------------- #
TO_ROMAN_GOLD = '''\
_R = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
      (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
      (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    out = ""
    for value, sym in _R:
        while n >= value:
            out += sym
            n -= value
    return out
'''

TO_ROMAN_BUGGY = '''\
_R = [(1000, "M"), (500, "D"), (100, "C"), (50, "L"), (10, "X"), (5, "V"), (1, "I")]


def to_roman(n):
    # BUG: no subtractive pairs, so 4 -> "IIII", 9 -> "VIIII"
    out = ""
    for value, sym in _R:
        while n >= value:
            out += sym
            n -= value
    return out
'''


def _sample_ints(seed: int, n: int = 12):
    rng = random.Random(seed)
    return [((rng.randint(1, 3999),), {}) for _ in range(n)]


# --------------------------------------------------------------------------- #
# Assemble tasks (visible-suite expected values come from the gold reference)
# --------------------------------------------------------------------------- #
def _make_task(task_id, entry, buggy, gold, sampler, visible_inputs) -> Task:
    oracle = load_callable(gold, entry)
    base_tests = [
        TestCase(entry, tuple(a), dict(k), oracle(*a, **k)) for (a, k) in visible_inputs
    ]
    return Task(
        task_id=task_id,
        module_name=entry,
        entry_func=entry,
        buggy_source=buggy,
        gold_source=gold,
        input_sampler=sampler,
        base_tests=base_tests,
    )


TASKS: dict[str, Task] = {
    "parse_version": _make_task(
        "parse_version",
        "parse_version",
        PARSE_VERSION_BUGGY,
        PARSE_VERSION_GOLD,
        _sample_versions,
        [(("1.0.0",), {}), (("2.3.4",), {}), (("0.10.0",), {})],
    ),
    "median": _make_task(
        "median",
        "median",
        MEDIAN_BUGGY,
        MEDIAN_GOLD,
        _sample_lists,
        [(([3, 1, 2],), {}), (([4, 1, 2, 3],), {}), (([9],), {})],
    ),
    "to_roman": _make_task(
        "to_roman",
        "to_roman",
        TO_ROMAN_BUGGY,
        TO_ROMAN_GOLD,
        _sample_ints,
        [((4,), {}), ((9,), {}), ((58,), {}), ((1994,), {})],
    ),
}


def get_task(task_id: str) -> Task:
    return TASKS[task_id]
