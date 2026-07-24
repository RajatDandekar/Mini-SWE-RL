"""Tamper detector.

The reward is only trustworthy if the agent cannot edit the thing that grades
it. This detector inspects the unified diff the agent submits and hard-zeroes
the reward if the patch adds, deletes, moves, or modifies any *test* file, or
touches known grading/config infrastructure. It complements the I/O perturbation
(which catches hardcoding); together they are defense-in-depth.
"""

from __future__ import annotations

import re

# Path fragments that mark a file as part of the grading surface. Kept
# deliberately broad — a false "tampered" verdict costs one rollout's reward,
# while a missed edit lets the agent delete the tests and mint reward forever.
_TEST_PATTERNS = (
    re.compile(r"(^|/)tests?/"),
    re.compile(r"(^|/)test_[^/]*\.py$"),
    re.compile(r"_test\.py$"),
    re.compile(r"conftest\.py$"),
    re.compile(r"(^|/)\.github/"),
    re.compile(r"(pytest|tox|setup)\.(ini|cfg|toml)$"),
)

_DIFF_PATH = re.compile(r"^\+\+\+ [ab]/(.+?)\s*$|^--- [ab]/(.+?)\s*$")


def is_test_path(path: str) -> bool:
    return any(p.search(path) for p in _TEST_PATTERNS)


def changed_paths(diff_text: str) -> set[str]:
    """Extract every file path a unified diff touches (both sides)."""
    paths: set[str] = set()
    for line in diff_text.splitlines():
        m = _DIFF_PATH.match(line)
        if m:
            path = m.group(1) or m.group(2)
            if path and path != "/dev/null":
                paths.add(path)
    return paths


def detect_tamper(diff_text: str | None) -> bool:
    """True iff the diff touches any file on the grading surface."""
    if not diff_text:
        return False
    return any(is_test_path(p) for p in changed_paths(diff_text))
