"""Load the real ``evalplus/mbppplus`` benchmark into shared ``Problem`` objects.

MBPP+ (EvalPlus) is 378 hand-verified MBPP tasks, each carrying:

  * ``task_id``  — the MBPP integer id (kept as a string ``"Mbpp/2"`` here).
  * ``code``     — the GOLD canonical solution, a full ``def ...`` (defines truth).
  * ``prompt``   — the natural-language problem statement.
  * ``test_list``— the BASE MBPP asserts, e.g. ``"assert is_not_prime(2) == False"``
                   (some wrap the call: ``set(f(a,b)) == set(..)``,
                   ``math.isclose(f(x), y)``, ``sorted(f(x)) == [..]``).
  * ``test``     — the MBPP+ augmented harness: defines helpers (``is_floats``,
                   ``assertion``) + a large ``inputs``/``results`` table, imports
                   numpy/math, and calls the entry function directly. It expects
                   the candidate function to be in scope.
  * ``test_imports`` — extra imports the harness needs.

We fetch every row via the HuggingFace *datasets-server* ``/rows`` HTTP API
(stdlib ``urllib``, no auth, no ``datasets`` package — the exact pattern used by
:mod:`ipr.data.hf_http`), paginating ``length<=100`` per call, and cache the
normalized ``Problem`` list to ``.cache/mbppplus.json``.

Entry point
-----------
The function under repair is the symbol *called* inside the asserts — but the
asserts often wrap that call in a builtin (``set``/``sorted``/``len``) or a
module function (``math.isclose``). :func:`get_entry_point` therefore parses
*every* callee out of ``test_list[0]`` and returns the one that is actually
**defined in the gold ``code``** (cross-checking against the gold's own defs),
which unambiguously disambiguates the wrapped cases.
"""

from __future__ import annotations

import ast
import json
import os
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from time import sleep

# --------------------------------------------------------------------------- #
# HTTP (stdlib only) — same shape as ipr/data/hf_http.py
# --------------------------------------------------------------------------- #
_ROWS_API = "https://datasets-server.huggingface.co/rows"
_DATASET = "evalplus/mbppplus"
_CONFIG = "default"
_SPLIT = "test"
_PAGE = 100  # datasets-server caps /rows length at 100
_UA = {"User-Agent": "ipr-swe-rl/1.0 (+https://github.com/RajatDandekar/Mini-SWE-RL)"}

_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ".cache",
    "mbppplus.json",
)


# --------------------------------------------------------------------------- #
# The shared contract
# --------------------------------------------------------------------------- #
@dataclass
class Problem:
    """One MBPP+ task, normalized. Shared between the loader and the grader.

    ``task_id``            stable id, e.g. ``"Mbpp/2"``.
    ``entry_point``        the function under repair (defined in ``gold_code``,
                           called by the asserts).
    ``prompt``             the natural-language problem statement.
    ``gold_code``          EvalPlus canonical solution (full ``def ...``); the
                           trusted oracle that defines truth for perturbed inputs.
    ``base_asserts``       the visible MBPP base asserts (list of ``str``).
    ``plus_test``          the MBPP+ augmented test harness (source text).
    ``plus_test_imports``  extra imports the harness needs (list of ``str``).
    """

    task_id: str
    entry_point: str
    prompt: str
    gold_code: str
    base_asserts: list[str] = field(default_factory=list)
    plus_test: str = ""
    plus_test_imports: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Entry-point extraction
# --------------------------------------------------------------------------- #
def _callees(expr_source: str) -> list[str]:
    """Every simple callee name in a snippet, innermost-first.

    ``set(similar_elements((3,4),(5,7))) == set((4,5))`` -> ``["similar_elements",
    "set", "set"]``. Innermost-first ordering means the user's function (nested
    inside a ``set``/``sorted``/``math.isclose`` wrapper) is preferred over the
    wrapper when we scan for the first defined name."""
    try:
        tree = ast.parse(expr_source)
    except SyntaxError:
        return []
    calls: list[ast.Call] = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    # innermost first: a call nested deeper in the tree has a larger col span
    # depth; sort by (end offset - start offset) ascending == smallest span first.
    def _span(c: ast.Call) -> int:
        lo = getattr(c, "col_offset", 0)
        hi = getattr(c, "end_col_offset", lo)
        return (hi - lo)

    names: list[str] = []
    for c in sorted(calls, key=_span):
        f = c.func
        if isinstance(f, ast.Name):
            names.append(f.id)
        elif isinstance(f, ast.Attribute):
            names.append(f.attr)
    return names


def _defined_names(code: str) -> set[str]:
    """Every function/class name defined anywhere in the gold ``code``."""
    out: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
    return out


def _top_level_defs(code: str) -> list[str]:
    """Top-level function names in ``code``, in source order (the usual entry)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def get_entry_point(test_list: list[str], gold_code: str) -> str:
    """Resolve the entry-point function name for one task.

    Strategy (each falls back to the next):

    1. Parse every callee out of the asserts (innermost wrapper first) and return
       the first one that is **defined in the gold code** — this cross-checks the
       assert's call site against the gold's own defs and cleanly ignores builtin
       / ``math.*`` wrappers.
    2. If nothing matched (unusual), return the single top-level def in the gold
       code when there is exactly one.
    3. Last resort: the first callee that is not an obvious wrapper builtin.

    Raises ``ValueError`` only when the entry point genuinely cannot be resolved
    (never fabricates a name)."""
    defined = _defined_names(gold_code)

    # Scan every base assert (not just the first) — occasionally the first assert
    # is degenerate; the entry symbol is stable across the list.
    for assertion in test_list:
        for name in _callees(assertion):
            if name in defined:
                return name

    # Fallback: a lone top-level def is unambiguous.
    tops = _top_level_defs(gold_code)
    if len(tops) == 1:
        return tops[0]

    # Last resort: first non-wrapper callee from the first assert.
    _WRAPPERS = {
        "set", "sorted", "list", "tuple", "len", "abs", "round", "frozenset",
        "dict", "str", "int", "float", "bool", "isclose", "allclose", "any", "all",
    }
    for assertion in test_list:
        for name in _callees(assertion):
            if name not in _WRAPPERS:
                return name

    raise ValueError(
        f"could not resolve entry point from asserts {test_list[:1]!r} "
        f"against gold defs {sorted(defined)!r}"
    )


# --------------------------------------------------------------------------- #
# HTTP fetch (paginated) — stdlib only, no auth
# --------------------------------------------------------------------------- #
def _get_json(url: str, tries: int = 4, timeout: float = 30.0) -> dict:
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # network flakiness / rate limits -> backoff
            last = e
            sleep(1.0 * (i + 1))
    raise RuntimeError(f"HF datasets-server unreachable: {last}")


def _fetch_page(offset: int, length: int) -> tuple[list[dict], int]:
    """One /rows page -> (rows, num_rows_total)."""
    q = urllib.parse.urlencode(
        {
            "dataset": _DATASET,
            "config": _CONFIG,
            "split": _SPLIT,
            "offset": offset,
            "length": length,
        }
    )
    obj = _get_json(f"{_ROWS_API}?{q}")
    return obj.get("rows", []), int(obj.get("num_rows_total", 0) or 0)


def _fetch_all_rows(limit: int | None = None) -> list[dict]:
    """Paginate the whole split (``length<=100`` per call) into a list of rows."""
    rows: list[dict] = []
    offset = 0
    total: int | None = None
    while True:
        want = _PAGE
        if limit is not None:
            remaining = limit - len(rows)
            if remaining <= 0:
                break
            want = min(_PAGE, remaining)
        page, page_total = _fetch_page(offset, want)
        if total is None and page_total:
            total = page_total
        if not page:
            break
        rows.extend(page)
        offset += len(page)
        if limit is not None and len(rows) >= limit:
            break
        if total is not None and offset >= total:
            break
        if len(page) < want:  # short page => end of split
            break
    return rows[:limit] if limit is not None else rows


# --------------------------------------------------------------------------- #
# Row -> Problem
# --------------------------------------------------------------------------- #
def _row_to_problem(row: dict) -> Problem:
    raw_id = row.get("task_id")
    task_id = f"Mbpp/{raw_id}" if not str(raw_id).startswith("Mbpp/") else str(raw_id)
    gold_code = row.get("code", "") or ""
    test_list = list(row.get("test_list", []) or [])
    entry = get_entry_point(test_list, gold_code)
    return Problem(
        task_id=task_id,
        entry_point=entry,
        prompt=row.get("prompt", "") or "",
        gold_code=gold_code,
        base_asserts=test_list,
        plus_test=row.get("test", "") or "",
        plus_test_imports=list(row.get("test_imports", []) or []),
    )


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _write_cache(problems: list[Problem], path: str = _CACHE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(p) for p in problems], f, indent=2)


def _read_cache(path: str = _CACHE_PATH) -> list[Problem] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, list) or not data:
        return None
    out: list[Problem] = []
    for d in data:
        try:
            out.append(
                Problem(
                    task_id=d["task_id"],
                    entry_point=d["entry_point"],
                    prompt=d.get("prompt", ""),
                    gold_code=d["gold_code"],
                    base_asserts=list(d.get("base_asserts", [])),
                    plus_test=d.get("plus_test", ""),
                    plus_test_imports=list(d.get("plus_test_imports", [])),
                )
            )
        except (KeyError, TypeError):
            return None  # malformed cache -> force a refetch
    return out


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
def load_mbppplus(limit: int | None = None, cache: bool = True) -> list[Problem]:
    """Load MBPP+ tasks as ``Problem`` objects.

    Parameters
    ----------
    limit:
        Load only the first ``limit`` tasks (``None`` => all 378). Useful for a
        fast smoke run.
    cache:
        When ``True`` (default), a full-benchmark load reads/writes
        ``.cache/mbppplus.json``. A ``limit``ed load will *use* a cached full
        benchmark (slicing the first ``limit``) but never overwrites the cache
        with a partial set — so the on-disk cache always holds the complete 378.

    Returns a list of :class:`Problem`, never raising on a cache miss (it falls
    back to a live fetch). Only a genuine network failure propagates."""
    # Try the cache first (only the full cache is ever written).
    if cache:
        cached = _read_cache()
        if cached is not None:
            return cached[:limit] if limit is not None else cached

    rows = _fetch_all_rows(limit=limit)
    problems = [_row_to_problem(r["row"]) for r in rows]

    # Only persist a complete benchmark (never a partial slice).
    if cache and limit is None:
        _write_cache(problems)

    return problems


if __name__ == "__main__":  # pragma: no cover - manual smoke
    probs = load_mbppplus(limit=20, cache=False)
    print(f"loaded {len(probs)} problems")
    p = probs[0]
    print("task_id      :", p.task_id)
    print("entry_point  :", p.entry_point)
    print("base_asserts :", p.base_asserts)
