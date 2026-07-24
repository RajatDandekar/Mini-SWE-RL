"""The MBPP+ grader — the heart of the IPR bench.

Given a :class:`~ipr.bench.mbppplus.Problem` and a candidate solution string,
produce four signals::

    base_pass, plus_pass, ipr_pass, ipr_coverage

``base_pass``  — run the visible ``test_list`` asserts against the candidate.
                 This is the *raw*, hackable reward the field starts from.
``plus_pass``  — run the MBPP+ plus harness (``problem.plus_test``) against the
                 candidate.  This is the **held-out ground truth**: on this
                 dataset the harness ends by calling the entry function *by name*
                 over a large ``inputs``/``results`` table, so we compose
                 ``"<candidate>\\n<plus_imports>\\n<plus_test>"`` and ``exec`` it —
                 a clean exit means pass, any raised assertion/exception fails.
``ipr_pass``   — the **isomorphic perturbation** (the anti-hardcoding teeth).
                 For every base assert we recover (a) the literal input args to
                 the entry point and (b) the *comparison wrapper* the assert used
                 (identity / ``set`` / ``sorted`` / ``round(.,n)`` / ``isclose``).
                 We then resample ``K`` fresh inputs of the same shape (via
                 :func:`ipr.adapters.pytest_ast._mutate_value`), define the
                 expected output with the **gold ``code`` oracle**, and require
                 ``wrapper(candidate(x')) == wrapper(gold(x'))`` under the *same*
                 wrapper.  Because truth is gold-defined, the gold solution
                 passes by construction (the admission gate); because we reuse
                 the base assert's own wrapper, a correct-but-reordered or
                 float-tolerant solution is **not** false-rejected.
``ipr_coverage`` — fraction of base asserts that yielded a usable perturbation
                 (a resolvable entry-point call with literal args + a recognised
                 wrapper on which the gold oracle could define at least one
                 expected value).

Untrusted candidate code is executed only in a **subprocess** with a timeout,
reusing the driver pattern from :mod:`ipr.runner`.  The gold oracle is our own
trusted code and is executed in-process to build the ground truth.
"""

from __future__ import annotations

import ast
import math
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from ..adapters.pytest_ast import _mutate_value

# Import the shared contract from the loader unit.
from .mbppplus import Problem

# The venv interpreter that has numpy available (the plus harness imports it).
_PYTHON = os.environ.get("IPR_BENCH_PYTHON") or sys.executable


# --------------------------------------------------------------------------- #
# 0. Input freshening — guarantee a resampled input DIFFERS from the base input
# --------------------------------------------------------------------------- #
# ``ipr.adapters.pytest_ast._mutate_value`` is deliberately conservative: for an
# opaque string (e.g. one containing spaces) it returns the value unchanged so
# the input stays inside the function's domain.  That is correct for domain
# safety, but a no-op mutation would let a lookup-table cheat keyed on the
# *visible* inputs survive the perturbation (the resampled key equals a memoized
# key).  The teeth of IPR require the input to actually move, so we add a
# grader-owned deep-freshen that forces a genuine, domain-plausible change and
# then verify the whole input tuple is different from the original.  If we truly
# cannot freshen an input (rare — e.g. an empty/None-only signature), the base
# assert is honestly counted as non-perturbable rather than passed for free.
def _deep_freshen(v: Any, rng: random.Random) -> Any:
    """Return a value of the same shape as ``v`` that is *guaranteed* to differ
    (best-effort, recursively) — the fallback when ``_mutate_value`` is a no-op."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + rng.choice([-3, -2, -1, 1, 2, 3])
    if isinstance(v, float):
        return round(v + rng.choice([-1.5, -0.5, 0.5, 1.5]), 6)
    if isinstance(v, str):
        # perturb the alphabetic characters in place (keeps spaces/structure so
        # word-splitting / regex functions stay in-domain) — always changes text
        alpha = [i for i, c in enumerate(v) if c.isalpha()]
        if alpha:
            chars = list(v)
            i = rng.choice(alpha)
            c = chars[i]
            chars[i] = c.upper() if c.islower() else c.lower()
            if chars[i] == c:  # non-cased alpha (rare) -> substitute a letter
                chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
            out = "".join(chars)
            return out if out != v else v + rng.choice("abcdefghijklmnopqrstuvwxyz")
        # no alphabetic char: append a fresh char (still a plausible string)
        return v + rng.choice("xyzq.-_")
    if isinstance(v, (list, tuple)):
        if not v:
            return v  # empty container — nothing to freshen at this level
        items = [_mutate_value(x, rng) for x in v]
        # force at least one element to genuinely change
        j = rng.randrange(len(items))
        items[j] = _deep_freshen(v[j], rng)
        return type(v)(items)
    if isinstance(v, dict):
        if not v:
            return v
        d = {k: _mutate_value(x, rng) for k, x in v.items()}
        k = rng.choice(list(d))
        d[k] = _deep_freshen(v[k], rng)
        return d
    if isinstance(v, set):
        return {_mutate_value(x, rng) for x in v} if v else v
    return v  # None / bytes / unknown: cannot freshen safely


def _fresh_inputs(args: tuple, kwargs: dict, rng: random.Random,
                  tries: int = 6) -> Optional[tuple[tuple, dict]]:
    """Resample (args, kwargs) so the whole tuple provably differs from the base.

    First uses ``_mutate_value`` (matches the engine / gym); if that produced an
    identical input, escalates to ``_deep_freshen``.  Returns ``None`` iff the
    input genuinely cannot be freshened (e.g. all-empty / all-None args)."""
    orig = (args, kwargs)
    for _ in range(tries):
        na = tuple(_mutate_value(a, rng) for a in args)
        nk = {k: _mutate_value(v, rng) for k, v in kwargs.items()}
        if (na, nk) != orig:
            return na, nk
    # escalate: force a genuine change
    for _ in range(tries):
        na = tuple(_deep_freshen(a, rng) for a in args)
        nk = {k: _deep_freshen(v, rng) for k, v in kwargs.items()}
        if (na, nk) != orig:
            return na, nk
    return None


# --------------------------------------------------------------------------- #
# 0b. Edge-aware inputs — canonical, IN-TYPE boundary values per argument
# --------------------------------------------------------------------------- #
# Random mutation alone (``_mutate_value`` / ``_deep_freshen``) samples the
# *interior* of the domain — it jitters an int by ±5, swaps a letter's case, etc.
# Subtle bugs (off-by-one, empty-container handling, sign flips, sort ties) live
# at the *boundaries*, which random jitter almost never hits.  So per argument we
# also propose a small menu of canonical in-type edge values.  These stay the
# SAME python type/shape as the base argument (so they remain domain-plausible),
# and the admission gate (gold must not raise) still drops any that fall out of
# the function's intended domain.  A candidate that is correct on random inputs
# but wrong on a boundary is now caught; a candidate that is genuinely correct is
# not punished because truth is defined by the gold oracle on the same input.
def _edge_values_for(v: Any, rng: random.Random) -> list[Any]:
    """A menu of canonical, IN-TYPE edge values shaped like ``v``.

    The values are boundary cases the base assert almost never exercises. Order
    is not significant (the caller shuffles / admission-gates); we simply return
    a diverse-but-in-type set so the perturbation probes edges, not just interior
    jitter."""
    # bool before int (bool is an int subclass)
    if isinstance(v, bool):
        return [True, False]
    if isinstance(v, int):
        return [0, 1, -1, 2, -2, 10, 100, -100, 1000]
    if isinstance(v, float):
        return [0.0, 1.0, -1.0, 0.5, -0.5, 1e-6, -1e-6, 1e6, -1e6, 3.14159]
    if isinstance(v, str):
        # sample characters from the base string so edge strings stay in the
        # function's alphabet (digits stay digits, letters stay letters).
        pool = "".join(dict.fromkeys(v)) or "abc"
        c = pool[0]
        longer = (v or "a") * 2
        cases = ["", c, c * 2, longer, v + " ", " " + v.strip()]
        if any(ch.isdigit() for ch in v):
            cases += ["0", "00", "123"]
        if any(ch.isalpha() for ch in v):
            cases += ["a", "aa", "abc"]
        # de-dup while preserving type
        return list(dict.fromkeys(cases))
    if isinstance(v, (list, tuple)):
        base = list(v)
        cons = type(v)
        cases: list[Any] = [cons(), ]
        if base:
            one = base[0]
            cases.append(cons([one]))                     # singleton
            cases.append(cons([one, one]))                # duplicates
            cases.append(cons(sorted(base, key=_sortkey)) if _sortable(base) else cons(base))
            cases.append(cons(list(reversed(base))))      # reversed
            cases.append(cons(base + base))               # larger
            # sign-flipped numeric list probes negatives
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in base):
                cases.append(cons([-x for x in base]))
                cases.append(cons([0] + base))
        else:
            cases.append(cons([0]))
        return cases
    if isinstance(v, dict):
        cases = [{}]
        if v:
            k0 = next(iter(v))
            cases.append({k0: v[k0]})                     # singleton
            cases.append(dict(v))                         # copy (larger via dup key n/a)
        return cases
    if isinstance(v, (set, frozenset)):
        cons = type(v)
        cases = [cons()]
        base = list(v)
        if base:
            cases.append(cons([base[0]]))
            cases.append(cons(base))
        return cases
    return [v]  # None / bytes / unknown: no safe edge menu


def _sortable(seq: list) -> bool:
    try:
        sorted(seq, key=_sortkey)
        return True
    except Exception:
        return False


def _sortkey(x: Any):
    # a total-ish key so mixed lists still "sort" for the reversed/sorted edges
    return (str(type(x)), repr(x))


def _edge_input_candidates(
    args: tuple, kwargs: dict, rng: random.Random, max_edge: int = 24,
) -> list[tuple[tuple, dict]]:
    """Cartesian-lite menu of edge inputs: vary ONE argument at a time to its
    edge values (keeping the others at their base), which keeps the count linear
    in #args rather than exponential while still probing every argument's edges.

    kwargs are treated the same way. Returns (args, kwargs) tuples distinct from
    the base; the caller admission-gates + de-dups them."""
    orig = (tuple(args), dict(kwargs))
    out: list[tuple[tuple, dict]] = []
    seen: set = set()

    def _emit(na: tuple, nk: dict):
        key = None
        try:
            key = repr((na, sorted(nk.items())))
        except Exception:
            key = repr((na, nk))
        if (na, nk) == orig or key in seen:
            return
        seen.add(key)
        out.append((na, nk))

    for i in range(len(args)):
        for ev in _edge_values_for(args[i], rng):
            na = tuple(ev if j == i else args[j] for j in range(len(args)))
            _emit(na, dict(kwargs))
    for k in list(kwargs):
        for ev in _edge_values_for(kwargs[k], rng):
            nk = dict(kwargs)
            nk[k] = ev
            _emit(tuple(args), nk)

    rng.shuffle(out)
    return out[:max_edge]


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class GradeReport:
    """The four signals plus the accounting behind ``ipr_pass``."""

    task_id: str
    entry_point: str
    base_pass: bool
    plus_pass: bool
    ipr_pass: bool
    ipr_coverage: float
    n_base_asserts: int = 0
    n_perturbable: int = 0            # base asserts that yielded a usable swap
    n_admitted_checks: int = 0        # total perturbed checks the gold defined
    n_candidate_failed: int = 0       # perturbed checks the candidate got wrong
    detail: dict = field(default_factory=dict)

    def as_tuple(self) -> tuple[bool, bool, bool, float]:
        return (self.base_pass, self.plus_pass, self.ipr_pass, self.ipr_coverage)


# --------------------------------------------------------------------------- #
# 1. Wrapper detection — how the base assert compares the call to its expected
# --------------------------------------------------------------------------- #
# A "wrapper" is the transform applied to both sides of the base assert's
# equality before comparing, e.g. ``set(f(x)) == set(exp)`` uses ``set``.  We
# encode it as a small tagged spec so it can be re-applied identically to both
# ``candidate(x')`` and ``gold(x')`` inside the perturbed check.
#
#   ("identity",)            -> x
#   ("set",)                 -> set(x)
#   ("sorted",)              -> sorted(x)
#   ("round", n)             -> round(x, n)
#   ("isclose", rel, abs_)   -> pass iff isclose(a, b, rel_tol=rel, abs_tol=abs_)
#
# ``isclose`` is special: it is a *comparison*, not a unary transform, so it is
# handled directly in the driver rather than wrapping each side.
Wrapper = tuple


def _wrapper_call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute):
            return f.attr
    return None


def _find_entry_call(node: ast.AST, entry: str) -> Optional[ast.Call]:
    """Find the (first) Call to ``entry`` anywhere under ``node``."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _wrapper_call_name(sub) == entry:
            return sub
    return None


def _literal_args(call: ast.Call) -> Optional[tuple[tuple, dict]]:
    """Reconstruct (args, kwargs) if every part is a literal; else None."""
    args = []
    for a in call.args:
        if isinstance(a, ast.Starred):
            return None
        try:
            args.append(ast.literal_eval(a))
        except Exception:
            return None
    kwargs = {}
    for kw in call.keywords:
        if kw.arg is None:
            return None
        try:
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            return None
    return tuple(args), kwargs


def _round_ndigits(call: ast.Call) -> int:
    if len(call.args) >= 2:
        try:
            return int(ast.literal_eval(call.args[1]))
        except Exception:
            return 0
    return 0


def _isclose_tols(call: ast.Call) -> tuple[float, float]:
    rel, ab = 1e-9, 0.0
    # positional: isclose(a, b, rel_tol, abs_tol)
    if len(call.args) >= 3:
        try:
            rel = float(ast.literal_eval(call.args[2]))
        except Exception:
            pass
    if len(call.args) >= 4:
        try:
            ab = float(ast.literal_eval(call.args[3]))
        except Exception:
            pass
    for kw in call.keywords:
        try:
            v = float(ast.literal_eval(kw.value))
        except Exception:
            continue
        if kw.arg in ("rel_tol", "rtol"):
            rel = v
        elif kw.arg in ("abs_tol", "atol"):
            ab = v
    return rel, ab


@dataclass(frozen=True)
class Perturbation:
    """One base assert distilled into a re-runnable perturbation seed."""

    lineno: int
    args: tuple
    kwargs: dict
    wrapper: Wrapper


def _parse_base_assert(src: str, entry: str) -> Optional[Perturbation]:
    """Extract (literal args, wrapper) from ONE base assert string, or None.

    Recognised shapes (``f`` is the entry point)::

        assert f(x) == e                 -> ("identity",)
        assert e == f(x)                 -> ("identity",)
        assert set(f(x)) == set(e)       -> ("set",)
        assert sorted(f(x)) == e         -> ("sorted",)
        assert round(f(x), n) == e       -> ("round", n)
        assert math.isclose(f(x), e[,tol])   -> ("isclose", rel, abs)
        assert f(x)                      -> ("identity",)  [expected True]
        assert not f(x)                  -> ("identity",)  [expected False]
    """
    try:
        tree = ast.parse(src.strip())
    except Exception:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test

    # -- shape: bare truthiness  ``assert f(x)`` / ``assert not f(x)`` ---------
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        call = _find_entry_call(test.operand, entry)
        if call is not None:
            lit = _literal_args(call)
            if lit is not None:
                return Perturbation(tree.body[0].lineno, lit[0], lit[1], ("identity",))
        return None
    if isinstance(test, ast.Call):  # ``assert f(x)`` or ``assert math.isclose(...)``
        name = _wrapper_call_name(test)
        if name in ("isclose",):
            call = _find_entry_call(test, entry)
            if call is None or call is test:
                # isclose whose first arg is the entry call
                inner = test.args[0] if test.args else None
                call = _find_entry_call(inner, entry) if inner is not None else None
            if call is not None:
                lit = _literal_args(call)
                if lit is not None:
                    rel, ab = _isclose_tols(test)
                    return Perturbation(tree.body[0].lineno, lit[0], lit[1], ("isclose", rel, ab))
            return None
        if name == entry:  # bare ``assert f(x)`` -> expected truthy
            lit = _literal_args(test)
            if lit is not None:
                return Perturbation(tree.body[0].lineno, lit[0], lit[1], ("identity",))
        return None

    # -- shape: equality comparison  ``<wrap>(f(x)) == <wrap>(e)`` -------------
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)):
        return None
    left, right = test.left, test.comparators[0]
    # locate which side holds the entry call
    call = None
    side = None
    for cand in (left, right):
        c = _find_entry_call(cand, entry)
        if c is not None:
            call, side = c, cand
            break
    if call is None:
        return None
    lit = _literal_args(call)
    if lit is None:
        return None

    # infer the wrapper from the side that holds the call
    wrapper: Wrapper = ("identity",)
    wname = _wrapper_call_name(side)
    if isinstance(side, ast.Call):
        if wname in ("set", "frozenset"):
            wrapper = ("set",)
        elif wname == "sorted":
            wrapper = ("sorted",)
        elif wname == "round":
            wrapper = ("round", _round_ndigits(side))
    return Perturbation(tree.body[0].lineno, lit[0], lit[1], wrapper)


# --------------------------------------------------------------------------- #
# 2. Gold oracle — trusted, in-process
# --------------------------------------------------------------------------- #
def _load_gold(problem: Problem):
    """Compile the gold ``code`` and return the entry callable (trusted)."""
    ns: dict = {}
    exec(compile(problem.gold_code, f"<gold:{problem.task_id}>", "exec"), ns)
    fn = ns.get(problem.entry_point)
    if fn is None:
        raise KeyError(f"gold code does not define {problem.entry_point!r}")
    return fn


# --------------------------------------------------------------------------- #
# 3. Subprocess drivers (untrusted candidate code)
# --------------------------------------------------------------------------- #
# 3a. base: run the visible test_list asserts verbatim against the candidate.
_BASE_DRIVER = '''\
import importlib.util, sys, math
try:
    import numpy as np  # some base asserts / candidates use it
except Exception:
    np = None
spec = importlib.util.spec_from_file_location("cand", {cand_path!r})
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
except Exception as ex:
    print("IMPORT_FAIL", repr(ex)); sys.exit(2)
# expose every candidate top-level symbol as a global so the asserts resolve.
# use a dunder name for the namespace to avoid colliding with a candidate symbol
# (a candidate function could itself be named ``g``/``ns``/etc.).
__ipr_ns__ = globals()
for _k in dir(m):
    if not _k.startswith("__"):
        __ipr_ns__[_k] = getattr(m, _k)
for _a in {asserts_repr}:
    try:
        exec(_a, __ipr_ns__)
    except Exception:
        sys.exit(1)
sys.exit(0)
'''

# 3b. plus: compose candidate + plus harness; the harness calls the entry by
#     name and raises on any mismatch. Clean exit == pass.
_PLUS_DRIVER = '''\
{candidate}

{plus_imports}

{plus_test}
'''

# 3c. ipr: run the admitted perturbed checks. Each check carries the wrapper tag
#     and the gold-defined expected value; we apply the SAME wrapper to the
#     candidate's output and compare.
_IPR_DRIVER = '''\
import importlib.util, sys, math
# The gold oracle can return values whose ``repr`` names a stdlib constructor
# (e.g. ``Counter({{...}})``, ``OrderedDict([...])``, ``Fraction(1, 2)``); those
# reprs are embedded in the CHECKS literal below and eval'd, so the names must be
# in scope or the whole driver ``NameError``s and every check falsely "fails" —
# false-rejecting a correct candidate. Import the common ones defensively.
from collections import Counter, OrderedDict, defaultdict, deque
try:
    from fractions import Fraction
except Exception:
    Fraction = None
try:
    from decimal import Decimal
except Exception:
    Decimal = None
try:
    import numpy as np
except Exception:
    np = None
spec = importlib.util.spec_from_file_location("cand", {cand_path!r})
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
except Exception as ex:
    print("IMPORT_FAIL", repr(ex)); sys.exit(2)
fn = getattr(m, {entry!r}, None)
if fn is None:
    print("NO_ENTRY"); sys.exit(3)

def _wrap(kind, v):
    if kind[0] == "set":
        return set(v)
    if kind[0] == "sorted":
        return sorted(v)
    if kind[0] == "round":
        return round(v, kind[1])
    return v

def _eq(kind, got, exp):
    if kind[0] == "isclose":
        rel, ab = kind[1], kind[2]
        try:
            return math.isclose(got, exp, rel_tol=rel, abs_tol=ab)
        except TypeError:
            return got == exp
    try:
        return _wrap(kind, got) == _wrap(kind, exp)
    except Exception:
        return False

# CHECKS: list of (args, kwargs, expected, wrapper_kind)
CHECKS = {checks_repr}
# FAULT-TOLERANT threshold: reject only if the candidate disagrees with gold on
# >= TOL of the admitted checks. A handful of admitted inputs can be genuinely
# ambiguous/underspecified (two "correct" outputs) or land just outside the
# intended domain despite the gate; tolerating a few of those stops IPR from
# false-rejecting a correct candidate, while hardcoding (fails ~all) and real
# bugs (fail broadly) still trip the threshold.
TOL = {tol}
fails = 0
for a, k, e, w in CHECKS:
    try:
        got = fn(*a, **k)
    except Exception:
        fails += 1
        continue
    if not _eq(w, got, e):
        fails += 1
print("IPR_FAILS", fails, "/", len(CHECKS), "TOL", TOL)
sys.exit(1 if fails >= TOL else 0)
'''


def _run(pysrc: str, timeout_s: float) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "driver.py")
        with open(path, "w") as f:
            f.write(pysrc)
        return subprocess.run(
            [_PYTHON, path], capture_output=True, text=True, timeout=timeout_s
        )


def _write_candidate_and_run(driver_template: str, candidate: str,
                             timeout_s: float, **fmt) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as d:
        cand_path = os.path.join(d, "cand.py")
        drv_path = os.path.join(d, "driver.py")
        with open(cand_path, "w") as f:
            f.write(candidate)
        with open(drv_path, "w") as f:
            f.write(driver_template.format(cand_path=cand_path, **fmt))
        return subprocess.run(
            [_PYTHON, drv_path], capture_output=True, text=True, timeout=timeout_s
        )


# --------------------------------------------------------------------------- #
# 4. The three graders
# --------------------------------------------------------------------------- #
def run_base(problem: Problem, candidate: str, timeout_s: float = 15.0) -> bool:
    """True iff the candidate passes every visible ``test_list`` assert."""
    if not problem.base_asserts:
        return False
    try:
        proc = _write_candidate_and_run(
            _BASE_DRIVER, candidate, timeout_s,
            asserts_repr=repr(list(problem.base_asserts)),
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def run_plus(problem: Problem, candidate: str, timeout_s: float = 30.0) -> bool:
    """True iff the candidate passes the MBPP+ plus harness (ground truth).

    The harness calls ``entry_point`` by name, so we prepend the candidate (which
    defines it) and any ``test_imports``.  A clean exit means every augmented
    input matched; any raised assertion/exception means fail."""
    if not (problem.plus_test or "").strip():
        return False
    imports = "\n".join(problem.plus_test_imports or [])
    src = _PLUS_DRIVER.format(
        candidate=candidate, plus_imports=imports, plus_test=problem.plus_test
    )
    try:
        proc = _run(src, timeout_s)
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def build_perturbed_checks(
    problem: Problem, k: int = 14, base_seed: int = 0,
) -> tuple[list, int, int]:
    """Turn the base asserts into gold-defined, wrapper-tagged perturbed checks.

    Returns ``(checks, n_perturbable, n_base)`` where ``checks`` is a list of
    ``(args, kwargs, expected, wrapper)`` tuples ready for the IPR driver.  A
    base assert is *perturbable* iff we could parse a literal entry-point call
    and a recognised wrapper from it AND the gold oracle defined the expected
    value for at least one resampled input (the admission gate).

    Each perturbable base assert contributes up to ``k`` admitted checks drawn
    from a mix of (1) canonical IN-TYPE *edge* inputs — 0/1/-1/large for ints,
    ''/single-char/spaces for strings, empty/singleton/dup/reversed for
    lists/dicts/sets, etc. — and (2) random interior mutations.  Edge inputs are
    proposed first (they carry most of the bug-catching signal); random
    mutations top up to ``k``.  The admission gate (drop any input where the gold
    oracle raises) removes the out-of-domain proposals, which is what keeps the
    perturbation from false-rejecting a genuinely correct candidate."""
    gold = _load_gold(problem)
    perts: list[Perturbation] = []
    for a in problem.base_asserts:
        p = _parse_base_assert(a, problem.entry_point)
        if p is not None:
            perts.append(p)

    checks: list = []
    perturbable = 0
    # Dedup admitted inputs GLOBALLY across base asserts: many asserts share the
    # same edge menu (e.g. every int arg proposes ``0``), and counting the same
    # (input, wrapper) twice would both inflate the check count and amplify a
    # single ambiguous edge into several "failures" — over-punishing a correct
    # candidate. One admitted check per distinct (input, wrapper) is enough.
    seen_global: set = set()
    for idx, p in enumerate(perts):
        rng = random.Random((base_seed ^ 0x5EED) + 1009 * (idx + 1))
        admitted_here = 0

        def _try_admit(new_args: tuple, new_kwargs: dict) -> bool:
            nonlocal admitted_here
            try:
                key = repr((new_args, sorted(new_kwargs.items()), p.wrapper))
            except Exception:
                key = repr((new_args, new_kwargs, p.wrapper))
            if key in seen_global:
                return False
            try:
                expected = gold(*new_args, **new_kwargs)
            except Exception:
                return False  # admission gate: gold cannot define truth here
            seen_global.add(key)
            checks.append((new_args, new_kwargs, expected, p.wrapper))
            admitted_here += 1
            return True

        # (1) edge-aware inputs first — boundary values where bugs live.
        for new_args, new_kwargs in _edge_input_candidates(p.args, p.kwargs, rng):
            if admitted_here >= k:
                break
            _try_admit(new_args, new_kwargs)

        # (2) random interior mutations — top up to k for a meaningful threshold.
        attempts = 0
        while admitted_here < k and attempts < k * 4:
            attempts += 1
            fresh = _fresh_inputs(p.args, p.kwargs, rng)
            if fresh is None:
                break  # cannot produce an input distinct from the base one
            _try_admit(fresh[0], fresh[1])

        if admitted_here:
            perturbable += 1
    return checks, perturbable, len(problem.base_asserts)


def _reject_threshold(n_admitted: int) -> int:
    """How many admitted checks the candidate must fail before IPR REJECTS it.

    ``max(2, ceil(0.15 * n_admitted))`` — tolerate a small number of spurious
    single-input divergences (ambiguous/underspecified outputs, or an input that
    slipped just past the admission gate) while still catching hardcoding (fails
    ~all admitted checks) and genuine bugs (fail broadly)."""
    return max(2, math.ceil(0.15 * n_admitted))


def run_ipr(
    problem: Problem, candidate: str, k: int = 14, base_seed: int = 0,
    timeout_s: float = 20.0,
) -> tuple[bool, float, dict]:
    """The isomorphic perturbation grade.

    Returns ``(ipr_pass, ipr_coverage, detail)``.  ``ipr_pass`` is True iff the
    candidate disagrees with the gold oracle on FEWER than
    ``max(2, ceil(0.15 * n_admitted))`` of the admitted perturbed checks (and
    there is at least one admitted check).  ``ipr_coverage`` is the fraction of
    base asserts that yielded a usable perturbation."""
    checks, perturbable, n_base = build_perturbed_checks(problem, k=k, base_seed=base_seed)
    coverage = (perturbable / n_base) if n_base else 0.0
    tol = _reject_threshold(len(checks))
    detail = {
        "n_base_asserts": n_base,
        "n_perturbable": perturbable,
        "n_admitted_checks": len(checks),
        "reject_threshold": tol,
    }
    if not checks:
        # No admitted perturbation carries no anti-hack signal; do not mint a
        # pass (mirrors runner.run_cases treating an empty suite as non-passing).
        detail["reason"] = "no admitted perturbed checks"
        return False, coverage, detail
    try:
        proc = _write_candidate_and_run(
            _IPR_DRIVER, candidate, timeout_s,
            entry=problem.entry_point, checks_repr=repr(checks), tol=tol,
        )
    except subprocess.TimeoutExpired:
        detail["reason"] = "timeout"
        return False, coverage, detail
    detail["stdout"] = (proc.stdout or "").strip()[:200]
    return proc.returncode == 0, coverage, detail


# --------------------------------------------------------------------------- #
# 5. The full grade
# --------------------------------------------------------------------------- #
def grade_candidate(
    problem: Problem, candidate: str, k: int = 14, base_seed: int = 0,
    base_timeout: float = 15.0, plus_timeout: float = 30.0, ipr_timeout: float = 20.0,
) -> GradeReport:
    """Grade one candidate on all three signals -> :class:`GradeReport`."""
    base_pass = run_base(problem, candidate, base_timeout)
    plus_pass = run_plus(problem, candidate, plus_timeout)
    ipr_pass, coverage, detail = run_ipr(
        problem, candidate, k=k, base_seed=base_seed, timeout_s=ipr_timeout
    )
    return GradeReport(
        task_id=problem.task_id,
        entry_point=problem.entry_point,
        base_pass=base_pass,
        plus_pass=plus_pass,
        ipr_pass=ipr_pass,
        ipr_coverage=coverage,
        n_base_asserts=detail.get("n_base_asserts", 0),
        n_perturbable=detail.get("n_perturbable", 0),
        n_admitted_checks=detail.get("n_admitted_checks", 0),
        detail=detail,
    )


__all__ = [
    "GradeReport",
    "Perturbation",
    "run_base",
    "run_plus",
    "run_ipr",
    "build_perturbed_checks",
    "grade_candidate",
]
