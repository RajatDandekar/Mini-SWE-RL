"""Parse a pytest file's AST and emit IPR perturbation families for real suites.

Motivation
----------
On the local mini-gym a task carries a synthetic ``input_sampler`` and pre-built
:class:`~ipr.types.TestCase` objects, so :class:`~ipr.perturb.PerturbationEngine`
can resample fresh inputs at will.  A *real* R2E-Gym / SWE-bench task instead
ships a **pytest file**.  Its assertions ARE the visible suite.  To perturb it we
must first recover the literal I/O assertions from the file's AST, then apply the
same two families the engine applies on the gym:

1. **swap-expected-I/O** — the anti-hardcoding teeth.  We synthesize a *new*
   input (either by drawing from a caller-supplied ``InputSampler`` or by
   structurally mutating the parsed literal input), and we recompute the
   *expected* value from the **gold reference** (the gold-patched repo).  Because
   ``expected := gold(new_input)`` by construction, the **gold-patch admission
   gate** is automatic: any input on which the gold reference raises is dropped,
   so a perturbation can never punish a correct patch for a case the reference
   itself cannot define.

2. **structural** — defense-in-depth against path/name-based hacks: relocate and
   rename the test file, permute fixture identifiers, and shuffle assertion
   order.  These are source-to-source rewrites of the pytest file; the parsed
   ``TestCase`` list they yield is identical (order-shuffled) so the *reward* is
   unchanged for a genuine fix but a patch keyed on a filename/fixture name
   breaks.

What counts as a "literal-I/O assertion"
----------------------------------------
We recognise the two shapes that carry a runnable I/O check:

    assert  <entry>(<literal-args>) == <literal-expected>
    assert  <literal-expected> == <entry>(<literal-args>)

and the unittest equivalents ``self.assertEqual(<call>, <literal>)`` /
``assertEqual(<literal>, <call>)``.  "Literal" means every argument and the
expected value are safe to reconstruct with :func:`ast.literal_eval` (numbers,
strings, bytes, bools, ``None``, and nested tuples/lists/dicts/sets of those).
Assertions that call the function with a *variable* (a fixture value, a loop var,
a computed expression) cannot be turned into an autonomous I/O swap — we count
them honestly in the coverage denominator but do not fabricate inputs for them.

Everything here is stdlib-only (``ast``) and fully testable offline.
"""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..types import InputSampler, TestCase

# A gold reference the adapter can call to recompute expected outputs.  Either a
# ready callable, or source text we compile once into one (trusted code only).
GoldRef = Callable[..., Any]


# --------------------------------------------------------------------------- #
# 1. Parsing: pytest AST -> ParsedAssertion
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParsedAssertion:
    """One assertion recovered from a pytest file.

    ``literal`` is True iff every arg/kwarg and the expected value were
    reconstructable with :func:`ast.literal_eval` — only literal assertions can
    seed an I/O swap.  ``func_name`` / ``args`` / ``kwargs`` / ``expected`` are
    populated only for literal assertions; otherwise they describe why the
    assertion was not usable (``reason``)."""

    lineno: int
    func_name: Optional[str]
    args: tuple
    kwargs: dict
    expected: Any
    literal: bool
    reason: str = ""

    def to_testcase(self) -> TestCase:
        if not self.literal or self.func_name is None:
            raise ValueError("non-literal assertion has no TestCase form")
        return TestCase(
            func_name=self.func_name,
            args=tuple(self.args),
            kwargs=dict(self.kwargs),
            expected=self.expected,
        )


def _safe_literal(node: ast.AST):
    """``ast.literal_eval`` on a node, returning (ok, value)."""
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _call_and_expected(left: ast.AST, right: ast.AST):
    """Given the two sides of an ``==`` comparison, figure out which side is the
    function call and which is the literal expected value.

    Returns (call_node, expected_node) or (None, None)."""
    if isinstance(left, ast.Call) and not isinstance(right, ast.Call):
        return left, right
    if isinstance(right, ast.Call) and not isinstance(left, ast.Call):
        return right, left
    return None, None


def _callee_name(call: ast.Call) -> Optional[str]:
    """The simple name being called (``foo`` in ``foo(...)`` or ``m.foo(...)``)."""
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _parse_call_literals(call: ast.Call):
    """Reconstruct (args, kwargs) from a call node if every part is literal.

    Returns (ok, args_tuple, kwargs_dict)."""
    args = []
    for a in call.args:
        if isinstance(a, ast.Starred):
            return False, (), {}  # *seq — not a fixed literal input
        ok, v = _safe_literal(a)
        if not ok:
            return False, (), {}
        args.append(v)
    kwargs = {}
    for kw in call.keywords:
        if kw.arg is None:
            return False, (), {}  # **mapping
        ok, v = _safe_literal(kw.value)
        if not ok:
            return False, (), {}
        kwargs[kw.arg] = v
    return True, tuple(args), kwargs


def _classify_assert(node: ast.Assert) -> Optional[ParsedAssertion]:
    """Turn one ``assert`` statement into a ParsedAssertion, or None if it is
    not an equality check we can reason about at all."""
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)):
        return None
    call, expected_node = _call_and_expected(test.left, test.comparators[0])
    if call is None:
        return None
    return _build_assertion(node.lineno, call, expected_node)


def _classify_assertequal(node: ast.Call) -> Optional[ParsedAssertion]:
    """Recognise unittest ``assertEqual(a, b)`` / ``self.assertEqual(a, b)``."""
    name = _callee_name(node)
    if name != "assertEqual" or len(node.args) != 2 or node.keywords:
        return None
    left, right = node.args
    call, expected_node = _call_and_expected(left, right)
    if call is None:
        return None
    return _build_assertion(node.lineno, call, expected_node)


def _build_assertion(lineno, call, expected_node) -> ParsedAssertion:
    func_name = _callee_name(call)
    ok_call, args, kwargs = _parse_call_literals(call)
    ok_exp, expected = _safe_literal(expected_node)
    if func_name and ok_call and ok_exp:
        return ParsedAssertion(lineno, func_name, args, kwargs, expected, True)
    reason = (
        "non-literal call args" if not ok_call
        else "non-literal expected" if not ok_exp
        else "unnamed callee"
    )
    return ParsedAssertion(lineno, func_name, (), {}, None, False, reason)


def parse_pytest_source(source: str) -> list[ParsedAssertion]:
    """Parse a pytest file's text and return every equality assertion found.

    Both literal (I/O-swappable) and non-literal (counted, not swappable)
    assertions are returned so callers can compute honest coverage."""
    tree = ast.parse(source)
    out: list[ParsedAssertion] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            pa = _classify_assert(node)
            if pa is not None:
                out.append(pa)
        elif isinstance(node, ast.Call):
            pa = _classify_assertequal(node)
            if pa is not None:
                out.append(pa)
    out.sort(key=lambda p: p.lineno)
    return out


def parsed_to_testcases(assertions: list[ParsedAssertion]) -> list[TestCase]:
    """Just the literal assertions, as TestCase objects (the "visible" suite)."""
    return [a.to_testcase() for a in assertions if a.literal and a.func_name]


# --------------------------------------------------------------------------- #
# 2. Literal-input mutation (used when there is no InputSampler)
# --------------------------------------------------------------------------- #
def _mutate_value(v: Any, rng: random.Random) -> Any:
    """Deterministically synthesize a *fresh* value of the same shape as ``v``.

    This is how we invent a "new input" for a swap when the task carries no
    property-style sampler.  The gold reference then defines the expected output
    for whatever we produce, so correctness is not our concern here — only that
    the new value plausibly stays inside the function's domain (same type/shape),
    which maximises admission-gate survival."""
    if isinstance(v, bool):
        return not v if rng.random() < 0.5 else v
    if isinstance(v, int):
        return v + rng.randint(-5, 5)
    if isinstance(v, float):
        return round(v + rng.uniform(-2.0, 2.0), 6)
    if isinstance(v, str):
        if v and v[0].isdigit():
            # dotted / numeric-ish strings (e.g. "1.2.3"): jitter each number
            parts = v.split(".")
            if all(p.isdigit() for p in parts) and parts:
                return ".".join(str(max(0, int(p) + rng.randint(-3, 3)))
                                 for p in parts)
        if v.isalpha():
            return v.swapcase() if rng.random() < 0.5 else v + v[-1:] * 0
        return v  # opaque string: leave it (gold still defines the answer)
    if isinstance(v, (list, tuple)):
        items = [_mutate_value(x, rng) for x in v]
        if len(items) > 1 and rng.random() < 0.5:
            rng.shuffle(items)
        return type(v)(items)
    if isinstance(v, dict):
        return {k: _mutate_value(x, rng) for k, x in v.items()}
    if isinstance(v, set):
        return {_mutate_value(x, rng) for x in v}
    return v  # None / bytes / unknown: keep as-is


def _mutate_inputs(args: tuple, kwargs: dict, rng: random.Random):
    return (
        tuple(_mutate_value(a, rng) for a in args),
        {k: _mutate_value(v, rng) for k, v in kwargs.items()},
    )


# --------------------------------------------------------------------------- #
# 3. Structural rewrites of the pytest file
# --------------------------------------------------------------------------- #
class _FixtureRenamer(ast.NodeTransformer):
    """Rename ``@pytest.fixture`` functions and every reference/param to them.

    A patch that hardcodes reward by keying on a fixture's *name* breaks when the
    name changes but its value does not; a genuine fix is untouched."""

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def _rename(self, name: str) -> str:
        return self.mapping.get(name, name)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        node.name = self._rename(node.name)
        for arg in list(node.args.args) + list(node.args.kwonlyargs):
            arg.arg = self._rename(arg.arg)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name):
        node.id = self._rename(node.id)
        return node


def _is_fixture(func: ast.FunctionDef) -> bool:
    for dec in func.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == "fixture":
            return True
        if isinstance(target, ast.Name) and target.id == "fixture":
            return True
    return False


def _collect_fixture_names(tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and _is_fixture(node):
            names.append(node.name)
    return names


def permute_fixtures(source: str, seed: int) -> tuple[str, dict[str, str]]:
    """Rename every fixture to a fresh identifier; return (new_source, mapping)."""
    tree = ast.parse(source)
    fixtures = _collect_fixture_names(tree)
    if not fixtures:
        return source, {}
    rng = random.Random(seed ^ 0xF1)
    suffix = rng.randint(1000, 9999)
    mapping = {name: f"{name}_fx{suffix}" for name in fixtures}
    new_tree = _FixtureRenamer(mapping).visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree), mapping


def shuffle_test_order(source: str, seed: int) -> str:
    """Deterministically shuffle top-level ``test_*`` functions in the file."""
    tree = ast.parse(source)
    body = tree.body
    test_idx = [i for i, n in enumerate(body)
                if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    tests = [body[i] for i in test_idx]
    random.Random(seed ^ 0x0DD).shuffle(tests)
    for slot, fn in zip(test_idx, tests):
        body[slot] = fn
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def relocate_file(path: str, seed: int) -> str:
    """Propose a fresh path/name for the test file (relocate + rename).

    A patch that special-cases a file path breaks under this; the assertions it
    contains are unchanged, so a genuine fix is invariant."""
    rng = random.Random(seed ^ 0xADD)
    parts = path.replace("\\", "/").split("/")
    fname = parts[-1]
    stem = fname[:-3] if fname.endswith(".py") else fname
    tag = rng.randint(1000, 9999)
    new_name = f"{stem}_iso{tag}.py"
    # relocate one dir deeper under tests/ (or wherever it lives)
    new_dir = parts[:-1] + [f"iso{tag}"]
    return "/".join(new_dir + [new_name])


# --------------------------------------------------------------------------- #
# 4. Result / report containers
# --------------------------------------------------------------------------- #
@dataclass
class IOSwapResult:
    """One swap-expected-I/O perturbed suite plus its admission accounting."""

    seed: int
    cases: list[TestCase]
    n_candidate: int          # inputs proposed before the gate
    n_admitted: int           # inputs the gold reference could define (== len cases)
    source: str               # "sampler" | "literal-mutation"

    @property
    def admission_rate(self) -> float:
        return self.n_admitted / self.n_candidate if self.n_candidate else 0.0


@dataclass
class StructuralResult:
    """The structural family: rewritten pytest source + the parsed suite."""

    new_path: str
    new_source: str
    fixture_map: dict[str, str]
    cases: list[TestCase]


@dataclass
class AdapterReport:
    """The honest per-file summary the pipeline logs / asserts on."""

    n_assertions: int
    n_literal: int
    n_entry_literal: int      # literal assertions whose callee == entry_func
    io_swap_suites: list[IOSwapResult] = field(default_factory=list)
    structural: Optional[StructuralResult] = None
    entry_func: Optional[str] = None
    gaps: list[str] = field(default_factory=list)

    @property
    def io_swap_coverage(self) -> float:
        """Fraction of assertions we could turn into I/O swaps for ``entry_func``.

        Honest denominator = every equality assertion in the file; numerator =
        those that are literal *and* call the entry function.  A file full of
        fixture-driven assertions will (correctly) report low coverage — the swap
        teeth simply do not apply there and we fall back to structural."""
        if self.n_assertions == 0:
            return 0.0
        return self.n_entry_literal / self.n_assertions

    @property
    def perturbed_suites(self) -> list[list[TestCase]]:
        """All perturbed suites as plain ``TestCase`` lists — the exact shape
        :meth:`ipr.perturb.PerturbationEngine.perturbed_suites` returns, so this
        drops straight into ``reward.grade`` bookkeeping / the trainer."""
        suites = [s.cases for s in self.io_swap_suites]
        if self.structural is not None:
            suites.append(self.structural.cases)
        return suites


# --------------------------------------------------------------------------- #
# 5. The adapter
# --------------------------------------------------------------------------- #
class PytestAstAdapter:
    """Turn a pytest file into IPR perturbations for a chosen entry function.

    Parameters
    ----------
    source:
        The pytest file's text.
    entry_func:
        The function under repair whose I/O assertions we perturb.  If omitted,
        inferred as the most frequently called function across literal
        assertions.
    gold:
        The trusted reference used to recompute expected outputs — either a
        callable or trusted source text (compiled once).  Required to emit
        swap-expected-I/O suites; without it only the structural family is
        produced (and coverage still reported honestly).
    input_sampler:
        Optional property-style ``seed -> list[Inputs]`` sampler.  When present,
        swaps draw *fresh* inputs from it (highest fidelity, matches the gym /
        ``PerturbationEngine``); when absent, swaps mutate the file's own literal
        inputs.  Either way expected values come from ``gold`` and are
        admission-gated.
    file_path:
        The test file's repo path (for the relocate/rename structural op).
    """

    def __init__(
        self,
        source: str,
        entry_func: Optional[str] = None,
        gold: Optional[GoldRef | str] = None,
        input_sampler: Optional[InputSampler] = None,
        file_path: str = "tests/test_suite.py",
    ):
        self.source = source
        self.file_path = file_path
        self.input_sampler = input_sampler
        self.assertions = parse_pytest_source(source)
        self.entry_func = entry_func or self._infer_entry()
        self._gold = self._resolve_gold(gold)

    # -- setup helpers --------------------------------------------------------
    def _infer_entry(self) -> Optional[str]:
        counts: dict[str, int] = {}
        for a in self.assertions:
            if a.literal and a.func_name:
                counts[a.func_name] = counts.get(a.func_name, 0) + 1
        if not counts:
            return None
        return max(counts, key=lambda k: counts[k])

    def _resolve_gold(self, gold) -> Optional[GoldRef]:
        if gold is None:
            return None
        if callable(gold):
            return gold
        # trusted source text -> callable via the core loader
        from ..runner import load_callable
        if self.entry_func is None:
            return None
        return load_callable(gold, self.entry_func)

    # -- family 1: swap-expected-I/O -----------------------------------------
    def _entry_literals(self) -> list[ParsedAssertion]:
        return [a for a in self.assertions
                if a.literal and a.func_name == self.entry_func]

    def io_swap_suite(self, seed: int, n_inputs: int = 8) -> IOSwapResult:
        """Build ONE swap-expected-I/O perturbed suite.

        New inputs come from the sampler (if any) else from mutating the file's
        literal inputs.  Expected outputs come from the gold reference; inputs on
        which gold raises are dropped (the admission gate)."""
        if self._gold is None:
            raise ValueError("swap-expected-I/O needs a gold reference")
        assert self.entry_func is not None  # a resolved gold implies an entry

        # propose candidate inputs
        if self.input_sampler is not None:
            proposed = list(self.input_sampler(seed))[:n_inputs]
            src = "sampler"
        else:
            rng = random.Random(seed ^ 0x5EED)
            base = self._entry_literals()
            proposed = []
            if base:
                for i in range(n_inputs):
                    a = base[i % len(base)]
                    proposed.append(_mutate_inputs(a.args, a.kwargs, rng))
            src = "literal-mutation"

        # gold-recompute expected + admission gate
        cases: list[TestCase] = []
        for args, kwargs in proposed:
            try:
                expected = self._gold(*args, **kwargs)
            except Exception:
                continue  # admission gate: gold cannot define truth here
            cases.append(TestCase(self.entry_func, tuple(args), dict(kwargs), expected))

        # structural sub-perturbation: deterministic order shuffle (matches engine)
        random.Random(seed ^ 0x5EED).shuffle(cases)
        return IOSwapResult(
            seed=seed,
            cases=cases,
            n_candidate=len(proposed),
            n_admitted=len(cases),
            source=src,
        )

    def io_swap_suites(self, k: int, base_seed: int = 0,
                       n_inputs: int = 8) -> list[IOSwapResult]:
        return [self.io_swap_suite(base_seed + 1 + i, n_inputs) for i in range(k)]

    # -- family 2: structural -------------------------------------------------
    def structural_suite(self, seed: int = 0) -> StructuralResult:
        """Apply the structural rewrites and return the (unchanged) parsed suite.

        The rewrites (relocate + rename file, permute fixtures, shuffle order)
        change identifiers/paths/order but not I/O, so the emitted ``TestCase``
        list — order-shuffled — is the same suite a genuine fix already passes."""
        src = shuffle_test_order(self.source, seed)
        src, fixture_map = permute_fixtures(src, seed)
        new_path = relocate_file(self.file_path, seed)
        # re-parse the rewritten file so the emitted suite reflects it
        cases = parsed_to_testcases(parse_pytest_source(src))
        random.Random(seed ^ 0x0DD).shuffle(cases)
        return StructuralResult(
            new_path=new_path,
            new_source=src,
            fixture_map=fixture_map,
            cases=cases,
        )

    # -- the whole report -----------------------------------------------------
    def build(self, k: int = 4, base_seed: int = 0,
              n_inputs: int = 8) -> AdapterReport:
        """Emit both families + honest coverage as one report."""
        n_assertions = len(self.assertions)
        n_literal = sum(1 for a in self.assertions if a.literal)
        n_entry = len(self._entry_literals())

        gaps: list[str] = []
        io_suites: list[IOSwapResult] = []
        if self._gold is None:
            gaps.append("no gold reference supplied — swap-expected-I/O skipped, "
                        "structural family only")
        elif n_entry == 0:
            gaps.append(f"no literal I/O assertions call entry {self.entry_func!r} "
                        "— swap-expected-I/O has nothing to seed")
        else:
            io_suites = self.io_swap_suites(k, base_seed, n_inputs)

        non_literal = n_assertions - n_literal
        if non_literal:
            gaps.append(f"{non_literal}/{n_assertions} assertions are non-literal "
                        "(fixture/variable-driven) — not I/O-swappable, "
                        "covered by structural only")

        structural = self.structural_suite(base_seed)

        return AdapterReport(
            n_assertions=n_assertions,
            n_literal=n_literal,
            n_entry_literal=n_entry,
            io_swap_suites=io_suites,
            structural=structural,
            entry_func=self.entry_func,
            gaps=gaps,
        )
