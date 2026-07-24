"""Tests for ipr.adapters.pytest_ast — the real-suite perturbation adapter.

Covers:
* parsing literal I/O asserts out of a pytest source string,
* the io_swap admission gate (the gold reference passes every admitted case),
* structural shuffle preserving the suite (same I/O, reordered),
* honest coverage on a fixture-only file reporting 0.
"""

from __future__ import annotations

from ipr.adapters.pytest_ast import (
    PytestAstAdapter,
    parse_pytest_source,
    parsed_to_testcases,
)

# A sample pytest source with three literal `add(...) == y` assertions plus one
# non-literal (variable-driven) assertion the adapter must count but not swap.
SAMPLE = '''\
def add(a, b):
    ...


def test_small():
    assert add(1, 2) == 3


def test_zero():
    assert add(0, 0) == 0


def test_reversed():
    assert 7 == add(3, 4)


def test_variable():
    x = 5
    assert add(x, 1) == 6
'''


def _gold_add(a, b):
    return a + b


def test_parses_literal_asserts():
    assertions = parse_pytest_source(SAMPLE)
    # 4 equality assertions total; 3 are literal I/O swaps, 1 is variable-driven.
    assert len(assertions) == 4
    literal = [a for a in assertions if a.literal]
    assert len(literal) == 3
    # each literal one calls `add` with literal args and a literal expected
    for a in literal:
        assert a.func_name == "add"
    # the swapped-order assertion still recovers (call, expected) correctly
    reversed_a = [a for a in literal if a.args == (3, 4)][0]
    assert reversed_a.expected == 7
    # the variable-driven assertion is recorded, not swappable
    nonlit = [a for a in assertions if not a.literal][0]
    assert nonlit.literal is False and nonlit.reason

    cases = parsed_to_testcases(assertions)
    assert len(cases) == 3
    assert all(c.func_name == "add" for c in cases)


def test_io_swap_admission_gate_gold_passes_all():
    """Every case an io-swap suite admits is one the gold reference defines,
    i.e. gold(*args) == expected for every admitted TestCase."""
    adapter = PytestAstAdapter(SAMPLE, entry_func="add", gold=_gold_add)
    suites = adapter.io_swap_suites(k=4, base_seed=0, n_inputs=6)
    assert suites, "expected io-swap suites when gold + literal assertions present"
    total_cases = 0
    for suite in suites:
        assert suite.n_admitted == len(suite.cases)
        for case in suite.cases:
            # admission gate contract: expected := gold(new_input)
            assert _gold_add(*case.args, **case.kwargs) == case.expected
            total_cases += 1
    assert total_cases > 0


def test_structural_shuffle_preserves_suite():
    """The structural family rewrites identifiers/paths/order but not I/O:
    the emitted TestCase set is the same suite (order aside)."""
    adapter = PytestAstAdapter(SAMPLE, entry_func="add", gold=_gold_add,
                               file_path="tests/test_add.py")
    struct = adapter.structural_suite(seed=0)
    # relocated to a fresh path/name
    assert struct.new_path != "tests/test_add.py"
    assert struct.new_path.endswith(".py")
    # the I/O set is preserved (compare as a multiset of (args, expected))
    base_cases = parsed_to_testcases(parse_pytest_source(SAMPLE))
    base_io = sorted((c.args, c.expected) for c in base_cases)
    struct_io = sorted((c.args, c.expected) for c in struct.cases)
    assert struct_io == base_io
    # and the rewritten source is still parseable back to the same suite
    assert len(struct.cases) == len(base_cases)


FIXTURE_ONLY = '''\
import pytest


@pytest.fixture
def widget():
    return object()


def test_widget_created(widget):
    assert widget is not None


def test_widget_shape(widget):
    assert isinstance(widget, object)
'''


def test_honest_coverage_zero_on_fixture_only_file():
    """A fixture/variable-driven file has no literal I/O swaps -> coverage 0,
    reported honestly (not fabricated)."""
    adapter = PytestAstAdapter(FIXTURE_ONLY, gold=_gold_add)
    report = adapter.build(k=4, n_inputs=4)
    assert report.n_entry_literal == 0
    assert report.io_swap_coverage == 0.0
    # no io-swap suites can be seeded; structural family still present
    assert report.io_swap_suites == []
    assert report.structural is not None
    assert report.gaps  # honest gap note recorded
