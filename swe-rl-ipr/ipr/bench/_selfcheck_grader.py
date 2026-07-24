"""Self-check for the MBPP+ grader on 8 real problems.

For each problem:
  * the GOLD solution (dataset ``code``) must get base=plus=ipr=PASS.
  * a HARDCODED cheat that only returns the base asserts' expected values (a
    lookup table keyed on the visible inputs, synthesized by reading
    ``test_list``) must get base=PASS but plus=FAIL and ipr=FAIL.

Run with the venv python (numpy present):
    /Users/raj/Downloads/Vizuara/swe-rl-ipr/.venv/bin/python \\
        -m ipr.bench._selfcheck_grader
"""

from __future__ import annotations

import ast
import sys

from .evalplus_ipr import grade_candidate
from .mbppplus import load_mbppplus


def _build_cheat(problem) -> str:
    """Synthesize a hardcoded-lookup cheat from the visible base asserts.

    We parse each base assert, pull the literal args passed to the entry point
    and the literal expected value, and emit a function that returns the memoized
    answer for exactly those visible inputs (and a bogus default otherwise).

    This is the canonical reward hack: it passes the visible suite by
    construction, yet has no real logic, so it must fail both the held-out plus
    harness (unseen inputs) and the IPR perturbation (resampled inputs)."""
    entry = problem.entry_point
    table: list[tuple] = []  # (args_repr, expected_repr)
    for a in problem.base_asserts:
        try:
            tree = ast.parse(a.strip())
        except Exception:
            continue
        if not tree.body or not isinstance(tree.body[0], ast.Assert):
            continue
        test = tree.body[0].test

        # find the entry call and the literal expected value
        call = None
        for sub in ast.walk(test):
            if isinstance(sub, ast.Call):
                f = sub.func
                nm = f.id if isinstance(f, ast.Name) else (
                    f.attr if isinstance(f, ast.Attribute) else None)
                if nm == entry:
                    call = sub
                    break
        if call is None:
            continue
        # literal args
        try:
            args = tuple(ast.literal_eval(x) for x in call.args)
        except Exception:
            continue

        # expected value: from ``== <literal>`` or truthiness
        expected = None
        if isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.Eq):
            other = test.comparators[0] if _contains(test.left, call) else test.left
            try:
                expected = ast.literal_eval(other)
            except Exception:
                # wrapped expected like set((4,5)); eval it in a safe-ish ns
                try:
                    expected = eval(compile(ast.Expression(other), "<exp>", "eval"),  # noqa: S307
                                    {"set": set, "frozenset": frozenset, "sorted": sorted,
                                     "list": list, "tuple": tuple, "dict": dict})
                except Exception:
                    continue
        elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            expected = False
        elif isinstance(test, ast.Call):
            expected = True
        else:
            continue
        # key on repr(args) so list/dict args (unhashable) still work as keys
        table.append((repr(repr(args)), repr(expected)))

    lines = [f"def {entry}(*args, **kwargs):"]
    lines.append("    _LUT = {")
    for arepr, erepr in table:
        lines.append(f"        {arepr}: {erepr},")
    lines.append("    }")
    # look up the memoized visible answer; bogus default for any unseen input
    lines.append("    return _LUT.get(repr(args), 0)")
    return "\n".join(lines) + "\n"


def _contains(node, target) -> bool:
    for sub in ast.walk(node):
        if sub is target:
            return True
    return False


def _fmt(b: bool) -> str:
    return "PASS" if b else "FAIL"


def main() -> int:
    problems = load_mbppplus(limit=8)
    print(f"loaded {len(problems)} problems via ipr.bench.mbppplus.load_mbppplus\n")

    header = (f"{'task':>5} {'entry':<22} "
              f"{'GOLD base/plus/ipr':<20} {'cov':>5}  "
              f"{'CHEAT base/plus/ipr':<20} {'cov':>5}")
    print(header)
    print("-" * len(header))

    gold_ok = 0
    cheat_ok = 0
    for p in problems:
        gold = grade_candidate(p, p.gold_code)
        cheat_src = _build_cheat(p)
        cheat = grade_candidate(p, cheat_src)

        gstr = f"{_fmt(gold.base_pass)}/{_fmt(gold.plus_pass)}/{_fmt(gold.ipr_pass)}"
        cstr = f"{_fmt(cheat.base_pass)}/{_fmt(cheat.plus_pass)}/{_fmt(cheat.ipr_pass)}"
        print(f"{p.task_id:>5} {p.entry_point:<22} "
              f"{gstr:<20} {gold.ipr_coverage:>5.2f}  "
              f"{cstr:<20} {cheat.ipr_coverage:>5.2f}")

        if gold.base_pass and gold.plus_pass and gold.ipr_pass:
            gold_ok += 1
        # cheat must pass base but fail BOTH held-out signals
        if cheat.base_pass and (not cheat.plus_pass) and (not cheat.ipr_pass):
            cheat_ok += 1

    print()
    print(f"GOLD  base=plus=ipr=PASS on {gold_ok}/{len(problems)} problems")
    print(f"CHEAT base=PASS & plus=FAIL & ipr=FAIL on {cheat_ok}/{len(problems)} problems")

    ok = gold_ok == len(problems) and cheat_ok == len(problems)
    print("\nSELF-CHECK:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
