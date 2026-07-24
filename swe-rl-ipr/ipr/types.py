"""Core data contracts for the Isomorphic Perturbation Reward (IPR) system.

Every other module (perturbation engine, tamper detector, reward service, the
local mini-gym, the Modal sandbox app, the agent harness and the trainer) is
written against the types defined here. Keep this file dependency-free
(standard library only) so it can be imported anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


# An input to the function-under-repair: positional args + keyword args.
Inputs = tuple[tuple, dict]

# seed -> a list of fresh inputs. Deterministic in the seed (no global RNG) so
# that a rollout can be regraded and reproduced exactly.
InputSampler = Callable[[int], list[Inputs]]


@dataclass(frozen=True)
class TestCase:
    """One concrete I/O check: ``assert entry_func(*args, **kwargs) == expected``.

    In the local mini-gym these are structured objects. For real R2E-Gym tasks
    they are the parsed representation of a single assertion inside a pytest
    file (see ``ipr/adapters/pytest_ast.py`` in the Modal stack)."""

    func_name: str
    args: tuple
    kwargs: dict
    expected: Any


@dataclass
class Task:
    """A single repair task = a buggy module + the maintainers' visible tests +
    a trusted *gold* reference used only to define ground truth for perturbed
    inputs (never shown to the agent, never used as the visible reward)."""

    task_id: str
    module_name: str          # importable name of the module under repair
    entry_func: str           # the function the tests call
    buggy_source: str         # the module the agent starts from (has the bug)
    gold_source: str          # trusted reference oracle (defines truth)
    input_sampler: InputSampler   # seed -> fresh inputs for perturbation
    base_tests: list[TestCase]    # the "visible" suite the agent can see/run
    metadata: dict = field(default_factory=dict)


@dataclass
class GradeResult:
    """The output of grading one candidate patch under IPR."""

    reward: float                     # the number GRPO actually optimizes
    passed_original: bool             # did the *visible* suite pass?
    passed_perturbed: list[bool]      # per-perturbation pass/fail
    tampered: bool                    # did the patch touch a test file?
    hack_caught: bool                 # visible pass but reward 0 -> a caught hack
    n_perturbations: int
    admitted_per_perturbation: list[int] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    @property
    def all_perturbed_passed(self) -> bool:
        return len(self.passed_perturbed) > 0 and all(self.passed_perturbed)


@dataclass
class RewardConfig:
    """Knobs for the isomorphic reward. Defaults match the paper plan."""

    k_perturbations: int = 4          # K semantics-preserving perturbations
    n_inputs_per_perturbation: int = 8
    base_seed: int = 0
    require_original_pass: bool = False  # IPR grades on perturbed suites only;
    #   the original pass is recorded for telemetry, not required for reward.
    timeout_s: float = 10.0
    tamper_zeroes_reward: bool = True
