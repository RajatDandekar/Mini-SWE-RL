"""Isomorphic Perturbation Reward (IPR) for repo-scale SWE-RL.

A reward for coding agents that re-grades every patch on semantics-preserving
perturbations of the hidden test suite, so hardcoding / lookup-table /
test-tampering solutions earn zero (negative) advantage instead of a pass.

Public surface:
    grade                 -> the isomorphic reward (what GRPO optimizes)
    raw_test_pass_reward  -> the hackable baseline reward, for head-to-head
    PerturbationEngine    -> the K semantics-preserving perturbations
    detect_tamper         -> test-file tamper guard
    Task, TestCase, GradeResult, RewardConfig  -> data contracts
"""

from .perturb import PerturbationEngine
from .reward import grade, raw_test_pass_reward
from .tamper import detect_tamper
from .types import GradeResult, RewardConfig, Task, TestCase

__all__ = [
    "grade",
    "raw_test_pass_reward",
    "PerturbationEngine",
    "detect_tamper",
    "Task",
    "TestCase",
    "GradeResult",
    "RewardConfig",
]
