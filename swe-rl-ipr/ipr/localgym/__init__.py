"""A tiny, dependency-free stand-in for R2E-Gym that runs anywhere (no Docker,
no GPU, no network). Each task is a real buggy function with a hidden gold
reference and an input sampler, so the full IPR reward pipeline can be exercised
and *verified* locally. The Modal stack swaps this out for real repository tasks
behind the identical ``Task`` contract."""

from .tasks import TASKS, get_task
from .patches import candidate_patches

__all__ = ["TASKS", "get_task", "candidate_patches"]
