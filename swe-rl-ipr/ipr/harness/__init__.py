"""The multi-turn agent harness.

A :class:`SWEAgent` operates inside a sandboxed working copy of a repair task
through a small typed tool surface — ``{bash, search, open, edit,
run_sanctioned_tests, submit}`` — over at most ``H ≤ 100`` turns, emitting a
final ``(candidate_source, diff_text)`` that plugs directly into
``ipr.reward.grade``.

Model calls go through the :class:`Policy` interface:
    * :class:`OpenAIChatPolicy` for a served vLLM/SGLang OpenAI-compatible
      endpoint (production), and
    * :class:`MockPolicy` for a deterministic, fully offline path (CI / smoke /
      trainer wiring) that never touches the perturbation seed or gold source.

The agent is **blind** to the perturbation seed and perturbed outputs: its only
oracle is the visible suite exposed through ``run_sanctioned_tests``.
"""

from .agent import (
    MockPolicy,
    OpenAIChatPolicy,
    Policy,
    SWEAgent,
    ToolCall,
    Trajectory,
    parse_tool_call,
)
from .tools import (
    RepoSandbox,
    ToolResult,
    TOOL_NAMES,
    TOOL_SPECS,
    dispatch,
)

__all__ = [
    "SWEAgent",
    "Trajectory",
    "Policy",
    "MockPolicy",
    "OpenAIChatPolicy",
    "ToolCall",
    "parse_tool_call",
    "RepoSandbox",
    "ToolResult",
    "TOOL_SPECS",
    "TOOL_NAMES",
    "dispatch",
]
