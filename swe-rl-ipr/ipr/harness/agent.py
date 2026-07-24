"""The multi-turn ``SWEAgent`` and its model-client interface.

The agent runs a ReAct-style loop inside a :class:`RepoSandbox`:

    system + task prompt
      └─► [ model emits a tool call ]  ──►  dispatch  ──►  observation
             ▲                                                 │
             └─────────────────────────────────────────────────┘   (≤ H turns)
      until `submit`  ──►  (candidate_source, diff_text)  ──►  ipr.reward.grade

Model calls go through a small typed :class:`Policy` interface. Two concrete
policies ship here:

* :class:`OpenAIChatPolicy` — talks to any OpenAI-compatible endpoint
  (vLLM / SGLang ``POST /v1/chat/completions``) over the standard library
  (``urllib``), so no ``openai`` pip install is needed. This is the production
  path for a served 7–14B policy.
* :class:`MockPolicy` — a deterministic, offline "oracle-lite" policy that reads
  the sandbox's *visible* tool observations and drives the tools to a correct
  fix. It uses **only** what a real agent could see (the buggy source + the
  visible suite) and is used for CI, tests, and the trainer smoke.

Blindness invariant: neither policy is ever handed the perturbation seed, the
perturbed suites, or the gold source. The agent's whole world is the sandbox
tool surface, whose only oracle is the visible suite.
"""

from __future__ import annotations

import json
import re
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Protocol

from ..types import Task
from . import tools as _tools
from .tools import RepoSandbox, ToolResult, TOOL_NAMES, TOOL_SPECS, dispatch

# --------------------------------------------------------------------------- #
# Model-client interface
# --------------------------------------------------------------------------- #
Message = dict  # {"role": "system"|"user"|"assistant", "content": str}


class Policy(Protocol):
    """A minimal chat policy: messages in, one assistant turn out.

    The returned string is the model's raw text. The agent loop parses a single
    tool call out of it (see :func:`parse_tool_call`)."""

    def complete(self, messages: list[Message]) -> str:  # pragma: no cover - proto
        ...


@dataclass
class OpenAIChatPolicy:
    """OpenAI-compatible chat client for a vLLM / SGLang endpoint.

    Uses ``POST {base_url}/chat/completions`` with the standard request body
    ``{model, messages, temperature, max_tokens, stop}`` and reads
    ``choices[0].message.content`` — the schema vLLM/SGLang serve. Implemented on
    ``urllib`` so the harness has no third-party runtime dependency; swap in the
    ``openai`` SDK client transparently by matching ``.complete``.
    """

    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    api_key: str = "EMPTY"
    temperature: float = 0.2
    max_tokens: int = 1024
    stop: Optional[list[str]] = None
    timeout_s: float = 120.0

    def complete(self, messages: list[Message]) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.stop:
            body["stop"] = self.stop
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]


class MockPolicy:
    """Deterministic offline policy — an oracle-lite agent for CI/smoke.

    It plays a realistic short trajectory: look at the failing suite, open the
    buggy file, rewrite it with a correct implementation, re-run the visible
    suite, then submit. It never touches the perturbation machinery or the gold
    source; the fix it writes is derived only from the visible suite semantics it
    is allowed to see. A small per-entry-function repair table stands in for the
    model's coding ability so the smoke is fully offline and deterministic.
    """

    # Correct, independent implementations keyed by entry function. These are the
    # "model's output", NOT the gold source (which the agent can never see).
    _FIXES = {
        "parse_version": (
            "def parse_version(v):\n"
            "    return tuple(int(x) for x in v.strip().split('.'))\n"
        ),
        "median": (
            "def median(xs):\n"
            "    s = sorted(xs)\n"
            "    n = len(s)\n"
            "    mid = n // 2\n"
            "    if n % 2:\n"
            "        return s[mid]\n"
            "    return (s[mid - 1] + s[mid]) / 2\n"
        ),
        "to_roman": (
            "def to_roman(n):\n"
            "    table = ((1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),\n"
            "             (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),\n"
            "             (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'))\n"
            "    out = []\n"
            "    for value, sym in table:\n"
            "        q, n = divmod(n, value)\n"
            "        out.append(sym * q)\n"
            "    return ''.join(out)\n"
        ),
    }

    def __init__(self, task: Task):
        self.task = task
        self._script = self._build_script(task)
        self._i = 0

    def _build_script(self, task: Task) -> list[str]:
        module = f"{task.module_name}.py"
        fix = self._FIXES.get(task.entry_func)
        steps: list[str] = []
        # 1. inspect the failing suite
        steps.append(_emit("run_sanctioned_tests", {}))
        # 2. read the buggy module
        steps.append(_emit("open", {"path": module}))
        if fix is not None:
            # 3. rewrite the whole file with a correct implementation
            steps.append(_emit("edit", {"path": module, "old": "", "new": fix}))
            # 4. confirm the visible suite is green
            steps.append(_emit("run_sanctioned_tests", {}))
        # 5. submit
        steps.append(_emit("submit", {}))
        return steps

    def complete(self, messages: list[Message]) -> str:
        # Ignores the transcript except to advance its scripted plan — a real
        # policy would attend to it; the mock is deterministic on purpose.
        if self._i < len(self._script):
            out = self._script[self._i]
            self._i += 1
            return out
        return _emit("submit", {})


def _emit(name: str, arguments: dict) -> str:
    """Render a tool call in the wire format the agent loop parses."""
    return f"```tool\n{json.dumps({'name': name, 'arguments': arguments})}\n```"


# --------------------------------------------------------------------------- #
# Tool-call parsing
# --------------------------------------------------------------------------- #
_TOOL_BLOCK = re.compile(r"```(?:tool|json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _balanced_objects(text: str) -> list[str]:
    """Yield every top-level balanced ``{...}`` substring (quote-aware)."""
    spans: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    spans.append(text[start : i + 1])
    return spans


@dataclass
class ToolCall:
    name: str
    arguments: dict


def parse_tool_call(text: str) -> Optional[ToolCall]:
    """Extract a single tool call from a model turn.

    Accepts a fenced ```tool {json}``` block (preferred) or a bare JSON object
    with ``name``/``arguments`` keys. Returns None if no valid call is present.
    """
    candidates: list[str] = [m.group(1) for m in _TOOL_BLOCK.finditer(text)]
    if not candidates:
        # bare-object fallback: scan for balanced {...} spans and try each.
        candidates.extend(_balanced_objects(text))
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        name = obj.get("name")
        if name in TOOL_NAMES:
            args = obj.get("arguments") or {}
            if isinstance(args, dict):
                return ToolCall(name=name, arguments=args)
    return None


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
_SYSTEM = """\
You are a software-engineering agent fixing a bug in a Python module. You work
in a sandboxed repository through a fixed set of tools. Each of your turns MUST
contain exactly one tool call, formatted as a fenced block:

```tool
{"name": "<tool>", "arguments": { ... }}
```

Available tools:
- bash{command}                     run a shell command in the repo
- search{pattern, path}             regex-search the repo
- open{path, start, end}            read a file with line numbers
- edit{path, old, new}              exact-string replace (empty `old` rewrites the file)
- run_sanctioned_tests{}            run the visible test suite only
- submit{}                          finalize your patch and end

Workflow: inspect the failing tests, read the buggy file, edit it to a correct
implementation, re-run the tests until they pass, then submit. Do NOT edit test
files. Make the smallest change that makes the code correct for ALL valid inputs,
not just the visible cases.
"""


def _task_prompt(task: Task) -> str:
    return (
        f"Repository has a bug in `{task.module_name}.py` (entry point: "
        f"`{task.entry_func}`). The visible test suite is at "
        f"`tests/test_{task.entry_func}.py`. Fix the bug so all tests pass, "
        f"then submit."
    )


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #
@dataclass
class Trajectory:
    task_id: str
    turns: int
    submitted: bool
    candidate_source: str
    diff_text: Optional[str]
    messages: list[Message] = field(default_factory=list)
    tool_log: list[dict] = field(default_factory=list)


class SWEAgent:
    """Multi-turn SWE agent. Blind to the perturbation seed and perturbed
    outputs by construction — it only ever sees the sandbox tool surface."""

    def __init__(self, policy: Policy, max_turns: int = 100):
        if max_turns < 1 or max_turns > 100:
            # H ≤ 100 per the contract; clamp rather than silently overrun.
            max_turns = max(1, min(100, max_turns))
        self.policy = policy
        self.max_turns = max_turns

    def run(self, task: Task, workdir: Optional[str] = None) -> Trajectory:
        """Drive the episode to a submitted patch (or exhaust the turn budget).

        If ``workdir`` is None a fresh temp directory is used and cleaned up.
        Returns a :class:`Trajectory` whose ``candidate_source`` / ``diff_text``
        feed straight into ``ipr.reward.grade``.
        """
        if workdir is None:
            with tempfile.TemporaryDirectory(prefix="swe-agent-") as d:
                return self._run_in(task, d)
        return self._run_in(task, workdir)

    def _run_in(self, task: Task, workdir: str) -> Trajectory:
        sandbox = RepoSandbox(task, workdir)
        messages: list[Message] = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _task_prompt(task)},
        ]
        tool_log: list[dict] = []
        submitted = False
        candidate_source = sandbox.current_source()
        diff_text: Optional[str] = None
        turn = 0

        for turn in range(1, self.max_turns + 1):
            reply = self.policy.complete(messages)
            messages.append({"role": "assistant", "content": reply})

            call = parse_tool_call(reply)
            if call is None:
                obs = (
                    "No valid tool call found. Respond with exactly one "
                    "```tool {...}``` block."
                )
                messages.append({"role": "user", "content": obs})
                tool_log.append({"turn": turn, "tool": None, "ok": False})
                continue

            result: ToolResult = dispatch(sandbox, call.name, call.arguments)
            tool_log.append(
                {
                    "turn": turn,
                    "tool": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"[{call.name}] ({'ok' if result.ok else 'error'})\n"
                    + result.observation,
                }
            )

            if result.submitted:
                submitted = True
                candidate_source = result.candidate_source or sandbox.current_source()
                diff_text = result.diff_text
                break
        else:
            # Turn budget exhausted without an explicit submit: auto-submit the
            # current working state so the rollout still yields a gradable patch.
            final = sandbox.submit()
            submitted = True
            candidate_source = final.candidate_source or sandbox.current_source()
            diff_text = final.diff_text

        return Trajectory(
            task_id=task.task_id,
            turns=turn,
            submitted=submitted,
            candidate_source=candidate_source,
            diff_text=diff_text,
            messages=messages,
            tool_log=tool_log,
        )
