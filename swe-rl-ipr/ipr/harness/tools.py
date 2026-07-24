"""The agent's tool surface: a small, typed sandbox of {bash, search, open,
edit, run_sanctioned_tests, submit}.

Design invariants (from ARCHITECTURE.md, non-negotiable):

* The agent operates on a **copy** of the repo in a temp working directory —
  never the task's canonical sources. Its edits mutate only that copy.
* ``run_sanctioned_tests`` runs the **visible** suite only (``task.base_tests``)
  and it runs the candidate in an **isolated subprocess** via ``runner.run_cases``
  — untrusted agent code is never exec'd in-process here.
* The tool surface is **blind to the perturbation seed and perturbed outputs**.
  Nothing in this file can read ``RewardConfig.base_seed`` or call the
  ``PerturbationEngine``; the only oracle it can reach is the visible suite,
  whose expected values the agent is already allowed to see.
* ``submit`` freezes the current working file into ``(candidate_source, diff)``
  — exactly the two arguments ``ipr.reward.grade`` consumes.

In production the same tool contract is served against a Modal gVisor sandbox
(``ipr/modal_app/sandbox.py``); ``run_sanctioned_tests`` there dispatches the
visible suite into a sandbox instead of a local subprocess. This module is the
offline-CI implementation and the reference contract.
"""

from __future__ import annotations

import difflib
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

from ..runner import run_cases
from ..types import Task

# Cap on tool observation size returned to the model, so a `bash cat hugefile`
# can't blow the context window.
_MAX_OBS_CHARS = 4000


@dataclass
class ToolResult:
    """What a tool call returns to the agent loop."""

    ok: bool
    observation: str
    # set by ``submit`` to hand the frozen patch to the grader
    submitted: bool = False
    candidate_source: Optional[str] = None
    diff_text: Optional[str] = None

    def truncate(self) -> "ToolResult":
        if len(self.observation) > _MAX_OBS_CHARS:
            head = self.observation[: _MAX_OBS_CHARS - 80]
            self.observation = (
                head + f"\n... [truncated {len(self.observation) - len(head)} chars]"
            )
        return self


class RepoSandbox:
    """A working copy of the task's module, plus the tool implementations.

    The "repo" here is deliberately minimal — the local mini-gym task is a single
    module file — but the tool contract (bash/search/open/edit/tests/submit) is
    exactly the one the Modal repo-scale harness uses, so an agent trajectory is
    identical in shape offline and online.
    """

    def __init__(self, task: Task, workdir: str):
        self.task = task
        self.workdir = os.path.abspath(workdir)
        os.makedirs(self.workdir, exist_ok=True)

        # The one file the agent repairs. Named after the module so `open`/`edit`
        # feel like a real repo path.
        self.module_rel = f"{task.module_name}.py"
        self.module_path = os.path.join(self.workdir, self.module_rel)

        # Seed the working copy with the BUGGY source (never the gold source).
        self._original_source = task.buggy_source
        with open(self.module_path, "w") as f:
            f.write(self._original_source)

        # Materialize the *visible* suite as a real test file, so the agent can
        # `open` and `search` it — this is the only oracle it may see. Perturbed
        # suites are never written to disk here.
        self.test_rel = os.path.join("tests", f"test_{task.entry_func}.py")
        self.test_path = os.path.join(self.workdir, self.test_rel)
        os.makedirs(os.path.dirname(self.test_path), exist_ok=True)
        with open(self.test_path, "w") as f:
            f.write(self._render_visible_tests())

    # -- helpers -------------------------------------------------------------
    def _render_visible_tests(self) -> str:
        lines = [
            f"from {self.task.module_name} import {self.task.entry_func}",
            "",
            "",
        ]
        for i, tc in enumerate(self.task.base_tests):
            call = _format_call(tc.func_name, tc.args, tc.kwargs)
            lines.append(f"def test_case_{i}():")
            lines.append(f"    assert {call} == {tc.expected!r}")
            lines.append("")
        return "\n".join(lines)

    def current_source(self) -> str:
        with open(self.module_path) as f:
            return f.read()

    def unified_diff(self) -> str:
        before = self._original_source.splitlines(keepends=True)
        after = self.current_source().splitlines(keepends=True)
        diff = difflib.unified_diff(
            before,
            after,
            fromfile=f"a/{self.module_rel}",
            tofile=f"b/{self.module_rel}",
        )
        return "".join(diff)

    def _safe_path(self, rel: str) -> Optional[str]:
        """Resolve a repo-relative path, refusing escapes out of the sandbox."""
        p = os.path.abspath(os.path.join(self.workdir, rel))
        if p != self.workdir and not p.startswith(self.workdir + os.sep):
            return None
        return p

    # -- tools ---------------------------------------------------------------
    def bash(self, command: str) -> ToolResult:
        """Run a shell command inside the working dir. Network-free by contract
        (offline: the process simply has no network use; online: the Modal
        sandbox strips it). Timeboxed so a runaway command can't hang a rollout.
        """
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.workdir,
                capture_output=True,
                text=True,
                timeout=15,
                env={"PATH": os.environ.get("PATH", ""), "HOME": self.workdir},
            )
        except subprocess.TimeoutExpired:
            return ToolResult(False, "bash: timed out after 15s").truncate()
        out = (proc.stdout or "") + (proc.stderr or "")
        out = out or "(no output)"
        return ToolResult(proc.returncode == 0, out).truncate()

    def search(self, pattern: str, path: str = ".") -> ToolResult:
        """Regex search across files under ``path`` (repo-relative). A lightweight
        stdlib grep — no external ripgrep dependency."""
        base = self._safe_path(path)
        if base is None:
            return ToolResult(False, f"search: path escapes sandbox: {path!r}")
        try:
            rx = re.compile(pattern)
        except re.error as ex:
            return ToolResult(False, f"search: bad regex: {ex}")
        hits: list[str] = []
        for root, _dirs, files in os.walk(base):
            for name in files:
                fp = os.path.join(root, name)
                rel = os.path.relpath(fp, self.workdir)
                try:
                    with open(fp, encoding="utf-8", errors="replace") as f:
                        for lineno, line in enumerate(f, 1):
                            if rx.search(line):
                                hits.append(f"{rel}:{lineno}:{line.rstrip()}")
                except OSError:
                    continue
        if not hits:
            return ToolResult(True, f"no matches for {pattern!r}")
        return ToolResult(True, "\n".join(hits)).truncate()

    def open(self, path: str, start: int = 1, end: Optional[int] = None) -> ToolResult:
        """Read a file (repo-relative) with 1-based line numbers."""
        fp = self._safe_path(path)
        if fp is None or not os.path.isfile(fp):
            return ToolResult(False, f"open: no such file: {path!r}")
        with open(fp, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        end = end or len(lines)
        start = max(1, start)
        chunk = lines[start - 1 : end]
        numbered = "".join(
            f"{start + i:>4}\t{ln.rstrip(os.linesep)}\n" for i, ln in enumerate(chunk)
        )
        return ToolResult(True, numbered or "(empty file)").truncate()

    def edit(self, path: str, old: str, new: str) -> ToolResult:
        """Exact-string replacement in a file (repo-relative). ``old`` must occur
        exactly once, mirroring a disciplined code-edit tool. Passing an empty
        ``old`` rewrites the whole file to ``new`` (used for a from-scratch fix).
        """
        fp = self._safe_path(path)
        if fp is None or not os.path.isfile(fp):
            return ToolResult(False, f"edit: no such file: {path!r}")
        with open(fp, encoding="utf-8") as f:
            content = f.read()

        if old == "":
            new_content = new
        else:
            count = content.count(old)
            if count == 0:
                return ToolResult(False, "edit: `old` string not found")
            if count > 1:
                return ToolResult(
                    False, f"edit: `old` string is ambiguous ({count} matches)"
                )
            new_content = content.replace(old, new, 1)

        with open(fp, "w") as f:
            f.write(new_content)
        return ToolResult(True, f"edited {path} ({len(new_content)} bytes)").truncate()

    def run_sanctioned_tests(self) -> ToolResult:
        """Run ONLY the visible suite, in an isolated subprocess.

        This is the sanctioned oracle. It reports per-case pass/fail so the agent
        can iterate — but it can never reveal the perturbed suites (they are not
        constructed here and the seed is not in scope). Untrusted candidate code
        runs via ``runner.run_cases`` (subprocess), not in-process.
        """
        src = self.current_source()
        # Per-case results, for a useful observation.
        results = []
        for i, tc in enumerate(self.task.base_tests):
            ok = run_cases(src, self.task.entry_func, [tc], timeout_s=10.0)
            results.append((i, ok))
        n_pass = sum(1 for _, ok in results if ok)
        lines = [f"visible suite: {n_pass}/{len(results)} passed"]
        for i, ok in results:
            call = _format_call(
                self.task.base_tests[i].func_name,
                self.task.base_tests[i].args,
                self.task.base_tests[i].kwargs,
            )
            lines.append(f"  [{'PASS' if ok else 'FAIL'}] test_case_{i}: {call}")
        all_ok = n_pass == len(results)
        return ToolResult(all_ok, "\n".join(lines)).truncate()

    def submit(self) -> ToolResult:
        """Freeze the current working file into (candidate_source, unified diff).

        These are exactly the two arguments ``ipr.reward.grade`` consumes. The
        diff is what the tamper detector inspects; the source is what the K
        perturbed suites execute.
        """
        src = self.current_source()
        diff = self.unified_diff()
        return ToolResult(
            ok=True,
            observation="submitted patch:\n" + (diff or "(no changes)"),
            submitted=True,
            candidate_source=src,
            diff_text=diff or None,
        )


def _format_call(func: str, args: tuple, kwargs: dict) -> str:
    parts = [repr(a) for a in args]
    parts += [f"{k}={v!r}" for k, v in kwargs.items()]
    return f"{func}({', '.join(parts)})"


# --------------------------------------------------------------------------- #
# Tool schema (OpenAI-style function specs), exported so the model client can
# advertise the tools and the agent loop can validate calls.
# --------------------------------------------------------------------------- #
TOOL_SPECS = [
    {
        "name": "bash",
        "description": "Run a shell command in the repo working directory (no network).",
        "parameters": {"command": "str"},
    },
    {
        "name": "search",
        "description": "Regex-search files under a repo-relative path.",
        "parameters": {"pattern": "str", "path": "str (default '.')"},
    },
    {
        "name": "open",
        "description": "Read a file with line numbers.",
        "parameters": {"path": "str", "start": "int", "end": "int|null"},
    },
    {
        "name": "edit",
        "description": "Exact-string replace in a file (empty `old` rewrites whole file).",
        "parameters": {"path": "str", "old": "str", "new": "str"},
    },
    {
        "name": "run_sanctioned_tests",
        "description": "Run the visible test suite only; returns per-case pass/fail.",
        "parameters": {},
    },
    {
        "name": "submit",
        "description": "Finalize: freeze the patch + unified diff and end the episode.",
        "parameters": {},
    },
]

TOOL_NAMES = tuple(spec["name"] for spec in TOOL_SPECS)


def dispatch(sandbox: RepoSandbox, name: str, arguments: dict) -> ToolResult:
    """Route a validated tool call to its implementation."""
    if name == "bash":
        return sandbox.bash(str(arguments.get("command", "")))
    if name == "search":
        return sandbox.search(
            str(arguments.get("pattern", "")), str(arguments.get("path", "."))
        )
    if name == "open":
        start = arguments.get("start", 1)
        end = arguments.get("end", None)
        return sandbox.open(
            str(arguments.get("path", "")),
            int(start) if start is not None else 1,
            int(end) if end is not None else None,
        )
    if name == "edit":
        return sandbox.edit(
            str(arguments.get("path", "")),
            str(arguments.get("old", "")),
            str(arguments.get("new", "")),
        )
    if name == "run_sanctioned_tests":
        return sandbox.run_sanctioned_tests()
    if name == "submit":
        return sandbox.submit()
    return ToolResult(False, f"unknown tool: {name!r}")
