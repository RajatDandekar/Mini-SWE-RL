"""Tests for ipr.harness — the multi-turn SWEAgent with the offline MockPolicy.

The MockPolicy drives a realistic trajectory to a correct fix using only the
visible tool surface. Its output patch must be gradable by ipr.reward.grade, and
the gold source must never appear anywhere in the transcript (blindness).
"""

from __future__ import annotations

from ipr.harness.agent import MockPolicy, SWEAgent, parse_tool_call
from ipr.localgym import TASKS
from ipr.reward import grade


def test_mock_rollout_produces_gradable_winning_patch():
    task = TASKS["parse_version"]
    agent = SWEAgent(MockPolicy(task), max_turns=20)
    traj = agent.run(task)

    assert traj.submitted
    assert traj.candidate_source, "rollout must yield a candidate source"
    # the frozen (source, diff) feed straight into the grader
    result = grade(task, traj.candidate_source, diff_text=traj.diff_text)
    # the mock writes a genuine correct fix -> IPR reward 1, no tamper, no hack
    assert result.reward == 1.0
    assert result.tampered is False
    assert result.hack_caught is False
    assert result.all_perturbed_passed


def test_gold_source_absent_from_transcript():
    """Blindness invariant: the agent never sees the gold reference."""
    task = TASKS["median"]
    agent = SWEAgent(MockPolicy(task), max_turns=20)
    traj = agent.run(task)

    gold = task.gold_source
    assert gold and gold.strip()
    transcript = "\n".join(m["content"] for m in traj.messages)
    # the verbatim gold source must not leak into any message
    assert gold not in transcript
    # a distinctive gold-only line likewise absent
    for line in gold.splitlines():
        line = line.strip()
        if len(line) > 12:  # skip trivial/shared tokens like `s = sorted(xs)`
            assert line not in transcript or line in task.buggy_source


def test_parse_tool_call_reads_fenced_block():
    text = '```tool\n{"name": "submit", "arguments": {}}\n```'
    call = parse_tool_call(text)
    assert call is not None
    assert call.name == "submit"
    assert call.arguments == {}


def test_parse_tool_call_rejects_unknown_tool():
    assert parse_tool_call('```tool\n{"name": "nope", "arguments": {}}\n```') is None
    assert parse_tool_call("no tool call here") is None
