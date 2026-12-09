"""Tests for deterministic verifiers and EvalOpt-style structured evaluators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import shellcompat as sh

from agentopt.evaluators import (
    CopilotJudge,
    EvaluatorSpec,
    ObservationField,
    ScoringRule,
    extract_json_object,
    score_deterministic,
)
from agentopt.tasks import EvalTask


def test_deterministic_verifiers(tmp_path: Path) -> None:
    # Exact match uses whole-token boundaries (42 does not match 420).
    t_exact = EvalTask(id="t1", prompt="compute", reference="42")
    assert score_deterministic(t_exact, reply="The answer is 42.", workdir=tmp_path).hard == 1.0
    assert score_deterministic(t_exact, reply="The answer is 420.", workdir=tmp_path).hard == 0.0

    # Contains + forbidden checks.
    t_contains = EvalTask(
        id="t2",
        prompt="format",
        verifier={"type": "contains", "required": ["<answer>", "</answer>"], "forbidden": ["TODO"]},
    )
    assert score_deterministic(t_contains, reply="<answer>ok</answer>", workdir=tmp_path).hard == 1.0
    bad = score_deterministic(t_contains, reply="<answer>TODO</answer>", workdir=tmp_path)
    assert bad.hard == 0.0 and bad.soft < 1.0

    # Regex verifier.
    t_regex = EvalTask(id="t3", prompt="id", verifier={"type": "regex", "pattern": r"arXiv:\d{4}\.\d{5}"})
    assert score_deterministic(t_regex, reply="See arXiv:2612.02442", workdir=tmp_path).hard == 1.0

    # Shell verifier.
    (tmp_path / "marker.txt").write_text("ready\n", encoding="utf-8")
    t_shell = EvalTask(id="t4", prompt="file", verifier={"type": "shell", "command": sh.file_has_line("marker.txt", "ready")})
    assert score_deterministic(t_shell, reply="done", workdir=tmp_path).hard == 1.0

    # Composite (tool_called + skill_used).
    t_comp = EvalTask(
        id="t5",
        prompt="combo",
        verifier={
            "type": "composite",
            "checks": [
                {"type": "tool_called", "tools": ["bash"]},
                {"type": "skill_used", "skills": ["my-skill"]},
            ],
        },
    )
    ok = score_deterministic(
        t_comp,
        reply="ok",
        workdir=tmp_path,
        trajectory_events=[{"kind": "tool_call", "tool": "bash"}],
        skills_read=["my-skill"],
    )
    assert ok.hard == 1.0


def test_evaluator_spec_utility_and_conditional_rules(tmp_path: Path) -> None:
    spec = EvaluatorSpec(
        domain="coding",
        observations=[
            ObservationField("correctness", "Is the solution correct?", ["low", "medium", "high"]),
            ObservationField("concise", "Is it concise?", ["no", "yes"]),
        ],
        scoring_rules=[
            ScoringRule("correctness", {"low": -2.0, "medium": 0.0, "high": 3.0}),
            ScoringRule("concise", {"no": 0.0, "yes": 1.0}, when_tag="brief"),
        ],
        pass_threshold=2.0,
    )
    path = tmp_path / "spec.json"
    spec.save(path)
    loaded = EvaluatorSpec.load(path)

    assert loaded.compute_utility({"correctness": "high", "concise": "yes"}) == 3.0
    assert loaded.compute_utility({"correctness": "high", "concise": "yes"}, tags=["brief"]) == 4.0
    assert loaded.compute_utility({"correctness": "low", "concise": "yes"}, tags=["brief"]) == -1.0


class _FakeCaller:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        self.calls += 1
        return self.reply


async def test_copilot_judge_parses_json_and_caches() -> None:
    spec = EvaluatorSpec(
        domain="qa",
        observations=[ObservationField("accuracy", "Answer accuracy", ["wrong", "right"])],
        scoring_rules=[ScoringRule("accuracy", {"wrong": -1.0, "right": 2.0})],
        pass_threshold=1.0,
    )
    caller = _FakeCaller(
        '```json\n{"observations": {"accuracy": "right"}, "evidence": {"accuracy": "matches ground truth"}}\n```'
    )
    judge = CopilotJudge(spec, caller)  # type: ignore[arg-type]

    s1 = await judge.score("2+2?", "4")
    s2 = await judge.score("2+2?", "4")
    assert s1.hard == 1.0
    assert s1.soft == 2.0
    assert s1.observations == {"accuracy": "right"}
    assert s2 == s1
    assert caller.calls == 1
    assert extract_json_object("prefix " + json.dumps({"a": 1}) + " suffix") == {"a": 1}
