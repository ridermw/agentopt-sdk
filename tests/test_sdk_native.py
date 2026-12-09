"""Offline coverage for live SDK switches and structured completions."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel
from rich.console import Console

from agentopt.cli import handle_repl_command
from agentopt.config import RuntimeConfig
from agentopt.envgen import BehaviorMap, synthesize_tasks
from agentopt.eval_runner import SuiteReport
from agentopt.evalopt import PreferencePair, evolve_evaluator
from agentopt.evaluators import CopilotJudge, CopilotSdkTextCaller, EvaluatorSpec, ObservationField
from agentopt.harness import AgentOptHarness
from agentopt.skillopt import optimize_skill
from agentopt.tasks import EvalTask
from test_harness import FakeClient


@pytest.fixture
def harness(tmp_path: Path) -> AgentOptHarness:
    fake = FakeClient([[{"reply": "first"}], [{"reply": "second"}]])
    config = RuntimeConfig(model="model-a", reasoning_effort="low", workdir=tmp_path, copilot_home=tmp_path)
    return AgentOptHarness(config, session_dir=tmp_path / "session", client_factory=lambda _: fake)


async def test_no_session_switch(harness):
    assert not await harness.set_model("model-b", reasoning_effort="high")
    assert harness._session is None
    async with harness:
        await harness.run("hello")
        assert harness._session.params["model"] == "model-b"
        assert harness._session.params["inference"] == {"reasoning_effort": "high"}


async def test_live_switch(harness):
    async with harness:
        await harness.run("hello")
        session = harness._session
        session.set_model = AsyncMock()
        assert await harness.set_model("model-b")
        session.set_model.assert_awaited_once_with("model-b", reasoning_effort="low")
        assert harness._session is session and not session.disconnected


@pytest.mark.parametrize("raises", [True, False], ids=["failed", "unsupported"])
async def test_switch_falls_back_to_transcript(harness, raises):
    async with harness:
        await harness.run("hello")
        session = harness._session
        if raises:
            session.set_model = AsyncMock(side_effect=RuntimeError("switch failed"))
        assert not await harness.set_model("model-c", reasoning_effort="medium")
        assert session.disconnected and harness._session is None
        await harness.run("continue")
        assert harness._session.params["model"] == "model-c"
        assert harness._session.params["inference"] == {"reasoning_effort": "medium"}
        assert harness._session.rpc.history.imported


async def test_repl_reports_live_or_deferred(harness):
    buf = io.StringIO()
    out = Console(file=buf, width=120)
    async with harness:
        await handle_repl_command(harness, "effort", "high", out=out)
        assert "next turn" in buf.getvalue()
        await harness.run("hello")
        session = harness._session
        session.set_model = AsyncMock()
        await handle_repl_command(harness, "model", "model-b", out=out)
        await handle_repl_command(harness, "effort", "off", out=out)
        assert buf.getvalue().count("live in-session") == 1
        assert "Reasoning effort set to off (applies on next turn; conversation kept)" in buf.getvalue()
        session.set_model.assert_awaited_once_with("model-b", reasoning_effort="high")
        assert harness.config.reasoning_effort is None
        assert session.disconnected and harness._session is None
        await harness.run("continue")
        assert harness._session.params["model"] == "model-b"
        assert "inference" not in harness._session.params
        assert harness._session.rpc.history.imported


@pytest.mark.parametrize("supports_schema", [True, False])
async def test_judge_observation_schema(supports_schema):
    spec = EvaluatorSpec("qa", [ObservationField("accuracy", "", ["low", "high"])], [], model="judge")
    schema = spec.build_observation_schema()
    obs = schema["properties"]["observations"]
    assert obs["properties"]["accuracy"] == {"type": "string", "enum": ["low", "high"]}
    assert obs["required"] == ["accuracy"] and obs["additionalProperties"] is False
    reply = '{"observations": {"accuracy": "high"}, "evidence": {"accuracy": "correct"}}'

    async def plain(system, user, *, model=None):
        assert model == "judge"
        return reply

    async def structured(system, user, *, model=None, response_schema):
        assert response_schema == schema
        return await plain(system, user, model=model)

    caller = SimpleNamespace(complete=structured if supports_schema else plain)
    score = await CopilotJudge(spec, caller).score("task", "answer")
    assert score.observations == {"accuracy": "high"}


class Answer(BaseModel, extra="forbid"):
    answer: int


@pytest.fixture
def text_session(tmp_path):
    reply = SimpleNamespace(data=SimpleNamespace(content='{"answer": 42}'))
    session = SimpleNamespace(session_id="test", disconnect=AsyncMock(), send_and_wait=AsyncMock(return_value=reply))
    client = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), delete_session=AsyncMock(),
                             create_session=AsyncMock(return_value=session))
    caller = CopilotSdkTextCaller(copilot_home=tmp_path, client_factory=lambda _: client)
    return caller, client, session


@pytest.mark.parametrize("schema", [Answer.model_json_schema(), Answer], ids=["dict", "pydantic"])
async def test_complete_forwards_schema(text_session, schema):
    caller, client, session = text_session
    async with caller:
        assert await caller.complete("system", "prompt", model="judge", response_schema=schema) == '{"answer": 42}'
    session.send_and_wait.assert_awaited_once_with("prompt", response_schema=schema, timeout=300.0)
    assert client.create_session.call_args.kwargs["model"] == "judge"
    session.disconnect.assert_awaited_once()
    client.delete_session.assert_awaited_once_with("test")


@pytest.mark.parametrize("schema,typed", [(Answer.model_json_schema(), True), (Answer, True), (Answer, False)])
async def test_complete_json(text_session, schema, typed):
    caller, client, session = text_session
    if typed:
        session.send_and_wait_typed = AsyncMock(return_value=Answer(answer=42))
    async with caller:
        assert await caller.complete_json("system", "prompt", schema=schema) == {"answer": 42}
    if schema is Answer and typed:
        session.send_and_wait_typed.assert_awaited_once_with("prompt", Answer, timeout=300.0)
        session.send_and_wait.assert_not_awaited()
    else:
        session.send_and_wait.assert_awaited_once_with("prompt", response_schema=schema, timeout=300.0)
    client.create_session.assert_awaited_once()
    session.disconnect.assert_awaited_once()
    client.delete_session.assert_awaited_once_with("test")


@pytest.mark.parametrize("accepts_timeout", [False, True])
async def test_legacy_session_schema_fallback(text_session, accepts_timeout):
    caller, _, session = text_session

    async def plain(prompt):
        return SimpleNamespace(data=SimpleNamespace(content='Prefix {"answer": 2}'))

    async def with_timeout(prompt, *, timeout):
        assert timeout == 300.0
        return await plain(prompt)

    session.send_and_wait = with_timeout if accepts_timeout else plain
    async with caller:
        assert await caller.complete_json("system", "prompt", schema=Answer.model_json_schema()) == {"answer": 2}


async def test_send_type_error_is_not_replayed(text_session):
    caller, client, session = text_session
    session.send_and_wait.side_effect = TypeError("invalid response")
    async with caller:
        with pytest.raises(TypeError, match="invalid response"):
            await caller.complete("system", "prompt", response_schema=Answer)
    session.send_and_wait.assert_awaited_once()
    client.delete_session.assert_awaited_once_with("test")


async def test_evalopt_native_revision_weights():
    async def complete(system_prompt, user_prompt, *, model=None, response_schema):
        props = response_schema["properties"]
        if "scoring_rules" in props:
            weights = props["scoring_rules"]["items"]["properties"]["weights"]
            assert weights["items"]["required"] == ["level", "weight"]
            return json.dumps({
                "direction": "reward accuracy", "lesson": "score correct answers higher",
                "observations": [{"name": "correct", "description": "Accuracy", "levels": ["yes", "no"]}],
                "scoring_rules": [{"field": "correct", "weights": [{"level": "yes", "weight": 1}], "when_tag": None}],
                "instructions": "", "pass_threshold": 1,
            })
        if "correct" in props["observations"]["properties"]:
            answer = "yes" if user_prompt.endswith("winner\n") else "no"
            return json.dumps({"observations": {"correct": answer}, "evidence": {"correct": "checked"}})
        return '{"observations": {}, "evidence": {}}'

    seed = EvaluatorSpec("qa", [], [])
    pair = PreferencePair("pair", "input", "task", "winner", "loser")
    result = await evolve_evaluator(seed, [pair], SimpleNamespace(complete=complete), steps=1)
    assert result.best_spec.scoring_rules[0].weights == {"yes": 1.0}


async def test_envgen_forwards_task_schema():
    complete = AsyncMock(return_value='{"tasks": []}')
    caller = SimpleNamespace(complete=complete)
    assert await synthesize_tasks(caller, BehaviorMap("test", 0, []), model="writer") == ([], [])
    kwargs = complete.await_args.kwargs
    assert kwargs["model"] == "writer"
    task = kwargs["response_schema"]["properties"]["tasks"]["items"]
    assert {"prompt", "verifier"} <= set(task["required"])
    assert task["properties"]["split"]["enum"] == ["train", "dev", "test"]


async def test_skillopt_forwards_edit_schema(text_session, monkeypatch):
    caller, client, session = text_session
    session.send_and_wait.return_value.data.content = '{"edits": []}'
    report = SuiteReport(total=1, passed=0, mean_hard=0, mean_soft=0, total_input_tokens=0,
                         total_output_tokens=0, outcomes=[])
    monkeypatch.setattr("agentopt.skillopt.run_eval_suite", AsyncMock(return_value=report))
    await optimize_skill([EvalTask(id="task", prompt="task")], epochs=1,
                         copilot_home=caller.copilot_home, client_factory=lambda _: client)
    edit = session.send_and_wait.await_args.kwargs["response_schema"]["properties"]["edits"]["items"]
    assert edit["properties"]["op"]["enum"] == ["add", "replace", "delete"]
