"""Tests for universal tool execution heartbeats and configurable/unlimited --turn-timeout."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import shellcompat as sh
from copilot.tools import ToolInvocation, _bind_progress_reporter
from rich.console import Console

from hammer import acp, cli
from hammer.config import RuntimeConfig, default_heartbeat_interval, default_turn_timeout
from hammer.harness import UNLIMITED_TURN_TIMEOUT_S, HammerHarness
from test_harness import FakeClient


async def test_long_tool_emits_heartbeats_and_sdk_report_progress(tmp_path: Path):
    progress_msgs: list[str] = []
    observer_events: list[tuple[str, dict[str, Any]]] = []

    class ProgressClient(FakeClient):
        async def create_session(self, **params: Any) -> Any:
            session = await super().create_session(**params)
            orig_send = session.send_and_wait

            async def wrapped_send(prompt: str, **kwargs: Any) -> Any:
                # Bind a real SDK progress reporter onto ToolInvocation during execution.
                bash_tool = session.params["tools"]["definitions"][0]
                orig_handler = bash_tool.handler

                async def wrapped_handler(inv: ToolInvocation) -> Any:
                    async def _record(msg: str) -> None:
                        progress_msgs.append(msg)

                    _bind_progress_reporter(inv, _record)
                    return await orig_handler(inv)

                bash_tool.handler = wrapped_handler
                return await orig_send(prompt)

            session.send_and_wait = wrapped_send
            return session

    cmd = sh.python_cmd("import time\ntime.sleep(0.45)\nprint('done-ok')\n", tmp_path / "scripts")
    client = ProgressClient(
        [
            [
                {"command": cmd, "description": "long step"},
                {"reply": "finished"},
            ]
        ]
    )
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", heartbeat_interval_s=0.1)
    async with HammerHarness(
        cfg,
        session_dir=tmp_path / "sess",
        client_factory=lambda _: client,
        observer=lambda kind, data: observer_events.append((kind, data)),
    ) as harness:
        res = await harness.run("run long step")

    assert res.reply == "finished"
    beats = [data for kind, data in observer_events if kind == "tool_heartbeat"]
    assert len(beats) >= 2
    assert all(b["description"] == "long step" and b["elapsed_s"] > 0 for b in beats)
    assert len(progress_msgs) >= 2
    assert any("still running" in m for m in progress_msgs)

    # Confirm no heartbeat fires after command completion.
    count_after = len(beats)
    await asyncio.sleep(0.2)
    assert len([d for k, d in observer_events if k == "tool_heartbeat"]) == count_after


async def test_heartbeat_zero_disables_heartbeats(tmp_path: Path):
    observer_events: list[tuple[str, dict[str, Any]]] = []
    cmd = sh.python_cmd("import time\ntime.sleep(0.25)\nprint('ok')\n", tmp_path / "scripts")
    client = FakeClient([[{"command": cmd, "description": "quiet step"}, {"reply": "ok"}]])
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", heartbeat_interval_s=0.0)
    async with HammerHarness(
        cfg,
        session_dir=tmp_path / "sess",
        client_factory=lambda _: client,
        observer=lambda kind, data: observer_events.append((kind, data)),
    ) as harness:
        res = await harness.run("run quiet step")

    assert res.reply == "ok"
    assert not [d for k, d in observer_events if k == "tool_heartbeat"]


async def test_turn_timeout_zero_maps_to_unlimited_and_custom_value_forwarded(tmp_path: Path):
    seen_timeouts: list[float] = []

    class TimeoutClient(FakeClient):
        async def create_session(self, **params: Any) -> Any:
            session = await super().create_session(**params)
            orig_send = session.send_and_wait

            async def wrapped_send(prompt: str, *, timeout: float = 60.0) -> Any:
                seen_timeouts.append(timeout)
                return await orig_send(prompt)

            session.send_and_wait = wrapped_send
            return session

    for configured, expected in ((0.0, UNLIMITED_TURN_TIMEOUT_S), (7200.0, 7200.0)):
        client = TimeoutClient([[{"reply": "ok"}]])
        cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", turn_timeout_s=configured)
        async with HammerHarness(cfg, session_dir=tmp_path / f"sess-{int(configured)}", client_factory=lambda _: client) as h:
            assert (await h.run("hi")).reply == "ok"

    assert seen_timeouts == [UNLIMITED_TURN_TIMEOUT_S, 7200.0]


def test_timing_cli_flags_env_defaults_and_validation(monkeypatch):
    monkeypatch.setenv("HAMMER_TURN_TIMEOUT", "14400")
    monkeypatch.setenv("HAMMER_HEARTBEAT", "15")
    assert default_turn_timeout() == 14400.0
    assert default_heartbeat_interval() == 15.0

    # Invalid env values safely fall back to defaults.
    monkeypatch.setenv("HAMMER_TURN_TIMEOUT", "-5")
    monkeypatch.setenv("HAMMER_HEARTBEAT", "nan")
    assert default_turn_timeout() == 3600.0
    assert default_heartbeat_interval() == 30.0

    parser = cli._build_parser()
    for argv in (
        ["--turn-timeout", "0", "--heartbeat", "10", "acp"],
        ["acp", "--turn-timeout", "0", "--heartbeat", "10"],
        ["eval", "--suite", "tasks.jsonl", "--turn-timeout", "7200", "--heartbeat", "0"],
    ):
        ns = parser.parse_args(argv)
        kw = cli._timing_kwargs(ns)
        assert "turn_timeout_s" in kw and "heartbeat_interval_s" in kw

    with pytest.raises(SystemExit):
        parser.parse_args(["--turn-timeout", "-1"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--heartbeat", "inf"])


def test_heartbeat_surfaces_in_observer_stream_json_and_acp(tmp_path: Path):
    assert "tool_heartbeat" in cli.STREAM_JSON_EVENTS

    buf = StringIO()
    obs = cli._make_observer(Console(file=buf, force_terminal=False, color_system=None), stream_text_to=None)
    obs(
        "tool_heartbeat",
        {"call_id": "c1", "tool": "bash", "description": "train", "elapsed_s": 60.0, "timeout_s": 1440, "background_after_s": None},
    )
    assert "still running (60s / timeout 1440s)" in buf.getvalue()

    server = acp.AcpServer(RuntimeConfig(workdir=tmp_path))
    server._observe("s1", "tool_heartbeat", {"call_id": "c1", "tool": "bash", "description": "train", "elapsed_s": 60.2})
    frame = json.loads(server.outbox.get_nowait().decode("utf-8"))
    assert frame["method"] == "session/update"
    upd = frame["params"]["update"]
    assert upd == {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "in_progress", "title": "train (60s)"}


async def test_bench_optimize_and_sleep_cli_pass_observer_for_live_heartbeats(monkeypatch, tmp_path: Path):
    from hammer import bench as bench_mod
    from hammer.bench import BASELINE, BenchCell, BenchResult
    from hammer.skillopt import OptimizationResult, optimize_skill
    from hammer.sleep import SessionDigest
    from hammer.tasks import EvalTask

    suite = tmp_path / "tasks.jsonl"
    suite.write_text(json.dumps(EvalTask(id="t1", prompt="hi", reference="hi", split="dev").to_dict()) + "\n", encoding="utf-8")
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: demo\ndescription: d\n---\nrule\n", encoding="utf-8")
    parser = cli._build_parser()
    seen_observers: list[tuple[str, Any]] = []

    async def fake_bench(tasks, models, variants, **kwargs):
        seen_observers.append(("bench", kwargs.get("observer")))
        cell = BenchCell(model="m1", skill=BASELINE, mean_hard=1.0, mean_soft=1.0, passed=1, total=1)
        return BenchResult(
            models=["m1"], skills=[], cells=[cell],
            target_evolvability={"m1": {"mean_delta_hard": 0.0, "mean_delta_soft": 0.0}},
            skill_efficacy={},
        )

    async def fake_opt(tasks, **kwargs):
        seen_observers.append(("opt", kwargs.get("observer")))
        return OptimizationResult(
            best_skill=skill.read_text(encoding="utf-8"),
            baseline_dev_hard=1.0, baseline_dev_soft=1.0,
            best_dev_hard=1.0, best_dev_soft=1.0, history=[],
        )

    monkeypatch.setattr(bench_mod, "run_transfer_bench", fake_bench)
    monkeypatch.setattr(cli, "optimize_skill", fake_opt)
    monkeypatch.setattr(cli, "harvest_sessions", lambda **kw: [SessionDigest(session_id="s1", cwd=str(tmp_path), intent="fix")])

    assert await cli._cmd_bench(
        parser.parse_args(["bench", "--suite", str(suite), "--models", "m1", "--heartbeat", "1", "--out", str(tmp_path / "b.json")])
    ) == 0
    assert await cli._cmd_optimize(
        parser.parse_args(["optimize", "--suite", str(suite), "--skill", str(skill), "--heartbeat", "1", "--out", str(tmp_path / "o")])
    ) == 0
    assert await cli._cmd_sleep(
        parser.parse_args(["sleep", "--skill", str(skill), "--heartbeat", "1"])
    ) == 0
    assert len(seen_observers) == 3 and all(callable(obs) for _, obs in seen_observers)

    # Verify optimize_skill itself forwards observer to run_eval_suite in both skill modes.
    from hammer import skillopt as skillopt_mod

    forwarded: list[Any] = []
    real_eval = skillopt_mod.run_eval_suite

    async def spy_eval(*args, **kwargs):
        forwarded.append(kwargs.get("observer"))
        return await real_eval(*args, **kwargs)

    monkeypatch.setattr(skillopt_mod, "run_eval_suite", spy_eval)
    def marker_obs(kind: str, data: dict[str, Any]) -> None:
        return None
    for via_provider in (False, True):
        await optimize_skill(
            [EvalTask(id="t1", prompt="hi", reference="hi", split="train"), EvalTask(id="t2", prompt="hi", reference="hi", split="dev")],
            initial_skill=skill.read_text(encoding="utf-8"),
            epochs=1,
            use_skill_provider=via_provider,
            observer=marker_obs,
            client_factory=lambda _: FakeClient([[{"reply": "hi"}], [{"reply": "hi"}], [{"reply": '{"edits": []}'}]]),
        )
    assert forwarded and all(obs is marker_obs for obs in forwarded)
