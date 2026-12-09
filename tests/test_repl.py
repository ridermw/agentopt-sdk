"""Offline tests for interactive REPL helpers and turn cancellation (no live Copilot calls)."""

from __future__ import annotations

import asyncio
import io
import json
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import shellcompat as sh
from rich.console import Console

from agentopt.auth import ModelEntry, to_model_entries
from agentopt.cli import (
    format_model_choices,
    format_session_lines,
    format_skill_lines,
    handle_repl_command,
    parse_effort,
    parse_repl_command,
    resolve_model_choice,
    run_turn_interruptible,
)
from agentopt.config import RuntimeConfig, list_sessions, make_session_dir
from agentopt.harness import AgentOptHarness
from agentopt.permissions import PermissionPolicy
from agentopt.skills import LocalSkillProvider, SkillEntry
from agentopt.transcript import TranscriptStore
from test_harness import FakeClient

MODELS = [
    ModelEntry(id="gpt-a", name="GPT A", supports_reasoning_effort=True),
    ModelEntry(id="claude-b", name="Claude B"),
    ModelEntry(id="auto", name="auto"),
]


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))


def _console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=200, color_system=None), buf


def _harness(tmp_path: Path, scripts: list[list[dict[str, Any]]], **kw: Any) -> tuple[AgentOptHarness, FakeClient]:
    fake = FakeClient(scripts)
    cfg = RuntimeConfig(model="gpt-a", workdir=tmp_path, permission_mode="auto")
    h = AgentOptHarness(
        cfg,
        session_dir=make_session_dir(tmp_path),
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
        **kw,
    )
    return h, fake


def test_parse_repl_command() -> None:
    assert parse_repl_command("/model") == ("model", "")
    assert parse_repl_command("  /MODEL gpt-a ") == ("model", "gpt-a")
    assert parse_repl_command("/effort high") == ("effort", "high")
    assert parse_repl_command("hello /model") is None
    assert parse_repl_command("//not a command") is None


def test_parse_effort() -> None:
    assert parse_effort("HIGH") == "high"
    assert parse_effort("off") is None
    with pytest.raises(ValueError):
        parse_effort("extreme")


def test_format_model_choices_marks_current_and_reasoning() -> None:
    lines = format_model_choices(MODELS, "claude-b")
    assert len(lines) == 3
    assert lines[0].lstrip().startswith("1.") and "[reasoning_effort]" in lines[0]
    assert lines[1].startswith("*") and "claude-b" in lines[1]
    assert "[reasoning_effort]" not in lines[1]
    assert not lines[0].startswith("*")


def test_resolve_model_choice() -> None:
    assert resolve_model_choice("1", MODELS) == "gpt-a"
    assert resolve_model_choice("claude-b", MODELS) == "claude-b"
    assert resolve_model_choice("CLAUDE-B", MODELS) == "claude-b"
    assert resolve_model_choice("", MODELS) is None
    assert resolve_model_choice("q", MODELS) is None
    with pytest.raises(ValueError):
        resolve_model_choice("9", MODELS)
    with pytest.raises(ValueError):
        resolve_model_choice("nope", MODELS)


def test_to_model_entries_reads_capabilities() -> None:
    raw = [
        SimpleNamespace(id="m1", name="M1", capabilities=SimpleNamespace(supports=SimpleNamespace(reasoning_effort=True))),
        SimpleNamespace(id="m2", name="M2"),
    ]
    entries = to_model_entries(raw)
    assert [(e.id, e.supports_reasoning_effort) for e in entries] == [("m1", True), ("m2", False)]


def test_format_skill_lines() -> None:
    provider = LocalSkillProvider.from_entries([SkillEntry(name="lint", description="Run linters", markdown="x")])
    pinned = "---\nname: pinned-one\ndescription: Pinned skill\n---\nbody"
    lines = format_skill_lines(provider, pinned)
    assert lines[0] == "- lint: Run linters"
    assert "[pinned] pinned-one: Pinned skill" in lines[1]
    assert format_skill_lines(None, None) == []


def test_list_sessions_filters_by_cwd_and_previews(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    other = tmp_path / "other"
    proj.mkdir()
    other.mkdir()
    s1 = make_session_dir(proj, "s1")
    time.sleep(0.01)
    s2 = make_session_dir(proj, "s2")
    make_session_dir(other, "s3")
    (s2 / "transcript.json").write_text(
        json.dumps({"items": [{"role": "user", "content": "fix   the\nbug"}, {"role": "assistant", "content": "ok"}]}),
        encoding="utf-8",
    )
    found = list_sessions(proj)
    assert [s.id for s in found] == ["s2", "s1"]
    assert found[0].items == 2 and found[0].preview == "fix the bug"
    lines = format_session_lines(found, current=s1)
    assert lines[1].startswith("* s1") and "fix the bug" in lines[0]
    assert len(list_sessions(None)) == 3
    assert len(list_sessions(proj, limit=1)) == 1


def test_close_dangling_tool_calls(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path)
    store.append_user("go")
    store.append_assistant("", [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}])
    store.append_tool_result("c1", "done")
    assert store.close_dangling_tool_calls("cancelled") == 1
    assert store.items[-1] == {"role": "tool", "tool_call_id": "c2", "content": "cancelled", "success": False}
    assert store.close_dangling_tool_calls("cancelled") == 0


async def test_repl_commands_model_effort_clear_skills_sessions(tmp_path: Path) -> None:
    h, fake = _harness(tmp_path, [[{"reply": "hi"}], [{"reply": "again"}], [{"reply": "fresh"}]])
    out, buf = _console()
    async with h:
        await h.run("hello")
        assert len(fake.sessions) == 1

        assert await handle_repl_command(h, "model", "claude-b", out=out)
        assert h.config.model == "claude-b" and h._session is None

        assert await handle_repl_command(h, "effort", "high", out=out)
        assert h.config.reasoning_effort == "high"
        await h.run("next")
        params = fake.sessions[-1].params
        assert params["model"] == "claude-b"
        assert params["inference"] == {"reasoning_effort": "high"}
        # Conversation is kept: the fresh SDK session imported the prior transcript.
        assert fake.sessions[-1].rpc.history.imported

        assert await handle_repl_command(h, "effort", "bogus", out=out)
        assert h.config.reasoning_effort == "high"
        assert await handle_repl_command(h, "effort", "off", out=out)
        assert h.config.reasoning_effort is None

        old_dir = h.session_dir
        assert await handle_repl_command(h, "clear", "", out=out)
        assert h.session_dir != old_dir and h.transcript.items == []
        await h.run("new start")
        assert h.transcript.items[0]["content"] == "new start"
        assert not fake.sessions[-1].rpc.history.imported

        assert await handle_repl_command(h, "sessions", "", out=out)
        assert await handle_repl_command(h, "skills", "", out=out)
        assert await handle_repl_command(h, "unknown", "", out=out)
        assert await handle_repl_command(h, "exit", "", out=out) is False
    text = buf.getvalue()
    assert "Switched model to claude-b" in text
    assert "Reasoning effort set to high" in text
    assert "Usage: /effort" in text
    assert old_dir.name in text and h.session_dir.name in text
    assert "No skills loaded" in text
    assert "Unknown command /unknown" in text


async def test_repl_model_picker_by_number(tmp_path: Path) -> None:
    h, fake = _harness(tmp_path, [])

    async def fake_list_models() -> list[ModelEntry]:
        return MODELS

    fake.list_models = fake_list_models  # type: ignore[attr-defined]
    answers = iter(["2"])
    prompt_session = SimpleNamespace(prompt=lambda _msg: next(answers))
    out, buf = _console()
    async with h:
        assert await handle_repl_command(h, "model", "", out=out, prompt_session=prompt_session)
    assert h.config.model == "claude-b"
    text = buf.getvalue()
    assert "*  1. gpt-a" in text and "[reasoning_effort]" in text
    assert "Switched model to claude-b" in text


async def test_harness_cancel_kills_bash_and_repairs_transcript(tmp_path: Path) -> None:
    # The sleeping command occupies the only default worker; cancellation must not queue behind it.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    h, fake = _harness(tmp_path, [[{"command": sh.sleep(30), "call_id": "c1"}, {"reply": "never"}], [{"reply": "after"}]])
    async with h:
        task = asyncio.ensure_future(h.run("long job"))
        for _ in range(200):
            if h.running_process_count():
                break
            await asyncio.sleep(0.02)
        assert h.running_process_count() == 1
        t0 = time.monotonic()
        task.cancel()
        killed = await h.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert killed == 1
        assert time.monotonic() - t0 < 5
        assert fake.sessions[0].aborted and h._session is None
        roles = [i["role"] for i in h.transcript.items]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert h.transcript.items[2]["success"] is False
        assert "interrupted" in h.transcript.items[3]["content"]

        # Let the bash worker thread finish; its stale result must not be appended.
        for _ in range(100):
            await asyncio.sleep(0.02)
        assert len(h.transcript.items) == 4

        res = await h.run("continue")
        assert res.reply == "after"
        assert fake.sessions[-1].rpc.history.imported


async def test_run_turn_interruptible_handles_sigint(tmp_path: Path) -> None:
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    h, fake = _harness(tmp_path, [[{"command": sh.sleep(30), "call_id": "c1"}, {"reply": "never"}]])
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGINT)

    async def send_sigint_when_running() -> None:
        for _ in range(500):
            if h.running_process_count():
                break
            await asyncio.sleep(0.02)
        assert h.running_process_count(), "shell command never started"
        # raise_signal delivers SIGINT in-process on POSIX and Windows alike (os.kill with
        # SIGINT would terminate the process on Windows instead of signalling it).
        signal.raise_signal(signal.SIGINT)

    async with h:
        sender = loop.create_task(send_sigint_when_running())
        res = await asyncio.wait_for(run_turn_interruptible(h, "long job"), timeout=10)
        await sender
    assert res is None
    assert h.running_process_count() == 0
    assert fake.sessions[0].aborted
    assert signal.getsignal(signal.SIGINT) == previous


async def test_run_turn_interruptible_returns_result(tmp_path: Path) -> None:
    h, _ = _harness(tmp_path, [[{"reply": "done"}]])
    async with h:
        res = await run_turn_interruptible(h, "quick", install_sigint=False)
    assert res is not None and res.reply == "done"
