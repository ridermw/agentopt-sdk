"""Offline tests for the v0.1.0 hardening fixes and headless worker primitives."""

from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import shellcompat as sh

import agentopt.cli as cli
import agentopt.harness as harness_mod
from agentopt.config import RuntimeConfig, agentopt_home, copilot_state_dir, make_session_dir, sessions_root
from agentopt.locking import LOCK_RELPATH, SessionBusyError, SessionLock
from agentopt.meter import Meter
from agentopt.permissions import PermissionPolicy
from agentopt.skillopt import (
    DEFAULT_PARSE_RETRIES,
    SkillEdit,
    _propose_edits,
    apply_edits,
    optimize_skill,
    parse_edit_proposal,
)
from agentopt.sleep import redact_secrets
from agentopt.terminal import TerminalSanitizer, sanitize_terminal_text
from test_harness import FakeClient, FakeSession

POSIX = os.name != "nt"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_MCP_CONFIG", raising=False)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _cfg(workdir: Path, **kw: Any) -> RuntimeConfig:
    return RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto", **kw)


def _harness(cfg: RuntimeConfig, session_dir: Path, client: Any, **kw: Any) -> harness_mod.AgentOptHarness:
    return harness_mod.AgentOptHarness(
        cfg,
        session_dir=session_dir,
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: client,
        **kw,
    )


# ---------------------------------------------------------------------------
# a) private 0700 state directories
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not POSIX, reason="POSIX permission bits")
def test_state_dirs_are_private_on_posix(tmp_path: Path) -> None:
    home = tmp_path / "home"
    # Simulate an existing directory with a group permission, inside pytest's private tmp_path.
    old_mask = os.umask(0o027)
    try:
        home.mkdir(mode=0o710)
    finally:
        os.umask(old_mask)
    assert _mode(home) == 0o710
    assert agentopt_home() == home
    assert _mode(home) == 0o700
    assert _mode(copilot_state_dir()) == 0o700
    assert _mode(sessions_root()) == 0o700
    override = copilot_state_dir(tmp_path / "custom-copilot")
    assert _mode(override) == 0o700
    sess = make_session_dir(tmp_path)
    assert _mode(sess) == 0o700


@pytest.mark.skipif(not POSIX, reason="POSIX permission bits")
def test_fresh_home_is_created_private(tmp_path: Path) -> None:
    root = sessions_root()
    assert _mode(tmp_path / "home") == 0o700
    assert _mode(root) == 0o700


@pytest.mark.skipif(not POSIX, reason="POSIX permission bits")
def test_nested_state_dirs_are_private_before_chmod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "nested"
    state = root / "state"
    # Observe creation modes without the follow-up chmod that tightens existing directories.
    monkeypatch.setattr(os, "chmod", lambda *_: None)
    original = os.umask(0)
    try:
        assert copilot_state_dir(state) == state
        assert _mode(root) == _mode(state) == 0o700
    finally:
        os.umask(original)


def test_state_dirs_work_without_chmod_semantics(tmp_path: Path) -> None:
    # Cross-platform: the helpers create directories and never raise (Windows skips chmod).
    assert sessions_root().is_dir()
    assert copilot_state_dir().is_dir()
    assert make_session_dir(tmp_path).is_dir()


# ---------------------------------------------------------------------------
# b) terminal escape-sequence sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("plain text\twith tab\nand newline", "plain text\twith tab\nand newline"),
        ("\x1b]0;evil title\x07after", "after"),
        ("\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\", "link"),
        ("\x1b]52;c;ZXZpbA==\x07clip", "clip"),
        ("a\x1bP1$qm\x1b\\b", "ab"),
        ("a\x1b_apc payload\x1b\\b", "ab"),
        ("a\x1b^pm payload\x1b\\b", "ab"),
        ("a\x1bXsos payload\x1b\\b", "ab"),
        ("\x1b[2J\x1b[Hcleared", "cleared"),
        ("x\x1b[10;20Hy\x1b[Kz", "xyz"),
        ("\x1b[?1049hscreen", "screen"),
        ("\x1bcreset", "reset"),
        ("bell\x07 bs\x08 nul\x00!", "bell bs nul!"),
        ("crlf\r\nline", "crlf\nline"),
        ("c1\x9b2Jz", "c1z"),
        ("unicode é 中文 😀", "unicode é 中文 😀"),
        ("dangling \x1b]0;never terminated", "dangling "),
    ],
)
def test_sanitize_terminal_text_strips_dangerous_sequences(raw: str, expected: str) -> None:
    assert sanitize_terminal_text(raw) == expected


def test_sanitize_terminal_text_keeps_sgr_colors() -> None:
    colored = "\x1b[1;31mred bold\x1b[0m normal"
    assert sanitize_terminal_text(colored) == colored
    assert sanitize_terminal_text("") == ""


def test_terminal_sanitizer_handles_arbitrary_chunk_boundaries() -> None:
    raw = "a\x1b]title\x1b\\b\x90hidden\x9cc\x1b[2J\x1b[1;31mred\x9b0m\r\n"
    expected = "abc\x1b[1;31mred\x1b[0m\n"
    sanitizer = TerminalSanitizer()
    assert "".join(sanitizer.feed(ch) for ch in raw) == expected


def test_cli_observer_sanitizes_streamed_text_and_tool_descriptions() -> None:
    from rich.console import Console

    out_buf, err_buf = io.StringIO(), io.StringIO()
    out = Console(file=out_buf, force_terminal=False, width=200)
    err = Console(file=err_buf, force_terminal=False, width=200)
    observe = cli._make_observer(err, stream_text_to=out)
    observe("text_delta", {"delta": "hi\x1b]0;pwned\x07 there\x1b[2J"})
    observe("text_delta", {"delta": "\x1b]0;hidden"})
    observe("text_delta", {"delta": " title\x07visible"})
    observe("text_delta", {"delta": "\x1b]dangling"})
    observe("turn_start", {})
    observe("text_delta", {"delta": "next"})
    assert out_buf.getvalue() == "hi therevisiblenext"
    observe("tool_start", {"description": "List [bold]files\x1b]52;c;eA==\x07", "timeout_s": 5})
    observe("error", {"message": "boom\x1b[H"})
    assert "\x1b" not in out_buf.getvalue() and "hi there" in out_buf.getvalue()
    err_text = err_buf.getvalue()
    assert "\x1b" not in err_text and "\x07" not in err_text
    assert "List [bold]files" in err_text  # rich markup in untrusted text is shown literally
    assert "boom" in err_text


# ---------------------------------------------------------------------------
# c) absolute MCP bridge command in the prompt hint
# ---------------------------------------------------------------------------


def test_mcp_bridge_command_is_absolute() -> None:
    cmd = harness_mod.mcp_bridge_command(powershell=sh.IS_PS)
    tokens = cmd.split(" ")
    if tokens[0] == "&":
        tokens = tokens[1:]
    first = tokens[0].strip("'")
    if cmd.endswith(" -m agentopt.mcp_bridge"):
        assert first == sys.executable or Path(first).is_absolute()
    else:
        assert cmd.endswith(" mcp")
        assert Path(" ".join(tokens[:-1]).strip("'")).is_absolute()


def test_mcp_bridge_command_falls_back_to_python_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_python = tmp_path / "py dir" / "python"
    fake_python.parent.mkdir()
    monkeypatch.setattr(harness_mod.sys, "executable", str(fake_python))
    monkeypatch.setattr(harness_mod.shutil, "which", lambda _name: None)
    bash_cmd = harness_mod.mcp_bridge_command(powershell=False)
    assert bash_cmd.endswith("-m agentopt.mcp_bridge")
    assert str(fake_python) in bash_cmd and bash_cmd.startswith("'")  # quoted because of the space
    ps_cmd = harness_mod.mcp_bridge_command(powershell=True)
    assert ps_cmd.startswith("& '") and ps_cmd.endswith("-m agentopt.mcp_bridge")


def test_mcp_prompt_line_mentions_absolute_command() -> None:
    line = harness_mod.mcp_cli_prompt_line(["docs"], command="/abs/bin/agentopt mcp")
    assert "\n" not in line.strip()
    assert "`agentopt mcp`" in line and "/abs/bin/agentopt mcp" in line


async def test_harness_prompt_uses_resolved_bridge_command(tmp_path: Path) -> None:
    client = FakeClient(scripts=[[{"reply": "ok"}]])
    cfg = _cfg(tmp_path, mcp_servers={"docs": {"command": "docs-mcp"}})
    async with _harness(cfg, tmp_path / "sess", client) as harness:
        await harness.run("hi")
    params = client.sessions[0].params
    prompt = params["system_message"]["content"]
    expected = harness_mod.mcp_bridge_command(powershell=sh.IS_PS)
    assert expected in prompt or expected == "agentopt mcp"
    # Still exactly one model-facing tool.
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]


# ---------------------------------------------------------------------------
# d) advisory session locking
# ---------------------------------------------------------------------------


def test_session_lock_contention_and_release(tmp_path: Path) -> None:
    sess = tmp_path / "sess"
    first = SessionLock(sess).acquire()
    assert first.held and (sess / LOCK_RELPATH).exists()
    second = SessionLock(sess)
    with pytest.raises(SessionBusyError):
        second.acquire()
    assert not second.held
    first.release()
    first.release()  # idempotent
    with SessionLock(sess) as again:
        assert again.held
    assert not again.held
    SessionLock(sess).acquire().release()


@pytest.mark.skipif(not POSIX, reason="POSIX permission bits")
def test_session_lock_enforces_private_session_dir_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. New custom session dir is created private (0700) along with .state.
    fresh = tmp_path / "fresh_custom_sess"
    with SessionLock(fresh):
        assert _mode(fresh) == 0o700
        assert _mode(fresh / ".state") == 0o700

    # 2. Existing recognized session dir (has session.json) is tightened to 0700.
    legacy = tmp_path / "legacy_sess"
    old_mask = os.umask(0o027)
    try:
        legacy.mkdir(mode=0o710)
    finally:
        os.umask(old_mask)
    assert _mode(legacy) == 0o710
    (legacy / "session.json").write_text('{"id": "legacy"}\n', encoding="utf-8")
    with SessionLock(legacy):
        assert _mode(legacy) == 0o700
        assert _mode(legacy / ".state") == 0o700

    # 3. Existing unrecognized non-private dir is rejected without modifying its permissions.
    shared = tmp_path / "shared_dir"
    old_mask = os.umask(0o027)
    try:
        shared.mkdir(mode=0o710)
    finally:
        os.umask(old_mask)
    assert _mode(shared) == 0o710
    with pytest.raises(PermissionError, match="non-private"):
        SessionLock(shared).acquire()
    assert _mode(shared) == 0o710
    assert not (shared / ".state").exists()

    # 4. Recognized session dir whose chmod fails (e.g. foreign-owned) is still rejected.
    foreign = tmp_path / "foreign_sess"
    old_mask = os.umask(0o027)
    try:
        foreign.mkdir(mode=0o710)
    finally:
        os.umask(old_mask)
    (foreign / "session.json").write_text('{"id": "foreign"}\n', encoding="utf-8")

    def fail_chmod(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(os, "chmod", fail_chmod)
    with pytest.raises(PermissionError, match="non-private"):
        SessionLock(foreign).acquire()


async def test_harness_holds_session_lock_until_close(tmp_path: Path) -> None:
    sess = tmp_path / "sess"
    client = FakeClient(scripts=[[{"reply": "one"}]])
    async with _harness(_cfg(tmp_path), sess, client) as harness:
        await harness.run("hi")
        with pytest.raises(SessionBusyError):
            SessionLock(sess).acquire()
        other = _harness(_cfg(tmp_path), sess, FakeClient(scripts=[]))
        with pytest.raises(SessionBusyError):
            await other.start()
        await other.close()
    # Released on close.
    SessionLock(sess).acquire().release()


@pytest.mark.parametrize("stage", ["disconnect", "delete_session", "stop"])
async def test_close_releases_lock_when_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    sess = tmp_path / "session"
    client = FakeClient([[{"reply": "ok"}]])
    harness = _harness(_cfg(tmp_path), sess, client)
    await harness.start()
    await harness.run("hi")
    entered = asyncio.Event()

    async def block(*_: Any) -> None:
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(client.sessions[0] if stage == "disconnect" else client, stage, block)
    closing = asyncio.create_task(harness.close())
    await asyncio.wait_for(entered.wait(), timeout=5)
    with pytest.raises(SessionBusyError):
        SessionLock(sess).acquire()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    SessionLock(sess).acquire().release()
    await harness.close()


async def test_switch_session_rotates_lock(tmp_path: Path) -> None:
    sess_a, sess_b = tmp_path / "a", tmp_path / "b"
    client = FakeClient(scripts=[[{"reply": "one"}], [{"reply": "two"}]])
    async with _harness(_cfg(tmp_path), sess_a, client) as harness:
        await harness.run("hi")
        await harness.switch_session(sess_b)
        SessionLock(sess_a).acquire().release()  # old session is free
        with pytest.raises(SessionBusyError):
            SessionLock(sess_b).acquire()
        # Switching into a busy session fails without dropping the current lock.
        blocker = SessionLock(sess_a).acquire()
        with pytest.raises(SessionBusyError):
            await harness.switch_session(sess_a)
        blocker.release()
        with pytest.raises(SessionBusyError):
            SessionLock(sess_b).acquire()
    SessionLock(sess_b).acquire().release()


# ---------------------------------------------------------------------------
# e) --json / --stream-json always produce valid JSON
# ---------------------------------------------------------------------------


def _patch_cli_harness(monkeypatch: pytest.MonkeyPatch, client: Any) -> None:
    real = harness_mod.AgentOptHarness

    def factory(cfg: RuntimeConfig, **kw: Any) -> harness_mod.AgentOptHarness:
        return real(cfg, client_factory=lambda _: client, **kw)

    monkeypatch.setattr(cli, "AgentOptHarness", factory)


def _run_main(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    return int(exc_info.value.code or 0)


@pytest.mark.parametrize("flag", ["--json", "--stream-json"])
@pytest.mark.parametrize("tty", [True, False])
def test_headless_permissions_keep_stdout_machine_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str, tty: bool
) -> None:
    from copilot.rpc import PermissionDecisionApproveOnce, PermissionDecisionReject

    stdin = io.StringIO("y\n")
    monkeypatch.setattr(stdin, "isatty", lambda: tty)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.chdir(tmp_path)
    send = FakeSession.send_and_wait

    async def request_then_send(self: FakeSession, prompt: str) -> Any:
        decide = self.params["permissions"]["on_request"]
        result = decide(SimpleNamespace(kind="custom-tool", tool_name="demo"), {})
        assert isinstance(result, PermissionDecisionApproveOnce if tty else PermissionDecisionReject)
        return await send(self, prompt)

    monkeypatch.setattr(FakeSession, "send_and_wait", request_then_send)
    _patch_cli_harness(monkeypatch, FakeClient([[{"reply": "done"}]]))
    assert _run_main(["-p", "hi", flag, "--permissions", "interactive"]) == 0
    captured = capsys.readouterr()
    results = [json.loads(line) for line in captured.out.splitlines()] if flag == "--stream-json" else [json.loads(captured.out)]
    assert results[-1]["reply"] == "done"
    assert ("Approve?" in captured.err) == tty
    assert (stdin.tell() > 0) == tty


def test_json_success_includes_ok_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _patch_cli_harness(monkeypatch, FakeClient(scripts=[[{"reply": "done"}]]))
    code = _run_main(["-p", "hi", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True and payload["reply"] == "done"
    assert payload["errors"] == [] and payload["session_dir"]


@pytest.mark.parametrize("exc, expected_code", [(RuntimeError("sdk exploded"), 1), (KeyboardInterrupt(), 130)])
def test_json_error_output_is_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc: BaseException,
    expected_code: int,
) -> None:
    monkeypatch.chdir(tmp_path)

    class Exploding:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        async def __aenter__(self) -> "Exploding":
            raise exc

        async def __aexit__(self, *_: Any) -> None:
            return None

    monkeypatch.setattr(cli, "AgentOptHarness", Exploding)
    code = _run_main(["-p", "hi", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == expected_code
    assert payload["ok"] is False
    assert payload["error"] == ("sdk exploded" if expected_code == 1 else "interrupted")
    assert payload["session_dir"] and Path(payload["session_dir"]).is_dir()


def test_json_error_on_busy_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sess = make_session_dir(tmp_path)
    _patch_cli_harness(monkeypatch, FakeClient(scripts=[[{"reply": "never"}]]))
    with SessionLock(sess):
        code = _run_main(["-p", "hi", "--json", "--resume", sess.name])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1 and payload["ok"] is False
    assert "in use" in payload["error"]


def test_stream_json_emits_jsonl_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    script = [
        {"command": sh.echo("streamed"), "description": "Echo", "call_id": "c1"},
        {"reply": "all done"},
    ]
    _patch_cli_harness(monkeypatch, FakeClient(scripts=[script]))
    code = _run_main(["-p", "hi", "--stream-json"])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    events = [json.loads(ln) for ln in lines]  # every line is standalone JSON
    types = [e["type"] for e in events]
    assert code == 0
    for kind in ("tool_start", "tool_done", "meter", "text_delta"):
        assert kind in types
    assert types.index("tool_start") < types.index("tool_done") < types.index("result")
    final = events[-1]
    assert final["type"] == "result" and final["ok"] is True
    assert final["reply"] == "all done" and final["errors"] == []
    assert final["meter"]["tool_calls"] == 1 and final["session_dir"]


def test_stream_json_error_still_ends_with_result_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("no client")

    monkeypatch.setattr(cli, "AgentOptHarness", boom)
    code = _run_main(["-p", "hi", "--stream-json"])
    events = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert code == 1
    assert events[-1]["type"] == "result" and events[-1]["ok"] is False
    assert events[-1]["error"] == "no client"


# ---------------------------------------------------------------------------
# f) SkillEdit strict validation, replace dedup, optimizer parse retries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        {"op": "add", "content": None},
        {"op": "add", "content": ["a", "b"]},
        {"op": "add", "content": {"x": 1}},
        {"op": "add", "content": 42},
        {"op": "add", "content": True},
        {"op": "add", "content": "   "},
        {"op": "replace", "target": "old", "content": None},
        {"op": "replace", "target": ["old"], "content": "new"},
        {"op": "replace", "target": None, "content": "new"},
        {"op": "delete", "target": 7},
        {"op": "delete"},
        {"op": "add", "content": "ok", "rationale": ["not", "text"]},
        {"op": "rewrite", "content": "x"},
    ],
)
def test_skill_edit_rejects_non_string_fields(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SkillEdit.from_dict(data)


def test_skill_edit_accepts_valid_strings() -> None:
    edit = SkillEdit.from_dict({"op": "REPLACE", "target": " old ", "content": " new rule ", "rationale": "why"})
    assert (edit.op, edit.target, edit.content, edit.rationale) == ("replace", "old", "new rule", "why")
    assert SkillEdit.from_dict({"op": "delete", "target": "x"}).target == "x"


def test_replace_does_not_duplicate_existing_rule() -> None:
    skill = "---\nname: demo\ndescription: d\n---\n# Demo\nAlways run tests first.\n"
    skill, _ = apply_edits(skill, [SkillEdit(op="add", content="Prefer small diffs."), SkillEdit(op="add", content="Check logs.")])
    out, applied = apply_edits(skill, [SkillEdit(op="replace", target="Check logs", content="Prefer small diffs.")])
    assert applied == []
    assert out.lower().count("prefer small diffs.") == 1
    # Replacement text already in the prefix is also a no-op.
    out2, applied2 = apply_edits(skill, [SkillEdit(op="replace", target="Check logs", content="Always run tests first.")])
    assert applied2 == [] and out2.count("Always run tests first.") == 1
    # A genuinely new replacement still applies.
    out3, applied3 = apply_edits(skill, [SkillEdit(op="replace", target="Check logs", content="Read the logs.")])
    assert len(applied3) == 1 and "Read the logs." in out3 and "Check logs." not in out3


def test_parse_edit_proposal_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        parse_edit_proposal("not json at all")
    with pytest.raises(ValueError):
        parse_edit_proposal('{"edits": {"op": "add"}}')
    with pytest.raises(ValueError):
        parse_edit_proposal('{"edits": [{"op": "add", "content": null}]}')
    for raw in ('{}', '{"edits": null}', '{"edits": [{"op": "add", "content": "Run tests."}'):
        with pytest.raises(ValueError):
            parse_edit_proposal(raw)
    assert parse_edit_proposal('{"edits": []}') == []


class _ScriptedCaller:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


async def test_propose_edits_retries_malformed_json() -> None:
    good = '{"edits": [{"op": "add", "content": "Run tests.", "rationale": "r"}]}'
    caller = _ScriptedCaller(["oops", '{"edits": [{"op": "add", "content": ["x"]}]}', good])
    edits = await _propose_edits(caller, "reflect")
    assert [e.content for e in edits] == ["Run tests."]
    assert len(caller.prompts) == 3 and "could not be parsed" in caller.prompts[1]


async def test_propose_edits_gives_up_after_retries() -> None:
    caller = _ScriptedCaller(["bad"] * (DEFAULT_PARSE_RETRIES + 1))
    with pytest.raises(ValueError):
        await _propose_edits(caller, "reflect")
    assert len(caller.prompts) == DEFAULT_PARSE_RETRIES + 1
    assert DEFAULT_PARSE_RETRIES == 2


def test_optimize_skill_exposes_parse_retries() -> None:
    import inspect

    param = inspect.signature(optimize_skill).parameters["parse_retries"]
    assert param.default == 2


# ---------------------------------------------------------------------------
# g) sk- secret redaction precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "secret",
    [
        "sk-proj-AbCdEf0123456789_ghIJklMNop-qrST",
        "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA-BBBB_cc",
        "sk-svcacct-0123456789abcdefghijKLMN",
        "sk-or-v1-" + "0123456789abcdef" * 4,
        "sk-ABCDEFGHIJKLMNOPQRSTuvwx1234",
    ],
)
def test_sk_keys_are_redacted(secret: str) -> None:
    out = redact_secrets(f"found {secret} trailing")
    assert secret not in out and "[REDACTED]" in out and out.endswith(" trailing")


@pytest.mark.parametrize(
    "prose",
    [
        "sk-this-is-not-a-secret-phrase",
        "use the sk-learn style naming",
        "task-abcdefghijklmnopqrstuvwxyz0123",
        "risk-assessment-for-the-quarterly-planning-cycle",
        "sk-short",
        "sk-or-v1-not-a-key",
    ],
)
def test_sk_prose_is_not_redacted(prose: str) -> None:
    assert redact_secrets(prose) == prose


# ---------------------------------------------------------------------------
# Headless budgets: --max-turns / --max-tokens
# ---------------------------------------------------------------------------


def _command_script(n: int) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = [
        {"command": sh.echo(f"step-{i}"), "description": f"Step {i}", "call_id": f"c{i}"} for i in range(n)
    ]
    steps.append({"reply": "finished"})
    return steps


def _assert_budget_stop(harness: harness_mod.AgentOptHarness, res: Any, needle: str) -> None:
    assert res.budget_exceeded and needle in res.budget_exceeded
    assert any(e.startswith("budget_exceeded") for e in res.errors)
    kinds = [e["kind"] for e in harness.trajectory.read_all()]
    assert "budget_exceeded" in kinds
    # Transcript stays well-formed: every tool call has a result.
    calls = {c["id"] for it in harness.transcript.items for c in (it.get("tool_calls") or [])}
    results = {it.get("tool_call_id") for it in harness.transcript.items if it.get("role") == "tool"}
    assert calls <= results


async def test_max_turns_stops_cleanly(tmp_path: Path) -> None:
    client = FakeClient(scripts=[_command_script(6)])
    async with _harness(_cfg(tmp_path), tmp_path / "sess", client, max_turns=2) as harness:
        assert harness.config.max_turns == 2
        res = await asyncio.wait_for(harness.run("go"), timeout=30)
        _assert_budget_stop(harness, res, "max_turns=2")
        assert res.meter["turns"] == 2
        assert res.meter["tool_calls"] <= 2
        assert client.sessions[0].aborted


async def test_max_tokens_stops_cleanly(tmp_path: Path) -> None:
    client = FakeClient(scripts=[_command_script(6)])
    cfg = _cfg(tmp_path, max_tokens=300)  # every fake step costs 170 tokens
    async with _harness(cfg, tmp_path / "sess", client) as harness:
        res = await asyncio.wait_for(harness.run("go"), timeout=30)
        _assert_budget_stop(harness, res, "max_tokens=300")
        assert res.meter["turns"] == 2


async def test_budget_is_per_prompt_and_unlimited_by_default(tmp_path: Path) -> None:
    client = FakeClient(scripts=[_command_script(3)])
    async with _harness(_cfg(tmp_path), tmp_path / "sess", client) as harness:
        res = await harness.run("go")
    assert res.budget_exceeded is None and res.errors == [] and res.reply == "finished"
    assert res.meter["tool_calls"] == 3


async def test_budget_does_not_hang_when_sdk_ignores_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness_mod, "BUDGET_ABORT_GRACE_S", 0.2)

    class StuckSession(FakeSession):
        async def abort(self) -> None:  # the SDK never acknowledges the abort
            return None

        async def send_and_wait(self, prompt: str) -> Any:
            await super().send_and_wait(prompt)
            await asyncio.Event().wait()  # and the call never returns

    class StuckClient(FakeClient):
        async def create_session(self, **params: Any) -> FakeSession:
            script = self._scripts.pop(0) if self._scripts else []
            sess = StuckSession(f"sess-{len(self.sessions)}", params, script)
            self.sessions.append(sess)
            return sess

    client = StuckClient(scripts=[[{"command": sh.echo("x"), "call_id": "c1"}]])
    async with _harness(_cfg(tmp_path, max_turns=1), tmp_path / "sess", client) as harness:
        res = await asyncio.wait_for(harness.run("go"), timeout=15)
        _assert_budget_stop(harness, res, "max_turns=1")


def test_cli_budget_flags_parse() -> None:
    parser = cli._build_parser()
    args = parser.parse_args(["-p", "x", "--max-turns", "5", "--max-tokens", "1000", "--stream-json"])
    assert (args.max_turns, args.max_tokens, args.stream_json) == (5, 1000, True)
    assert cli._budget_kwargs(args) == {"max_turns": 5, "max_tokens": 1000}
    ev = parser.parse_args(["eval", "--suite", "t.jsonl", "--max-turns", "3", "--max-tokens", "50"])
    assert (ev.max_turns, ev.max_tokens) == (3, 50)
    ev_default = parser.parse_args(["eval", "--suite", "t.jsonl"])
    assert cli._budget_kwargs(ev_default) == {"max_turns": None, "max_tokens": None}
    with pytest.raises(SystemExit):
        parser.parse_args(["-p", "x", "--max-turns", "0"])


def test_cli_max_turns_reaches_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _patch_cli_harness(monkeypatch, FakeClient(scripts=[_command_script(5)]))
    code = _run_main(["-p", "go", "--json", "--max-turns", "1"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1  # budget stop is reported as an error
    assert payload["ok"] is True and "max_turns=1" in payload["budget_exceeded"]
    assert any("budget_exceeded" in e for e in payload["errors"])


# ---------------------------------------------------------------------------
# Transcript stats in the meter line
# ---------------------------------------------------------------------------


def test_meter_line_shows_transcript_stats_only_when_known() -> None:
    meter = Meter()
    assert "transcript" not in meter.format_line()
    meter.update_transcript_stats(6, 4300)
    assert "transcript 6 items (4.2 KB)" in meter.format_line()
    assert meter.to_dict()["transcript_items"] == 6


async def test_harness_updates_transcript_stats(tmp_path: Path) -> None:
    client = FakeClient(scripts=[_command_script(1)])
    async with _harness(_cfg(tmp_path), tmp_path / "sess", client) as harness:
        await harness.run("go")
        items = len(harness.transcript.items)
        size = harness.transcript.path.stat().st_size
    assert harness.meter.transcript_items == items
    assert harness.meter.transcript_bytes == size
    assert f"transcript {items} items" in harness.meter.format_line()


# ---------------------------------------------------------------------------
# REPL extraction keeps the public names importable from agentopt.cli
# ---------------------------------------------------------------------------


def test_repl_symbols_reexported_from_cli() -> None:
    import agentopt.repl as repl

    for name in (
        "format_model_choices",
        "format_session_lines",
        "format_skill_lines",
        "handle_repl_command",
        "parse_effort",
        "parse_repl_command",
        "resolve_model_choice",
        "run_turn_interruptible",
        "REPL_HELP",
    ):
        assert getattr(cli, name) is getattr(repl, name)
    assert cli._cmd_repl is repl._cmd_repl


def test_eval_runner_accepts_budgets() -> None:
    import inspect

    from agentopt.eval_runner import run_eval_suite

    params = inspect.signature(run_eval_suite).parameters
    assert params["max_turns"].default is None and params["max_tokens"].default is None


def test_mcp_bridge_command_quotes_executable_apostrophes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts = tmp_path / "O'Connor & Co"
    scripts.mkdir()
    exe = scripts / ("agentopt.exe" if os.name == "nt" else "agentopt")
    exe.touch()
    monkeypatch.setattr(harness_mod.sys, "executable", str(scripts / "python"))
    assert harness_mod.mcp_bridge_command(powershell=True) == "& '" + str(exe).replace("'", "''") + "' mcp"


async def test_programmatic_mcp_config_follows_lock(tmp_path: Path) -> None:
    sess = tmp_path / "one"
    first = _harness(_cfg(tmp_path, mcp_servers={"a": {}}), sess, FakeClient([]))
    config = sess / ".state" / "mcp.json"
    assert not config.exists()
    async with first:
        other = _harness(_cfg(tmp_path, mcp_servers={"b": {}}), sess, FakeClient([]))
        with pytest.raises(SessionBusyError):
            await other.start()
        assert json.loads(config.read_text()) == {"mcpServers": {"a": {}}}
        await first.switch_session(tmp_path / "two")
        async with other:
            current = Path(first._shell_env["AGENTOPT_MCP_CONFIG"])
            assert current == tmp_path / "two" / ".state" / "mcp.json"
            assert json.loads(current.read_text()) == {"mcpServers": {"a": {}}}
            assert json.loads(config.read_text()) == {"mcpServers": {"b": {}}}


async def test_failed_mcp_setup_releases_lock(tmp_path: Path) -> None:
    sess = tmp_path / "session"
    harness = _harness(_cfg(tmp_path, mcp_servers={"a": {"invalid": object()}}), sess, FakeClient([]))
    with pytest.raises(TypeError):
        await harness.start()
    SessionLock(sess).acquire().release()


@pytest.mark.parametrize("has_tools", [True, False])
async def test_budget_with_usage_after_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_tools: bool) -> None:
    async def send(self: FakeSession, prompt: str) -> None:
        calls = [{"toolCallId": "c1", "name": "docs_lookup"}] if has_tools else []
        self._emit("assistant.turn_start", {})
        self._emit("assistant.message", {"content": "finished", "toolRequests": calls})
        self._emit("assistant.usage", {"inputTokens": 1, "outputTokens": 1})
        await asyncio.sleep(0)  # allow the scheduled SDK abort to run
        assert self.aborted == has_tools

    monkeypatch.setattr(FakeSession, "send_and_wait", send)
    async with _harness(_cfg(tmp_path, max_turns=1), tmp_path / "sess", FakeClient([])) as harness:
        res = await harness.run("go")
        if has_tools:
            _assert_budget_stop(harness, res, "max_turns=1")
        else:
            assert res.reply == "finished" and res.budget_exceeded is None


def test_replace_prefix_with_substring_unless_duplicated_elsewhere() -> None:
    skill = "Always run tests first.\n"
    edit = SkillEdit(op="replace", target=skill.strip(), content="Run tests first.")
    assert apply_edits(skill, [edit]) == ("Run tests first.\n", [edit])
    repeated = skill * 2
    assert apply_edits(repeated, [edit]) == (repeated, [])


def test_budget_stop_kills_tracked_and_late_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    harness = _harness(_cfg(tmp_path), tmp_path / "session", FakeClient([]))
    state = harness_mod._TurnState(harness)
    epoch = harness._cancel_epoch
    running, late = Mock(), Mock()
    running.poll.return_value = None
    killed = []
    monkeypatch.setattr(harness_mod, "kill_process_tree", killed.append)
    harness._track_process(running, epoch)
    state.request_budget_stop()
    harness._track_process(late, epoch)
    assert killed == [running, late]
    assert harness._cancel_epoch != epoch


def test_json_line_roundtrips_unicode_on_ascii_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", stream)
    payload = {"delta": "中文 😀"}
    cli._emit_json_line(payload)
    assert json.loads(raw.getvalue()) == payload
