"""Tests for Tier 1 native OS sandboxing (v0.5.2) and cross-session cache/client perf wins."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from hammer import bash as bash_mod
from hammer import eval_runner as eval_runner_mod
from hammer import sandbox as sandbox_mod
from hammer.cli import _build_parser, _sandbox_kwargs
from hammer.config import RuntimeConfig
from hammer.harness import HammerHarness, render_system_prompt
from hammer.sandbox import (
    SandboxConfig,
    SandboxError,
    build_bwrap_argv,
    build_seatbelt_profile,
    default_sandbox,
    validate_sandbox,
    wrap_shell_argv,
)
from hammer.tasks import EvalTask
from test_harness import FakeClient


def test_sandbox_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HAMMER_SANDBOX", raising=False)
    assert default_sandbox() == "off"
    assert SandboxConfig().enabled is False

    monkeypatch.setenv("HAMMER_SANDBOX", "os")
    assert default_sandbox() == "os"
    cfg = RuntimeConfig()
    assert cfg.sandbox == "os"

    monkeypatch.setenv("HAMMER_SANDBOX", "bogus")
    assert default_sandbox() == "off"

    with pytest.raises(ValueError, match="unknown sandbox mode"):
        SandboxConfig(mode="docker")


def test_validate_sandbox_fails_closed(monkeypatch: pytest.MonkeyPatch):
    # Off always passes on every platform.
    assert validate_sandbox(SandboxConfig(mode="off"), platform="win32") is None

    # Windows fails closed when os sandbox is requested.
    with pytest.raises(SandboxError, match="not yet supported on Windows"):
        validate_sandbox(SandboxConfig(mode="os"), platform="win32")

    # Linux without bwrap fails closed.
    monkeypatch.setattr(sandbox_mod.shutil, "which", lambda name: None)
    with pytest.raises(SandboxError, match="bwrap"):
        validate_sandbox(SandboxConfig(mode="os"), platform="linux")

    # Darwin without sandbox-exec fails closed.
    monkeypatch.setattr(sandbox_mod.os.path, "isfile", lambda p: False)
    with pytest.raises(SandboxError, match="sandbox-exec"):
        validate_sandbox(SandboxConfig(mode="os"), platform="darwin")


def test_seatbelt_profile_structure_and_escape_hatch(tmp_path: Path):
    home = tmp_path / "home"
    wd = tmp_path / "work"
    sess = home / ".hammer" / "sessions" / "s1"
    extra = tmp_path / "cache"
    custom_copilot = tmp_path / "custom-copilot"
    for p in (home, wd, sess, extra, custom_copilot):
        p.mkdir(parents=True)

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(extra,))
    profile = build_seatbelt_profile(
        workdir=wd,
        config=cfg,
        session_dir=sess,
        copilot_home=custom_copilot,
        home=home,
    )
    assert "(deny file-write*)" in profile
    assert sandbox_mod._sbpl_quote(wd.resolve()) in profile
    assert sandbox_mod._sbpl_quote(sess.resolve()) in profile
    assert sandbox_mod._sbpl_quote(extra.resolve()) in profile
    assert sandbox_mod._sbpl_quote((home / ".ssh").resolve()) in profile
    assert sandbox_mod._sbpl_quote(custom_copilot.resolve()) in profile
    assert "(deny network*)" in profile

    # Explicitly allowing ~/.ssh removes it from deny clauses.
    cfg_allow_ssh = SandboxConfig(mode="os", no_network=False, allow_paths=(home / ".ssh",))
    profile2 = build_seatbelt_profile(workdir=wd, config=cfg_allow_ssh, home=home)
    assert "(deny network*)" not in profile2
    deny_block = profile2.split("(deny file-read*", 1)[1]
    assert ".ssh" not in deny_block

    # Reject control characters in paths.
    with pytest.raises(SandboxError, match="control character"):
        build_seatbelt_profile(workdir=Path("/tmp/bad\npath"), config=SandboxConfig(mode="os"), home=home)


def test_bwrap_argv_construction(tmp_path: Path):
    home = tmp_path / "home"
    wd = tmp_path / "work"
    sess = tmp_path / "sess"
    extra = tmp_path / "extra"
    ssh_dir = home / ".ssh"
    netrc = home / ".netrc"
    for p in (wd, sess, extra, ssh_dir):
        p.mkdir(parents=True)
    netrc.write_text("machine example\n", encoding="utf-8")

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(extra,))
    argv = build_bwrap_argv(
        ["bash", "-lc", "echo hi"],
        bwrap_exe="/usr/bin/bwrap",
        workdir=wd,
        config=cfg,
        session_dir=sess,
        home=home,
    )
    assert argv[0] == "/usr/bin/bwrap"
    assert "--ro-bind" in argv
    assert "--unshare-net" in argv
    assert "--bind" in argv and str(wd.resolve()) in argv
    assert str(sess.resolve()) in argv
    assert str(extra.resolve()) in argv
    assert "--tmpfs" in argv and str(ssh_dir.resolve()) in argv
    assert str(netrc.resolve()) in argv
    assert argv[-4:] == ["--", "bash", "-lc", "echo hi"]


def test_wrap_shell_argv_passthrough_when_off(tmp_path: Path):
    orig = ["bash", "-lc", "echo hi"]
    assert wrap_shell_argv(orig, config=None, workdir=tmp_path) == orig
    assert wrap_shell_argv(orig, config=SandboxConfig(mode="off"), workdir=tmp_path) == orig


@pytest.mark.skipif(sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"), reason="macOS Seatbelt only")
def test_real_macos_seatbelt_enforcement(tmp_path: Path):
    wd = tmp_path / "workspace"
    outside = tmp_path / "outside"
    secret_dir = tmp_path / "secret-copilot"
    allowed_dir = tmp_path / "allowed-extra"
    for p in (wd, outside, secret_dir, allowed_dir):
        p.mkdir()
    secret_file = secret_dir / "token.txt"
    secret_file.write_text("TOP_SECRET_TOKEN\n", encoding="utf-8")
    (allowed_dir / "ok.txt").write_text("ALLOWED_OK\n", encoding="utf-8")

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(allowed_dir,))

    # 1. Write inside workdir succeeds.
    r_ok = bash_mod.run_bash_sync(
        "echo inside > ok.txt && cat ok.txt",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_ok.exit_code == 0 and "inside" in r_ok.raw_output

    # 2. Write outside workdir fails (use a directory outside $TMPDIR since $TMPDIR is writable).
    outside_home = Path.home() / f".hammer-sandbox-test-{os.getpid()}"
    r_write_out = bash_mod.run_bash_sync(
        f"echo bad > '{outside_home}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_write_out.exit_code != 0
    assert not outside_home.exists()

    # 3. Reading copilot_home secret file is blocked.
    r_secret = bash_mod.run_bash_sync(
        f"cat '{secret_file}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_secret.exit_code != 0
    assert "TOP_SECRET_TOKEN" not in r_secret.raw_output

    # 4. Reading/writing explicitly allowed path succeeds.
    r_allow = bash_mod.run_bash_sync(
        f"cat '{allowed_dir / 'ok.txt'}' && echo wrote > '{allowed_dir / 'new.txt'}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_allow.exit_code == 0 and "ALLOWED_OK" in r_allow.raw_output
    assert (allowed_dir / "new.txt").read_text(encoding="utf-8").strip() == "wrote"

    # 5. Outbound network is blocked when no_network=True.
    # Bind a local listener to ensure the failure is Seatbelt denial, not unreachable internet.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        r_net = bash_mod.run_bash_sync(
            f"{sys.executable} -c \"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=2)\"",
            workdir=wd,
            shell="bash",
            sandbox=cfg,
            copilot_home=secret_dir,
        )
    finally:
        srv.close()
    assert r_net.exit_code != 0


async def test_harness_start_fails_closed_when_sandbox_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sandbox_mod, "detect_sandbox_backend", lambda platform=None: None)
    client = FakeClient([[{"reply": "should not run"}]])
    cfg = RuntimeConfig(workdir=tmp_path, sandbox="os")
    h = HammerHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client)
    with pytest.raises(SandboxError):
        await h.start()
    assert not client.started


def test_system_prompt_keeps_dynamic_transcript_path_at_end(tmp_path: Path):
    skill = "# My Reusable Skill\nFollow step A then step B."
    catalog = "## Available Skills\n- demo: Demo skill"
    mcp_hint = "MCP servers reachable from the shell via `hammer mcp`: kusto."

    p1 = render_system_prompt(
        tmp_path / "sess-001" / "transcript.json",
        skill_catalog_block=catalog,
        active_skill_markdown=skill,
        extra_blocks=[mcp_hint],
    )
    p2 = render_system_prompt(
        tmp_path / "sess-002" / "transcript.json",
        skill_catalog_block=catalog,
        active_skill_markdown=skill,
        extra_blocks=[mcp_hint],
    )
    # Everything before the final Transcript line is byte-identical across sessions.
    prefix1, tail1 = p1.rsplit("\n\nTranscript: ", 1)
    prefix2, tail2 = p2.rsplit("\n\nTranscript: ", 1)
    assert prefix1 == prefix2
    assert "My Reusable Skill" in prefix1
    assert "Available Skills" in prefix1
    assert "hammer mcp" in prefix1
    assert str(tmp_path / "sess-001" / "transcript.json") in tail1
    assert str(tmp_path / "sess-002" / "transcript.json") in tail2

    # Custom templates with inline {transcript_path} remain backwards-compatible.
    custom = tmp_path / "custom_prompt.md"
    custom.write_text("Tool: {shell_tool}\nFile: {transcript_path}\n", encoding="utf-8")
    rendered = render_system_prompt(tmp_path / "t.json", template_path=custom)
    assert rendered.count(str(tmp_path / "t.json")) == 1
    assert "\n\nTranscript: " not in rendered


async def test_shared_warm_client_reused_across_eval_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    created: list[Any] = []

    class CountingClient(FakeClient):
        def __init__(self, scripts):
            super().__init__(scripts)
            self.start_count = 0
            self.stop_count = 0

        async def start(self) -> None:
            self.start_count += 1
            await super().start()

        async def stop(self) -> None:
            self.stop_count += 1
            await super().stop()

    def fake_make_client(_state_dir: Path) -> CountingClient:
        c = CountingClient([[{"reply": "a"}], [{"reply": "b"}], [{"reply": "c"}]])
        created.append(c)
        return c

    monkeypatch.setattr(eval_runner_mod, "make_copilot_client", fake_make_client)

    tasks = [EvalTask(id=f"t{i}", prompt=f"say {i}") for i in range(3)]
    report = await eval_runner_mod.run_eval_suite(tasks, isolated_workdir=False, base_workdir=tmp_path)
    assert report.passed == 3
    # One shared CopilotClient started once and stopped once across all 3 tasks.
    assert len(created) == 1
    assert created[0].start_count == 1
    assert created[0].stop_count == 1
    assert len(created[0].sessions) == 3


def test_cli_sandbox_flags_parse_across_commands(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HAMMER_SANDBOX", raising=False)
    parser = _build_parser()

    a1 = parser.parse_args(["-p", "hi", "--sandbox", "os", "--sandbox-no-network", "--sandbox-allow", "/tmp/a", "--sandbox-allow", "/tmp/b"])
    assert _sandbox_kwargs(a1) == {"sandbox": "os", "sandbox_no_network": True, "sandbox_allow": ("/tmp/a", "/tmp/b")}

    a2 = parser.parse_args(["eval", "--suite", "s.jsonl", "--sandbox", "os", "--sandbox-allow", "/tmp/x"])
    assert _sandbox_kwargs(a2) == {"sandbox": "os", "sandbox_allow": ("/tmp/x",)}

    a3 = parser.parse_args(["bench", "--suite", "s.jsonl", "--models", "m1", "--sandbox", "os", "--sandbox-no-network"])
    assert _sandbox_kwargs(a3) == {"sandbox": "os", "sandbox_no_network": True}

    a4 = parser.parse_args(["optimize", "--suite", "s.jsonl", "--out", "o", "--sandbox", "os"])
    assert _sandbox_kwargs(a4) == {"sandbox": "os"}

    a5 = parser.parse_args(["acp", "--sandbox", "os", "--sandbox-allow", "/tmp/c"])
    assert _sandbox_kwargs(a5) == {"sandbox": "os", "sandbox_allow": ("/tmp/c",)}

    # Default is off (empty kwargs).
    a6 = parser.parse_args(["-p", "hi"])
    assert _sandbox_kwargs(a6) == {}
