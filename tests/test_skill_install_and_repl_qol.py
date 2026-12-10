"""Tests for the bundled hammer agent skill, `hammer skill --install`, and REPL QoL (/thinking, /yolo, /jobs)."""

from __future__ import annotations

import json
import time
from io import StringIO
from pathlib import Path

import pytest
import shellcompat as sh
from rich.console import Console

from hammer import cli, repl
from hammer.config import RuntimeConfig
from hammer.harness import HammerHarness
from hammer.skills import bundled_skill_path, install_bundled_skill, parse_frontmatter
from test_harness import FakeClient


def test_bundled_skill_exists_and_has_valid_frontmatter():
    path = bundled_skill_path()
    assert path.is_file()
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    assert meta.get("name") == "hammer"
    assert len(meta.get("description", "")) >= 40
    assert "hammer -p" in body and "hammer bench" in body


def test_install_bundled_skill_targets_and_auto_detection(tmp_path: Path):
    # No existing agent dirs -> falls back to ~/.agents/skills/hammer/SKILL.md
    fallback = install_bundled_skill("auto", home=tmp_path)
    assert fallback == [tmp_path / ".agents" / "skills" / "hammer" / "SKILL.md"]
    assert fallback[0].is_file()

    # Auto-detects existing opencode + copilot roots without creating unconfigured ones.
    home2 = tmp_path / "home2"
    (home2 / ".config" / "opencode").mkdir(parents=True)
    (home2 / ".copilot").mkdir(parents=True)
    detected = install_bundled_skill("auto", home=home2)
    assert set(detected) == {
        home2 / ".config" / "opencode" / "skills" / "hammer" / "SKILL.md",
        home2 / ".copilot" / "skills" / "hammer" / "SKILL.md",
    }
    assert not (home2 / ".claude").exists()

    # Target "all" installs into all four roots.
    all_paths = install_bundled_skill("all", home=home2)
    assert len(all_paths) == 4
    assert all(p.is_file() and p.read_bytes() == bundled_skill_path().read_bytes() for p in all_paths)

    with pytest.raises(ValueError, match="Unknown skill target"):
        install_bundled_skill("bogus", home=home2)


def test_cli_skill_subcommand_path_and_install_json(monkeypatch, tmp_path: Path, capsys):
    parser = cli._build_parser()
    assert cli._cmd_skill(parser.parse_args(["skill"])) == 0
    assert str(bundled_skill_path()) in capsys.readouterr().out

    (tmp_path / ".copilot").mkdir()
    monkeypatch.setattr(cli, "install_bundled_skill", lambda target: install_bundled_skill(target, home=tmp_path))
    for argv in (["skill", "--install", "--json"], ["--json", "skill", "--install"]):
        assert cli._cmd_skill(parser.parse_args(argv)) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["installed"] == [str(tmp_path / ".copilot" / "skills" / "hammer" / "SKILL.md")]


def test_yolo_flag_and_hammer_permissions_env(monkeypatch):
    parser = cli._build_parser()
    monkeypatch.delenv("HAMMER_PERMISSIONS", raising=False)
    assert cli._resolve_permissions(parser.parse_args([]), "interactive") == "interactive"
    assert cli._resolve_permissions(parser.parse_args(["--yolo"]), "interactive") == "auto"
    assert cli._resolve_permissions(parser.parse_args(["--permissions", "deny"]), "interactive") == "deny"

    monkeypatch.setenv("HAMMER_PERMISSIONS", "auto")
    assert cli._resolve_permissions(parser.parse_args([]), "interactive") == "auto"
    assert cli._resolve_permissions(parser.parse_args(["--permissions", "interactive"]), "interactive") == "interactive"


def test_observer_streams_and_toggles_reasoning_delta():
    err_buf = StringIO()
    out_buf = StringIO()
    err = Console(file=err_buf, force_terminal=False, color_system=None)
    out = Console(file=out_buf, force_terminal=False, color_system=None)
    thinking_state = {"enabled": True, "in_thought": False}

    obs = cli._make_observer(err, stream_text_to=out, thinking_state=thinking_state)
    obs("reasoning_delta", {"delta": "step 1 "})
    obs("reasoning_delta", {"delta": "step 2"})
    obs("text_delta", {"delta": "final answer"})
    assert "thinking: step 1 step 2\n" in err_buf.getvalue()
    assert "final answer" in out_buf.getvalue()
    assert thinking_state["in_thought"] is False

    # Disabled thinking_state suppresses reasoning_delta completely.
    err_buf2 = StringIO()
    obs2 = cli._make_observer(
        Console(file=err_buf2, force_terminal=False, color_system=None),
        stream_text_to=out,
        thinking_state={"enabled": False, "in_thought": False},
    )
    obs2("reasoning_delta", {"delta": "hidden"})
    assert err_buf2.getvalue() == ""
    assert "reasoning_delta" in cli.STREAM_JSON_EVENTS


async def test_repl_yolo_thinking_and_background_jobs_commands(tmp_path: Path):
    cmd = sh.python_cmd(
        "import sys, time\n"
        "print('bg-ready-marker', flush=True)\n"
        "time.sleep(20)\n",
        tmp_path / "scripts",
    )
    client = FakeClient(
        [
            [
                {"command": cmd, "description": "long server", "background_after_s": 1},
                {"reply": "started in background"},
            ]
        ]
    )
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="interactive")
    thinking_state = {"enabled": True, "in_thought": False}

    def _run_cmd(harness: HammerHarness, command: str, arg: str = ""):
        buf = StringIO()
        con = Console(file=buf, force_terminal=False, color_system=None, width=200)
        return con, buf

    async with HammerHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client) as harness:
        # /yolo toggles interactive -> auto -> interactive
        con, buf = _run_cmd(harness, "yolo")
        assert await repl.handle_repl_command(harness, "yolo", "", out=con, thinking_state=thinking_state) is True
        assert harness.permission_policy.mode == "auto"
        assert "YOLO mode: on" in buf.getvalue()

        # /thinking off / on
        con, buf = _run_cmd(harness, "thinking")
        assert await repl.handle_repl_command(harness, "thinking", "off", out=con, thinking_state=thinking_state) is True
        assert thinking_state["enabled"] is False
        assert "Thinking display: off" in buf.getvalue()

        # Run a background_after_s command -> tracked in harness.background_jobs()
        res = await harness.run("start background job")
        assert res.reply == "started in background"
        jobs = harness.background_jobs()
        assert len(jobs) == 1
        pid = jobs[0].pid
        assert jobs[0].is_running

        # /jobs lists the running process
        con, buf = _run_cmd(harness, "jobs")
        assert await repl.handle_repl_command(harness, "jobs", "", out=con, thinking_state=thinking_state) is True
        assert f"pid={pid}" in buf.getvalue()
        assert "[running]" in buf.getvalue()

        # /jobs tail <pid> prints log contents
        for _ in range(20):
            if jobs[0].log_path and "bg-ready-marker" in jobs[0].log_path.read_text(encoding="utf-8", errors="replace"):
                break
            time.sleep(0.1)
        con, buf = _run_cmd(harness, "jobs")
        assert await repl.handle_repl_command(harness, "jobs", f"tail {pid}", out=con, thinking_state=thinking_state) is True
        assert "bg-ready-marker" in buf.getvalue()

        # /jobs kill <pid> stops the detached process cleanly
        con, buf = _run_cmd(harness, "jobs")
        assert await repl.handle_repl_command(harness, "jobs", f"kill {pid}", out=con, thinking_state=thinking_state) is True
        assert not jobs[0].is_running
        assert f"Stopped background job {pid}" in buf.getvalue()


def test_read_log_tail_bounds_large_logs_and_concurrent_skill_installs(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    big_log = tmp_path / "big.log"
    big_log.write_text(("x" * 1000 + "\n") * 200 + "final-line-ok\n", encoding="utf-8")
    tailed = repl._read_log_tail(big_log, max_bytes=4096, max_lines=30)
    assert "final-line-ok" in tailed
    assert "[truncated to last 4,096 bytes]" in tailed

    # A single >max_bytes line without newlines still preserves its trailing marker.
    one_long = tmp_path / "one_long.log"
    one_long.write_text("a" * 8000 + "TAIL_END_MARKER", encoding="utf-8")
    tailed_long = repl._read_log_tail(one_long, max_bytes=4096, max_lines=30)
    assert "TAIL_END_MARKER" in tailed_long
    assert "[truncated to last 4,096 bytes]" in tailed_long

    home = tmp_path / "concurrent_home"
    (home / ".copilot").mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: install_bundled_skill("copilot", home=home), range(8)))
    assert all(len(r) == 1 and r[0].is_file() for r in results)
    assert not list((home / ".copilot" / "skills" / "hammer").glob("*.tmp"))
