"""Tests for the single shell tool execution, timeouts, and middle truncation (bash or PowerShell)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import shellcompat as sh

from agentopt.bash import bash_tool_schema, kill_process_tree, run_bash_sync, truncate_middle, validate_bash_args


def test_validate_bash_args_defaults_and_errors() -> None:
    assert validate_bash_args({"command": "echo hi", "description": "Print hi"}) == ("echo hi", "Print hi", 120, None)
    assert validate_bash_args({"command": "echo hi", "description": "Print hi", "timeout_s": 5}) == (
        "echo hi",
        "Print hi",
        5,
        None,
    )
    assert isinstance(validate_bash_args("not a dict"), str)
    assert isinstance(validate_bash_args({"description": "missing cmd"}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": 0}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": True}), str)


def test_validate_bash_args_background_after_s() -> None:
    ok = validate_bash_args({"command": "make", "description": "Build", "background_after_s": 30})
    assert ok == ("make", "Build", 120, 30)
    assert validate_bash_args({"command": "make", "background_after_s": "7"}) == ("make", "", 120, 7)
    for bad in (0, -1, True, "soon", 1.5j):
        assert isinstance(validate_bash_args({"command": "make", "background_after_s": bad}), str)


def test_bash_tool_schema_exposes_optional_background_after_s() -> None:
    schema = bash_tool_schema(user="someone")
    props = schema["parameters"]["properties"]
    assert props["background_after_s"]["type"] == "integer"
    assert "background_after_s" not in schema["parameters"]["required"]


def test_truncate_middle_preserves_head_and_tail(tmp_path: Path) -> None:
    text = "A" * 500 + "B" * 500
    out_file = tmp_path / "full.txt"
    truncated = truncate_middle(text, 200, out_file)
    assert truncated.startswith("A" * 100)
    assert truncated.endswith("B" * 100)
    assert "800 chars truncated" in truncated
    assert str(out_file) in truncated


def test_run_bash_sync_captures_stdout_stderr_and_exit_code(tmp_path: Path) -> None:
    cmd = sh.seq(sh.echo("out"), sh.echo_stderr("err"), sh.exit_with(3))
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=30)
    assert res.exit_code == 3
    assert not res.timed_out
    assert "out" in res.raw_output
    assert "err" in res.raw_output
    assert "[exit_code=3" in res.llm_output


def test_run_bash_sync_kills_process_group_on_timeout(tmp_path: Path) -> None:
    out_file = tmp_path / "timeout.txt"
    cmd = sh.seq(sh.echo("before"), sh.sleep(30))
    t0 = time.monotonic()
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=3, output_file=out_file)
    assert time.monotonic() - t0 < 25
    assert res.timed_out
    assert res.exit_code is None
    assert "timed out after 3s" in res.llm_output
    assert out_file.exists()


def test_run_bash_sync_spills_oversized_output_to_file(tmp_path: Path) -> None:
    out_file = tmp_path / "big.txt"
    cmd = sh.python_cmd("print('x' * 2000)\n", tmp_path / "scripts")
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=30, max_chars=200, output_file=out_file)
    assert res.exit_code == 0
    assert res.output_file == out_file
    assert out_file.exists()
    assert len(out_file.read_text(encoding="utf-8")) >= 2000
    assert "chars truncated" in res.llm_output


def test_run_bash_sync_background_fast_completion_returns_normally(tmp_path: Path) -> None:
    log = tmp_path / "log" / "outputs" / "t001_c1.log"
    cmd = sh.seq(sh.echo("quick"), sh.echo_stderr("oops"), sh.exit_with(4))
    res = run_bash_sync(cmd, workdir=tmp_path, background_after_s=30, output_file=log)
    assert not res.backgrounded
    assert not res.timed_out
    assert res.exit_code == 4
    assert res.llm_output.startswith("[exit_code=4")
    assert "quick" in res.raw_output and "oops" in res.raw_output
    assert res.output_file == log
    assert "quick" in log.read_text(encoding="utf-8")


def test_run_bash_sync_background_handoff_keeps_process_running(tmp_path: Path) -> None:
    log = tmp_path / "bg.log"
    # Long enough that the process is certainly still running when the handoff fires,
    # even with slow PowerShell startup on Windows runners.
    cmd = sh.ticker(40, 0.5)
    res = None
    try:
        t0 = time.monotonic()
        res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=1, background_after_s=4, output_file=log)
        assert time.monotonic() - t0 < 10
        assert res.backgrounded
        assert not res.timed_out
        assert res.exit_code is None
        assert res.pid is not None
        assert res.output_file == log
        assert res.llm_output.startswith(f"[running in background pid={res.pid} after 4s; log={log}]")
        # The process was not killed: it keeps appending to the log after we returned.
        before = log.read_text(encoding="utf-8")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and log.read_text(encoding="utf-8") == before:
            time.sleep(0.1)
        after = log.read_text(encoding="utf-8")
        assert len(after) > len(before)
        assert "started" in after
        assert "tick" in after
    finally:
        if res is not None and res.pid is not None:
            # Kill the whole tree (killpg on POSIX, taskkill /T on Windows) so the
            # child releases its log handle before tmp_path cleanup.
            kill_process_tree(SimpleNamespace(pid=res.pid, kill=lambda: None))
            _reap(res.pid)


def _reap(pid: int) -> None:
    import os

    # os.waitpid takes a process handle (not a pid) on Windows, so only reap on POSIX.
    if os.name != "nt":
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, OSError):
            pass
