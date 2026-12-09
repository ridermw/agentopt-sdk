"""Tests for the single bash tool execution, timeouts, and middle truncation."""

from __future__ import annotations

from pathlib import Path

from agentopt.bash import run_bash_sync, truncate_middle, validate_bash_args


def test_validate_bash_args_defaults_and_errors() -> None:
    assert validate_bash_args({"command": "echo hi", "description": "Print hi"}) == ("echo hi", "Print hi", 120)
    assert validate_bash_args({"command": "echo hi", "description": "Print hi", "timeout_s": 5}) == (
        "echo hi",
        "Print hi",
        5,
    )
    assert isinstance(validate_bash_args("not a dict"), str)
    assert isinstance(validate_bash_args({"description": "missing cmd"}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": 0}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": True}), str)


def test_truncate_middle_preserves_head_and_tail(tmp_path: Path) -> None:
    text = "A" * 500 + "B" * 500
    out_file = tmp_path / "full.txt"
    truncated = truncate_middle(text, 200, out_file)
    assert truncated.startswith("A" * 100)
    assert truncated.endswith("B" * 100)
    assert "800 chars truncated" in truncated
    assert str(out_file) in truncated


def test_run_bash_sync_captures_stdout_stderr_and_exit_code(tmp_path: Path) -> None:
    res = run_bash_sync("echo out; echo err >&2; exit 3", workdir=tmp_path, timeout_s=10)
    assert res.exit_code == 3
    assert not res.timed_out
    assert "out" in res.raw_output
    assert "err" in res.raw_output
    assert "[exit_code=3" in res.llm_output


def test_run_bash_sync_kills_process_group_on_timeout(tmp_path: Path) -> None:
    out_file = tmp_path / "timeout.txt"
    res = run_bash_sync("echo before; sleep 10", workdir=tmp_path, timeout_s=1, output_file=out_file)
    assert res.timed_out
    assert res.exit_code is None
    assert "timed out after 1s" in res.llm_output
    assert out_file.exists()


def test_run_bash_sync_spills_oversized_output_to_file(tmp_path: Path) -> None:
    out_file = tmp_path / "big.txt"
    res = run_bash_sync("python3 -c \"print('x' * 2000)\"", workdir=tmp_path, timeout_s=10, max_chars=200, output_file=out_file)
    assert res.exit_code == 0
    assert res.output_file == out_file
    assert out_file.exists()
    assert len(out_file.read_text(encoding="utf-8")) >= 2000
    assert "chars truncated" in res.llm_output
