"""Behavioral tests for CLI subcommand entrypoints, REPL loop, and SDK session.error handling."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hammer import cli, repl
from hammer import mxc as mxc_mod
from hammer.bench import BenchCell, BenchResult
from hammer.config import RuntimeConfig
from hammer.envgen import BehaviorMap, EnvGenResult, FailureMode
from hammer.eval_runner import SuiteReport, TaskRunOutcome
from hammer.evaluators import EvalScore
from hammer.harness import HammerHarness, RunResult, _TurnState
from hammer.skillopt import EpochRecord, OptimizationResult
from hammer.sleep import SessionDigest
from hammer.tasks import EvalTask
from test_harness import FakeClient


def test_sandbox_management_commands_parse_and_reject_unknown_actions():
    parser = cli._build_parser()
    install = parser.parse_args(["sandbox", "install"])
    status = parser.parse_args(["sandbox", "status"])
    assert install.subcommand == "sandbox"
    assert install.sandbox_action == "install"
    assert status.subcommand == "sandbox"
    assert status.sandbox_action == "status"

    with pytest.raises(SystemExit):
        parser.parse_args(["sandbox", "unknown"])


def test_sandbox_management_commands_dispatch_and_report_failures(monkeypatch, capsys, tmp_path):
    executable = tmp_path / "wxc-exec.exe"
    monkeypatch.setattr(mxc_mod, "install_mxc_executor", lambda: executable)
    monkeypatch.setattr(
        mxc_mod,
        "get_mxc_status",
        lambda: mxc_mod.MxcStatus(executable, "HAMMER_MXC_EXEC", "1.1.0", "valid", "passed", "pwsh.exe", "7.6.1", None),
    )

    def run(*argv: str) -> int:
        with pytest.raises(SystemExit) as exc:
            cli.main(list(argv))
        return int(exc.value.code)

    assert run("sandbox", "install") == 0
    assert str(executable) in capsys.readouterr().out
    assert run("sandbox", "status") == 0
    output = capsys.readouterr().out
    assert str(executable) in output
    assert "Microsoft Authenticode: valid" in output
    assert "PowerShell 7: 7.6.1" in output

    monkeypatch.setattr(
        mxc_mod,
        "get_mxc_status",
        lambda: mxc_mod.MxcStatus(None, None, "1.1.0", "not installed", "not run", None, None, "run `hammer sandbox install`"),
    )
    assert run("sandbox", "status") == 1
    assert "hammer sandbox install" in capsys.readouterr().err

    def reject_install():
        raise mxc_mod.MxcError("Windows only")

    monkeypatch.setattr(mxc_mod, "install_mxc_executor", reject_install)
    assert run("sandbox", "install") == 1
    assert "Windows only" in capsys.readouterr().err


def test_sandbox_install_and_status_are_windows_only(monkeypatch, capsys):
    monkeypatch.setattr(mxc_mod.sys, "platform", "linux")

    def run(*argv: str) -> int:
        with pytest.raises(SystemExit) as exc:
            cli.main(list(argv))
        return int(exc.value.code)

    assert run("sandbox", "install") == 1
    assert "only on Windows" in capsys.readouterr().err
    assert run("sandbox", "status") == 1
    assert "only on Windows" in capsys.readouterr().err


def _write_suite(path: Path, split: str = "dev") -> Path:
    task = EvalTask(id="t1", prompt="say hi", reference="hi", split=split)
    path.write_text(json.dumps(task.to_dict()) + "\n", encoding="utf-8")
    return path


def _sample_report(*, passed: bool = True) -> SuiteReport:
    score = EvalScore(1.0 if passed else 0.0, 1.0 if passed else 0.25, "ok" if passed else "mismatch")
    outcome = TaskRunOutcome(
        task_id="t1",
        split="dev",
        reply="hi" if passed else "no",
        score=score,
        skills_read=["demo"],
        meter={"input_tokens": 100, "output_tokens": 20},
        session_dir="s1",
    )
    return SuiteReport(
        total=1,
        passed=1 if passed else 0,
        mean_hard=score.hard,
        mean_soft=score.soft,
        total_input_tokens=100,
        total_output_tokens=20,
        outcomes=[outcome],
    )


async def test_cmd_eval_exit_codes_and_report_output(monkeypatch, tmp_path, capsys):
    suite = _write_suite(tmp_path / "tasks.jsonl")
    out_file = tmp_path / "report.json"
    captured: list[dict] = []

    async def fake_run_eval_suite(tasks, **kwargs):
        captured.append({"count": len(tasks), **kwargs})
        return _sample_report(passed=True)

    monkeypatch.setattr(cli, "run_eval_suite", fake_run_eval_suite)
    parser = cli._build_parser()
    args = parser.parse_args(["eval", "--suite", str(suite), "--out", str(out_file), "--model", "m1", "--account", "acct-1"])
    assert await cli._cmd_eval(args) == 0
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8"))["passed"] == 1
    assert captured[0]["model"] == "m1"
    assert captured[0]["account"] == "acct-1"
    assert "mean_hard=1.0000" in capsys.readouterr().out

    async def fake_fail(tasks, **kwargs):
        return _sample_report(passed=False)

    monkeypatch.setattr(cli, "run_eval_suite", fake_fail)
    assert await cli._cmd_eval(parser.parse_args(["eval", "--suite", str(suite)])) == 1


async def test_cmd_optimize_renders_history_and_test_summary(monkeypatch, tmp_path, capsys):
    suite = _write_suite(tmp_path / "tasks.jsonl")
    skill_path = tmp_path / "SKILL.md"
    skill_path.write_text("---\nname: demo\ndescription: d\n---\nbody\n", encoding="utf-8")
    out_dir = tmp_path / "opt_out"

    async def fake_optimize(tasks, **kwargs):
        assert len(tasks) == 1
        assert kwargs["executor_model"] == "m-exec"
        assert kwargs["optimizer_model"] == "m-opt"
        return OptimizationResult(
            best_skill=skill_path.read_text(encoding="utf-8"),
            baseline_dev_hard=0.5,
            baseline_dev_soft=0.5,
            best_dev_hard=1.0,
            best_dev_soft=1.0,
            history=[
                EpochRecord(
                    epoch=1, mode="diagnose", train_hard=1.0, train_soft=1.0,
                    dev_before_hard=0.5, dev_before_soft=0.5,
                    dev_after_hard=1.0, dev_after_soft=1.0,
                    accepted=True, reason="improved", applied_edits=[],
                )
            ],
            test_report=_sample_report(passed=True),
        )

    monkeypatch.setattr(cli, "optimize_skill", fake_optimize)
    parser = cli._build_parser()
    args = parser.parse_args([
        "optimize", "--suite", str(suite), "--skill", str(skill_path), "--out", str(out_dir),
        "--executor", "m-exec", "--optimizer", "m-opt",
    ])
    assert await cli._cmd_optimize(args) == 0
    stdout = capsys.readouterr().out
    assert "Dev hard: 0.5000 -> 1.0000" in stdout
    assert "Held-out test: 1/1" in stdout
    assert str(out_dir / "best_skill.md") in stdout.replace("\n", "")


async def test_cmd_sleep_empty_dry_run_no_gain_and_staged(monkeypatch, tmp_path, capsys):
    parser = cli._build_parser()
    skill = tmp_path / "demo" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: demo\ndescription: d\n---\norig\n", encoding="utf-8")

    # 1. No sessions
    monkeypatch.setattr(cli, "harvest_sessions", lambda **kwargs: [])
    assert await cli._cmd_sleep(parser.parse_args(["sleep", "--skill", str(skill)])) == 0
    assert "No local hammer sessions" in capsys.readouterr().out

    # 2. Dry run + task export
    digest = SessionDigest(session_id="s1", cwd=str(tmp_path), intent="fix bug", feedback_signals=["failed"])
    monkeypatch.setattr(cli, "harvest_sessions", lambda **kwargs: [digest])
    export_path = tmp_path / "exported.jsonl"
    assert await cli._cmd_sleep(
        parser.parse_args(["sleep", "--skill", str(skill), "--dry-run", "--export-tasks", str(export_path)])
    ) == 0
    assert export_path.is_file()
    assert "Dry run: harvested 1 sessions" in capsys.readouterr().out

    # 3. No improvement -> nothing staged
    async def fake_no_gain(tasks, **kwargs):
        return OptimizationResult(
            best_skill=skill.read_text(encoding="utf-8"),
            baseline_dev_hard=1.0, baseline_dev_soft=1.0,
            best_dev_hard=1.0, best_dev_soft=1.0, history=[],
        )

    monkeypatch.setattr(cli, "optimize_skill", fake_no_gain)
    assert await cli._cmd_sleep(parser.parse_args(["sleep", "--skill", str(skill)])) == 0
    assert "nothing staged" in capsys.readouterr().out

    # 4. Improvement -> stages proposal
    async def fake_improved(tasks, **kwargs):
        return OptimizationResult(
            best_skill="---\nname: demo\ndescription: d\n---\nimproved\n",
            baseline_dev_hard=0.0, baseline_dev_soft=0.0,
            best_dev_hard=1.0, best_dev_soft=1.0, history=[],
        )

    staged_dir = tmp_path / "staged" / "proposal-1"
    staged_dir.mkdir(parents=True)
    monkeypatch.setattr(cli, "optimize_skill", fake_improved)
    monkeypatch.setattr(
        cli,
        "stage_skill_proposal",
        lambda target, content, metadata: SimpleNamespace(
            proposal_dir=staged_dir, candidate_skill_path=staged_dir / "SKILL.md"
        ),
    )
    assert await cli._cmd_sleep(parser.parse_args(["sleep", "--skill", str(skill)])) == 0
    assert "Staged skill proposal at" in capsys.readouterr().out


async def test_cmd_envgen_empty_and_from_report(monkeypatch, tmp_path, capsys):
    from hammer import envgen as envgen_mod

    parser = cli._build_parser()
    out_tasks = tmp_path / "synth.jsonl"

    # Empty signals from sessions
    monkeypatch.setattr(cli, "harvest_sessions", lambda **kwargs: [])
    assert await cli._cmd_envgen(parser.parse_args(["envgen", "--from-sessions", "--out", str(out_tasks)])) == 0
    assert "No failure signals found" in capsys.readouterr().out

    # From report with accepted, dropped, and skipped duplicates
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps({"outcomes": [{"task_id": "t1", "reply": "bad", "score": {"hard": 0.0, "soft": 0.0, "rationale": "fail"}}]}),
        encoding="utf-8",
    )

    class DummyCaller:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    async def fake_run_envgen(signals, caller, **kwargs):
        assert len(signals) == 1
        bmap = BehaviorMap(
            source=kwargs["source"],
            total_signals=1,
            modes=[FailureMode(id="fm-1", label="format", count=1, examples=["fail"], refs=["t1"])],
        )
        return EnvGenResult(
            behavior_map=bmap,
            accepted=[EvalTask(id="gen-1", prompt="p", reference="r")],
            dropped=[{"id": "gen-2", "reason": "broken verifier"}],
            out_path=out_tasks,
            behavior_map_path=tmp_path / "behavior_map.json",
            written=1,
            skipped_duplicates=["gen-0"],
        )

    monkeypatch.setattr(cli, "CopilotSdkTextCaller", DummyCaller)
    monkeypatch.setattr(envgen_mod, "run_envgen", fake_run_envgen)
    assert await cli._cmd_envgen(
        parser.parse_args(["envgen", "--from-report", str(report_path), "--out", str(out_tasks)])
    ) == 0
    stdout = capsys.readouterr().out
    assert "Accepted 1 probed tasks, dropped 1" in stdout
    assert "Skipped 1 duplicate task IDs" in stdout


async def test_cmd_bench_empty_split_and_matrix_output(monkeypatch, tmp_path, capsys):
    from hammer import bench as bench_mod

    suite = _write_suite(tmp_path / "tasks.jsonl", split="dev")
    out_json = tmp_path / "bench.json"
    parser = cli._build_parser()

    # Empty split returns 1
    assert await cli._cmd_bench(
        parser.parse_args(["bench", "--suite", str(suite), "--split", "test", "--models", "m1", "--out", str(out_json)])
    ) == 1

    base_cell = BenchCell(
        model="m1", skill="baseline", mean_hard=1.0, mean_soft=1.0, passed=1, total=1,
        input_tokens=80, output_tokens=15,
    )
    cell = BenchCell(
        model="m1", skill="demo", mean_hard=0.5, mean_soft=0.5, passed=0, total=1,
        delta_hard=-0.5, delta_soft=-0.5, negative_transfer=True, input_tokens=100, output_tokens=20,
    )
    bench_result = BenchResult(
        models=["m1"], skills=["demo"], cells=[base_cell, cell],
        target_evolvability={"m1": {"mean_delta_hard": -0.5, "mean_delta_soft": -0.5}},
        skill_efficacy={"demo": {"mean_delta_hard": -0.5, "mean_delta_soft": -0.5}},
    )

    async def fake_run_bench(tasks, models, variants, **kwargs):
        kwargs["on_cell"]("m1", "demo", _sample_report(passed=False))
        return bench_result

    monkeypatch.setattr(bench_mod, "run_transfer_bench", fake_run_bench)
    assert await cli._cmd_bench(
        parser.parse_args(["bench", "--suite", str(suite), "--models", "m1", "--out", str(out_json)])
    ) == 0
    assert out_json.is_file()
    stdout = capsys.readouterr().out
    assert "negative transfer:" in stdout
    assert str(out_json) in stdout.replace("\n", "")


async def test_cmd_repl_loop_commands_turns_interrupts_and_exit(monkeypatch, tmp_path, capsys):
    import prompt_toolkit

    session_dir = tmp_path / "s-repl"
    session_dir.mkdir(mode=0o700)
    responses = iter([
        KeyboardInterrupt(),
        "   ",
        "/status",
        "say hi",
        "interrupt me",
        "/exit",
    ])

    class FakePromptSession:
        def prompt(self, prompt_text: str) -> str:
            nxt = next(responses)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    class FakeHarness:
        def __init__(self, cfg, **kwargs):
            self.config = cfg
            self.session_dir = kwargs["session_dir"]
            self.meter = SimpleNamespace(format_line=lambda: "[meter] turns=1")
            self.transcript = SimpleNamespace(path=self.session_dir / "transcript.json")
            self.prompts: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    async def fake_run_turn(harness, text):
        harness.prompts.append(text)
        if text == "interrupt me":
            return None
        return RunResult(session_dir=harness.session_dir, reply="hello", meter={}, errors=["soft-err"])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prompt_toolkit, "PromptSession", FakePromptSession)
    monkeypatch.setattr(repl, "HammerHarness", FakeHarness)
    monkeypatch.setattr(repl, "run_turn_interruptible", fake_run_turn)
    monkeypatch.setattr(cli, "_select_session", lambda args, cwd: session_dir)

    parser = cli._build_parser()
    assert await repl._cmd_repl(parser.parse_args([])) == 0
    captured = capsys.readouterr()
    assert "(Ctrl+D or /exit to quit)" in captured.out
    assert "turns=1" in captured.out
    assert "Interrupted." in captured.err
    assert "soft-err" in captured.err


async def test_turn_state_session_error_records_or_suppresses(tmp_path):
    events: list[tuple[str, dict]] = []
    client = FakeClient([[{"reply": "ok"}]])
    cfg = RuntimeConfig(workdir=tmp_path)
    harness = HammerHarness(
        cfg,
        session_dir=tmp_path / "sess",
        client_factory=lambda _: client,
        observer=lambda k, d: events.append((k, d)),
    )
    state = _TurnState(harness)

    state.on_event({"type": "session.error", "data": {"message": "boom", "errorType": "RateLimit"}})
    assert state.errors == ["boom"]
    assert ("error", {"message": "boom"}) in events

    state.reload_requested = True
    state.on_event({"type": "session.error", "data": {"message": "aborted for reload"}})
    assert state.errors == ["boom"]

    state.reload_requested = False
    state.budget_stop = True
    state.on_event({"type": "session.error", "data": {"message": "aborted for budget"}})
    assert state.errors == ["boom"]
