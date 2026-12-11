"""Offline tests for EnvOpt-lite behavior maps, task synthesis, and probing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import shellcompat as sh

from hammer.cli import _build_parser
from hammer.envgen import (
    FailureSignal,
    build_behavior_map,
    normalize_synth_tasks,
    probe_task,
    run_envgen,
    signals_from_report,
    signals_from_sessions,
    write_tasks_jsonl,
)
from hammer.sleep import SessionDigest
from hammer.tasks import EvalTask, load_task_suite


class FakeCaller:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        self.prompts.append(user_prompt)
        return self.reply


REPORT = {
    "total": 4,
    "passed": 1,
    "outcomes": [
        {"task_id": "a", "split": "dev", "score": {"hard": 0.0, "soft": 0.0, "rationale": "shell verifier exit=1: cat: out.txt: No such file or directory"}, "errors": []},
        {"task_id": "b", "split": "dev", "score": {"hard": 0.0, "soft": 0.5, "rationale": "missing=['42']"}, "errors": []},
        {"task_id": "c", "split": "dev", "score": {"hard": 0.0, "soft": 0.0, "rationale": "shell verifier exit=1: ls: report.csv: No such file or directory"}, "errors": ["Command timed out after 30s"]},
        {"task_id": "d", "split": "dev", "score": {"hard": 1.0, "soft": 1.0, "rationale": "ok"}, "errors": []},
    ],
}


def test_behavior_map_from_report_clusters_and_counts() -> None:
    signals = signals_from_report(REPORT, {"a": EvalTask(id="a", prompt="Write out.txt", tags=["files"])})
    assert {s.ref for s in signals} == {"a", "b", "c"}
    bmap = build_behavior_map(signals, source="report")
    by_id = {m.id: m for m in bmap.modes}
    assert by_id["missing_file"].count == 2
    assert by_id["missing_file"].refs == ["a", "c"]
    assert by_id["missing_file"].tags == ["files"]
    assert by_id["missing_content"].count == 1
    assert by_id["timeout"].count == 1
    assert bmap.modes[0].id == "missing_file"  # most frequent first
    assert bmap.total_signals == 4
    assert "Write out.txt" in bmap.contexts


def test_behavior_map_groups_unknown_errors_by_similarity() -> None:
    signals = [
        FailureSignal("session", "s1", "widget registry rejected payload shape"),
        FailureSignal("session", "s2", "widget registry rejected payload shape v2"),
        FailureSignal("session", "s3", "completely different oddity happened"),
    ]
    bmap = build_behavior_map(signals)
    counts = sorted(m.count for m in bmap.modes)
    assert counts == [1, 2]
    assert all(m.id.startswith("other-") for m in bmap.modes)


def test_signals_from_sessions_uses_errors_and_feedback() -> None:
    d = SessionDigest(session_id="s1", cwd="/tmp/x", intent="fix tests",
                      feedback_signals=["that is wrong, use pytest instead"], errors=["Permission denied: /etc/x"])
    signals = signals_from_sessions([d])
    bmap = build_behavior_map(signals)
    ids = {m.id for m in bmap.modes}
    assert "permission" in ids
    assert len(signals) == 2


def _good_task(tid: str = "good") -> dict:
    return {
        "id": tid,
        "failure_mode": "missing_file",
        "split": "train",
        "prompt": "Create out.txt containing hello.",
        "setup_cmd": sh.write_file("seed.txt", "seed"),
        "verifier": {"type": "shell", "command": sh.file_has_line("out.txt", "hello")},
        "reference_solution_cmd": sh.write_file("out.txt", "hello"),
    }


def test_probe_accepts_well_posed_task() -> None:
    tasks, dropped = normalize_synth_tasks([_good_task()])
    assert not dropped
    res = probe_task(tasks[0])
    assert res.accepted, res.reason


@pytest.mark.parametrize(
    "patch, reason_fragment",
    [
        ({"setup_cmd": "exit 3"}, "setup_cmd failed"),
        ({"verifier": {"type": "shell", "command": "exit 0"}}, "vacuously"),
        ({"reference_solution_cmd": sh.write_file("out.txt", "bye")}, "still fails"),
        ({"reference_solution_cmd": "exit 7"}, "reference_solution_cmd failed"),
        ({"verifier": {"type": "contains", "forbidden": ["x"]}, "reference_solution_cmd": None}, "vacuously"),
    ],
)
def test_probe_drops_bad_tasks(patch: dict, reason_fragment: str) -> None:
    raw = {**_good_task(), **patch}
    tasks, _ = normalize_synth_tasks([raw])
    res = probe_task(tasks[0])
    assert not res.accepted
    assert reason_fragment in res.reason


def test_normalize_synth_tasks_validates_and_assigns_splits() -> None:
    tasks, dropped = normalize_synth_tasks(
        [
            {"id": "A b", "prompt": "p", "verifier": {"type": "regex", "pattern": "x"}},
            {"id": "A b", "prompt": "p2", "verifier": {"type": "regex", "pattern": "y"}, "split": "test"},
            {"prompt": "", "verifier": {"type": "shell", "command": "true"}},
            {"prompt": "p", "verifier": {"type": "llm"}},
            {"prompt": "p", "verifier": {"type": "shell"}},
            "junk",
        ]
    )
    assert [t.id for t in tasks][0] == "envgen-a-b"
    assert tasks[1].id.startswith("envgen-a-b-") and tasks[1].split == "test"
    assert tasks[0].split in ("train", "dev", "test")
    assert len(dropped) == 4


def test_write_tasks_jsonl_append_dedupes(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    t1 = EvalTask(id="x", prompt="p", verifier={"type": "regex", "pattern": "a"})
    t2 = EvalTask(id="y", prompt="q", verifier={"type": "regex", "pattern": "b"})
    assert write_tasks_jsonl([t1], out) == (1, [])
    assert write_tasks_jsonl([t1, t2], out, append=True) == (1, ["x"])
    assert [t.id for t in load_task_suite(out)] == ["x", "y"]
    # Without --append the file is overwritten.
    assert write_tasks_jsonl([t2], out) == (1, [])
    assert [t.id for t in load_task_suite(out)] == ["y"]


async def test_run_envgen_end_to_end_with_fake_caller(tmp_path: Path) -> None:
    reply = json.dumps(
        {
            "tasks": [
                _good_task("make-out"),
                {**_good_task("vacuous"), "verifier": {"type": "shell", "command": sh.file_has_line("seed.txt", "seed")}},
                {"id": "reply-check", "split": "dev", "prompt": "Say the magic word.",
                 "verifier": {"type": "contains", "required": ["xyzzy"]}},
            ]
        }
    )
    caller = FakeCaller(f"Here you go:\n```json\n{reply}\n```")
    out = tmp_path / "gen" / "tasks.jsonl"
    signals = signals_from_report(REPORT)
    res = await run_envgen(signals, caller, out=out, source="report", count=3)
    assert "behavior map" in caller.prompts[0].lower()
    assert [t.id for t in res.accepted] == ["envgen-make-out", "envgen-reply-check"]
    assert res.dropped == [{"id": "envgen-vacuous", "reason": "verifier passes vacuously before any solution"}]
    loaded = load_task_suite(out)
    assert loaded[0].metadata["reference_solution_cmd"] == sh.write_file("out.txt", "hello")
    bm = json.loads((tmp_path / "gen" / "behavior_map.json").read_text())
    assert bm["modes"][0]["id"] == "missing_file"
    assert bm["synthesis"]["dropped"][0]["id"] == "envgen-vacuous"

    res2 = await run_envgen(signals, caller, out=out, source="report", count=3, append=True)
    assert res2.written == 0 and set(res2.skipped_duplicates) == {"envgen-make-out", "envgen-reply-check"}
    assert len(load_task_suite(out)) == 2


async def test_run_envgen_requires_signals(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        await run_envgen([], FakeCaller("{}"), out=tmp_path / "t.jsonl", source="x")


def test_cli_parses_envgen(tmp_path: Path) -> None:
    parser = _build_parser()
    args = parser.parse_args(["envgen", "--from-report", "r.json", "--out", "t.jsonl", "--append"])
    assert args.from_report == Path("r.json") and args.count == 6 and args.append and args.model == "auto"
    args = parser.parse_args(["envgen", "--from-sessions", "--project", ".", "--out", "t.jsonl", "--count", "3"])
    assert args.from_sessions and args.count == 3
    with pytest.raises(SystemExit):
        parser.parse_args(["envgen", "--out", "t.jsonl"])
    with pytest.raises(SystemExit):
        parser.parse_args(["envgen", "--from-report", "r", "--from-sessions", "--out", "t.jsonl"])
