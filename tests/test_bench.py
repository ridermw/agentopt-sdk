"""Offline tests for parallel/repeated rollouts and the SkillLens transfer matrix."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from agentopt.bench import (
    BASELINE,
    build_variants,
    BenchCell,
    compute_transfer_matrix,
    render_bench_table,
    render_efficiency_table,
    run_transfer_bench,
    write_bench_result,
)
from agentopt.cli import _build_parser
from agentopt.eval_runner import SuiteReport, aggregate_rollouts, run_eval_suite
from agentopt.evaluators import EvalScore
from agentopt.eval_runner import TaskRunOutcome
from agentopt.tasks import EvalTask


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))


class _Tracker:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.calls = 0


class _Session:
    def __init__(self, params: dict[str, Any], reply_fn: Any, tracker: _Tracker) -> None:
        self.session_id = f"s-{id(self)}"
        self.params = params
        self._reply_fn = reply_fn
        self._tracker = tracker
        self._listeners: list[Any] = []

    def on(self, fn: Any) -> Any:
        self._listeners.append(fn)
        return lambda: None

    async def disconnect(self) -> None:
        pass

    async def send_and_wait(self, prompt: str) -> Any:
        t = self._tracker
        t.active += 1
        t.peak = max(t.peak, t.active)
        t.calls += 1
        call_no = t.calls
        await asyncio.sleep(0.02)
        t.active -= 1
        reply = self._reply_fn(self.params, prompt, call_no)
        for fn in list(self._listeners):
            fn({"type": "assistant.usage", "data": {"inputTokens": 10, "outputTokens": 2}})
            fn({"type": "assistant.message", "data": {"content": reply, "toolRequests": []}})
        return SimpleNamespace(data=SimpleNamespace(content=reply))


class _Client:
    def __init__(self, reply_fn: Any) -> None:
        self.tracker = _Tracker()
        self.reply_fn = reply_fn
        self.sessions: list[_Session] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def create_session(self, **params: Any) -> _Session:
        sess = _Session(params, self.reply_fn, self.tracker)
        self.sessions.append(sess)
        return sess

    async def delete_session(self, session_id: str) -> None:
        pass


def _tasks(n: int) -> list[EvalTask]:
    return [EvalTask(id=f"t{i}", prompt=f"say ok{i}", reference=f"ok{i}") for i in range(n)]


async def test_workers_bound_concurrency_and_preserve_order() -> None:
    client = _Client(lambda params, prompt, n: prompt.replace("say ", ""))
    report = await run_eval_suite(_tasks(5), client_factory=lambda _: client, workers=2)
    assert client.tracker.peak == 2
    assert [o.task_id for o in report.outcomes] == ["t0", "t1", "t2", "t3", "t4"]
    assert report.passed == 5 and report.mean_hard == 1.0


async def test_default_is_sequential_and_backwards_compatible() -> None:
    client = _Client(lambda params, prompt, n: prompt.replace("say ", ""))
    report = await run_eval_suite(_tasks(3), client_factory=lambda _: client)
    assert client.tracker.peak == 1
    assert report.rollouts_k == 1
    assert all(o.rollouts == 1 for o in report.outcomes)
    assert report.outcomes[0].score.details == {}
    assert report.total_input_tokens == 30
    assert report.total_turns == 3
    assert report.cache_read_tokens == 0
    assert report.to_dict()["total_turns"] == 3


async def test_rollouts_k_averages_scores_and_sums_tokens() -> None:
    # Every other call fails, so each task averages to 0.5 across k=2.
    client = _Client(lambda params, prompt, n: prompt.replace("say ", "") if n % 2 else "nope")
    report = await run_eval_suite(_tasks(2), client_factory=lambda _: client, rollouts_k=2)
    assert client.tracker.calls == 4
    assert report.mean_hard == 0.5
    assert report.passed == 0
    o = report.outcomes[0]
    assert o.rollouts == 2 and len(o.score.details["rollouts"]) == 2
    assert o.meter["input_tokens"] == 20
    assert report.to_dict()["rollouts_k"] == 2


def test_aggregate_rollouts_single_is_identity() -> None:
    o = TaskRunOutcome("t", "dev", "r", EvalScore(1.0, 0.5, "x"), {}, [], "")
    assert aggregate_rollouts([o]) is o


def _rep(hard: float, soft: float) -> SuiteReport:
    return SuiteReport(total=4, passed=int(hard * 4), mean_hard=hard, mean_soft=soft,
                       total_input_tokens=0, total_output_tokens=0, outcomes=[])


def test_compute_transfer_matrix_deltas_flags_and_marginals() -> None:
    reports = {
        ("m1", BASELINE): _rep(0.5, 0.5),
        ("m1", "s1"): _rep(0.75, 0.6),
        ("m1", "s2"): _rep(0.25, 0.4),
        ("m2", BASELINE): _rep(0.25, 0.2),
        ("m2", "s1"): _rep(0.75, 0.7),
        ("m2", "s2"): _rep(0.25, 0.3),
    }
    res = compute_transfer_matrix(reports, ["m1", "m2"], ["s1", "s2"])
    assert res.cell("m1", "s1").delta_hard == 0.25
    assert res.cell("m1", "s2").delta_hard == -0.25
    assert res.cell("m1", "s2").negative_transfer is True
    assert res.cell("m2", "s2").negative_transfer is False  # zero delta is not negative
    assert res.cell("m1", BASELINE).negative_transfer is False
    assert res.target_evolvability["m1"]["mean_delta_hard"] == 0.0
    assert res.target_evolvability["m2"]["mean_delta_hard"] == 0.25
    assert res.skill_efficacy["s1"]["mean_delta_hard"] == 0.375
    assert res.skill_efficacy["s2"]["mean_delta_hard"] == -0.125
    assert res.skill_efficacy["s1"]["mean_delta_soft"] == 0.3
    assert [(c.model, c.skill) for c in res.negative_transfers] == [("m1", "s2")]

    console = Console(record=True, width=160)
    console.print(render_bench_table(res))
    text = console.export_text()
    assert "Efficacy" in text and "-0.25" in text and "m2" in text


def test_build_variants_names(tmp_path: Path) -> None:
    a = tmp_path / "alpha" / "SKILL.md"
    a.parent.mkdir()
    a.write_text("---\nname: alpha\ndescription: A\n---\nBody\n", encoding="utf-8")
    b = tmp_path / "beta.md"
    b.write_text("No frontmatter\n", encoding="utf-8")
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    variants = build_variants([a, b, b], [skills_dir])
    assert [v.name for v in variants] == ["alpha", "beta", "beta-2", "skills"]
    assert variants[0].markdown is not None and variants[3].skill_paths == [skills_dir]


async def test_run_transfer_bench_end_to_end_with_fake_client(tmp_path: Path) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: helper\ndescription: h\n---\nAlways answer with the token.\n", encoding="utf-8")

    def reply(params: dict[str, Any], prompt: str, n: int) -> str:
        has_skill = "Active Skill" in params["system_message"]["content"]
        token = prompt.replace("say ", "")
        if params["model"] == "weak":
            return "nope" if has_skill else token  # skill hurts the weak model
        return token if has_skill else "nope"  # skill helps the strong model

    client = _Client(reply)
    res = await run_transfer_bench(
        _tasks(2), ["strong", "weak"], build_variants([skill]),
        client_factory=lambda _: client, workers=2,
    )
    assert res.cell("strong", "helper").delta_hard == 1.0
    assert res.cell("weak", "helper").delta_hard == -1.0
    assert res.cell("weak", "helper").negative_transfer
    assert res.skill_efficacy["helper"]["mean_delta_hard"] == 0.0
    out = tmp_path / "bench.json"
    write_bench_result(res, out)
    data = json.loads(out.read_text())
    assert data["negative_transfer"] == [{"model": "weak", "skill": "helper", "delta_hard": -1.0}]
    assert "strong::baseline" in data["reports"]


def test_cli_parses_bench_and_parallel_flags() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        ["bench", "--suite", "s.jsonl", "--models", "m1,m2", "--skill-file", "a.md", "--skills", "d", "--rollouts-k", "3"]
    )
    assert args.models == "m1,m2" and args.workers == 2 and args.rollouts_k == 3 and args.split == "dev"
    opt = parser.parse_args(["optimize", "--suite", "s", "--out", "o", "--workers", "4", "--rollouts-k", "2"])
    assert opt.workers == 4 and opt.rollouts_k == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--suite", "s", "--workers", "0"])


def _eff_rep(*, total: int, inp: int, out: int, cache: int, turns: int, k: int = 1) -> SuiteReport:
    return SuiteReport(total=total, passed=total, mean_hard=1.0, mean_soft=1.0, total_input_tokens=inp,
                       total_output_tokens=out, outcomes=[], rollouts_k=k, cache_read_tokens=cache, total_turns=turns)


def test_suite_report_efficiency_fields_default_to_zero() -> None:
    rep = SuiteReport(total=1, passed=1, mean_hard=1.0, mean_soft=1.0, total_input_tokens=5,
                      total_output_tokens=1, outcomes=[])
    assert rep.cache_read_tokens == 0 and rep.total_turns == 0
    d = rep.to_dict()
    assert d["cache_read_tokens"] == 0 and d["total_turns"] == 0


def test_bench_token_efficiency_metrics(tmp_path: Path) -> None:
    reports = {
        # baseline: 4 tasks, 4000 tokens -> 1000/task, 50% cache, 3 turns/task
        ("m1", BASELINE): _eff_rep(total=4, inp=3000, out=1000, cache=1500, turns=12),
        # skill: 4 tasks, 2000 tokens -> 500/task (0.5x), 75% cache, 1.5 turns/task
        ("m1", "s1"): _eff_rep(total=4, inp=1600, out=400, cache=1200, turns=6),
        # k=2 rollouts: 2 tasks x 2 runs, 6000 tokens -> 1500 per task run (1.5x)
        ("m1", "s2"): _eff_rep(total=2, inp=6000, out=0, cache=0, turns=8, k=2),
        # zero-token baseline -> ratio is None
        ("m2", BASELINE): _eff_rep(total=2, inp=0, out=0, cache=0, turns=0),
        ("m2", "s1"): _eff_rep(total=2, inp=100, out=0, cache=0, turns=2),
        ("m2", "s2"): _eff_rep(total=2, inp=0, out=0, cache=0, turns=0),
    }
    res = compute_transfer_matrix(reports, ["m1", "m2"], ["s1", "s2"])
    base = res.cell("m1", BASELINE)
    assert base.avg_tokens_per_task == 1000.0
    assert base.token_ratio_vs_baseline == 1.0
    assert base.cache_hit_pct == 50.0
    assert base.avg_turns_per_task == 3.0
    s1 = res.cell("m1", "s1")
    assert s1.avg_tokens_per_task == 500.0
    assert s1.token_ratio_vs_baseline == 0.5
    assert s1.cache_hit_pct == 75.0
    assert s1.avg_turns_per_task == 1.5
    s2 = res.cell("m1", "s2")
    assert s2.avg_tokens_per_task == 1500.0
    assert s2.token_ratio_vs_baseline == 1.5
    assert s2.cache_hit_pct == 0.0
    assert s2.avg_turns_per_task == 2.0
    assert res.cell("m2", BASELINE).token_ratio_vs_baseline is None
    assert res.cell("m2", "s1").token_ratio_vs_baseline is None
    assert BenchCell("m", "s", 0.0, 0.0, 0, 0).avg_tokens_per_task == 0.0

    out = tmp_path / "bench.json"
    write_bench_result(res, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    cell = next(c for c in data["cells"] if c["model"] == "m1" and c["skill"] == "s1")
    assert cell["avg_tokens_per_task"] == 500.0
    assert cell["token_ratio_vs_baseline"] == 0.5
    assert cell["cache_hit_pct"] == 75.0
    assert cell["avg_turns_per_task"] == 1.5
    assert cell["cache_read_tokens"] == 1200 and cell["total_turns"] == 6
    m2 = next(c for c in data["cells"] if c["model"] == "m2" and c["skill"] == "s1")
    assert m2["token_ratio_vs_baseline"] is None

    console = Console(record=True, width=160)
    console.print(render_efficiency_table(res))
    text = console.export_text()
    assert "Token efficiency" in text
    assert "0.50x" in text and "1.50x" in text and "n/a" in text and "75.0" in text
