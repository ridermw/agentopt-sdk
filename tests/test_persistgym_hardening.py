"""Tests for transcript edit archiving, reload provenance notes, and eval/bench/optimize provenance files."""

from __future__ import annotations

import csv
import json

import shellcompat as sh

from agentopt import cli
from agentopt.bench import BASELINE, BenchCell, BenchResult, write_bench_result
from agentopt.config import RuntimeConfig
from agentopt.eval_runner import SuiteReport, TaskRunOutcome, write_suite_report
from agentopt.evaluators import EvalScore
from agentopt.harness import AgentOptHarness
from agentopt.provenance import COST_COLUMNS, append_cost_row, collect_run_metadata, config_digest
from agentopt.skillopt import optimize_skill
from agentopt.tasks import EvalTask
from agentopt.transcript import TranscriptStore
from test_harness import FakeClient


def test_transcript_archive_preserves_pre_edit_history_monotonically(tmp_path):
    store = TranscriptStore(tmp_path)
    store.append_user("initial fact: secret-code-42")
    store.append_assistant("noted")
    store.save(mark_good=True)

    # Invalid edit must NOT create an archive snapshot.
    store.path.write_text("{broken json", encoding="utf-8")
    bad = store.detect_and_adopt_edit()
    assert bad.edited and not bad.valid and bad.archive_path is None
    assert not (tmp_path / "log" / "outputs").exists()

    # Restore valid file, then prune it -> archive 001 preserves initial items.
    store.save(mark_good=True)
    store.path.write_text(json.dumps({"items": [{"role": "user", "content": "pruned summary"}]}) + "\n", encoding="utf-8")
    first = store.detect_and_adopt_edit()
    assert first.edited and first.valid and first.archive_path is not None
    assert first.archive_path.name == "transcript-edit-001.json"
    archived_1 = json.loads(first.archive_path.read_text(encoding="utf-8"))
    assert archived_1["items"][0]["content"] == "initial fact: secret-code-42"

    store.mark_edit_accepted()

    # Re-open a fresh TranscriptStore (simulating resume) and edit again -> 002 without clobbering 001.
    resumed = TranscriptStore(tmp_path)
    assert resumed.load_existing()
    resumed.path.write_text(json.dumps({"items": [{"role": "user", "content": "second prune"}]}) + "\n", encoding="utf-8")
    second = resumed.detect_and_adopt_edit()
    assert second.edited and second.valid and second.archive_path is not None
    assert second.archive_path.name == "transcript-edit-002.json"
    archived_2 = json.loads(second.archive_path.read_text(encoding="utf-8"))
    assert archived_2["items"][0]["content"] == "pruned summary"
    # Archive 001 remains untouched.
    assert json.loads(first.archive_path.read_text(encoding="utf-8"))["items"][0]["content"] == "initial fact: secret-code-42"


def test_transcript_archive_multi_edit_before_mark_accepted_uses_live_before_items(tmp_path):
    store = TranscriptStore(tmp_path)
    store.append_user("turn 0")
    store.save(mark_good=True)

    # First edit leaves edited_pending=True (simulating mid-run reload).
    store.path.write_text(json.dumps({"items": [{"role": "user", "content": "after edit 1"}]}) + "\n", encoding="utf-8")
    first = store.detect_and_adopt_edit()
    assert first.valid and first.archive_path is not None
    store.append_assistant("derived fact after edit 1")
    store.save(mark_good=False)

    # Second edit BEFORE mark_edit_accepted() must archive the intermediate items, NOT stale last_good_path.
    store.path.write_text(json.dumps({"items": [{"role": "user", "content": "after edit 2"}]}) + "\n", encoding="utf-8")
    second = store.detect_and_adopt_edit()
    assert second.valid and second.archive_path is not None
    archived_2 = json.loads(second.archive_path.read_text(encoding="utf-8"))["items"]
    assert any("derived fact after edit 1" in str(it.get("content")) for it in archived_2)
    assert all("turn 0" not in str(it.get("content")) for it in archived_2)


async def test_harness_reload_note_mentions_archive_and_reasoning_reset(tmp_path):
    tpath = tmp_path / "session" / "transcript.json"
    tpath.parent.mkdir(parents=True, mode=0o700)
    edit_cmd = sh.python_cmd(
        "import json\n"
        f"p = {json.dumps(str(tpath))}\n"
        "d = json.load(open(p, encoding='utf-8'))\n"
        "d['items'] = [{'role': 'user', 'content': 'kept summary'}]\n"
        "json.dump(d, open(p, 'w', encoding='utf-8'))\n",
        tmp_path / "scripts",
    )
    client = FakeClient(
        [
            [{"command": edit_cmd, "description": "prune transcript"}],
            [{"reply": "resumed cleanly"}],
        ]
    )
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto")
    events: list[tuple[str, dict]] = []
    async with AgentOptHarness(
        cfg, session_dir=tpath.parent, client_factory=lambda _: client, observer=lambda k, d: events.append((k, d))
    ) as harness:
        res = await harness.run("remember alpha=99 then prune")

    assert res.reply == "resumed cleanly"
    assert res.reloads == 1
    archive = tpath.parent / "log" / "outputs" / "transcript-edit-001.json"
    assert archive.is_file()
    archived_items = json.loads(archive.read_text(encoding="utf-8"))["items"]
    assert any("alpha=99" in str(it.get("content")) for it in archived_items)

    # Second SDK session received the reload note with archive path + provenance reminder.
    second_session = client.sessions[1]
    reload_prompt = second_session.prompts_received[0]
    assert "transcript-edit-001.json" in reload_prompt
    assert "Native reasoning resets on reload" in reload_prompt

    edit_events = [d for k, d in events if k == "transcript_edit"]
    assert edit_events and edit_events[0]["archive_path"] == str(archive)


def test_provenance_meta_and_costs_for_eval_and_bench(tmp_path):
    outcome = TaskRunOutcome(
        task_id="t1",
        split="dev",
        reply="ok",
        score=EvalScore(1.0, 1.0, "matched"),
        meter={"input_tokens": 500, "output_tokens": 50, "cache_read_tokens": 200, "premium_cost": 1.0},
        skills_read=[],
        session_dir="s1",
    )
    report = SuiteReport(
        total=1,
        passed=1,
        mean_hard=1.0,
        mean_soft=1.0,
        total_input_tokens=500,
        total_output_tokens=50,
        outcomes=[outcome],
        cache_read_tokens=200,
        total_premium_cost=1.0,
        total_nano_aiu=1234.0,
    )
    eval_out = tmp_path / "eval_run.json"
    write_suite_report(report, eval_out, model="m-test", config={"suite": "s.jsonl"})

    meta_path = tmp_path / "eval_run.meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["kind"] == "eval"
    assert meta["model"] == "m-test"
    assert meta["config_hash"] == config_digest({"suite": "s.jsonl"})
    assert meta["schema_version"] == 1

    base = BenchCell(model="m1", skill=BASELINE, mean_hard=0.5, mean_soft=0.5, passed=1, total=2, input_tokens=100, output_tokens=20)
    demo = BenchCell(model="m1", skill="demo", mean_hard=1.0, mean_soft=1.0, passed=2, total=2, delta_hard=0.5, delta_soft=0.5, input_tokens=120, output_tokens=25)
    bench = BenchResult(
        models=["m1"],
        skills=["demo"],
        cells=[base, demo],
        target_evolvability={"m1": {"mean_delta_hard": 0.5, "mean_delta_soft": 0.5}},
        skill_efficacy={"demo": {"mean_delta_hard": 0.5, "mean_delta_soft": 0.5}},
    )
    bench_out = tmp_path / "bench_run.json"
    write_bench_result(bench, bench_out, config={"models": ["m1"]})
    assert (tmp_path / "bench_run.meta.json").is_file()

    # Both eval and bench appended to the shared costs.csv with intact headers.
    with (tmp_path / "costs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0].keys()) == COST_COLUMNS
    assert len(rows) == 3  # 1 eval + 2 bench cells
    assert [r["kind"] for r in rows] == ["eval", "bench", "bench"]
    assert rows[0]["model"] == "m-test"
    assert rows[2]["label"] == "demo"


async def test_optimize_writes_meta_and_costs(tmp_path):
    tasks = [
        EvalTask(id="tr1", prompt="say hi", reference="hi", split="train"),
        EvalTask(id="dv1", prompt="say hi", reference="hi", split="dev"),
    ]
    out_dir = tmp_path / "opt_out"
    res = await optimize_skill(
        tasks,
        initial_skill="---\nname: demo\ndescription: d\n---\nSay hi.\n",
        skill_name="demo",
        epochs=1,
        out_dir=out_dir,
        client_factory=lambda _: FakeClient([[{"reply": "hi"}], [{"reply": "hi"}], [{"reply": '{"edits": []}'}]]),
    )
    assert res.best_dev_hard == 1.0
    assert (out_dir / "meta.json").is_file()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "optimize"
    assert meta["skill_name"] == "demo"
    assert meta["executed_eval_phases"] >= 2
    assert meta["tasks_digest"] and meta["initial_skill_digest"]

    # costs.csv accumulates across all executed eval phases (baseline dev + train), not just best_dev.
    with (out_dir / "costs.csv").open(encoding="utf-8", newline="") as handle:
        opt_rows = list(csv.DictReader(handle))
    assert len(opt_rows) == 1
    assert int(opt_rows[0]["input_tokens"]) >= 300  # FakeClient emits 150 input tokens per eval phase

    # Changing starting skill or preferences produces a distinct config_hash.
    out_dir_2 = tmp_path / "opt_out_2"
    await optimize_skill(
        tasks,
        initial_skill="---\nname: demo\ndescription: d\n---\nDifferent skill.\n",
        skill_name="demo",
        preferences="Prefer concise replies.",
        epochs=1,
        out_dir=out_dir_2,
        client_factory=lambda _: FakeClient([[{"reply": "hi"}], [{"reply": "hi"}], [{"reply": '{"edits": []}'}]]),
    )
    meta2 = json.loads((out_dir_2 / "meta.json").read_text(encoding="utf-8"))
    assert meta2["config_hash"] != meta["config_hash"]
    assert meta2["preferences_digest"] is not None


async def test_cli_eval_and_bench_record_distinct_config_hashes(monkeypatch, tmp_path):
    from agentopt import bench as bench_mod

    suite = tmp_path / "tasks.jsonl"
    suite.write_text(json.dumps(EvalTask(id="t1", prompt="hi", reference="hi", split="dev").to_dict()) + "\n", encoding="utf-8")
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: demo\ndescription: d\n---\nrule\n", encoding="utf-8")

    sample_rep = SuiteReport(
        total=1, passed=1, mean_hard=1.0, mean_soft=1.0,
        total_input_tokens=100, total_output_tokens=10, outcomes=[],
    )

    async def fake_eval(tasks, **kwargs):
        return sample_rep

    monkeypatch.setattr(cli, "run_eval_suite", fake_eval)
    parser = cli._build_parser()
    base_out = tmp_path / "eval_base.json"
    skill_out = tmp_path / "eval_skill.json"
    assert await cli._cmd_eval(parser.parse_args(["eval", "--suite", str(suite), "--out", str(base_out)])) == 0
    assert await cli._cmd_eval(
        parser.parse_args(["eval", "--suite", str(suite), "--skill-file", str(skill), "--out", str(skill_out)])
    ) == 0
    base_meta = json.loads(base_out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    skill_meta = json.loads(skill_out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert base_meta["config_hash"] and skill_meta["config_hash"]
    assert base_meta["config_hash"] != skill_meta["config_hash"]

    base_cell = BenchCell(model="m1", skill=BASELINE, mean_hard=1.0, mean_soft=1.0, passed=1, total=1)
    file_cell = BenchCell(model="m1", skill="demo", mean_hard=1.0, mean_soft=1.0, passed=1, total=1)
    dir_cell = BenchCell(model="m1", skill="pack", mean_hard=1.0, mean_soft=1.0, passed=1, total=1)

    skill_pack = tmp_path / "pack"
    (skill_pack / "helper").mkdir(parents=True)
    (skill_pack / "helper" / "SKILL.md").write_text("---\nname: helper\ndescription: h\n---\nhelp\n", encoding="utf-8")

    async def fake_bench(tasks, models, variants, **kwargs):
        cells = [base_cell]
        if any(v.name == "demo" for v in variants):
            cells.append(file_cell)
        if any(v.name == "pack" for v in variants):
            cells.append(dir_cell)
        skill_names = [v.name for v in variants]
        return BenchResult(
            models=["m1"],
            skills=skill_names,
            cells=cells,
            target_evolvability={"m1": {"mean_delta_hard": 0.0, "mean_delta_soft": 0.0}},
            skill_efficacy={s: {"mean_delta_hard": 0.0, "mean_delta_soft": 0.0} for s in skill_names},
        )

    monkeypatch.setattr(bench_mod, "run_transfer_bench", fake_bench)
    bench_base = tmp_path / "bench_base.json"
    bench_with_variants = tmp_path / "bench_variants.json"
    assert await cli._cmd_bench(
        parser.parse_args(["bench", "--suite", str(suite), "--models", "m1", "--out", str(bench_base)])
    ) == 0
    assert await cli._cmd_bench(
        parser.parse_args([
            "bench", "--suite", str(suite), "--models", "m1",
            "--skill-file", str(skill), "--skills", str(skill_pack),
            "--out", str(bench_with_variants),
        ])
    ) == 0
    bench_base_meta = json.loads(bench_base.with_suffix(".meta.json").read_text(encoding="utf-8"))
    bench_var_meta = json.loads(bench_with_variants.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert bench_base_meta["config_hash"] and bench_var_meta["config_hash"]
    assert bench_base_meta["config_hash"] != bench_var_meta["config_hash"]


def test_collect_run_metadata_outside_git_and_append_cost_row_defaults(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    meta = collect_run_metadata("custom", workdir=tmp_path)
    assert meta["kind"] == "custom"
    assert meta["git_commit"] is None
    csv_path = tmp_path / "sub" / "costs.csv"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: append_cost_row(csv_path, {"kind": "custom", "label": f"r{i}"}), range(8)))
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert all(r["timestamp_utc"].endswith("Z") and r["kind"] == "custom" for r in rows)
