"""Offline tests for EvalOpt disagreement preference mining."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentopt.cli import _build_parser, main
from agentopt.evalopt import load_preference_pairs
from agentopt.evaluators import EvaluatorSpec
from agentopt.mine import (
    adjudicate,
    code_density_signal,
    length_signal,
    load_pool,
    pair_stats,
    run_ingest,
    run_select,
    score_candidates,
    select_pairs,
    structure_signal,
)

LONG_PROSE = "This answer explains the approach in a lot of plain words without any structure at all. " * 6
STRUCTURED = "# Plan\n- step one\n- step two\n1. verify"
CODE = "Use this:\n```python\nprint('hi')\n```"


def _pool() -> list[dict]:
    return [
        {"input_id": "i1", "task": "Explain how to print", "candidates": [
            {"id": "prose", "content": LONG_PROSE},
            {"id": "struct", "content": STRUCTURED},
            {"id": "code", "content": CODE},
        ]},
        {"input_id": "i2", "task": "Summarize", "candidates": [
            {"id": "big", "content": "# H\n- a\n- b\n```sh\nls\n```\nmore words here and there"},
            {"id": "tiny", "content": "ok"},
        ]},
    ]


def _write_pool(tmp_path: Path, jsonl: bool = False) -> Path:
    if jsonl:
        path = tmp_path / "pool.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in _pool()), encoding="utf-8")
    else:
        path = tmp_path / "pool.json"
        path.write_text(json.dumps(_pool()), encoding="utf-8")
    return path


def test_heuristic_signals() -> None:
    assert length_signal("") == 0.0 and length_signal(LONG_PROSE) > length_signal("ok")
    assert structure_signal(STRUCTURED) == 1.0 and structure_signal(LONG_PROSE) == 0.0
    assert code_density_signal(CODE) > 0.5 and code_density_signal("use `ls` now") > 0
    assert code_density_signal("") == 0.0


def test_load_pool_json_and_jsonl(tmp_path: Path) -> None:
    for jsonl in (False, True):
        pool = load_pool(_write_pool(tmp_path, jsonl))
        assert [p.input_id for p in pool] == ["i1", "i2"]
        assert [c.id for c in pool[0].candidates] == ["prose", "struct", "code"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"input_id": "x", "task": "t", "candidates": [{"id": "a"}, {"id": "a"}]}]))
    with pytest.raises(ValueError):
        load_pool(bad)


async def test_disagreement_ranking_and_anchor_selection(tmp_path: Path) -> None:
    pool = load_pool(_write_pool(tmp_path))
    scores = await score_candidates(pool)
    stats = pair_stats(scores)
    assert len(stats) == 4  # 3 pairs for i1, 1 pair for i2
    by_key = {(s.input_id, s.a, s.b): s for s in stats}
    # Long prose wins on length but loses on structure/code: signals disagree.
    assert by_key[("i1", "prose", "struct")].disagreement > 0
    # The big structured answer dominates "ok" on every signal: an anchor.
    anchor = by_key[("i2", "big", "tiny")]
    assert anchor.disagreement == 0 and anchor.consensus == "big"

    chosen, anchors = select_pairs(stats, max_pairs=3, anchor_ratio=0.34, seed=7)
    assert len(chosen) == 2 and len(anchors) == 1
    assert anchors[0].input_id == "i2"
    assert chosen[0].disagreement >= chosen[1].disagreement
    # Deterministic for a fixed seed.
    assert select_pairs(stats, max_pairs=3, anchor_ratio=0.34, seed=7) == (chosen, anchors)
    assert select_pairs(stats, max_pairs=0) == ([], [])


class _JudgeCaller:
    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        cand = user_prompt.split("=== CANDIDATE OUTPUT ===", 1)[1]
        return json.dumps({"observations": {"good": "yes" if "print" in cand else "no"}})


async def test_judges_add_a_signal(tmp_path: Path) -> None:
    spec = EvaluatorSpec.from_dict({
        "domain": "toy",
        "observations": [{"name": "good", "description": "d", "levels": ["no", "yes"]}],
        "scoring_rules": [{"field": "good", "weights": {"no": 0, "yes": 1}}],
    })
    pool = load_pool(_write_pool(tmp_path))
    scores = await score_candidates(pool, [spec], _JudgeCaller())
    assert scores["i1"]["code"]["judge1:toy"] == 1.0
    assert scores["i1"]["prose"]["judge1:toy"] == 0.0
    with pytest.raises(ValueError):
        await score_candidates(pool, [spec], None)


async def test_select_writes_blinded_questions_and_ingest_round_trip(tmp_path: Path) -> None:
    pool = load_pool(_write_pool(tmp_path))
    mining = tmp_path / "mining"
    res = await run_select(pool, mining, max_pairs=4, anchor_ratio=0.25, seed=3)
    assert res.disagreement_pairs + res.anchor_pairs == 4

    questions = [json.loads(line) for line in (mining / "questions.jsonl").read_text().splitlines()]
    key = json.loads((mining / "blind_key.json").read_text())
    assert len(questions) == 4
    for q in questions:
        assert set(q) == {"question_id", "task", "A", "B"}  # no candidate ids or signals leak
    assert sum(1 for e in key["questions"].values() if e["anchor"]) == res.anchor_pairs

    # Same seed reproduces identical files.
    res_b = await run_select(pool, tmp_path / "again", max_pairs=4, anchor_ratio=0.25, seed=3)
    assert (tmp_path / "again" / "questions.jsonl").read_text() == (mining / "questions.jsonl").read_text()
    assert res_b.anchor_pairs == res.anchor_pairs

    qids = sorted(key["questions"])
    answers = [
        {"question_id": qids[0], "rater": "r1", "answer": "A"},
        {"question_id": qids[0], "rater": "r2", "answer": "A"},
        {"question_id": qids[0], "rater": "r3", "answer": "B"},
        {"question_id": qids[1], "rater": "r1", "answer": "tie"},
        {"question_id": qids[1], "rater": "r2", "answer": "tie"},
        {"question_id": qids[2], "rater": "r1", "answer": "b"},
        {"question_id": qids[2], "rater": "r1", "answer": "A"},  # rater changed mind: last wins
        {"question_id": "nope", "rater": "r1", "answer": "A"},
        {"question_id": qids[2], "rater": "r2", "answer": "maybe"},
    ]
    ans_path = tmp_path / "answers.jsonl"
    ans_path.write_text("".join(json.dumps(a) + "\n" for a in answers))
    out = tmp_path / "pairs.jsonl"
    ing = run_ingest(mining, ans_path, out)
    assert ing.dropped_ties == [qids[1]]
    assert ing.unanswered == [qids[3]]
    assert ing.invalid == 2
    assert len(ing.pairs) == 2

    first = next(p for p in ing.pairs if p["pair_id"] == qids[0])
    entry = key["questions"][qids[0]]
    contents = key["inputs"][entry["input_id"]]["candidates"]
    assert first["winner"] == contents[entry["A"]] and first["loser"] == contents[entry["B"]]
    assert first["human_share"] == round(2 / 3, 4)

    # Output is directly consumable by agentopt evalopt.
    loaded = load_preference_pairs(out)
    assert [p.pair_id for p in loaded] == [p["pair_id"] for p in ing.pairs]
    assert loaded[0].task in ("Explain how to print", "Summarize")


def test_adjudicate_anchor_accuracy() -> None:
    key = {
        "questions": {"q-0001": {"input_id": "i", "A": "x", "B": "y", "anchor": True, "expected": "B"}},
        "inputs": {"i": {"task": "t", "candidates": {"x": "X", "y": "Y"}}},
    }
    res = adjudicate(key, [
        {"question_id": "q-0001", "rater": "good", "answer": "B"},
        {"question_id": "q-0001", "rater": "bad", "answer": "A"},
        {"question_id": "q-0001", "rater": "good2", "answer": "B"},
    ])
    assert res.anchor_accuracy == {"bad": 0.0, "good": 1.0, "good2": 1.0}
    assert res.pairs[0]["winner"] == "Y" and res.pairs[0]["anchor"] is True


def test_cli_mine_select_and_ingest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = _build_parser()
    args = parser.parse_args(["mine", "select", "--pool", "p.json", "--out", "d", "--judge", "a.json", "--judge", "b.json"])
    assert args.judge == [Path("a.json"), Path("b.json")] and args.max_pairs == 20 and args.anchor_ratio == 0.2
    assert args.seed == 42

    pool = _write_pool(tmp_path)
    mining = tmp_path / "m"
    with pytest.raises(SystemExit) as exc:
        main(["mine", "select", "--pool", str(pool), "--out", str(mining), "--max-pairs", "2"])
    assert exc.value.code == 0
    key = json.loads((mining / "blind_key.json").read_text())
    answers = tmp_path / "a.json"
    answers.write_text(json.dumps([{"question_id": q, "rater": "r", "answer": "A"} for q in key["questions"]]))
    out = tmp_path / "pairs.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["mine", "ingest", "--mining-dir", str(mining), "--answers", str(answers), "--out", str(out)])
    assert exc.value.code == 0
    assert len(load_preference_pairs(out)) == 2
