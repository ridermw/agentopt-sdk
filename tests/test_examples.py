"""Validate the examples/ starter kit so it stays runnable."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agentopt.evalopt import load_preference_pairs, split_pairs_by_input
from agentopt.evaluators import EvaluatorSpec, score_deterministic
from agentopt.skills import discover_skills
from agentopt.tasks import load_task_suite
from agentopt.distill import validate_skill_markdown

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_tasks_cover_splits_and_verifiers_pass_on_reference_solutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verifiers call `python3` (bash) or `python` (PowerShell): resolve both to this interpreter.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("python", "python3"):
        if os.name == "nt":
            (bindir / f"{name}.cmd").write_text(f'@"{sys.executable}" %*\r\n', encoding="utf-8")
        else:
            shim = bindir / name
            shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
            shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    tasks = {t.id: t for t in load_task_suite(EXAMPLES / "tasks.jsonl")}
    assert {t.split for t in tasks.values()} == {"train", "dev", "test"}
    assert all(t.verifier for t in tasks.values())

    (tmp_path / "hello.txt").write_text("hello world\n", encoding="utf-8")
    (tmp_path / "fizz.py").write_text(
        "for i in range(1, 16):\n"
        "    print('FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else i)\n",
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(json.dumps({"name": "agentopt", "retries": 3}), encoding="utf-8")
    replies = {"hello-file": "Created.", "arithmetic": "391", "fizzbuzz-script": "Done.", "json-config": "done"}
    for tid, task in tasks.items():
        score = score_deterministic(task, reply=replies[tid], workdir=tmp_path)
        assert score is not None and score.hard == 1.0, (tid, score)

    empty = tmp_path / "empty"
    empty.mkdir()
    for tid, task in tasks.items():
        bad = score_deterministic(task, reply="I am not sure.", workdir=empty)
        assert bad is not None and bad.hard == 0.0, tid


def test_seed_evaluator_is_valid() -> None:
    spec = EvaluatorSpec.load(EXAMPLES / "seed_evaluator.json")
    names = {o.name for o in spec.observations}
    assert {r.field for r in spec.scoring_rules} <= names
    for rule in spec.scoring_rules:
        levels = next(o.levels for o in spec.observations if o.name == rule.field)
        assert set(rule.weights) <= set(levels)
    best = {o.name: o.levels[-1] for o in spec.observations}
    assert spec.compute_utility(best) >= spec.pass_threshold


def test_pairs_span_distinct_inputs_and_split() -> None:
    pairs = load_preference_pairs(EXAMPLES / "pairs.jsonl")
    assert len(pairs) >= 6
    assert len({p.input_id for p in pairs}) == len(pairs)
    fit, check, confirm = split_pairs_by_input(pairs)
    assert fit and check and confirm


def test_example_skill_is_valid() -> None:
    skills = discover_skills([EXAMPLES / "skills"])
    assert [s.name for s in skills] == ["concise-coder"]
    assert validate_skill_markdown(skills[0].markdown) == []
