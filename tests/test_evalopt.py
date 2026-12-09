"""Tests for EvalOpt direction-maintaining evaluator evolution."""

from __future__ import annotations

import json
from pathlib import Path

from agentopt.evalopt import PreferencePair, evolve_evaluator, split_pairs_by_input
from agentopt.evaluators import EvaluatorSpec, ObservationField, ScoringRule


def _make_pairs() -> list[PreferencePair]:
    # Winners always include "VERIFIED", losers always omit it.
    pairs = []
    for i in range(1, 9):
        pairs.append(
            PreferencePair(
                pair_id=f"p{i}",
                input_id=f"task-{i}",
                task=f"Solve task {i}",
                winner=f"Clean solution {i} [VERIFIED]",
                loser=f"Rough solution {i}",
            )
        )
    return pairs


def test_split_pairs_is_task_disjoint_and_deterministic() -> None:
    pairs = _make_pairs()
    fit, check, confirm = split_pairs_by_input(pairs)
    fit_ids = {p.input_id for p in fit}
    check_ids = {p.input_id for p in check}
    confirm_ids = {p.input_id for p in confirm}
    assert fit_ids.isdisjoint(check_ids)
    assert fit_ids.isdisjoint(confirm_ids)
    assert check_ids.isdisjoint(confirm_ids)
    assert len(fit) + len(check) + len(confirm) == len(pairs)


class _SimulatedEvalOptCaller:
    """Deterministic caller for both judge observation extraction and evaluator revision."""

    def __init__(self) -> None:
        self.propose_step = 0

    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        # Judge call: score candidate based on which observations the spec asks for.
        if "=== CANDIDATE OUTPUT ===" in user_prompt:
            candidate = user_prompt.split("=== CANDIDATE OUTPUT ===", 1)[1]
            obs: dict[str, str] = {}
            if "- length " in user_prompt:
                obs["length"] = "ok"
            if "- verified " in user_prompt:
                obs["verified"] = "yes" if "[VERIFIED]" in candidate else "no"
            return json.dumps({"observations": obs, "evidence": {k: f"observed {v}" for k, v in obs.items()}})

        # Evolution proposal call:
        # Step 1: inconclusive (staged) — adds verified field with 0 weights
        # Step 2: confirms — assigns positive weight to verified=yes
        # Step 3: regresses (rolled back) — flips weight negative
        self.propose_step += 1
        if self.propose_step == 1:
            return json.dumps(
                {
                    "direction": "check-verification-tag",
                    "lesson": "Add verified observation first.",
                    "observations": [
                        {"name": "length", "description": "Length ok", "levels": ["ok"]},
                        {"name": "verified", "description": "Has [VERIFIED]", "levels": ["no", "yes"]},
                    ],
                    "scoring_rules": [
                        {"field": "length", "weights": {"ok": 0.0}},
                        {"field": "verified", "weights": {"no": 0.0, "yes": 0.0}},
                    ],
                }
            )
        if self.propose_step == 2:
            return json.dumps(
                {
                    "direction": "check-verification-tag",
                    "lesson": "Reward verified=yes.",
                    "observations": [
                        {"name": "length", "description": "Length ok", "levels": ["ok"]},
                        {"name": "verified", "description": "Has [VERIFIED]", "levels": ["no", "yes"]},
                    ],
                    "scoring_rules": [
                        {"field": "length", "weights": {"ok": 0.0}},
                        {"field": "verified", "weights": {"no": 0.0, "yes": 2.0}},
                    ],
                }
            )
        return json.dumps(
            {
                "direction": "bad-flip",
                "lesson": "Penalize verified.",
                "observations": [
                    {"name": "length", "description": "Length ok", "levels": ["ok"]},
                    {"name": "verified", "description": "Has [VERIFIED]", "levels": ["no", "yes"]},
                ],
                "scoring_rules": [
                    {"field": "length", "weights": {"ok": 0.0}},
                    {"field": "verified", "weights": {"no": 2.0, "yes": -2.0}},
                ],
            }
        )


async def test_evolve_evaluator_stages_confirms_and_rolls_back(tmp_path: Path) -> None:
    seed = EvaluatorSpec(
        domain="coding",
        observations=[ObservationField("length", "Length ok", ["ok"])],
        scoring_rules=[ScoringRule("length", {"ok": 0.0})],
    )
    caller = _SimulatedEvalOptCaller()
    out_dir = tmp_path / "evalopt_run"

    res = await evolve_evaluator(seed, _make_pairs(), caller, steps=3, out_dir=out_dir)  # type: ignore[arg-type]

    assert res.baseline_confirm_accuracy == 0.5
    assert res.best_confirm_accuracy == 1.0
    assert [h.decision for h in res.history] == ["stage", "confirm", "rollback"]
    assert (out_dir / "final.json").exists()
    assert (out_dir / "state.json").exists()

    saved = EvaluatorSpec.load(out_dir / "final.json")
    assert any(o.name == "verified" for o in saved.observations)
