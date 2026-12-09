"""EvalOpt-style direction-maintaining evaluator evolution from pairwise preferences.

Implements the core EvalOpt loop (arXiv:2612.02431):
  1. Task-disjoint splits into FIT, CHECK, and CONFIRM preference pairs.
  2. Diagnose recurring errors on FIT where score(winner) <= score(loser).
  3. Propose a targeted EvaluatorSpec revision (direction) via Copilot SDK.
  4. Verify on CHECK (must fix more pairs than it breaks) and validate on CONFIRM.
  5. Keep W (working), R (reference), and B (best confirmed) versions and carry
     forward failure diagnoses across linked attempts before switching direction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentopt.evaluators import (
    CopilotJudge,
    CopilotSdkTextCaller,
    EvaluatorSpec,
    ObservationField,
    ScoringRule,
    array_schema,
    complete_with_schema,
    extract_json_object,
    object_schema,
)


@dataclass(frozen=True)
class PreferencePair:
    """One pairwise human-preference comparison for evaluator evolution."""

    pair_id: str
    input_id: str
    task: str
    winner: str
    loser: str
    human_share: float = 1.0
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> "PreferencePair":
        def _text(val: Any) -> str:
            if isinstance(val, dict):
                return str(val.get("content") or val.get("text") or json.dumps(val))
            return str(val or "")

        return cls(
            pair_id=str(data.get("pair_id") or f"pair-{index + 1:04d}"),
            input_id=str(data.get("input_id") or data.get("pair_id") or f"input-{index + 1:04d}"),
            task=str(data["task"]),
            winner=_text(data["winner"]),
            loser=_text(data["loser"]),
            human_share=float(data.get("human_share", 1.0)),
            tags=tuple(data.get("tags") or ()),
        )


def load_preference_pairs(path: Path) -> list[PreferencePair]:
    pairs: list[PreferencePair] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if stripped:
            pairs.append(PreferencePair.from_dict(json.loads(stripped), idx))
    return pairs


def split_pairs_by_input(
    pairs: list[PreferencePair],
    *,
    fit_ratio: float = 0.5,
    check_ratio: float = 0.25,
) -> tuple[list[PreferencePair], list[PreferencePair], list[PreferencePair]]:
    """Deterministically partition pairs into task-disjoint (fit, check, confirm) splits."""
    groups: dict[str, list[PreferencePair]] = {}
    for p in pairs:
        groups.setdefault(p.input_id, []).append(p)

    # Sort deterministically by hash of input_id so splits are stable across runs.
    ordered_ids = sorted(groups.keys(), key=lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest())
    n = len(ordered_ids)
    n_fit = max(1, int(round(n * fit_ratio))) if n >= 3 else max(1, n)
    n_check = max(1, int(round(n * check_ratio))) if n >= 3 else 0
    if n >= 3 and n_fit + n_check >= n:
        n_check = max(1, n - n_fit - 1)

    fit_ids = set(ordered_ids[:n_fit])
    check_ids = set(ordered_ids[n_fit : n_fit + n_check])
    confirm_ids = set(ordered_ids[n_fit + n_check :])

    fit = [p for p in pairs if p.input_id in fit_ids]
    check = [p for p in pairs if p.input_id in check_ids]
    confirm = [p for p in pairs if p.input_id in confirm_ids]
    return fit, check, confirm


@dataclass
class PairOutcome:
    pair_id: str
    winner_score: float
    loser_score: float
    agreement: float  # 1.0 win, 0.5 tie, 0.0 loss (weighted by human_share when desired)
    winner_obs: dict[str, Any]
    loser_obs: dict[str, Any]


@dataclass
class SplitMetrics:
    accuracy: float
    wins: int
    ties: int
    losses: int
    outcomes: list[PairOutcome]


async def evaluate_pairs(spec: EvaluatorSpec, pairs: list[PreferencePair], caller: CopilotSdkTextCaller) -> SplitMetrics:
    """Evaluate an EvaluatorSpec on a list of pairwise preferences."""
    if not pairs:
        return SplitMetrics(accuracy=0.0, wins=0, ties=0, losses=0, outcomes=[])
    judge = CopilotJudge(spec, caller)
    outcomes: list[PairOutcome] = []
    wins = ties = losses = 0
    total_agree = 0.0
    for pair in pairs:
        w = await judge.score(pair.task, pair.winner, tags=list(pair.tags))
        lose = await judge.score(pair.task, pair.loser, tags=list(pair.tags))
        if w.soft > lose.soft:
            wins += 1
            agree = 1.0
        elif w.soft < lose.soft:
            losses += 1
            agree = 0.0
        else:
            ties += 1
            agree = 0.5
        total_agree += agree
        outcomes.append(
            PairOutcome(
                pair_id=pair.pair_id,
                winner_score=w.soft,
                loser_score=lose.soft,
                agreement=agree,
                winner_obs=w.observations,
                loser_obs=lose.observations,
            )
        )
    return SplitMetrics(
        accuracy=round(total_agree / len(pairs), 4),
        wins=wins,
        ties=ties,
        losses=losses,
        outcomes=outcomes,
    )


def compare_check_outcomes(before: SplitMetrics, after: SplitMetrics) -> tuple[int, int]:
    """Return (fixed_count, broken_count) comparing pair-by-pair outcomes."""
    b_map = {o.pair_id: o.agreement for o in before.outcomes}
    fixed = broken = 0
    for o in after.outcomes:
        prev = b_map.get(o.pair_id, 0.5)
        if o.agreement > prev:
            fixed += 1
        elif o.agreement < prev:
            broken += 1
    return fixed, broken


@dataclass
class EvolutionRecord:
    step: int
    direction: str
    decision: str  # "confirm" | "stage" | "rollback"
    fit_accuracy: float
    check_accuracy: float
    confirm_accuracy: float
    fixed: int
    broken: int
    lesson: str


@dataclass
class EvolutionResult:
    best_spec: EvaluatorSpec
    baseline_confirm_accuracy: float
    best_confirm_accuracy: float
    history: list[EvolutionRecord] = field(default_factory=list)


_TEXT = {"type": "string"}
_REVISION_SCHEMA = object_schema(
    direction=_TEXT,
    lesson=_TEXT,
    observations=array_schema(object_schema(name=_TEXT, description=_TEXT, levels=array_schema(_TEXT))),
    scoring_rules=array_schema(object_schema(
        field=_TEXT,
        # Strict JSON schemas need closed objects, but level names are proposed at runtime.
        weights=array_schema(object_schema(level=_TEXT, weight={"type": "number"})),
        when_tag={"type": ["string", "null"]},
    )),
    instructions=_TEXT,
    pass_threshold={"type": "number"},
)


def _revision_rule(data: dict[str, Any]) -> ScoringRule:
    weights = data.get("weights")
    if isinstance(weights, list):
        data = {**data, "weights": {entry["level"]: entry["weight"] for entry in weights}}
    return ScoringRule.from_dict(data)


def _apply_revision(base: EvaluatorSpec, proposal: dict[str, Any]) -> EvaluatorSpec:
    """Apply a proposed EvaluatorSpec JSON update safely."""
    obs_list = proposal.get("observations")
    rules_list = proposal.get("scoring_rules")
    if not isinstance(obs_list, list) or not isinstance(rules_list, list):
        raise ValueError("Proposal must include 'observations' and 'scoring_rules' lists.")
    return EvaluatorSpec(
        domain=base.domain,
        observations=[ObservationField.from_dict(o) for o in obs_list],
        scoring_rules=[_revision_rule(r) for r in rules_list],
        pass_threshold=float(proposal.get("pass_threshold", base.pass_threshold)),
        model=base.model,
        instructions=str(proposal.get("instructions", base.instructions)),
    )


def _build_evolution_prompt(
    working: EvaluatorSpec,
    fit_pairs: list[PreferencePair],
    fit_metrics: SplitMetrics,
    lessons: list[str],
    current_direction: str,
) -> str:
    pair_map = {p.pair_id: p for p in fit_pairs}
    errors = [o for o in fit_metrics.outcomes if o.agreement < 1.0][:5]
    examples = []
    for err in errors:
        p = pair_map[err.pair_id]
        examples.append(
            {
                "pair_id": p.pair_id,
                "task": p.task[:300],
                "winner_excerpt": p.winner[:300],
                "loser_excerpt": p.loser[:300],
                "winner_score": err.winner_score,
                "loser_score": err.loser_score,
                "winner_obs": err.winner_obs,
                "loser_obs": err.loser_obs,
            }
        )
    direction_note = (
        f"Current direction (keep refining this direction unless evidence shows it is exhausted): {current_direction}"
        if current_direction
        else "No active direction yet: diagnose the biggest recurring error pattern and propose one focused direction."
    )
    return (
        "You are evolving a structured EvalOpt evaluator spec to better match human preferences.\n"
        f"{direction_note}\n\n"
        f"Current evaluator spec:\n{json.dumps(working.to_dict(), indent=2)}\n\n"
        f"FIT accuracy: {fit_metrics.accuracy:.4f} (wins={fit_metrics.wins}, ties={fit_metrics.ties}, losses={fit_metrics.losses})\n"
        f"Error examples on FIT:\n{json.dumps(examples, indent=2)}\n\n"
        f"Lessons from earlier attempts:\n{json.dumps(lessons[-8:], indent=2)}\n\n"
        "Return ONLY a JSON object with:\n"
        '{"direction": "<short name of correction direction>", '
        '"lesson": "<what you changed and why>", '
        '"observations": [...], '
        '"scoring_rules": [...], '
        '"instructions": "<optional concise domain guidance>"}\n'
    )


async def evolve_evaluator(
    seed: EvaluatorSpec,
    pairs: list[PreferencePair],
    caller: CopilotSdkTextCaller,
    *,
    steps: int = 4,
    max_stage_per_direction: int = 2,
    out_dir: Path | None = None,
) -> EvolutionResult:
    """Run EvalOpt's depth-first direction-maintaining evaluator evolution loop."""
    fit, check, confirm = split_pairs_by_input(pairs)
    eval_check = check or fit
    eval_confirm = confirm or eval_check

    ref_spec = seed
    working_spec = seed
    best_spec = seed

    ref_fit = await evaluate_pairs(ref_spec, fit, caller)
    ref_check = await evaluate_pairs(ref_spec, eval_check, caller)
    best_confirm = await evaluate_pairs(best_spec, eval_confirm, caller)
    baseline_confirm_acc = best_confirm.accuracy

    working_fit = ref_fit
    current_direction = ""
    staged_in_direction = 0
    lessons: list[str] = []
    history: list[EvolutionRecord] = []

    for step in range(1, steps + 1):
        prompt = _build_evolution_prompt(working_spec, fit, working_fit, lessons, current_direction)
        raw = await complete_with_schema(
            caller,
            "You are an expert evaluator designer. Return only valid JSON.",
            prompt,
            schema=_REVISION_SCHEMA,
        )
        try:
            proposal = extract_json_object(raw)
            candidate = _apply_revision(working_spec, proposal)
        except Exception as exc:
            lessons.append(f"Step {step}: invalid proposal JSON ({exc})")
            continue

        direction = str(proposal.get("direction") or current_direction or f"direction-{step}")
        lesson = str(proposal.get("lesson") or "")

        cand_fit = await evaluate_pairs(candidate, fit, caller)
        cand_check = await evaluate_pairs(candidate, eval_check, caller)
        fixed, broken = compare_check_outcomes(ref_check, cand_check)

        if fixed > broken and cand_check.accuracy >= ref_check.accuracy:
            decision = "confirm"
            working_spec = candidate
            ref_spec = candidate
            working_fit = cand_fit
            ref_fit = cand_fit
            ref_check = cand_check
            staged_in_direction = 0
            current_direction = ""
            cand_confirm = await evaluate_pairs(candidate, eval_confirm, caller)
            confirm_acc = cand_confirm.accuracy
            if confirm_acc > best_confirm.accuracy:
                best_spec = candidate
                best_confirm = cand_confirm
            lessons.append(f"CONFIRMED ({direction}): fixed={fixed} broken={broken} check={cand_check.accuracy:.3f}. {lesson}")
        elif fixed >= broken and staged_in_direction < max_stage_per_direction:
            # Inconclusive check: stay in the same direction to repair/refine the correction.
            decision = "stage"
            working_spec = candidate
            working_fit = cand_fit
            current_direction = direction
            staged_in_direction += 1
            confirm_acc = best_confirm.accuracy
            lessons.append(
                f"STAGED ({direction}, attempt {staged_in_direction}): fixed={fixed} broken={broken}. "
                f"Refine this direction next. {lesson}"
            )
        else:
            decision = "rollback"
            working_spec = ref_spec
            working_fit = ref_fit
            current_direction = ""
            staged_in_direction = 0
            confirm_acc = best_confirm.accuracy
            lessons.append(f"ROLLED BACK ({direction}): fixed={fixed} broken={broken}. {lesson}")

        history.append(
            EvolutionRecord(
                step=step,
                direction=direction,
                decision=decision,
                fit_accuracy=cand_fit.accuracy,
                check_accuracy=cand_check.accuracy,
                confirm_accuracy=confirm_acc,
                fixed=fixed,
                broken=broken,
                lesson=lesson,
            )
        )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        best_spec.save(out_dir / "final.json")
        state = {
            "baseline_confirm_accuracy": baseline_confirm_acc,
            "best_confirm_accuracy": best_confirm.accuracy,
            "lessons": lessons,
            "history": [r.__dict__ for r in history],
        }
        (out_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    return EvolutionResult(
        best_spec=best_spec,
        baseline_confirm_accuracy=baseline_confirm_acc,
        best_confirm_accuracy=best_confirm.accuracy,
        history=history,
    )
