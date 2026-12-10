"""SkillLens-style cross-model skill transfer matrix.

Evaluates a task suite on every (model x skill variant) cell, always including a
no-skill baseline per model, then reports:

* ``delta_hard`` / ``delta_soft``: variant minus the same model's baseline.
* ``negative_transfer``: True when a skill makes a model worse (delta_hard < 0).
* Target Evolvability per model: mean delta across all skill variants, i.e. how
  much that model benefits from skills in general.
* Efficacy per skill: mean delta across all models, i.e. how well that skill
  transfers beyond the model it was written or optimized on.

Each cell also carries token-efficiency metrics: average tokens (input + output)
per task run, the ratio of that average to the same model's baseline, the cache
hit percentage (cache-read / input tokens), and average turns per task run. A
task run is one rollout, so ``--rollouts-k`` does not inflate the averages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from hammer.eval_runner import SuiteReport, run_eval_suite, shared_copilot_client
from hammer.evaluators import EvaluatorSpec
from hammer.provenance import append_cost_row, collect_run_metadata, config_digest, write_run_meta
from hammer.skills import LocalSkillProvider, parse_frontmatter
from hammer.tasks import EvalTask

BASELINE = "baseline"


@dataclass
class SkillVariant:
    """One skill condition: pinned markdown, a SkillProvider directory set, or neither (baseline)."""

    name: str
    markdown: str | None = None
    skill_paths: list[Path] = field(default_factory=list)

    def provider(self) -> LocalSkillProvider | None:
        return LocalSkillProvider.from_paths(self.skill_paths) if self.skill_paths else None

    def to_dict(self) -> dict[str, Any]:
        kind = "pinned" if self.markdown is not None else ("provider" if self.skill_paths else "none")
        return {"name": self.name, "kind": kind, "skill_paths": [str(p) for p in self.skill_paths]}


def _unique_name(base: str, taken: set[str]) -> str:
    name = base or "skill"
    idx = 2
    while name in taken:
        name = f"{base}-{idx}"
        idx += 1
    taken.add(name)
    return name


def build_variants(skill_files: list[Path] | None = None, skill_dirs: list[Path] | None = None) -> list[SkillVariant]:
    """Build named skill variants from CLI inputs (baseline is added by the bench itself)."""
    taken = {BASELINE}
    variants: list[SkillVariant] = []
    for path in skill_files or []:
        md = Path(path).read_text(encoding="utf-8")
        meta, _ = parse_frontmatter(md)
        default = path.parent.name if path.name.lower() == "skill.md" else path.stem
        variants.append(SkillVariant(name=_unique_name(str(meta.get("name") or default), taken), markdown=md))
    for path in skill_dirs or []:
        p = Path(path)
        default = p.parent.name if p.is_file() and p.name.lower() == "skill.md" else p.name
        variants.append(SkillVariant(name=_unique_name(default, taken), skill_paths=[p]))
    return variants


@dataclass
class BenchCell:
    model: str
    skill: str
    mean_hard: float
    mean_soft: float
    passed: int
    total: int
    delta_hard: float = 0.0
    delta_soft: float = 0.0
    negative_transfer: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    total_turns: int = 0
    rollouts_k: int = 1
    token_ratio_vs_baseline: float | None = None
    total_premium_cost: float = 0.0
    total_nano_aiu: float = 0.0

    @property
    def runs(self) -> int:
        return max(0, self.total) * max(1, self.rollouts_k)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def avg_tokens_per_task(self) -> float:
        return round(self.total_tokens / self.runs, 1) if self.runs else 0.0

    @property
    def avg_cost_per_task(self) -> float:
        return self.total_premium_cost / self.runs if self.runs else 0.0

    @property
    def cache_hit_pct(self) -> float:
        return round(100.0 * self.cache_read_tokens / self.input_tokens, 1) if self.input_tokens > 0 else 0.0

    @property
    def avg_turns_per_task(self) -> float:
        return round(self.total_turns / self.runs, 2) if self.runs else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "skill": self.skill,
            "mean_hard": self.mean_hard,
            "mean_soft": self.mean_soft,
            "passed": self.passed,
            "total": self.total,
            "delta_hard": self.delta_hard,
            "delta_soft": self.delta_soft,
            "negative_transfer": self.negative_transfer,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_turns": self.total_turns,
            "total_premium_cost": self.total_premium_cost,
            "total_nano_aiu": self.total_nano_aiu,
            "avg_cost_per_task": self.avg_cost_per_task,
            "avg_tokens_per_task": self.avg_tokens_per_task,
            "token_ratio_vs_baseline": self.token_ratio_vs_baseline,
            "cache_hit_pct": self.cache_hit_pct,
            "avg_turns_per_task": self.avg_turns_per_task,
        }


@dataclass
class BenchResult:
    models: list[str]
    skills: list[str]  # excludes baseline
    cells: list[BenchCell]
    target_evolvability: dict[str, dict[str, float]]
    skill_efficacy: dict[str, dict[str, float]]
    reports: dict[str, dict[str, Any]] = field(default_factory=dict)

    def cell(self, model: str, skill: str) -> BenchCell:
        for c in self.cells:
            if c.model == model and c.skill == skill:
                return c
        raise KeyError((model, skill))

    @property
    def negative_transfers(self) -> list[BenchCell]:
        return [c for c in self.cells if c.negative_transfer]

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": self.models,
            "skills": self.skills,
            "baseline": BASELINE,
            "cells": [c.to_dict() for c in self.cells],
            "target_evolvability": self.target_evolvability,
            "skill_efficacy": self.skill_efficacy,
            "negative_transfer": [{"model": c.model, "skill": c.skill, "delta_hard": c.delta_hard} for c in self.negative_transfers],
            "reports": self.reports,
        }


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def compute_transfer_matrix(
    reports: dict[tuple[str, str], SuiteReport],
    models: list[str],
    skills: list[str],
    *,
    include_reports: bool = False,
) -> BenchResult:
    """Pure aggregation: turn per-cell SuiteReports into deltas, flags, and marginal means."""
    cells: list[BenchCell] = []
    for model in models:
        base = reports[(model, BASELINE)]
        base_cell: BenchCell | None = None
        for skill in [BASELINE, *skills]:
            rep = reports[(model, skill)]
            d_hard = round(rep.mean_hard - base.mean_hard, 4)
            d_soft = round(rep.mean_soft - base.mean_soft, 4)
            cell = BenchCell(
                model=model,
                skill=skill,
                mean_hard=rep.mean_hard,
                mean_soft=rep.mean_soft,
                passed=rep.passed,
                total=rep.total,
                delta_hard=d_hard,
                delta_soft=d_soft,
                negative_transfer=skill != BASELINE and d_hard < 0,
                total_premium_cost=rep.total_premium_cost,
                total_nano_aiu=rep.total_nano_aiu,
                input_tokens=rep.total_input_tokens,
                output_tokens=rep.total_output_tokens,
                cache_read_tokens=getattr(rep, "cache_read_tokens", 0) or 0,
                total_turns=getattr(rep, "total_turns", 0) or 0,
                rollouts_k=getattr(rep, "rollouts_k", 1) or 1,
            )
            if base_cell is None:
                base_cell = cell
            base_avg = base_cell.avg_tokens_per_task
            cell.token_ratio_vs_baseline = round(cell.avg_tokens_per_task / base_avg, 3) if base_avg > 0 else None
            cells.append(cell)

    def _deltas(pred: Callable[[BenchCell], bool]) -> dict[str, float]:
        chosen = [c for c in cells if c.skill != BASELINE and pred(c)]
        return {
            "mean_delta_hard": _mean([c.delta_hard for c in chosen]),
            "mean_delta_soft": _mean([c.delta_soft for c in chosen]),
            "negative_count": float(sum(1 for c in chosen if c.negative_transfer)),
        }

    evolvability = {m: _deltas(lambda c, m=m: c.model == m) for m in models}
    efficacy = {s: _deltas(lambda c, s=s: c.skill == s) for s in skills}
    raw = (
        {f"{m}::{s}": reports[(m, s)].to_dict() for m in models for s in [BASELINE, *skills]}
        if include_reports
        else {}
    )
    return BenchResult(
        models=list(models),
        skills=list(skills),
        cells=cells,
        target_evolvability=evolvability,
        skill_efficacy=efficacy,
        reports=raw,
    )


EvalFn = Callable[..., Awaitable[SuiteReport]]


async def run_transfer_bench(
    tasks: list[EvalTask],
    models: list[str],
    variants: list[SkillVariant],
    *,
    judge_spec: EvaluatorSpec | None = None,
    judge_model: str | None = None,
    workers: int = 1,
    rollouts_k: int = 1,
    copilot_home: Path | None = None,
    account: str | None = None,
    client_factory: Callable[[Path], Any] | None = None,
    mcp_servers: dict[str, Any] | None = None,
    observer: Any = None,
    eval_fn: EvalFn | None = None,
    on_cell: Callable[[str, str, SuiteReport], Any] | None = None,
    shell: str | None = None,
    turn_timeout_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    sandbox: str | None = None,
    sandbox_no_network: bool = False,
    sandbox_allow: tuple[str, ...] = (),
) -> BenchResult:
    """Evaluate baseline plus every skill variant on every model and build the transfer matrix."""
    if not models:
        raise ValueError("bench needs at least one model")
    if not tasks:
        raise ValueError("bench needs at least one task")
    run = eval_fn or run_eval_suite
    all_variants = [SkillVariant(name=BASELINE), *variants]
    reports: dict[tuple[str, str], SuiteReport] = {}
    extra_kw: dict[str, Any] = {
        **({"shell": shell} if shell else {}),
        **({"turn_timeout_s": turn_timeout_s} if turn_timeout_s is not None else {}),
        **({"heartbeat_interval_s": heartbeat_interval_s} if heartbeat_interval_s is not None else {}),
        **({"sandbox": sandbox} if sandbox is not None else {}),
        **({"sandbox_no_network": sandbox_no_network} if sandbox_no_network else {}),
        **({"sandbox_allow": tuple(sandbox_allow)} if sandbox_allow else {}),
    }
    async with shared_copilot_client(copilot_home, enabled=client_factory is None and eval_fn is None) as shared:
        if shared is not None:
            extra_kw["shared_client"] = shared
        for model in models:
            for variant in all_variants:
                rep = await run(
                    tasks,
                    model=model,
                    judge_spec=judge_spec,
                    judge_model=judge_model,
                    skill_provider=variant.provider(),
                    active_skill_markdown=variant.markdown,
                    copilot_home=copilot_home,
                    account=account,
                    observer=observer,
                    client_factory=client_factory,
                    workers=workers,
                    rollouts_k=rollouts_k,
                    mcp_servers=mcp_servers,
                    **extra_kw,
                )
                reports[(model, variant.name)] = rep
                if on_cell is not None:
                    on_cell(model, variant.name, rep)
    return compute_transfer_matrix(reports, models, [v.name for v in variants], include_reports=True)


def write_bench_result(
    result: BenchResult,
    path: Path,
    *,
    config: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = collect_run_metadata(
        "bench",
        report_file=path.name,
        models=result.models,
        skills=result.skills,
        cell_count=len(result.cells),
        config_hash=config_digest(config) if config is not None else None,
    )
    write_run_meta(path.with_suffix(".meta.json"), meta)
    csv_path = path.parent / "costs.csv"
    for cell in result.cells:
        append_cost_row(
            csv_path,
            {
                "timestamp_utc": meta["timestamp_utc"],
                "kind": "bench",
                "label": cell.skill,
                "model": cell.model,
                "passed": cell.passed,
                "total": cell.total,
                "mean_hard": cell.mean_hard,
                "mean_soft": cell.mean_soft,
                "input_tokens": cell.input_tokens,
                "output_tokens": cell.output_tokens,
                "cache_read_tokens": cell.cache_read_tokens,
                "premium_cost": round(cell.total_premium_cost, 6),
                "nano_aiu": round(cell.total_nano_aiu, 2),
            },
        )


def _fmt_delta(delta: float) -> str:
    return f"{delta:+.2f}"


def render_bench_table(result: BenchResult) -> Any:
    """Build a Rich table: rows are models, columns are baseline plus each skill (hard and delta)."""
    from rich.table import Table

    table = Table(title="hammer bench: skill transfer matrix (mean hard, delta vs baseline)")
    table.add_column("Model")
    table.add_column(BASELINE, justify="right")
    for skill in result.skills:
        table.add_column(skill, justify="right")
    table.add_column("Evolvability", justify="right")
    for model in result.models:
        row = [model, f"{result.cell(model, BASELINE).mean_hard:.2f}"]
        for skill in result.skills:
            c = result.cell(model, skill)
            color = "red" if c.negative_transfer else ("green" if c.delta_hard > 0 else "dim")
            flag = " !" if c.negative_transfer else ""
            row.append(f"{c.mean_hard:.2f} [{color}]({_fmt_delta(c.delta_hard)}){flag}[/{color}]")
        row.append(_fmt_delta(result.target_evolvability[model]["mean_delta_hard"]))
        table.add_row(*row)
    if result.skills:
        table.add_section()
        table.add_row(
            "[bold]Efficacy[/bold]",
            "-",
            *[_fmt_delta(result.skill_efficacy[s]["mean_delta_hard"]) for s in result.skills],
            "",
        )
    return table


def _fmt_ratio(ratio: float | None) -> str:
    return "n/a" if ratio is None else f"{ratio:.2f}x"


def render_efficiency_table(result: BenchResult) -> Any:
    """Build a compact Rich table of per-cell token efficiency (one row per model x skill)."""
    from rich.table import Table

    table = Table(title="Token efficiency: tokens/task, vs baseline, cache %, turns/task")
    table.add_column("Model")
    table.add_column("Skill")
    table.add_column("Tokens/task", justify="right")
    table.add_column("vs baseline", justify="right")
    table.add_column("Cache %", justify="right")
    table.add_column("Turns/task", justify="right")
    show_cost = any(c.avg_cost_per_task for c in result.cells)
    if show_cost:
        table.add_column("Cost/task", justify="right")
    for model in result.models:
        for skill in [BASELINE, *result.skills]:
            c = result.cell(model, skill)
            ratio = _fmt_ratio(c.token_ratio_vs_baseline)
            if skill != BASELINE and c.token_ratio_vs_baseline is not None:
                color = "green" if c.token_ratio_vs_baseline < 1.0 else ("red" if c.token_ratio_vs_baseline > 1.0 else "dim")
                ratio = f"[{color}]{ratio}[/{color}]"
            table.add_row(
                model,
                skill,
                f"{c.avg_tokens_per_task:,.0f}",
                ratio,
                f"{c.cache_hit_pct:.1f}",
                f"{c.avg_turns_per_task:.2f}",
                *([f"{c.avg_cost_per_task:g}x"] if show_cost else []),
            )
    return table
