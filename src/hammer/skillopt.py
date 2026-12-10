"""Closed-loop SkillOpt text-space skill optimizer over the GitHub Copilot SDK.

Implements the core controls from SkillOpt (arXiv:2605.23904) and SkillLens
(arXiv:2605.23899):
  - Rollout on train split with executor model (via HammerHarness)
  - Separate failure/success minibatch reflection with SkillLens meta-skill rubric
  - Bounded structured edits (add / replace / delete under an edit budget)
  - Rejected-edit buffer so the optimizer avoids repeating harmful updates
  - Held-out validation gate on dev split (with optional no-regression check)
  - Slow-update longitudinal consolidation when consecutive epochs stall
  - Portable best_skill.md export
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hammer.eval_runner import SuiteReport, TaskRunOutcome, run_eval_suite, shared_copilot_client
from hammer.evaluators import (
    CopilotSdkTextCaller, EvaluatorSpec, array_schema, complete_with_schema, extract_json_object, object_schema,
)
from hammer.provenance import append_cost_row, collect_run_metadata, config_digest, write_run_meta
from hammer.skills import LocalSkillProvider, SkillEntry, parse_frontmatter
from hammer.tasks import EvalTask


# Validated meta-skill rubric distilled from SkillLens (arXiv:2605.23899):
# concrete failure mechanisms, actionable specificity, and high-risk action blacklists.
SKILLLENS_META_SKILL = """\
Follow these three quality rules when proposing skill edits:
1. Failure-mechanism encoding: State the concrete failure trigger and why it fails, not vague advice like "be careful".
2. Actionable specificity: Give exact, executable rules, commands, formats, or verification steps the agent can follow immediately.
3. High-risk action blacklist: Explicitly forbid recurring anti-patterns observed in failed trajectories.
Keep every rule concise (1-2 sentences) and general across tasks in the domain rather than memorizing one task ID.
"""

LEARNED_START = "<!-- hammer-learned:start -->"
LEARNED_END = "<!-- hammer-learned:end -->"
_LEARNED_MARKER_PAIRS = (
    (LEARNED_START, LEARNED_END),
    ("<!-- agentopt-learned:start -->", "<!-- agentopt-learned:end -->"),
)


_EDIT_SCHEMA = object_schema(edits=array_schema(object_schema(
    op={"type": "string", "enum": ["add", "replace", "delete"]},
    target={"type": "string"},
    content={"type": "string"},
    rationale={"type": "string"},
)))


@dataclass(frozen=True)
class SkillEdit:
    """One bounded text-space edit to a SKILL.md document."""

    op: str  # "add" | "replace" | "delete"
    content: str = ""
    target: str = ""
    rationale: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillEdit":
        op = str(data.get("op") or "").strip().lower()
        if op not in ("add", "replace", "delete"):
            raise ValueError(f"Unsupported skill edit op: {op!r}")
        content = _strict_text(data, "content", required=op in ("add", "replace"))
        target = _strict_text(data, "target", required=op == "replace")
        if op == "delete" and not (target or content):
            raise ValueError("Skill edit op 'delete' needs a non-empty string 'target' (or 'content').")
        return cls(
            op=op,
            content=content,
            target=target,
            rationale=_strict_text(data, "rationale", required=False),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "content": self.content,
            "target": self.target,
            "rationale": self.rationale,
        }


def _strict_text(data: dict[str, Any], key: str, *, required: bool) -> str:
    """Return data[key] as stripped text; reject non-string values instead of stringifying them."""
    value = data.get(key)
    if value is None:
        if required:
            raise ValueError(f"Skill edit field {key!r} is required and must be a string.")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Skill edit field {key!r} must be a string, got {type(value).__name__}.")
    text = value.strip()
    if required and not text:
        raise ValueError(f"Skill edit field {key!r} must be a non-empty string.")
    return text


@dataclass
class RejectedEntry:
    epoch: int
    edits: list[SkillEdit]
    dev_before: float
    dev_after: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "edits": [e.to_dict() for e in self.edits],
            "dev_before": self.dev_before,
            "dev_after": self.dev_after,
            "reason": self.reason,
        }


def _split_learned_section(markdown: str) -> tuple[str, list[str], str]:
    """Extract (prefix_before_block, rule_lines, suffix_after_block) from a SKILL.md."""
    # Ignore markers inside fenced code blocks by locating markers on their own lines.
    lines = markdown.splitlines()
    in_fence = False
    start_idx = end_idx = -1
    expected_end = ""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if start_idx < 0:
            for start_marker, end_marker in _LEARNED_MARKER_PAIRS:
                if stripped == start_marker:
                    start_idx = i
                    expected_end = end_marker
                    break
        elif stripped == expected_end:
            end_idx = i
            break

    if start_idx >= 0 and end_idx > start_idx:
        prefix = "\n".join(lines[:start_idx]).rstrip()
        raw_rules = lines[start_idx + 1 : end_idx]
        rules = [_clean_bullet(r) for r in raw_rules if r.strip()]
        suffix = "\n".join(lines[end_idx + 1 :]).lstrip()
        return prefix, rules, suffix

    return markdown.rstrip(), [], ""


def _clean_bullet(line: str) -> str:
    return re.sub(r"^\s*[-*]\s+", "", line).strip()


def _render_skill(prefix: str, rules: list[str], suffix: str) -> str:
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    if rules:
        block = [LEARNED_START, *(f"- {r}" for r in rules), LEARNED_END]
        parts.append("\n".join(block))
    if suffix:
        parts.append(suffix)
    return "\n\n".join(parts).rstrip() + "\n"


def _apply_add(prefix: str, rules: list[str], suffix: str, edit: SkillEdit) -> tuple[str, list[str], str, bool]:
    rule = _clean_bullet(edit.content)
    if not rule or any(r.lower() == rule.lower() for r in rules) or rule.lower() in prefix.lower():
        return prefix, rules, suffix, False
    return prefix, [*rules, rule], suffix, True


def _apply_delete(prefix: str, rules: list[str], suffix: str, edit: SkillEdit) -> tuple[str, list[str], str, bool]:
    target = _clean_bullet(edit.target or edit.content)
    if not target:
        return prefix, rules, suffix, False
    new_rules = [r for r in rules if target.lower() not in r.lower()]
    if len(new_rules) < len(rules):
        return prefix, new_rules, suffix, True
    if target in prefix and "---" not in target:
        return prefix.replace(target, "", 1).rstrip(), rules, suffix, True
    if target in suffix:
        return prefix, rules, suffix.replace(target, "", 1).lstrip(), True
    return prefix, rules, suffix, False


def _replacement_conflicts(replacement: str, rules: list[str], skip_idx: int | None, other_text: list[str]) -> bool:
    needle = replacement.lower()
    if any(rule.lower() == needle for i, rule in enumerate(rules) if i != skip_idx):
        return True
    return any(needle in text.lower() for text in other_text)


def _apply_replace(prefix: str, rules: list[str], suffix: str, edit: SkillEdit) -> tuple[str, list[str], str, bool]:
    target = _clean_bullet(edit.target)
    replacement = _clean_bullet(edit.content)
    if not target or not replacement:
        return prefix, rules, suffix, False
    idx = next((i for i, rule in enumerate(rules) if target.lower() in rule.lower()), None)
    if idx is not None:
        if replacement == rules[idx] or _replacement_conflicts(replacement, rules, idx, [prefix, suffix]):
            return prefix, rules, suffix, False
        updated = list(rules)
        updated[idx] = replacement
        return prefix, updated, suffix, True

    in_prefix = edit.target in prefix and "---" not in edit.target
    body, other = (prefix, suffix) if in_prefix else (suffix, prefix)
    before, match, after = body.partition(edit.target)
    if not match or match == edit.content:
        return prefix, rules, suffix, False
    if _replacement_conflicts(replacement, rules, None, [before, after, other]):
        return prefix, rules, suffix, False
    if in_prefix:
        return before + edit.content + after, rules, suffix, True
    return prefix, rules, before + edit.content + after, True


_EDIT_HANDLERS = {
    "add": _apply_add,
    "delete": _apply_delete,
    "replace": _apply_replace,
}


def apply_edits(
    skill_markdown: str,
    edits: list[SkillEdit],
    *,
    budget: int = 4,
) -> tuple[str, list[SkillEdit]]:
    """Apply up to *budget* bounded edits while preserving frontmatter and avoiding duplicates."""
    meta, _ = parse_frontmatter(skill_markdown)
    prefix, rules, suffix = _split_learned_section(skill_markdown)
    applied: list[SkillEdit] = []

    for edit in edits:
        if len(applied) >= budget:
            break
        handler = _EDIT_HANDLERS.get(edit.op)
        if handler is None:
            continue
        prefix, rules, suffix, changed = handler(prefix, rules, suffix, edit)
        if changed:
            applied.append(edit)

    # Ensure YAML frontmatter remains untouched at top of file.
    updated = _render_skill(prefix, rules, suffix)
    if meta and not updated.startswith("---"):
        updated = skill_markdown
    return updated, applied


@dataclass
class EpochRecord:
    epoch: int
    mode: str  # "normal" | "slow_update"
    train_hard: float
    train_soft: float
    dev_before_hard: float
    dev_before_soft: float
    dev_after_hard: float
    dev_after_soft: float
    accepted: bool
    reason: str
    applied_edits: list[SkillEdit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "mode": self.mode,
            "train_hard": self.train_hard,
            "train_soft": self.train_soft,
            "dev_before_hard": self.dev_before_hard,
            "dev_before_soft": self.dev_before_soft,
            "dev_after_hard": self.dev_after_hard,
            "dev_after_soft": self.dev_after_soft,
            "accepted": self.accepted,
            "reason": self.reason,
            "applied_edits": [e.to_dict() for e in self.applied_edits],
        }


@dataclass
class OptimizationResult:
    best_skill: str
    baseline_dev_hard: float
    baseline_dev_soft: float
    best_dev_hard: float
    best_dev_soft: float
    test_report: SuiteReport | None = None
    history: list[EpochRecord] = field(default_factory=list)
    rejected: list[RejectedEntry] = field(default_factory=list)


def _passes_gate(
    before: SuiteReport,
    after: SuiteReport,
    *,
    no_regression: bool = False,
) -> tuple[bool, str]:
    if no_regression:
        before_by_id = {o.task_id: o.score.hard for o in before.outcomes}
        regressed = [
            o.task_id
            for o in after.outcomes
            if before_by_id.get(o.task_id, 0.0) >= 1.0 and o.score.hard < 1.0
        ]
        if regressed:
            return False, f"blocked by no-regression gate: regressed tasks {regressed}"

    if after.mean_hard > before.mean_hard:
        return True, f"dev mean_hard improved ({before.mean_hard:.4f} -> {after.mean_hard:.4f})"
    if after.mean_hard == before.mean_hard and after.mean_soft > before.mean_soft:
        return True, f"dev mean_soft improved at equal hard ({before.mean_soft:.4f} -> {after.mean_soft:.4f})"
    return (
        False,
        f"no dev gain (hard {before.mean_hard:.4f} -> {after.mean_hard:.4f}, "
        f"soft {before.mean_soft:.4f} -> {after.mean_soft:.4f})",
    )


def _summarize_outcomes(outcomes: list[TaskRunOutcome], limit: int = 6) -> list[dict[str, Any]]:
    rows = []
    for o in outcomes[:limit]:
        rows.append(
            {
                "task_id": o.task_id,
                "hard": o.score.hard,
                "soft": o.score.soft,
                "rationale": o.score.rationale[:300],
                "reply_excerpt": o.reply[:300],
                "skills_read": o.skills_read,
            }
        )
    return rows


def _build_reflection_prompt(
    current_skill: str,
    train_report: SuiteReport,
    rejected: list[RejectedEntry],
    *,
    edit_budget: int,
    preferences: str = "",
    slow_update: bool = False,
) -> str:
    failures = [o for o in train_report.outcomes if o.score.hard < 1.0]
    successes = [o for o in train_report.outcomes if o.score.hard >= 1.0]
    mode_note = (
        "This is a SLOW UPDATE consolidation pass after stalled epochs. "
        "Synthesize patterns across failures and rejected edits; consider replacing or pruning weak rules."
        if slow_update
        else "Analyze the failure minibatch while preserving behaviors that worked in the success minibatch."
    )
    pref_block = f"\nUser preferences / house rules:\n{preferences.strip()}\n" if preferences.strip() else ""
    rej_block = json.dumps([r.to_dict() for r in rejected[-6:]], indent=2) if rejected else "[]"

    return (
        "You are a SkillOpt text-space optimizer improving a reusable SKILL.md for a frozen coding agent.\n"
        f"{mode_note}\n\n"
        f"{SKILLLENS_META_SKILL}\n"
        f"{pref_block}\n"
        f"Current SKILL.md:\n```markdown\n{current_skill}\n```\n\n"
        f"Train summary: {train_report.passed}/{train_report.total} passed "
        f"(mean_hard={train_report.mean_hard:.4f}, mean_soft={train_report.mean_soft:.4f})\n\n"
        f"Failed train trajectories:\n{json.dumps(_summarize_outcomes(failures), indent=2)}\n\n"
        f"Succeeded train trajectories:\n{json.dumps(_summarize_outcomes(successes), indent=2)}\n\n"
        f"Previously rejected edits (do NOT repeat these):\n{rej_block}\n\n"
        f"Propose at most {edit_budget} bounded edits.\n"
        "Respond ONLY with a single valid JSON object:\n"
        '{"edits": [{"op": "add"|"replace"|"delete", "target": "<existing substring for replace/delete>", '
        '"content": "<concise actionable rule>", "rationale": "<failure mechanism addressed>"}]}\n'
    )


OPTIMIZER_SYSTEM = "You are a disciplined text-space skill optimizer. Output only valid JSON."
DEFAULT_PARSE_RETRIES = 2


def parse_edit_proposal(raw: str) -> list[SkillEdit]:
    """Parse an optimizer reply into SkillEdits; raises ValueError on malformed JSON or edits."""
    parsed = extract_json_object(raw)
    raw_edits = parsed.get("edits")
    if not isinstance(raw_edits, list):
        raise ValueError("'edits' must be a JSON array.")
    edits: list[SkillEdit] = []
    for entry in raw_edits:
        if not isinstance(entry, dict):
            raise ValueError(f"each edit must be a JSON object, got {type(entry).__name__}.")
        edits.append(SkillEdit.from_dict(entry))
    return edits


class _InvalidEditProposal(ValueError):
    """The optimizer returned a reply that failed parsing after all retries."""


async def _propose_edits(caller: Any, prompt: str, *, retries: int = DEFAULT_PARSE_RETRIES) -> list[SkillEdit]:
    """Ask the optimizer for edits, re-asking up to *retries* times when the reply is malformed."""
    current = prompt
    for attempt in range(retries + 1):
        raw = await complete_with_schema(caller, OPTIMIZER_SYSTEM, current, schema=_EDIT_SCHEMA)
        try:
            return parse_edit_proposal(raw)
        except ValueError as exc:
            if attempt >= retries:
                raise _InvalidEditProposal(str(exc)) from exc
            current = (
                f"{prompt}\n\nYour previous reply could not be parsed ({exc}). "
                'Reply with ONLY one JSON object of the form {"edits": [...]}, where every '
                "op/content/target/rationale value is a string."
            )
    raise AssertionError("unreachable")


async def optimize_skill(
    tasks: list[EvalTask],
    *,
    initial_skill: str = "",
    skill_name: str = "optimized-skill",
    executor_model: str = "auto",
    optimizer_model: str = "auto",
    judge_spec: EvaluatorSpec | None = None,
    judge_model: str | None = None,
    epochs: int = 3,
    edit_budget: int = 4,
    no_regression: bool = False,
    slow_update_patience: int = 2,
    preferences: str = "",
    use_skill_provider: bool = False,
    copilot_home: Path | None = None,
    account: str | None = None,
    out_dir: Path | None = None,
    client_factory: Callable[[Path], Any] | None = None,
    workers: int = 1,
    rollouts_k: int = 1,
    mcp_servers: dict[str, Any] | None = None,
    shell: str | None = None,
    turn_timeout_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    sandbox: str | None = None,
    sandbox_no_network: bool = False,
    sandbox_allow: tuple[str, ...] = (),
    observer: Any = None,
    parse_retries: int = DEFAULT_PARSE_RETRIES,
) -> OptimizationResult:
    """Run the closed-loop SkillOpt optimization over train/dev/(optional test) splits."""
    train_tasks = [t for t in tasks if t.split == "train"]
    dev_tasks = [t for t in tasks if t.split == "dev"]
    test_tasks = [t for t in tasks if t.split == "test"]
    if not train_tasks:
        # Auto-split if caller gave only dev tasks: first half train, second half dev.
        mid = max(1, len(tasks) // 2)
        train_tasks = tasks[:mid]
        dev_tasks = tasks[mid:] or tasks
    if not dev_tasks:
        dev_tasks = train_tasks

    base_skill = initial_skill.strip()
    if not base_skill:
        base_skill = f"---\nname: {skill_name}\ndescription: Learned operating skill\n---\n\n# {skill_name}\n"
    elif not base_skill.endswith("\n"):
        base_skill += "\n"

    shell_kw: dict[str, Any] = {
        **({"shell": shell} if shell else {}),
        **({"turn_timeout_s": turn_timeout_s} if turn_timeout_s is not None else {}),
        **({"heartbeat_interval_s": heartbeat_interval_s} if heartbeat_interval_s is not None else {}),
        **({"sandbox": sandbox} if sandbox is not None else {}),
        **({"sandbox_no_network": sandbox_no_network} if sandbox_no_network else {}),
        **({"sandbox_allow": tuple(sandbox_allow)} if sandbox_allow else {}),
        **({"observer": observer} if observer is not None else {}),
    }
    eval_totals: dict[str, Any] = {
        "phases": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "premium_cost": 0.0,
        "nano_aiu": 0.0,
    }

    async def _eval_skill(
        split_tasks: list[EvalTask], skill_md: str, *, shared_client: Any | None = None
    ) -> SuiteReport:
        if use_skill_provider:
            meta, _ = parse_frontmatter(skill_md)
            provider = LocalSkillProvider.from_entries(
                [
                    SkillEntry(
                        name=meta.get("name") or skill_name,
                        description=meta.get("description") or "Optimized skill",
                        markdown=skill_md,
                    )
                ]
            )
            rep = await run_eval_suite(
                split_tasks,
                model=executor_model,
                judge_spec=judge_spec,
                judge_model=judge_model,
                skill_provider=provider,
                copilot_home=copilot_home,
                account=account,
                client_factory=client_factory,
                shared_client=shared_client,
                workers=workers,
                rollouts_k=rollouts_k,
                mcp_servers=mcp_servers,
                **shell_kw,
            )
        else:
            rep = await run_eval_suite(
                split_tasks,
                model=executor_model,
                judge_spec=judge_spec,
                judge_model=judge_model,
                active_skill_markdown=skill_md,
                copilot_home=copilot_home,
                account=account,
                client_factory=client_factory,
                shared_client=shared_client,
                workers=workers,
                rollouts_k=rollouts_k,
                mcp_servers=mcp_servers,
                **shell_kw,
            )
        eval_totals["phases"] += 1
        eval_totals["input_tokens"] += rep.total_input_tokens
        eval_totals["output_tokens"] += rep.total_output_tokens
        eval_totals["cache_read_tokens"] += rep.cache_read_tokens
        eval_totals["premium_cost"] += rep.total_premium_cost
        eval_totals["nano_aiu"] += rep.total_nano_aiu
        return rep

    best_skill = base_skill
    history: list[EpochRecord] = []
    rejected: list[RejectedEntry] = []
    stalled = 0
    test_report: SuiteReport | None = None

    async with shared_copilot_client(copilot_home, enabled=client_factory is None) as shared:
        best_dev = await _eval_skill(dev_tasks, best_skill, shared_client=shared)
        baseline_dev_hard = best_dev.mean_hard
        baseline_dev_soft = best_dev.mean_soft

        async with CopilotSdkTextCaller(
            model=optimizer_model,
            copilot_home=copilot_home,
            account=account,
            client_factory=client_factory,
        ) as optimizer_caller:
            for epoch in range(1, epochs + 1):
                train_report = await _eval_skill(train_tasks, best_skill, shared_client=shared)
                if train_report.passed == train_report.total and train_report.mean_soft >= 1.0:
                    history.append(
                        EpochRecord(
                            epoch=epoch,
                            mode="normal",
                            train_hard=train_report.mean_hard,
                            train_soft=train_report.mean_soft,
                            dev_before_hard=best_dev.mean_hard,
                            dev_before_soft=best_dev.mean_soft,
                            dev_after_hard=best_dev.mean_hard,
                            dev_after_soft=best_dev.mean_soft,
                            accepted=False,
                            reason="train split already at 100%; stopping early",
                            applied_edits=[],
                        )
                    )
                    break

                is_slow = stalled >= slow_update_patience
                reflect_prompt = _build_reflection_prompt(
                    best_skill,
                    train_report,
                    rejected,
                    edit_budget=edit_budget,
                    preferences=preferences,
                    slow_update=is_slow,
                )
                try:
                    proposed = await _propose_edits(optimizer_caller, reflect_prompt, retries=parse_retries)
                except _InvalidEditProposal as exc:
                    stalled += 1
                    history.append(
                        EpochRecord(
                            epoch=epoch,
                            mode="slow_update" if is_slow else "normal",
                            train_hard=train_report.mean_hard,
                            train_soft=train_report.mean_soft,
                            dev_before_hard=best_dev.mean_hard,
                            dev_before_soft=best_dev.mean_soft,
                            dev_after_hard=best_dev.mean_hard,
                            dev_after_soft=best_dev.mean_soft,
                            accepted=False,
                            reason=f"optimizer returned invalid edit JSON: {exc}",
                            applied_edits=[],
                        )
                    )
                    continue

                candidate_skill, applied = apply_edits(best_skill, proposed, budget=edit_budget)
                if not applied:
                    stalled += 1
                    history.append(
                        EpochRecord(
                            epoch=epoch,
                            mode="slow_update" if is_slow else "normal",
                            train_hard=train_report.mean_hard,
                            train_soft=train_report.mean_soft,
                            dev_before_hard=best_dev.mean_hard,
                            dev_before_soft=best_dev.mean_soft,
                            dev_after_hard=best_dev.mean_hard,
                            dev_after_soft=best_dev.mean_soft,
                            accepted=False,
                            reason="no applicable edits proposed",
                            applied_edits=[],
                        )
                    )
                    continue

                cand_dev = await _eval_skill(dev_tasks, candidate_skill, shared_client=shared)
                accepted, reason = _passes_gate(best_dev, cand_dev, no_regression=no_regression)
                prev_dev_hard, prev_dev_soft = best_dev.mean_hard, best_dev.mean_soft

                if accepted:
                    best_skill = candidate_skill
                    best_dev = cand_dev
                    stalled = 0
                else:
                    stalled += 1
                    rejected.append(
                        RejectedEntry(
                            epoch=epoch,
                            edits=applied,
                            dev_before=prev_dev_hard,
                            dev_after=cand_dev.mean_hard,
                            reason=reason,
                        )
                    )

                history.append(
                    EpochRecord(
                        epoch=epoch,
                        mode="slow_update" if is_slow else "normal",
                        train_hard=train_report.mean_hard,
                        train_soft=train_report.mean_soft,
                        dev_before_hard=prev_dev_hard,
                        dev_before_soft=prev_dev_soft,
                        dev_after_hard=cand_dev.mean_hard,
                        dev_after_soft=cand_dev.mean_soft,
                        accepted=accepted,
                        reason=reason,
                        applied_edits=applied,
                    )
                )

        if test_tasks:
            test_report = await _eval_skill(test_tasks, best_skill, shared_client=shared)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "best_skill.md").write_text(best_skill, encoding="utf-8")
        summary = {
            "baseline_dev_hard": baseline_dev_hard,
            "baseline_dev_soft": baseline_dev_soft,
            "best_dev_hard": best_dev.mean_hard,
            "best_dev_soft": best_dev.mean_soft,
            "history": [h.to_dict() for h in history],
            "rejected": [r.to_dict() for r in rejected],
            "test_report": test_report.to_dict() if test_report is not None else None,
        }
        (out_dir / "history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        opt_config = {
            "skill_name": skill_name,
            "initial_skill_digest": config_digest(base_skill),
            "tasks_digest": config_digest([t.to_dict() for t in tasks]),
            "preferences_digest": config_digest(preferences) if preferences else None,
            "judge_digest": config_digest(judge_spec.to_dict()) if judge_spec is not None else None,
            "judge_model": judge_model,
            "executor_model": executor_model,
            "optimizer_model": optimizer_model,
            "epochs": epochs,
            "edit_budget": edit_budget,
            "rollouts_k": rollouts_k,
            "no_regression": no_regression,
            "slow_update_patience": slow_update_patience,
            "use_skill_provider": use_skill_provider,
            "mcp_servers": sorted((mcp_servers or {}).keys()),
            "shell": shell,
        }
        meta = collect_run_metadata(
            "optimize",
            executed_eval_phases=eval_totals["phases"],
            config_hash=config_digest(opt_config),
            **opt_config,
        )
        write_run_meta(out_dir / "meta.json", meta)
        append_cost_row(
            out_dir / "costs.csv",
            {
                "timestamp_utc": meta["timestamp_utc"],
                "kind": "optimize",
                "label": skill_name,
                "model": executor_model,
                "passed": best_dev.passed,
                "total": best_dev.total,
                "mean_hard": best_dev.mean_hard,
                "mean_soft": best_dev.mean_soft,
                "input_tokens": eval_totals["input_tokens"],
                "output_tokens": eval_totals["output_tokens"],
                "cache_read_tokens": eval_totals["cache_read_tokens"],
                "premium_cost": round(eval_totals["premium_cost"], 6),
                "nano_aiu": round(eval_totals["nano_aiu"], 2),
            },
        )

    return OptimizationResult(
        best_skill=best_skill,
        baseline_dev_hard=baseline_dev_hard,
        baseline_dev_soft=baseline_dev_soft,
        best_dev_hard=best_dev.mean_hard,
        best_dev_soft=best_dev.mean_soft,
        test_report=test_report,
        history=history,
        rejected=rejected,
    )
