"""Task suite evaluation runner over HammerHarness with SkillProvider and judges."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from hammer.auth import make_copilot_client
from hammer.bash import run_bash_sync
from hammer.config import RuntimeConfig, copilot_state_dir, default_account, make_session_dir
from hammer.evaluators import (
    CopilotJudge,
    CopilotSdkTextCaller,
    EvalScore,
    EvaluatorSpec,
    score_deterministic,
)
from hammer.harness import HammerHarness, Observer
from hammer.media import MediaError
from hammer.permissions import PermissionPolicy
from hammer.provenance import append_cost_row, collect_run_metadata, config_digest, write_run_meta
from hammer.sandbox import SandboxConfig, default_sandbox, validate_sandbox
from hammer.skills import LocalSkillProvider
from hammer.tasks import EvalTask


@contextlib.asynccontextmanager
async def shared_copilot_client(
    copilot_home: Path | None, *, enabled: bool = True
) -> AsyncIterator[Any | None]:
    """Start one CopilotClient for a batch of eval/bench/optimize rollouts and close it cleanly."""
    if not enabled:
        yield None
        return
    client = make_copilot_client(copilot_state_dir(copilot_home))
    await client.start()
    try:
        yield client
    finally:
        with contextlib.suppress(Exception):
            await client.stop()


@dataclass
class TaskRunOutcome:
    task_id: str
    split: str
    reply: str
    score: EvalScore
    meter: dict[str, Any]
    skills_read: list[str]
    session_dir: str
    errors: list[str] = field(default_factory=list)
    rollouts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "reply": self.reply,
            "score": self.score.to_dict(),
            "meter": self.meter,
            "skills_read": self.skills_read,
            "session_dir": self.session_dir,
            "errors": self.errors,
            "rollouts": self.rollouts,
        }


@dataclass
class SuiteReport:
    total: int
    passed: int
    mean_hard: float
    mean_soft: float
    total_input_tokens: int
    total_output_tokens: int
    outcomes: list[TaskRunOutcome]
    rollouts_k: int = 1
    # Token-efficiency inputs (default 0 keeps older constructors and JSON readers working).
    cache_read_tokens: int = 0
    total_turns: int = 0
    total_premium_cost: float = 0.0
    total_nano_aiu: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "mean_hard": self.mean_hard,
            "mean_soft": self.mean_soft,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_turns": self.total_turns,
            "total_premium_cost": self.total_premium_cost,
            "total_nano_aiu": self.total_nano_aiu,
            "rollouts_k": self.rollouts_k,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _collect_judge_images(
    task: EvalTask, workdir: Path, events: list[dict[str, Any]]
) -> tuple[list[Path], list[str]]:
    """Resolve optional visual artifacts to attach to CopilotJudge.score.

    Returns ``(resolved_paths, missing_explicit_paths)``. Explicitly configured
    ``task.metadata["judge_images"]`` that are absent are reported in the second list
    so visual evals fail closed instead of silently grading text-only.
    """
    meta = task.metadata if isinstance(task.metadata, dict) else {}
    seen: set[Path] = set()
    resolved: list[Path] = []
    missing_explicit: list[str] = []

    def _resolve(raw: str) -> Path:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = workdir / p
        return p.resolve()

    for item in meta.get("judge_images") or []:
        if not isinstance(item, str) or not item.strip():
            continue
        p = _resolve(item.strip())
        if not p.is_file():
            missing_explicit.append(item.strip())
            continue
        if p not in seen:
            seen.add(p)
            resolved.append(p)

    if meta.get("judge_attach_viewed_images"):
        for ev in events:
            if ev.get("kind") == "tool_call" and ev.get("tool") == "view_media" and ev.get("success") and ev.get("path"):
                p = _resolve(str(ev["path"]))
                if p.is_file() and p not in seen:
                    seen.add(p)
                    resolved.append(p)
    return resolved, missing_explicit


async def _run_single_rollout(
    task: EvalTask,
    *,
    model: str,
    judge: CopilotJudge | None,
    skill_provider: LocalSkillProvider | None,
    active_skill_markdown: str | None,
    copilot_home: Path | None,
    isolated_workdir: bool,
    base_workdir: Path | None,
    observer: Observer | None,
    client_factory: Callable[[Path], Any] | None,
    shared_client: Any | None = None,
    mcp_servers: dict[str, Any] | None,
    enable_view_media: bool = False,
    mcp_mode: str = "cli",
    mcp_config_path: Path | None = None,
    max_turns: int | None = None,
    max_tokens: int | None = None,
    shell: str | None = None,
    account: str | None = None,
    turn_timeout_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    max_inline_images: int | None = None,
    sandbox: str | None = None,
    sandbox_no_network: bool = False,
    sandbox_allow: tuple[str, ...] = (),
) -> TaskRunOutcome:
    """Run one task once (one rollout) and score the resulting trajectory."""
    if skill_provider is not None:
        skill_provider.reset_read_log()

    if isolated_workdir:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"hammer-eval-{task.id}-")
        workdir = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        workdir = (base_workdir or Path.cwd()).resolve()

    try:
        effective_copilot_home = copilot_state_dir(copilot_home)
        sandbox_cfg = SandboxConfig(
            mode=sandbox if sandbox is not None else default_sandbox(),
            no_network=sandbox_no_network,
            allow_paths=tuple(Path(p) for p in sandbox_allow),
        )
        if task.setup_cmd:
            setup_res = await asyncio.to_thread(
                run_bash_sync,
                task.setup_cmd,
                workdir=workdir,
                timeout_s=task.timeout_s or 120,
                shell=shell,
                sandbox=sandbox_cfg,
                copilot_home=effective_copilot_home,
            )
            if setup_res.exit_code != 0:
                return TaskRunOutcome(
                    task_id=task.id,
                    split=task.split,
                    reply="",
                    score=EvalScore(0.0, 0.0, f"setup_cmd failed (exit={setup_res.exit_code})"),
                    meter={},
                    skills_read=[],
                    session_dir="",
                    errors=[setup_res.llm_output],
                )

        session_dir = make_session_dir(workdir)
        cfg = RuntimeConfig(
            model=model,
            workdir=workdir,
            bash_timeout_s=task.timeout_s or 120,
            permission_mode="auto",
            copilot_home=copilot_home,
            account=account,
            mcp_servers=mcp_servers,
            mcp_mode=mcp_mode,
            mcp_config_path=mcp_config_path,
            enable_view_media=enable_view_media,
            max_turns=max_turns,
            max_tokens=max_tokens,
            **({"shell": shell} if shell else {}),
            **({"turn_timeout_s": turn_timeout_s} if turn_timeout_s is not None else {}),
            **({"heartbeat_interval_s": heartbeat_interval_s} if heartbeat_interval_s is not None else {}),
            **({"max_inline_images": max_inline_images} if max_inline_images is not None else {}),
            sandbox=sandbox_cfg.mode,
            sandbox_no_network=sandbox_cfg.no_network,
            sandbox_allow=tuple(str(p) for p in sandbox_cfg.allow_paths),
        )
        async with HammerHarness(
            cfg,
            session_dir=session_dir,
            observer=observer,
            permission_policy=PermissionPolicy(mode="auto"),
            skill_provider=skill_provider,
            active_skill_markdown=active_skill_markdown,
            client_factory=client_factory,
            client=shared_client,
            sandbox_config=sandbox_cfg,
        ) as harness:
            res = await harness.run(task.prompt)
            events = harness.trajectory.read_all()

        used_skills = skill_provider.skills_read() if skill_provider is not None else []
        det_score = await asyncio.to_thread(
            score_deterministic,
            task,
            reply=res.reply,
            workdir=workdir,
            trajectory_events=events,
            skills_read=used_skills,
            sandbox=sandbox_cfg,
            copilot_home=effective_copilot_home,
        )

        judge_images, missing_judge_images = _collect_judge_images(task, workdir, events) if judge is not None else ([], [])
        if judge is not None and missing_judge_images:
            j_score = EvalScore(
                0.0,
                0.0,
                f"missing required judge_images: {', '.join(missing_judge_images)}",
                details={"missing_judge_images": missing_judge_images},
            )
            if det_score is None:
                score = j_score
            else:
                score = EvalScore(
                    hard=0.0,
                    soft=round(0.5 * det_score.soft, 4),
                    rationale=f"verifier: {det_score.rationale} | judge: {j_score.rationale}",
                    details={"deterministic": det_score.to_dict(), "judge": j_score.to_dict()},
                )
        elif judge is not None:
            try:
                j_score = await judge.score(
                    task.prompt, res.reply, tags=task.tags, images=judge_images or None, workdir=workdir
                )
            except (MediaError, OSError) as exc:
                j_score = EvalScore(
                    0.0,
                    0.0,
                    f"invalid judge_images: {exc}",
                    details={"media_error": str(exc)},
                )
            if det_score is None:
                score = j_score
            else:
                score = EvalScore(
                    hard=1.0 if (det_score.hard >= 1.0 and j_score.hard >= 1.0) else 0.0,
                    soft=round(0.5 * det_score.soft + 0.5 * j_score.soft, 4),
                    rationale=f"verifier: {det_score.rationale} | judge: {j_score.rationale}",
                    observations=j_score.observations,
                    details={"deterministic": det_score.to_dict(), "judge": j_score.to_dict()},
                )
        elif det_score is not None:
            score = det_score
        else:
            score = EvalScore(1.0 if not res.errors and res.reply.strip() else 0.0, 0.0, "no verifier or judge")

        return TaskRunOutcome(
            task_id=task.id,
            split=task.split,
            reply=res.reply,
            score=score,
            meter=res.meter,
            skills_read=used_skills,
            session_dir=str(res.session_dir),
            errors=res.errors,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def aggregate_rollouts(rollouts: list[TaskRunOutcome]) -> TaskRunOutcome:
    """Average hard/soft scores across k rollouts of the same task.

    A single rollout is returned unchanged so k=1 stays fully backwards compatible.
    Token meters are summed so cost accounting reflects every rollout.
    """
    if not rollouts:
        raise ValueError("aggregate_rollouts requires at least one rollout")
    if len(rollouts) == 1:
        return rollouts[0]
    k = len(rollouts)
    first = rollouts[0]
    hard = round(sum(r.score.hard for r in rollouts) / k, 4)
    soft = round(sum(r.score.soft for r in rollouts) / k, 4)
    meter: dict[str, Any] = {}
    for r in rollouts:
        for key, val in r.meter.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                meter[key] = meter.get(key, 0) + val
    skills: list[str] = []
    for r in rollouts:
        for name in r.skills_read:
            if name not in skills:
                skills.append(name)
    errors = [e for r in rollouts for e in r.errors]
    passes = sum(1 for r in rollouts if r.score.hard >= 1.0)
    score = EvalScore(
        hard=hard,
        soft=soft,
        rationale=f"{passes}/{k} rollouts passed; first: {first.score.rationale}",
        observations=first.score.observations,
        details={"rollouts": [r.score.to_dict() for r in rollouts]},
    )
    return TaskRunOutcome(
        task_id=first.task_id,
        split=first.split,
        reply=first.reply,
        score=score,
        meter=meter,
        skills_read=skills,
        session_dir=first.session_dir,
        errors=errors,
        rollouts=k,
    )


def _clone_provider(provider: LocalSkillProvider | None) -> LocalSkillProvider | None:
    """Give each concurrent rollout its own read log so skill attribution stays accurate."""
    if provider is None:
        return None
    return LocalSkillProvider.from_entries(list(provider.skills.values()))


async def run_eval_suite(
    tasks: list[EvalTask],
    *,
    model: str = "auto",
    judge_spec: EvaluatorSpec | None = None,
    judge_model: str | None = None,
    skill_provider: LocalSkillProvider | None = None,
    active_skill_markdown: str | None = None,
    copilot_home: Path | None = None,
    isolated_workdir: bool = True,
    base_workdir: Path | None = None,
    observer: Observer | None = None,
    client_factory: Callable[[Path], Any] | None = None,
    workers: int = 1,
    rollouts_k: int = 1,
    mcp_servers: dict[str, Any] | None = None,
    enable_view_media: bool = False,
    shell: str | None = None,
    account: str | None = None,
    mcp_mode: str = "cli",
    mcp_config_path: Path | None = None,
    max_turns: int | None = None,
    max_tokens: int | None = None,
    turn_timeout_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    max_inline_images: int | None = None,
    sandbox: str | None = None,
    sandbox_no_network: bool = False,
    sandbox_allow: tuple[str, ...] = (),
    shared_client: Any | None = None,
) -> SuiteReport:
    """Execute a suite of EvalTasks on HammerHarness and score every trajectory.

    ``workers`` bounds how many rollouts run concurrently (asyncio.Semaphore) and
    ``rollouts_k`` repeats every task k times, averaging hard/soft scores. With the
    defaults (1, 1) execution is strictly sequential, matching earlier behavior.
    """
    account = account or default_account()
    workers = max(1, int(workers))
    rollouts_k = max(1, int(rollouts_k))
    effective_sandbox = sandbox if sandbox is not None else default_sandbox()
    if effective_sandbox != "off":
        validate_sandbox(
            SandboxConfig(
                mode=effective_sandbox,
                no_network=sandbox_no_network,
                allow_paths=tuple(Path(p) for p in sandbox_allow),
            )
        )
    judge_caller: CopilotSdkTextCaller | None = None
    judge: CopilotJudge | None = None

    async with shared_copilot_client(
        copilot_home, enabled=shared_client is None and client_factory is None and bool(tasks)
    ) as own_client:
        active_client = shared_client if shared_client is not None else own_client
        try:
            if judge_spec is not None:
                judge_caller = CopilotSdkTextCaller(
                    model=judge_model or judge_spec.model or model,
                    copilot_home=copilot_home,
                    account=account,
                    client_factory=client_factory,
                )
                await judge_caller.start()
                judge = CopilotJudge(judge_spec, judge_caller)

            if not isolated_workdir and workers > 1:
                # Concurrent rollouts in one shared directory would trample each other's files.
                workers = 1

            semaphore = asyncio.Semaphore(workers)

            async def _one(task: EvalTask) -> TaskRunOutcome:
                async with semaphore:
                    return await _run_single_rollout(
                        task,
                        model=model,
                        judge=judge,
                        skill_provider=skill_provider if workers == 1 else _clone_provider(skill_provider),
                        active_skill_markdown=active_skill_markdown,
                        copilot_home=copilot_home,
                        account=account,
                        isolated_workdir=isolated_workdir,
                        base_workdir=base_workdir,
                        observer=observer,
                        client_factory=client_factory,
                        shared_client=active_client,
                        mcp_servers=mcp_servers,
                        enable_view_media=enable_view_media,
                        shell=shell,
                        mcp_mode=mcp_mode,
                        mcp_config_path=mcp_config_path,
                        max_turns=max_turns,
                        max_tokens=max_tokens,
                        turn_timeout_s=turn_timeout_s,
                        heartbeat_interval_s=heartbeat_interval_s,
                        max_inline_images=max_inline_images,
                        sandbox=sandbox,
                        sandbox_no_network=sandbox_no_network,
                        sandbox_allow=sandbox_allow,
                    )

            if workers == 1:
                per_task = []
                for task in tasks:
                    per_task.append([await _one(task) for _ in range(rollouts_k)])
            else:
                flat = await asyncio.gather(*(_one(task) for task in tasks for _ in range(rollouts_k)))
                per_task = [list(flat[i * rollouts_k : (i + 1) * rollouts_k]) for i in range(len(tasks))]
        finally:
            if judge_caller is not None:
                await judge_caller.close()

    outcomes = [aggregate_rollouts(group) for group in per_task]
    total = len(outcomes)
    passed = sum(1 for o in outcomes if o.score.hard >= 1.0)
    mean_hard = round(sum(o.score.hard for o in outcomes) / total, 4) if total else 0.0
    mean_soft = round(sum(o.score.soft for o in outcomes) / total, 4) if total else 0.0
    total_in = sum(int(o.meter.get("input_tokens") or 0) for o in outcomes)
    total_out = sum(int(o.meter.get("output_tokens") or 0) for o in outcomes)
    cache_read = sum(int(o.meter.get("cache_read_tokens") or 0) for o in outcomes)
    total_turns = sum(int(o.meter.get("turns") or 0) for o in outcomes)
    return SuiteReport(
        total=total,
        passed=passed,
        mean_hard=mean_hard,
        mean_soft=mean_soft,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        outcomes=outcomes,
        rollouts_k=rollouts_k,
        cache_read_tokens=cache_read,
        total_turns=total_turns,
        total_premium_cost=sum((o.meter.get("premium_cost", 0.0) for o in outcomes), 0.0),
        total_nano_aiu=sum((o.meter.get("total_nano_aiu", 0.0) for o in outcomes), 0.0),
    )


def write_suite_report(
    report: SuiteReport,
    path: Path,
    *,
    model: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = collect_run_metadata(
        "eval",
        report_file=path.name,
        model=model,
        rollouts_k=report.rollouts_k,
        total_tasks=report.total,
        passed=report.passed,
        config_hash=config_digest(config) if config is not None else None,
    )
    write_run_meta(path.with_suffix(".meta.json"), meta)
    append_cost_row(
        path.parent / "costs.csv",
        {
            "timestamp_utc": meta["timestamp_utc"],
            "kind": "eval",
            "label": path.stem,
            "model": model or "",
            "passed": report.passed,
            "total": report.total,
            "mean_hard": report.mean_hard,
            "mean_soft": report.mean_soft,
            "input_tokens": report.total_input_tokens,
            "output_tokens": report.total_output_tokens,
            "cache_read_tokens": report.cache_read_tokens,
            "premium_cost": round(report.total_premium_cost, 6),
            "nano_aiu": round(report.total_nano_aiu, 2),
        },
    )
