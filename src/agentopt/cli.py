"""CLI entrypoint for agentopt-sdk."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from agentopt import __version__
from agentopt.auth import get_auth_status, list_models, login_copilot, logout_copilot
from agentopt.config import (
    RuntimeConfig,
    copilot_state_dir,
    find_latest_session,
    make_session_dir,
    resolve_session_dir,
)
from agentopt.eval_runner import run_eval_suite, write_suite_report
from agentopt.evalopt import evolve_evaluator, load_preference_pairs
from agentopt.evaluators import CopilotSdkTextCaller, EvaluatorSpec
from agentopt.harness import AgentOptHarness
from agentopt.permissions import PermissionPolicy
from agentopt.skillopt import optimize_skill
from agentopt.skills import LocalSkillProvider
from agentopt.sleep import (
    adopt_staged_proposal,
    digests_to_tasks,
    find_latest_staged_proposal,
    harvest_sessions,
    stage_skill_proposal,
)
from agentopt.tasks import load_task_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentopt",
        description="Minimal Freehand-style coding agent harness built natively on the GitHub Copilot SDK.",
    )
    parser.add_argument("--version", action="version", version=f"agentopt {__version__}")
    parser.add_argument("-p", "--prompt", help="Run one task headlessly and print the final reply on stdout.")
    parser.add_argument("-c", "--continue", dest="continue_last", action="store_true", help="Resume last session in cwd.")
    parser.add_argument("--resume", metavar="SESSION_ID", help="Resume a specific session by ID or prefix.")
    parser.add_argument("--model", help="Copilot model ID (default: AGENTOPT_MODEL or 'auto').")
    parser.add_argument("--effort", choices=["low", "medium", "high"], help="Optional reasoning effort.")
    parser.add_argument(
        "--permissions",
        choices=["interactive", "auto", "deny"],
        default=None,
        help="Tool permission policy (default: interactive in REPL, auto with -p).",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Default bash command timeout in seconds (default: 120).")
    parser.add_argument("--skills", action="append", type=Path, default=[], help="Skill directory or SKILL.md path (repeatable).")
    parser.add_argument("--skill-file", type=Path, help="Pin a single SKILL.md directly into the session prompt.")
    parser.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result for headless -p runs.")

    sub = parser.add_subparsers(dest="subcommand")

    p_login = sub.add_parser("login", help="Sign in to GitHub Copilot using device-code OAuth.")
    p_login.add_argument("--allow-plaintext", action="store_true", help="Consent in advance to storing the sign-in file.")
    p_login.add_argument("--no-browser", action="store_true", help="Print the verification URL without opening a browser.")
    p_login.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_logout = sub.add_parser("logout", help="Sign out of the local Copilot SDK state directory.")
    p_logout.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_models = sub.add_parser("models", help="List models available on your GitHub Copilot subscription.")
    p_models.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_check = sub.add_parser("check", help="Run a live end-to-end check (auth, models, bash tool, meter).")
    p_check.add_argument("--model", default="auto", help="Model ID to test (default: auto).")
    p_check.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_eval = sub.add_parser("eval", help="Run a task suite on AgentOptHarness and score every trajectory.")
    p_eval.add_argument("--suite", required=True, type=Path, help="Path to tasks.jsonl or tasks.json.")
    p_eval.add_argument("--split", choices=["train", "dev", "test"], help="Filter tasks to one split.")
    p_eval.add_argument("--skills", action="append", type=Path, default=[], help="Skill directory or SKILL.md path (repeatable).")
    p_eval.add_argument("--skill-file", type=Path, help="Pin a single SKILL.md into every task prompt.")
    p_eval.add_argument("--judge", type=Path, help="Path to an EvalOpt EvaluatorSpec JSON file.")
    p_eval.add_argument("--model", default="auto", help="Executor model ID (default: auto).")
    p_eval.add_argument("--judge-model", help="Optional judge model ID override.")
    p_eval.add_argument("--no-isolate", action="store_true", help="Run tasks in cwd instead of fresh temp directories.")
    p_eval.add_argument("--out", type=Path, help="Write JSON report to this path.")
    p_eval.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_evalopt = sub.add_parser("evalopt", help="Evolve an EvaluatorSpec from pairwise human preferences.")
    p_evalopt.add_argument("--seed", required=True, type=Path, help="Seed EvaluatorSpec JSON file.")
    p_evalopt.add_argument("--pairs", required=True, type=Path, help="Pairwise preferences JSONL file.")
    p_evalopt.add_argument("--out", required=True, type=Path, help="Output directory for final.json and state.json.")
    p_evalopt.add_argument("--model", default="auto", help="Model ID for judging and proposing revisions (default: auto).")
    p_evalopt.add_argument("--steps", type=int, default=4, help="Maximum evolution steps (default: 4).")
    p_evalopt.add_argument("--max-stage", type=int, default=2, help="Max staged attempts per direction (default: 2).")
    p_evalopt.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_opt = sub.add_parser("optimize", help="Run closed-loop SkillOpt optimization to produce a gated best_skill.md.")
    p_opt.add_argument("--suite", required=True, type=Path, help="Task suite JSONL/JSON with train/dev/(optional test) splits.")
    p_opt.add_argument("--skill", type=Path, help="Initial SKILL.md to optimize (optional; starts from empty template).")
    p_opt.add_argument("--skill-name", default="optimized-skill", help="Skill name if --skill is omitted.")
    p_opt.add_argument("--out", required=True, type=Path, help="Output directory for best_skill.md and history.json.")
    p_opt.add_argument("--executor", default="auto", help="Frozen executor model ID (default: auto).")
    p_opt.add_argument("--optimizer", default="auto", help="Optimizer/reflection model ID (default: auto).")
    p_opt.add_argument("--judge", type=Path, help="Optional EvalOpt EvaluatorSpec JSON for open-ended scoring.")
    p_opt.add_argument("--judge-model", help="Optional judge model ID override.")
    p_opt.add_argument("--epochs", type=int, default=3, help="Number of optimization epochs (default: 3).")
    p_opt.add_argument("--edit-budget", type=int, default=4, help="Max bounded edits per epoch (default: 4).")
    p_opt.add_argument("--no-regression", action="store_true", help="Reject edits that regress any passing dev task.")
    p_opt.add_argument("--via-provider", action="store_true", help="Serve candidate skill via SDK SkillProvider instead of pinned prompt.")
    p_opt.add_argument("--preferences", default="", help="Optional house rules / user preferences for reflection.")
    p_opt.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_sleep = sub.add_parser("sleep", help="Harvest recent local sessions, optimize a skill, and stage a proposal.")
    p_sleep.add_argument("--project", type=Path, default=Path.cwd(), help="Filter harvested sessions to this project path.")
    p_sleep.add_argument("--all-projects", action="store_true", help="Harvest across all local sessions.")
    p_sleep.add_argument("--skill", type=Path, required=True, help="Target SKILL.md path to stage updates for.")
    p_sleep.add_argument("--max-sessions", type=int, default=20, help="Maximum recent sessions to harvest (default: 20).")
    p_sleep.add_argument("--executor", default="auto", help="Executor model ID (default: auto).")
    p_sleep.add_argument("--optimizer", default="auto", help="Optimizer model ID (default: auto).")
    p_sleep.add_argument("--judge", type=Path, help="Optional EvalOpt EvaluatorSpec JSON for scoring harvested tasks.")
    p_sleep.add_argument("--epochs", type=int, default=2, help="Optimization epochs (default: 2).")
    p_sleep.add_argument("--edit-budget", type=int, default=4, help="Max bounded edits per epoch (default: 4).")
    p_sleep.add_argument("--preferences", default="", help="Optional house rules for reflection.")
    p_sleep.add_argument("--dry-run", action="store_true", help="Harvest and print mined tasks without running optimization.")
    p_sleep.add_argument("--export-tasks", type=Path, help="Write harvested tasks to a reviewable JSONL file.")
    p_sleep.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_adopt = sub.add_parser("adopt", help="Apply a staged skill proposal to its target SKILL.md (with .bak backup).")
    p_adopt.add_argument("--staged", type=Path, help="Proposal directory (default: latest under ~/.agentopt/staged/).")

    return parser


def _make_observer(err_console: Console, *, stream_text_to: Console | None) -> Any:
    def observe(kind: str, data: dict[str, Any]) -> None:
        if kind == "text_delta" and stream_text_to is not None:
            stream_text_to.print(data["delta"], end="", markup=False, highlight=False)
        elif kind == "tool_start":
            desc = data.get("description") or data.get("command", "")
            err_console.print(f"[cyan]$ {desc}[/cyan] [dim](timeout {data.get('timeout_s')}s)[/dim]")
        elif kind == "tool_done":
            rc = data.get("exit_code")
            status = "timeout" if data.get("timed_out") else f"exit {rc}"
            err_console.print(f"[dim]  -> {status} ({data.get('elapsed_s', 0):.2f}s)[/dim]")
        elif kind == "transcript_edit":
            if data.get("valid"):
                err_console.print(
                    f"[yellow][transcript][/yellow] adopted edit "
                    f"({data['items_before']} -> {data['items_after']} items)"
                )
            else:
                err_console.print(f"[red][transcript][/red] invalid edit ignored: {data.get('error')}")
        elif kind == "transcript_rollback":
            err_console.print(f"[red][transcript][/red] rolled back edit: {data.get('error')}")
        elif kind == "error":
            err_console.print(f"[red][error][/red] {data.get('message')}")

    return observe


async def _cmd_login(args: argparse.Namespace) -> int:
    state_dir = copilot_state_dir(args.copilot_home)
    allow = args.allow_plaintext
    if not allow:
        if not sys.stdin.isatty():
            print(
                f"Pass --allow-plaintext when running non-interactively so sign-in can be stored under {state_dir}.",
                file=sys.stderr,
            )
            return 2
        print(
            f"agentopt runs the Copilot SDK runtime in isolated mode (keychain off), so your GitHub sign-in "
            f"is stored in a file under {state_dir}."
        )
        ans = input("Keep the sign-in in that file? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("Cancelled. Nothing was saved.")
            return 1
        allow = True

    def show_code(url: str, code: str) -> None:
        print(f"Open {url} and enter code: {code}", flush=True)

    status = await login_copilot(
        state_dir=state_dir,
        allow_plaintext=allow,
        open_browser=not args.no_browser,
        on_device_code=show_code,
    )
    print(f"Signed in with GitHub Copilot as {status.login}.")
    return 0


async def _cmd_logout(args: argparse.Namespace) -> int:
    await logout_copilot(copilot_state_dir(args.copilot_home))
    print("Signed out of GitHub Copilot.")
    return 0


async def _cmd_models(args: argparse.Namespace) -> int:
    models = await list_models(copilot_state_dir(args.copilot_home))
    for m in models:
        tag = " [reasoning_effort]" if m.supports_reasoning_effort else ""
        print(f"{m.id:32s} {m.name}{tag}")
    return 0


async def _cmd_check(args: argparse.Namespace) -> int:
    state_dir = copilot_state_dir(args.copilot_home)
    console = Console()
    console.print(f"agentopt {__version__} check (state: {state_dir})")

    status = await get_auth_status(state_dir)
    if not status.authenticated:
        console.print("[red]✗ auth:[/red] not signed in. Run `agentopt login` (or set AGENTOPT_COPILOT_HOME).")
        return 1
    console.print(f"[green]✓ auth:[/green] signed in as {status.login}")

    models = await list_models(state_dir)
    sample = ", ".join(m.id for m in models[:6])
    console.print(f"[green]✓ models:[/green] {len(models)} listed ({sample})")

    cfg = RuntimeConfig(
        model=args.model,
        workdir=Path.cwd(),
        permission_mode="auto",
        copilot_home=state_dir,
    )
    async with AgentOptHarness(cfg, observer=_make_observer(Console(stderr=True), stream_text_to=None)) as harness:
        res = await harness.run(
            "Use the bash tool to run `echo agentopt-check-ok` and then reply with only `agentopt-check-ok`."
        )

    ok_tool = res.meter.get("tool_calls", 0) >= 1
    ok_reply = "agentopt-check-ok" in res.reply
    ok_tokens = res.meter.get("input_tokens", 0) > 0
    console.print(f"[{'green' if ok_tool else 'red'}]{'✓' if ok_tool else '✗'} bash tool:[/] calls={res.meter.get('tool_calls', 0)}")
    console.print(f"[{'green' if ok_reply else 'red'}]{'✓' if ok_reply else '✗'} reply:[/] {res.reply.strip()!r}")
    console.print(
        f"[{'green' if ok_tokens else 'red'}]{'✓' if ok_tokens else '✗'} meter:[/] "
        f"turns={res.meter.get('turns')} in={res.meter.get('input_tokens')} out={res.meter.get('output_tokens')} "
        f"model={res.meter.get('last_model')}"
    )
    console.print(f"[dim]session: {res.session_dir}[/dim]")
    return 0 if (ok_tool and ok_reply and ok_tokens and not res.errors) else 1


def _select_session(args: argparse.Namespace, cwd: Path) -> Path:
    if args.resume:
        return resolve_session_dir(args.resume)
    if args.continue_last:
        found = find_latest_session(cwd)
        if found is None:
            raise FileNotFoundError(f"No previous session found for {cwd}")
        return found
    return make_session_dir(cwd)


def _load_skills_from_args(args: argparse.Namespace) -> tuple[LocalSkillProvider | None, str | None]:
    skill_paths = list(getattr(args, "skills", None) or [])
    provider = LocalSkillProvider.from_paths(skill_paths) if skill_paths else None
    skill_file = getattr(args, "skill_file", None)
    active_md = skill_file.read_text(encoding="utf-8") if skill_file is not None else None
    return provider, active_md


async def _cmd_eval(args: argparse.Namespace) -> int:
    tasks = load_task_suite(args.suite, split=args.split)
    provider, active_md = _load_skills_from_args(args)
    judge_spec = EvaluatorSpec.load(args.judge) if args.judge is not None else None
    err = Console(stderr=True)
    out = Console()

    report = await run_eval_suite(
        tasks,
        model=args.model,
        judge_spec=judge_spec,
        judge_model=args.judge_model,
        skill_provider=provider,
        active_skill_markdown=active_md,
        copilot_home=args.copilot_home,
        isolated_workdir=not args.no_isolate,
        observer=_make_observer(err, stream_text_to=None),
    )

    table = Table(title=f"agentopt eval ({report.passed}/{report.total} passed)")
    table.add_column("Task")
    table.add_column("Split")
    table.add_column("Hard", justify="right")
    table.add_column("Soft", justify="right")
    table.add_column("Skills")
    table.add_column("Rationale")
    for o in report.outcomes:
        table.add_row(
            o.task_id,
            o.split,
            f"{o.score.hard:.2f}",
            f"{o.score.soft:.2f}",
            ", ".join(o.skills_read) or "-",
            o.score.rationale[:80],
        )
    out.print(table)
    out.print(
        f"mean_hard={report.mean_hard:.4f}  mean_soft={report.mean_soft:.4f}  "
        f"tokens_in={report.total_input_tokens:,}  tokens_out={report.total_output_tokens:,}"
    )
    if args.out is not None:
        write_suite_report(report, args.out)
        out.print(f"Wrote report to {args.out}")
    return 0 if report.passed == report.total else 1


async def _cmd_evalopt(args: argparse.Namespace) -> int:
    seed = EvaluatorSpec.load(args.seed)
    pairs = load_preference_pairs(args.pairs)
    out = Console()
    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home) as caller:
        res = await evolve_evaluator(
            seed,
            pairs,
            caller,
            steps=args.steps,
            max_stage_per_direction=args.max_stage,
            out_dir=args.out,
        )
    out.print(
        f"EvalOpt complete: confirm accuracy {res.baseline_confirm_accuracy:.4f} -> {res.best_confirm_accuracy:.4f} "
        f"({len(res.history)} steps)"
    )
    out.print(f"Saved best evaluator spec to {args.out / 'final.json'}")
    return 0


async def _cmd_optimize(args: argparse.Namespace) -> int:
    tasks = load_task_suite(args.suite)
    initial_md = args.skill.read_text(encoding="utf-8") if args.skill is not None else ""
    judge_spec = EvaluatorSpec.load(args.judge) if args.judge is not None else None
    out = Console()

    res = await optimize_skill(
        tasks,
        initial_skill=initial_md,
        skill_name=args.skill_name,
        executor_model=args.executor,
        optimizer_model=args.optimizer,
        judge_spec=judge_spec,
        judge_model=args.judge_model,
        epochs=args.epochs,
        edit_budget=args.edit_budget,
        no_regression=args.no_regression,
        preferences=args.preferences,
        use_skill_provider=args.via_provider,
        copilot_home=args.copilot_home,
        out_dir=args.out,
    )

    table = Table(title="agentopt optimize")
    table.add_column("Epoch", justify="right")
    table.add_column("Mode")
    table.add_column("Train", justify="right")
    table.add_column("Dev Before", justify="right")
    table.add_column("Dev After", justify="right")
    table.add_column("Gate")
    table.add_column("Reason")
    for h in res.history:
        table.add_row(
            str(h.epoch),
            h.mode,
            f"{h.train_hard:.3f}",
            f"{h.dev_before_hard:.3f}",
            f"{h.dev_after_hard:.3f}",
            "[green]ACCEPT[/green]" if h.accepted else "[yellow]REJECT[/yellow]",
            h.reason[:70],
        )
    out.print(table)
    out.print(
        f"Dev hard: {res.baseline_dev_hard:.4f} -> {res.best_dev_hard:.4f} | "
        f"soft: {res.baseline_dev_soft:.4f} -> {res.best_dev_soft:.4f}"
    )
    if res.test_report is not None:
        out.print(
            f"Held-out test: {res.test_report.passed}/{res.test_report.total} "
            f"(mean_hard={res.test_report.mean_hard:.4f}, mean_soft={res.test_report.mean_soft:.4f})"
        )
    out.print(f"Exported best skill to {args.out / 'best_skill.md'}")
    return 0


async def _cmd_sleep(args: argparse.Namespace) -> int:
    out = Console()
    project = None if args.all_projects else args.project
    digests = harvest_sessions(project=project, max_sessions=args.max_sessions)
    if not digests:
        out.print("No local agentopt sessions found to harvest.")
        return 0

    tasks = digests_to_tasks(digests)
    if args.export_tasks is not None:
        args.export_tasks.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(t.to_dict(), ensure_ascii=False) for t in tasks]
        args.export_tasks.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out.print(f"Exported {len(tasks)} harvested tasks to {args.export_tasks}")

    if args.dry_run:
        out.print(f"Dry run: harvested {len(digests)} sessions into {len(tasks)} tasks.")
        for d in digests[:10]:
            out.print(f"- {d.session_id}: {d.intent[:90]} (feedback={len(d.feedback_signals)}, errors={len(d.errors)})")
        return 0

    initial_md = args.skill.read_text(encoding="utf-8") if args.skill.exists() else ""
    judge_spec = EvaluatorSpec.load(args.judge) if args.judge is not None else None
    res = await optimize_skill(
        tasks,
        initial_skill=initial_md,
        skill_name=args.skill.parent.name if args.skill.name.lower() == "skill.md" else args.skill.stem,
        executor_model=args.executor,
        optimizer_model=args.optimizer,
        judge_spec=judge_spec,
        epochs=args.epochs,
        edit_budget=args.edit_budget,
        no_regression=True,
        preferences=args.preferences,
        copilot_home=args.copilot_home,
    )
    if res.best_skill == initial_md:
        out.print("Sleep cycle finished: no candidate improved the held-out gate; nothing staged.")
        return 0

    staged = stage_skill_proposal(
        args.skill,
        res.best_skill,
        metadata={
            "harvested_sessions": len(digests),
            "baseline_dev_hard": res.baseline_dev_hard,
            "best_dev_hard": res.best_dev_hard,
            "baseline_dev_soft": res.baseline_dev_soft,
            "best_dev_soft": res.best_dev_soft,
        },
    )
    out.print(f"Staged skill proposal at: {staged.proposal_dir}")
    out.print(f"Review {staged.candidate_skill_path} and run `agentopt adopt` to apply.")
    return 0


def _cmd_adopt(args: argparse.Namespace) -> int:
    proposal_dir = args.staged or find_latest_staged_proposal()
    if proposal_dir is None:
        print("No staged skill proposals found under ~/.agentopt/staged/.", file=sys.stderr)
        return 1
    target, backup = adopt_staged_proposal(proposal_dir)
    print(f"Adopted staged skill into {target}")
    if backup is not None:
        print(f"Backed up previous skill to {backup}")
    return 0


async def _cmd_headless(args: argparse.Namespace) -> int:
    cwd = Path.cwd()
    session_dir = _select_session(args, cwd)
    provider, active_md = _load_skills_from_args(args)
    cfg = RuntimeConfig(
        model=args.model or RuntimeConfig().model,
        workdir=cwd,
        bash_timeout_s=args.timeout,
        permission_mode=args.permissions or "auto",
        reasoning_effort=args.effort,
        copilot_home=args.copilot_home,
    )
    err = Console(stderr=True)
    async with AgentOptHarness(
        cfg,
        session_dir=session_dir,
        observer=_make_observer(err, stream_text_to=None),
        skill_provider=provider,
        active_skill_markdown=active_md,
    ) as harness:
        res = await harness.run(args.prompt)

    if args.as_json:
        print(
            json.dumps(
                {
                    "session_dir": str(res.session_dir),
                    "reply": res.reply,
                    "meter": res.meter,
                    "reloads": res.reloads,
                    "skills_read": res.skills_read,
                    "errors": res.errors,
                },
                indent=2,
            )
        )
    else:
        print(res.reply)
        err.print(f"[dim]{harness.meter.format_line()} | session {res.session_dir.name}[/dim]")
    return 0 if not res.errors else 1


async def _cmd_repl(args: argparse.Namespace) -> int:
    from prompt_toolkit import PromptSession

    cwd = Path.cwd()
    session_dir = _select_session(args, cwd)
    provider, active_md = _load_skills_from_args(args)
    cfg = RuntimeConfig(
        model=args.model or RuntimeConfig().model,
        workdir=cwd,
        bash_timeout_s=args.timeout,
        permission_mode=args.permissions or "interactive",
        reasoning_effort=args.effort,
        copilot_home=args.copilot_home,
    )
    out = Console()
    err = Console(stderr=True)
    prompt_session: PromptSession[str] = PromptSession()

    out.print(f"[bold]agentopt {__version__}[/bold] [dim](model={cfg.model}, session={session_dir.name})[/dim]")
    out.print("[dim]Commands: /status, /transcript, /model <id>, /exit[/dim]")

    async with AgentOptHarness(
        cfg,
        session_dir=session_dir,
        observer=_make_observer(err, stream_text_to=out),
        permission_policy=PermissionPolicy(mode=cfg.permission_mode),
        skill_provider=provider,
        active_skill_markdown=active_md,
    ) as harness:
        while True:
            try:
                user_input = await asyncio.to_thread(prompt_session.prompt, "\n> ")
            except (EOFError, KeyboardInterrupt):
                break
            text = user_input.strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/status":
                out.print(harness.meter.format_line())
                out.print(f"session: {harness.session_dir}")
                continue
            if text == "/transcript":
                out.print(str(harness.transcript.path))
                continue
            if text.startswith("/model "):
                new_model = text.split(None, 1)[1].strip()
                if new_model:
                    harness.config.model = new_model
                    await harness._destroy_session()
                    out.print(f"Switched model to {new_model} (will apply on next turn).")
                continue

            res = await harness.run(text)
            out.print()
            err.print(f"[dim]{harness.meter.format_line()}[/dim]")
            if res.errors:
                for e in res.errors:
                    err.print(f"[red]{e}[/red]")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "login":
            code = asyncio.run(_cmd_login(args))
        elif args.subcommand == "logout":
            code = asyncio.run(_cmd_logout(args))
        elif args.subcommand == "models":
            code = asyncio.run(_cmd_models(args))
        elif args.subcommand == "check":
            code = asyncio.run(_cmd_check(args))
        elif args.subcommand == "eval":
            code = asyncio.run(_cmd_eval(args))
        elif args.subcommand == "evalopt":
            code = asyncio.run(_cmd_evalopt(args))
        elif args.subcommand == "optimize":
            code = asyncio.run(_cmd_optimize(args))
        elif args.subcommand == "sleep":
            code = asyncio.run(_cmd_sleep(args))
        elif args.subcommand == "adopt":
            code = _cmd_adopt(args)
        elif args.prompt is not None:
            code = asyncio.run(_cmd_headless(args))
        else:
            code = asyncio.run(_cmd_repl(args))
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
