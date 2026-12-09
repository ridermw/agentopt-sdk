"""CLI entrypoint for agentopt-sdk."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentopt import __version__
from agentopt.auth import (
    AccountChoice,
    ModelEntry,
    detect_auth_source,
    get_auth_status,
    get_quota,
    list_models,
    login_copilot,
    logout_copilot,
    resolve_github_host,
    resolve_login_target,
)
from agentopt.profiles import (
    list_profiles,
    load_profiles_store,
    remove_profile,
    resolve_effective_profile,
    use_profile,
)
from agentopt.config import (
    RuntimeConfig,
    SessionInfo,
    copilot_state_dir,
    discover_mcp_config_path,
    find_latest_session,
    load_mcp_config,
    list_sessions,
    make_session_dir,
    resolve_session_dir,
)
from agentopt.distill import DEFAULT_MAX_FILE_CHARS, DEFAULT_MAX_TOTAL_CHARS, distill_skill, resolve_out_path
from agentopt.eval_runner import run_eval_suite, write_suite_report
from agentopt.evalopt import evolve_evaluator, load_preference_pairs
from agentopt.evaluators import CopilotSdkTextCaller, EvaluatorSpec
from agentopt.harness import AgentOptHarness, RunResult
from agentopt.mcp_bridge import McpError, add_mcp_arguments, run_mcp_command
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


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return ivalue


def _add_parallel_args(p: argparse.ArgumentParser, *, default_workers: int = 1) -> None:
    p.add_argument(
        "--workers", type=_positive_int, default=default_workers,
        help=f"Concurrent task rollouts (default: {default_workers}).",
    )
    p.add_argument("--rollouts-k", type=_positive_int, default=1, help="Rollouts per task; scores are averaged (default: 1).")


SHELL_CHOICES = ["auto", "bash", "pwsh", "powershell"]


def _add_shell_arg(p: argparse.ArgumentParser, *, default: Any = None) -> None:
    p.add_argument(
        "--shell",
        choices=SHELL_CHOICES,
        default=default,
        help="Shell behind the single tool: auto (PowerShell on Windows, bash elsewhere), bash, pwsh, "
        "or powershell (default: AGENTOPT_SHELL or auto).",
    )


def _shell_from_args(args: argparse.Namespace) -> str | None:
    """Explicit --shell value, or None to fall back to AGENTOPT_SHELL / auto."""
    value = getattr(args, "shell", None)
    return str(value) if value else None


def _add_profile_arg(p: argparse.ArgumentParser, *, default: Any = argparse.SUPPRESS) -> None:
    p.add_argument(
        "--profile",
        metavar="NAME",
        default=default,
        help="Named Copilot account profile (default: AGENTOPT_PROFILE or active profile).",
    )


def _profile_from_args(args: argparse.Namespace) -> str | None:
    value = getattr(args, "profile", None)
    return str(value) if value else None


def _copilot_home_from_args(args: argparse.Namespace) -> Path | None:
    return getattr(args, "copilot_home", None)


def _mcp_config_path_from_args(args: argparse.Namespace) -> Path | None:
    """Explicit --mcp-config, else $AGENTOPT_MCP_CONFIG, else ~/.agentopt/mcp.json when present."""
    return discover_mcp_config_path(getattr(args, "mcp_config", None))


def _load_mcp_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    path = _mcp_config_path_from_args(args)
    return load_mcp_config(path) if path is not None else None


def _mcp_runtime_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """RuntimeConfig MCP fields: servers, mode (cli by default, native with --mcp-native), config path."""
    path = _mcp_config_path_from_args(args)
    return {
        "mcp_servers": load_mcp_config(path) if path is not None else None,
        "mcp_mode": "native" if getattr(args, "mcp_native", False) else "cli",
        "mcp_config_path": path.resolve() if path is not None else None,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentopt",
        allow_abbrev=False,  # Leave subcommand flags such as --skill to their own parser.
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
    _add_profile_arg(parser, default=None)
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result for headless -p runs.")
    parser.add_argument(
        "--mcp-config", type=Path,
        help="MCP servers JSON ({'mcpServers': {...}} or a direct mapping; default: ~/.agentopt/mcp.json if present).",
    )
    parser.add_argument(
        "--mcp-native", action="store_true",
        help="Attach MCP servers to the SDK session as native tools instead of the 1-tool `agentopt mcp` shell bridge.",
    )
    parser.add_argument(
        "--view-media", action="store_true",
        help="Opt in to a second tool, view_media, that shows image files (PNG/JPEG/GIF/WebP) natively to the model.",
    )

    _add_shell_arg(parser)
    sub = parser.add_subparsers(dest="subcommand")

    p_login = sub.add_parser("login", help="Sign in to GitHub Copilot using device-code OAuth.")
    p_login.add_argument("--allow-plaintext", action="store_true", help="Consent in advance to storing the sign-in file.")
    p_login.add_argument("--host", help="GitHub host (precedence: --host, AGENTOPT_GITHUB_HOST, profile host, GH_HOST, https://github.com).")
    p_login.add_argument("--default", dest="set_default", action="store_true", help="Make this profile the active default profile.")
    p_login.add_argument("--no-browser", action="store_true", help="Print the verification URL without opening a browser.")
    p_login.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_login)

    p_logout = sub.add_parser("logout", help="Sign out of the local Copilot SDK state directory.")
    p_logout.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_logout)

    p_accounts = sub.add_parser("accounts", help="Manage named GitHub, GHE, and EMU Copilot profiles.")
    p_accounts.add_argument("--json", dest="as_json", action="store_true", help="Print saved profiles as JSON.")
    acc_sub = p_accounts.add_subparsers(dest="accounts_command")
    p_acc_list = acc_sub.add_parser("list", help="List saved Copilot profiles.")
    p_acc_list.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="Print saved profiles as JSON.")
    p_acc_use = acc_sub.add_parser("use", help="Switch the active default Copilot profile.")
    p_acc_use.add_argument("profile_name", metavar="PROFILE", help="Saved profile name to activate.")
    p_acc_rm = acc_sub.add_parser("remove", help="Remove a saved Copilot profile.")
    p_acc_rm.add_argument("profile_name", metavar="PROFILE", help="Saved profile name to remove.")
    p_acc_rm.add_argument("--purge", action="store_true", help="Also delete the profile's isolated state directory.")

    p_models = sub.add_parser("models", help="List models available on your GitHub Copilot subscription.")
    p_models.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_models)

    p_quota = sub.add_parser("quota", help="Show current GitHub Copilot quota usage.")
    p_quota.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="Print raw quota JSON.")
    p_quota.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_quota)

    p_check = sub.add_parser("check", help="Run a live end-to-end check (auth, models, bash tool, meter).")
    p_check.add_argument("--model", default="auto", help="Model ID to test (default: auto).")
    p_check.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_check)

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
    _add_profile_arg(p_eval)
    p_eval.add_argument(
        "--mcp-config", type=Path, default=argparse.SUPPRESS,
        help="MCP servers JSON ({'mcpServers': {...}} or a direct mapping).",
    )
    p_eval.add_argument(
        "--mcp-native", action="store_true", default=argparse.SUPPRESS,
        help="Attach MCP servers as native SDK tools instead of the `agentopt mcp` shell bridge.",
    )
    p_eval.add_argument(
        "--view-media", action="store_true", default=argparse.SUPPRESS,
        help="Opt in to the view_media image tool for every task.",
    )
    _add_parallel_args(p_eval)

    _add_shell_arg(p_eval, default=argparse.SUPPRESS)

    p_evalopt = sub.add_parser("evalopt", help="Evolve an EvaluatorSpec from pairwise human preferences.")
    p_evalopt.add_argument("--seed", required=True, type=Path, help="Seed EvaluatorSpec JSON file.")
    p_evalopt.add_argument("--pairs", required=True, type=Path, help="Pairwise preferences JSONL file.")
    p_evalopt.add_argument("--out", required=True, type=Path, help="Output directory for final.json and state.json.")
    p_evalopt.add_argument("--model", default="auto", help="Model ID for judging and proposing revisions (default: auto).")
    p_evalopt.add_argument("--steps", type=int, default=4, help="Maximum evolution steps (default: 4).")
    p_evalopt.add_argument("--max-stage", type=int, default=2, help="Max staged attempts per direction (default: 2).")
    p_evalopt.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_evalopt)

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
    _add_profile_arg(p_opt)
    _add_parallel_args(p_opt)

    _add_shell_arg(p_opt, default=argparse.SUPPRESS)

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
    _add_profile_arg(p_sleep)

    p_distill = sub.add_parser(
        "distill", help="Distill local docs/source files into a SKILL.md (Resource2Skill-style)."
    )
    p_distill.add_argument(
        "--from", dest="sources", action="append", type=Path, required=True,
        help="File or directory to distill (repeatable).",
    )
    p_distill.add_argument("--name", required=True, help="Skill name (normalized to kebab-case).")
    p_distill.add_argument("--out", required=True, type=Path, help="Output SKILL.md path, or a directory to write SKILL.md into.")
    p_distill.add_argument("--goal", default="", help="Optional one-line description of what the skill should help with.")
    p_distill.add_argument("--model", default="auto", help="Model ID used for distillation (default: auto).")
    p_distill.add_argument("--max-chars", type=int, default=DEFAULT_MAX_TOTAL_CHARS, help=f"Total character budget across resources (default: {DEFAULT_MAX_TOTAL_CHARS}).")
    p_distill.add_argument("--max-file-chars", type=int, default=DEFAULT_MAX_FILE_CHARS, help=f"Per-file character cap (default: {DEFAULT_MAX_FILE_CHARS}).")
    p_distill.add_argument("--force", action="store_true", help="Overwrite --out if it already exists.")
    p_distill.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_distill)

    p_envgen = sub.add_parser(
        "envgen", help="Build a failure behavior map and synthesize probed tasks with verifiers (EnvOpt-lite)."
    )
    src = p_envgen.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-report", type=Path, help="An `agentopt eval --out` JSON report.")
    src.add_argument("--from-sessions", action="store_true", help="Harvest failures from local agentopt sessions.")
    p_envgen.add_argument("--project", type=Path, help="With --from-sessions, only harvest sessions started in this path.")
    p_envgen.add_argument("--suite", type=Path, help="Optional suite used to attach task tags/prompts to report failures.")
    p_envgen.add_argument("--out", required=True, type=Path, help="Output tasks JSONL (behavior_map.json is written alongside).")
    p_envgen.add_argument("--count", type=int, default=6, help="Number of tasks to synthesize (default: 6).")
    p_envgen.add_argument("--model", default="auto", help="Model ID used for synthesis (default: auto).")
    p_envgen.add_argument("--append", action="store_true", help="Append to --out, skipping task IDs already present.")
    p_envgen.add_argument("--max-sessions", type=int, default=50, help="Max sessions to harvest (default: 50).")
    p_envgen.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_envgen)

    p_bench = sub.add_parser(
        "bench", help="SkillLens-style transfer matrix: baseline plus each skill variant on each model."
    )
    p_bench.add_argument("--suite", required=True, type=Path, help="Task suite JSONL/JSON.")
    p_bench.add_argument("--models", required=True, help="Comma-separated model IDs, e.g. M1,M2.")
    p_bench.add_argument("--skill-file", action="append", type=Path, default=[], help="Pinned SKILL.md variant (repeatable).")
    p_bench.add_argument("--skills", action="append", type=Path, default=[], help="SkillProvider directory variant (repeatable).")
    p_bench.add_argument("--split", choices=["train", "dev", "test"], default="dev", help="Suite split to evaluate (default: dev).")
    p_bench.add_argument("--judge", type=Path, help="Optional EvaluatorSpec JSON for open-ended scoring.")
    p_bench.add_argument("--out", type=Path, default=Path("bench.json"), help="Output JSON (default: bench.json).")
    p_bench.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_bench)
    _add_parallel_args(p_bench, default_workers=2)

    _add_shell_arg(p_bench, default=argparse.SUPPRESS)

    p_mine = sub.add_parser("mine", help="Disagreement-based preference mining for EvalOpt.")
    mine_sub = p_mine.add_subparsers(dest="mine_command", required=True)
    p_sel = mine_sub.add_parser("select", help="Pick high-disagreement pairs and write blinded questions.")
    p_sel.add_argument("--pool", required=True, type=Path, help="Candidate pool JSON/JSONL.")
    p_sel.add_argument("--out", required=True, type=Path, help="Mining directory for questions.jsonl and blind_key.json.")
    p_sel.add_argument("--judge", action="append", type=Path, default=[], help="EvaluatorSpec JSON used as an extra signal (repeatable).")
    p_sel.add_argument("--max-pairs", type=int, default=20, help="Number of questions to write (default: 20).")
    p_sel.add_argument("--anchor-ratio", type=float, default=0.2, help="Fraction of high-agreement anchor pairs (default: 0.2).")
    p_sel.add_argument("--seed", type=int, default=42, help="Seed for anchors and blinding (default: 42).")
    p_sel.add_argument("--model", default="auto", help="Model ID for judges (default: auto).")
    p_sel.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_profile_arg(p_sel)
    p_ing = mine_sub.add_parser("ingest", help="Unblind rater answers into PreferencePair JSONL.")
    p_ing.add_argument("--mining-dir", required=True, type=Path, help="Directory written by `mine select`.")
    p_ing.add_argument("--answers", required=True, type=Path, help="Rater answers JSON/JSONL ({question_id, rater, answer}).")
    p_ing.add_argument("--out", required=True, type=Path, help="Output pairs JSONL for `agentopt evalopt --pairs`.")

    p_mcp = sub.add_parser(
        "mcp", help="Shell bridge to MCP servers: list, tools <server>, call <server> <tool> <json>."
    )
    add_mcp_arguments(p_mcp)

    p_adopt = sub.add_parser("adopt", help="Apply a staged skill proposal to its target SKILL.md (with .bak backup).")
    p_adopt.add_argument("--staged", type=Path, help="Proposal directory (default: latest under ~/.agentopt/staged/).")

    return parser


def _make_observer(err_console: Console, *, stream_text_to: Console | None) -> Any:
    def observe(kind: str, data: dict[str, Any]) -> None:
        if kind == "text_delta" and stream_text_to is not None:
            stream_text_to.print(data["delta"], end="", markup=False, highlight=False)
        elif kind == "tool_start":
            desc = data.get("description") or data.get("command", "")
            if data.get("background_after_s"):
                limit = f"background after {data['background_after_s']}s"
            elif data.get("timeout_s"):
                limit = f"timeout {data['timeout_s']}s"
            else:
                limit = str(data.get("tool") or "tool")
            err_console.print(f"[cyan]$ {desc}[/cyan] [dim]({limit})[/dim]")
        elif kind == "tool_done":
            rc = data.get("exit_code")
            if data.get("backgrounded"):
                status = "running in background"
            else:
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


def format_account_choices(accounts: list[AccountChoice]) -> list[str]:
    """Render a numbered account list for multi-account or EMU sign-in selection."""
    lines = []
    for idx, acc in enumerate(accounts, start=1):
        kind_tag = f" [{acc.kind}]" if acc.kind else ""
        lines.append(f"  {idx}. {acc.login} ({acc.host}){kind_tag}")
    return lines


def resolve_account_choice(answer: str, accounts: list[AccountChoice]) -> AccountChoice | None:
    """Map a picker answer (1-based number, login, or accountId) to an AccountChoice."""
    val = answer.strip()
    if not val or val.lower() in ("q", "quit", "cancel"):
        return None
    if val.isdigit():
        idx = int(val)
        if 1 <= idx <= len(accounts):
            return accounts[idx - 1]
        raise ValueError(f"Pick a number between 1 and {len(accounts)}.")
    for acc in accounts:
        if acc.account_id == val or acc.login == val:
            return acc
    lowered = val.lower()
    for acc in accounts:
        if acc.login.lower() == lowered:
            return acc
    raise ValueError(f"Unknown account {val!r}.")


async def _cmd_login(args: argparse.Namespace) -> int:
    copilot_home = _copilot_home_from_args(args)
    profile = _profile_from_args(args)
    set_default = bool(getattr(args, "set_default", False))
    state_dir, target_profile, normalized_host = resolve_login_target(
        state_dir=copilot_home,
        profile=profile,
        host=args.host,
        set_default=set_default,
    )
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

    def select_account(accounts: list[AccountChoice]) -> AccountChoice:
        if len(accounts) == 1:
            return accounts[0]
        print("Multiple Copilot accounts are available for this sign-in:", flush=True)
        for line in format_account_choices(accounts):
            print(line, flush=True)
        for _ in range(3):
            try:
                ans = input(f"Select account [1-{len(accounts)}] (or 'q' to cancel): ")
            except (EOFError, OSError):
                summary = ", ".join(f"{a.login} ({a.host})" for a in accounts)
                raise RuntimeError(
                    f"Multiple Copilot accounts available ({summary}); run `agentopt login` interactively to select one."
                ) from None
            try:
                choice = resolve_account_choice(ans, accounts)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                continue
            if choice is None:
                raise RuntimeError("Account selection cancelled.")
            return choice
        raise RuntimeError("Account selection failed after 3 invalid attempts.")

    status = await login_copilot(
        state_dir=copilot_home,
        profile=profile,
        host=args.host,
        allow_plaintext=allow,
        open_browser=not args.no_browser,
        set_default=set_default,
        on_device_code=show_code,
        on_select_account=select_account,
    )
    effective_host = status.host or normalized_host
    if target_profile is not None:
        print(f"Signed in with GitHub Copilot as {status.login} (profile: {target_profile}, host: {effective_host}).")
    else:
        print(f"Signed in with GitHub Copilot as {status.login}.")
    return 0


async def _cmd_logout(args: argparse.Namespace) -> int:
    copilot_home = _copilot_home_from_args(args)
    profile = _profile_from_args(args)
    prof = resolve_effective_profile(copilot_home, profile=profile)
    await logout_copilot(copilot_state_dir(copilot_home, profile=profile))
    if prof is not None:
        print(f"Signed out of GitHub Copilot (profile: {prof.name}).")
    else:
        print("Signed out of GitHub Copilot.")
    return 0


def _cmd_accounts(args: argparse.Namespace) -> int:
    subcmd = getattr(args, "accounts_command", None) or "list"
    if subcmd == "list":
        store = load_profiles_store()
        entries = list_profiles()
        if getattr(args, "as_json", False):
            print(
                json.dumps(
                    {
                        "active": store.get("active"),
                        "profiles": [entry.to_dict() for entry in entries],
                    },
                    indent=2,
                )
            )
            return 0
        if not entries:
            print(
                f"No saved Copilot profiles. Run 'agentopt login --profile <name>' to create one "
                f"(default state: {copilot_state_dir()})."
            )
            return 0
        w_name = max(len(e.name) for e in entries)
        w_host = max(len(e.host) for e in entries)
        w_login = max(len(e.login or "-") for e in entries)
        for e in entries:
            marker = "*" if e.active else " "
            login_str = e.login or "-"
            print(f"{marker} {e.name:<{w_name}}  {e.host:<{w_host}}  {login_str:<{w_login}}  {e.state_dir}")
        return 0
    if subcmd == "use":
        entry = use_profile(args.profile_name)
        login_note = f" ({entry.login})" if entry.login else ""
        print(f"Active Copilot profile set to {entry.name}{login_note} on {entry.host}.")
        return 0
    if subcmd == "remove":
        entry = remove_profile(args.profile_name, purge=bool(getattr(args, "purge", False)))
        if getattr(args, "purge", False):
            print(f"Removed Copilot profile {entry.name} and purged {entry.state_dir}.")
        else:
            print(f"Removed Copilot profile {entry.name} (kept state directory {entry.state_dir}).")
        return 0
    raise ValueError(f"Unknown accounts command: {subcmd!r}")


async def _cmd_models(args: argparse.Namespace) -> int:
    state_dir = copilot_state_dir(_copilot_home_from_args(args), profile=_profile_from_args(args))
    models = await list_models(state_dir)
    for m in models:
        tag = " [reasoning_effort]" if m.supports_reasoning_effort else ""
        print(f"{m.id:32s} {m.name}{tag}")
    return 0


async def _cmd_quota(args: argparse.Namespace) -> int:
    copilot_home = _copilot_home_from_args(args)
    profile = _profile_from_args(args)
    state_dir = copilot_state_dir(copilot_home, profile=profile)
    snapshots = await get_quota(state_dir)
    if getattr(args, "as_json", False):
        print(json.dumps(snapshots, indent=2))
    else:
        prof = resolve_effective_profile(copilot_home, profile=profile)
        profile_label = prof.name if prof is not None else "default"
        host_label = (
            prof.host
            if (prof is not None and prof.host)
            else resolve_github_host(None, profile=prof.name if prof else None, allow_active_profile=(copilot_home is None))
        )
        login_label = prof.login if (prof is not None and prof.login) else "-"
        auth_src = detect_auth_source(state_dir)
        console = Console()
        console.print(
            f"profile: {escape(profile_label)} | host: {escape(host_label)} | "
            f"login: {escape(login_label)} | auth: {escape(auth_src)}",
            soft_wrap=True,
        )
        table = Table("Quota", "Remaining %", "Used / Entitlement", "Reset Date")
        for name, snapshot in sorted(snapshots.items()):
            entitlement = "unlimited" if snapshot["isUnlimitedEntitlement"] else snapshot["entitlementRequests"]
            table.add_row(
                escape(name), f"{snapshot['remainingPercentage']:g}%",
                f"{snapshot['usedRequests']} / {entitlement}", escape(snapshot.get("resetDate") or "-"),
            )
        console.print(table)
    return 0


async def _cmd_check(args: argparse.Namespace) -> int:
    copilot_home = _copilot_home_from_args(args)
    profile = _profile_from_args(args)
    state_dir = copilot_state_dir(copilot_home, profile=profile)
    prof = resolve_effective_profile(copilot_home, profile=profile)
    profile_label = prof.name if prof is not None else "default"
    fallback_host = (
        prof.host
        if (prof is not None and prof.host)
        else resolve_github_host(None, profile=prof.name if prof else None, allow_active_profile=(copilot_home is None))
    )
    console = Console()
    console.print(
        f"agentopt {__version__} check (profile: {escape(profile_label)}, host: {escape(fallback_host)}, state: {state_dir})",
        soft_wrap=True,
    )

    status = await get_auth_status(state_dir)
    if not status.authenticated:
        console.print("[red]✗ auth:[/red] not signed in. Run `agentopt login` (or set AGENTOPT_COPILOT_HOME).")
        return 1
    effective_host = status.host or fallback_host
    console.print(
        f"[green]✓ auth:[/green] signed in as {escape(status.login)} (via {escape(detect_auth_source(state_dir))}) "
        f"| profile: {escape(profile_label)} | host: {escape(effective_host)}",
        soft_wrap=True,
    )

    models = await list_models(state_dir)
    sample = ", ".join(m.id for m in models[:6])
    console.print(f"[green]✓ models:[/green] {len(models)} listed ({sample})")

    cfg = RuntimeConfig(
        model=args.model,
        workdir=Path.cwd(),
        permission_mode="auto",
        copilot_home=state_dir,
        profile=profile,
        shell=_shell_from_args(args) or RuntimeConfig().shell,
    )
    async with AgentOptHarness(cfg, observer=_make_observer(Console(stderr=True), stream_text_to=None)) as harness:
        res = await harness.run(
            f"Use the {harness.shell_spec.tool_name} tool to run `echo agentopt-check-ok` and then reply with "
            "only `agentopt-check-ok`."
        )

    ok_tool = res.meter.get("tool_calls", 0) >= 1
    ok_reply = "agentopt-check-ok" in res.reply
    ok_tokens = res.meter.get("input_tokens", 0) > 0
    console.print(f"[{'green' if ok_tool else 'red'}]{'✓' if ok_tool else '✗'} {harness.shell_spec.tool_name} tool:[/] calls={res.meter.get('tool_calls', 0)}")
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
        profile=_profile_from_args(args),
        isolated_workdir=not args.no_isolate,
        observer=_make_observer(err, stream_text_to=None),
        workers=args.workers,
        rollouts_k=args.rollouts_k,
        **_mcp_runtime_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args),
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
    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, profile=_profile_from_args(args)) as caller:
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
        profile=_profile_from_args(args),
        out_dir=args.out,
        workers=args.workers,
        rollouts_k=args.rollouts_k,
        shell=_shell_from_args(args),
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
        profile=_profile_from_args(args),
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


async def _cmd_distill(args: argparse.Namespace) -> int:
    out_path = resolve_out_path(args.out)
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; pass --force to overwrite.", file=sys.stderr)
        return 1
    out = Console()
    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, profile=_profile_from_args(args)) as caller:
        res = await distill_skill(
            list(args.sources),
            args.name,
            caller,
            goal=args.goal,
            out=args.out,
            max_total_chars=args.max_chars,
            max_file_chars=args.max_file_chars,
        )
    out.print(f"Distilled {len(res.sources)} files ({res.total_chars:,} chars) into skill [bold]{res.name}[/bold]")
    out.print(f"description: {res.description}")
    if res.skipped:
        out.print(f"[dim]skipped {len(res.skipped)} files (see --max-chars / --max-file-chars)[/dim]")
    out.print(f"Wrote {res.out_path}")
    return 0


async def _cmd_envgen(args: argparse.Namespace) -> int:
    from agentopt.envgen import run_envgen, signals_from_report, signals_from_sessions

    out = Console()
    if args.from_report is not None:
        report = json.loads(args.from_report.read_text(encoding="utf-8"))
        tasks_by_id = {t.id: t for t in load_task_suite(args.suite)} if args.suite is not None else None
        signals = signals_from_report(report, tasks_by_id)
        source = f"report:{args.from_report.name}"
    else:
        digests = harvest_sessions(project=args.project, max_sessions=args.max_sessions)
        signals = signals_from_sessions(digests)
        source = "sessions" + (f":{args.project.resolve().name}" if args.project is not None else "")
    if not signals:
        out.print("No failure signals found; nothing to target.")
        return 0

    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, profile=_profile_from_args(args)) as caller:
        res = await run_envgen(
            signals, caller, out=args.out, source=source, count=args.count, model=args.model, append=args.append
        )

    table = Table(title=f"agentopt envgen behavior map ({res.behavior_map.total_signals} signals)")
    table.add_column("Failure mode")
    table.add_column("Count", justify="right")
    table.add_column("Example")
    for mode in res.behavior_map.modes:
        table.add_row(mode.label, str(mode.count), (mode.examples[0] if mode.examples else "")[:80])
    out.print(table)
    out.print(f"Accepted {len(res.accepted)} probed tasks, dropped {len(res.dropped)}.")
    for d in res.dropped:
        out.print(f"[dim]- dropped {escape(str(d['id']))}: {escape(str(d['reason']))}[/dim]", highlight=False)
    if res.skipped_duplicates:
        out.print(f"[dim]Skipped {len(res.skipped_duplicates)} duplicate task IDs already in {res.out_path}[/dim]")
    out.print(f"Wrote {res.written} tasks to {res.out_path} and behavior map to {res.behavior_map_path}")
    return 0


async def _cmd_bench(args: argparse.Namespace) -> int:
    from agentopt.bench import (
        build_variants,
        render_bench_table,
        render_efficiency_table,
        run_transfer_bench,
        write_bench_result,
    )

    tasks = load_task_suite(args.suite, split=args.split)
    if not tasks:
        print(f"No tasks in split {args.split!r} of {args.suite}.", file=sys.stderr)
        return 1
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variants = build_variants(args.skill_file, args.skills)
    judge_spec = EvaluatorSpec.load(args.judge) if args.judge is not None else None
    err = Console(stderr=True)
    out = Console()

    def on_cell(model: str, skill: str, rep: Any) -> None:
        err.print(f"[dim]{model} x {skill}: hard={rep.mean_hard:.3f} soft={rep.mean_soft:.3f}[/dim]")

    result = await run_transfer_bench(
        tasks,
        models,
        variants,
        judge_spec=judge_spec,
        workers=args.workers,
        rollouts_k=args.rollouts_k,
        copilot_home=args.copilot_home,
        profile=_profile_from_args(args),
        on_cell=on_cell,
        shell=_shell_from_args(args),
    )
    out.print(render_bench_table(result))
    out.print(render_efficiency_table(result))
    for c in result.negative_transfers:
        out.print(f"[red]negative transfer:[/red] {c.skill} on {c.model} ({c.delta_hard:+.3f} hard)")
    write_bench_result(result, args.out)
    out.print(f"Wrote bench results to {args.out}")
    return 0


async def _cmd_mine(args: argparse.Namespace) -> int:
    from agentopt.mine import load_pool, run_ingest, run_select

    out = Console()
    if args.mine_command == "select":
        pool = load_pool(args.pool)
        judges = [EvaluatorSpec.load(p) for p in args.judge]
        if judges:
            async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, profile=_profile_from_args(args)) as caller:
                res = await run_select(
                    pool, args.out, judges=judges, caller=caller,
                    max_pairs=args.max_pairs, anchor_ratio=args.anchor_ratio, seed=args.seed,
                )
        else:
            res = await run_select(
                pool, args.out, max_pairs=args.max_pairs, anchor_ratio=args.anchor_ratio, seed=args.seed
            )
        out.print(
            f"Selected {res.disagreement_pairs} disagreement + {res.anchor_pairs} anchor pairs "
            f"(from {res.total_pairs_considered} candidate pairs)."
        )
        out.print(f"Share {res.questions_path} with raters; keep {res.key_path} private.")
        return 0

    res_i = run_ingest(args.mining_dir, args.answers, args.out)
    out.print(
        f"Wrote {len(res_i.pairs)} preference pairs to {args.out} "
        f"(dropped {len(res_i.dropped_ties)} ties, {len(res_i.unanswered)} unanswered, {res_i.invalid} invalid answers)."
    )
    for rater, acc in res_i.anchor_accuracy.items():
        out.print(f"[dim]anchor agreement {rater}: {acc:.2f}[/dim]", highlight=False)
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
        profile=_profile_from_args(args),
        **_mcp_runtime_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args) or RuntimeConfig().shell,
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


REPL_HELP = (
    "Commands: /model [id], /effort <low|medium|high|off>, /skills, /sessions, /clear, "
    "/status, /transcript, /help, /exit"
)
EFFORT_CHOICES = ("low", "medium", "high", "off")


def parse_repl_command(text: str) -> tuple[str, str] | None:
    """Split '/cmd args' into (cmd, args). Returns None for normal prompts."""
    stripped = text.strip()
    if not stripped.startswith("/") or stripped.startswith("//"):
        return None
    head, _, rest = stripped.partition(" ")
    return head[1:].lower(), rest.strip()


def parse_effort(arg: str) -> str | None:
    """Validate an /effort argument. Returns the effort, or None for 'off'. Raises ValueError otherwise."""
    val = arg.strip().lower()
    if val in ("off", "none", "default"):
        return None
    if val in ("low", "medium", "high"):
        return val
    raise ValueError(f"Usage: /effort <{'|'.join(EFFORT_CHOICES)}>")


def format_model_choices(models: list[ModelEntry], current: str) -> list[str]:
    """Render a numbered model list, marking the current model and reasoning_effort support."""
    width = max((len(m.id) for m in models), default=0)
    lines = []
    for idx, m in enumerate(models, start=1):
        marker = "*" if m.id == current else " "
        tag = " [reasoning_effort]" if m.supports_reasoning_effort else ""
        name = f"  {m.name}" if m.name and m.name != m.id else ""
        lines.append(f"{marker}{idx:>3}. {m.id:<{width}}{name}{tag}")
    return lines


def resolve_model_choice(answer: str, models: list[ModelEntry]) -> str | None:
    """Map a picker answer (number or model ID) to a model ID. Returns None for blank/cancel."""
    val = answer.strip()
    if not val or val.lower() in ("q", "quit", "cancel"):
        return None
    if val.isdigit():
        idx = int(val)
        if 1 <= idx <= len(models):
            return models[idx - 1].id
        raise ValueError(f"Pick a number between 1 and {len(models)}.")
    for m in models:
        if m.id == val:
            return m.id
    lowered = val.lower()
    for m in models:
        if m.id.lower() == lowered:
            return m.id
    if val == "auto":
        return "auto"
    raise ValueError(f"Unknown model {val!r}.")


def format_skill_lines(provider: LocalSkillProvider | None, active_md: str | None) -> list[str]:
    lines: list[str] = []
    if provider is not None:
        for entry in sorted(provider.skills.values(), key=lambda e: e.name):
            src = f" ({entry.source_path})" if entry.source_path else ""
            lines.append(f"- {entry.name}: {entry.description}{src}")
    if active_md:
        from agentopt.skills import parse_frontmatter

        meta, _ = parse_frontmatter(active_md)
        lines.append(f"- [pinned] {meta.get('name') or 'skill-file'}: {meta.get('description') or ''}".rstrip(": "))
    return lines


def format_session_lines(sessions: list[SessionInfo], current: Path | None = None) -> list[str]:
    lines = []
    for info in sessions:
        marker = "*" if current is not None and info.path == current else " "
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(info.created_at))
        preview = f"  {info.preview}" if info.preview else ""
        lines.append(f"{marker} {info.id}  {when}  {info.items:>3} items{preview}")
    return lines


async def _cancel_turn(harness: AgentOptHarness, task: "asyncio.Future[Any]") -> None:
    if not task.done():
        task.cancel()
    # Kill bash first so a worker thread blocked on the subprocess can finish promptly.
    harness.kill_running_processes()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    await harness.cancel()


async def run_turn_interruptible(
    harness: AgentOptHarness,
    text: str,
    *,
    install_sigint: bool = True,
) -> RunResult | None:
    """Run one turn; Ctrl+C cancels the turn via harness.cancel() and returns None instead of exiting."""
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(harness.run(text))
    interrupted = False

    def on_sigint() -> None:
        nonlocal interrupted
        interrupted = True
        task.cancel()

    installed = False  # loop.add_signal_handler path (POSIX)
    fallback_installed = False  # signal.signal path (Windows, where the loop API is unsupported)
    previous_handler: Any = None
    if install_sigint:
        try:
            previous_handler = signal.getsignal(signal.SIGINT)
        except (ValueError, OSError):
            previous_handler = None
        try:
            loop.add_signal_handler(signal.SIGINT, on_sigint)
            installed = True
        except NotImplementedError:
            # Windows asyncio loops do not implement add_signal_handler: route SIGINT
            # through the plain signal module and hop back onto the loop thread.
            try:
                signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(on_sigint))
                fallback_installed = True
            except (ValueError, OSError, RuntimeError):
                fallback_installed = False
        except (RuntimeError, ValueError):
            installed = False
    try:
        return await task
    except asyncio.CancelledError:
        await _cancel_turn(harness, task)
        if not interrupted:
            raise  # cancelled from outside (not Ctrl+C): clean up, then propagate
        return None
    except KeyboardInterrupt:
        # Fallback path when no loop signal handler could be installed (e.g. Windows).
        await _cancel_turn(harness, task)
        return None
    finally:
        if installed:
            with contextlib.suppress(Exception):
                loop.remove_signal_handler(signal.SIGINT)
        if (installed or fallback_installed) and previous_handler is not None:
            with contextlib.suppress(Exception):
                signal.signal(signal.SIGINT, previous_handler)


async def _repl_pick_model(harness: AgentOptHarness, prompt_session: Any, out: Console) -> None:
    try:
        models = await harness.list_models()
    except Exception as exc:
        out.print(f"[red]Could not list models: {exc}[/red]")
        return
    if not models:
        out.print("No models available.")
        return
    out.print(f"Current model: [bold]{harness.config.model}[/bold]")
    for line in format_model_choices(models, harness.config.model):
        out.print(line, markup=False, highlight=False)
    try:
        answer = await asyncio.to_thread(prompt_session.prompt, "Pick a model (number or ID, Enter to cancel): ")
    except (EOFError, KeyboardInterrupt):
        out.print("Cancelled.")
        return
    try:
        choice = resolve_model_choice(answer, models)
    except ValueError as exc:
        out.print(f"[red]{exc}[/red]")
        return
    if choice is None:
        out.print("Model unchanged.")
        return
    await _repl_set_model(harness, choice, out, models=models)


async def _repl_set_model(
    harness: AgentOptHarness, model_id: str, out: Console, *, models: list[ModelEntry] | None = None
) -> None:
    harness.config.model = model_id
    await harness.reset_sdk_session()
    out.print(f"Switched model to {model_id} (applies on next turn).")
    if harness.config.reasoning_effort and models is not None:
        entry = next((m for m in models if m.id == model_id), None)
        if entry is not None and not entry.supports_reasoning_effort:
            out.print(f"[yellow]{model_id} does not advertise reasoning_effort; consider /effort off.[/yellow]")


async def handle_repl_command(
    harness: AgentOptHarness,
    cmd: str,
    arg: str,
    *,
    out: Console,
    prompt_session: Any = None,
    provider: LocalSkillProvider | None = None,
    active_md: str | None = None,
) -> bool:
    """Execute one slash command. Returns False when the REPL should exit."""
    if cmd in ("exit", "quit"):
        return False
    if cmd == "help":
        out.print(REPL_HELP)
    elif cmd == "status":
        out.print(harness.meter.format_line())
        out.print(
            f"model: {harness.config.model}  effort: {harness.config.reasoning_effort or 'off'}  "
            f"session: {harness.session_dir}"
        )
    elif cmd == "transcript":
        out.print(str(harness.transcript.path))
    elif cmd == "model":
        if arg:
            await _repl_set_model(harness, arg, out)
        elif prompt_session is not None:
            await _repl_pick_model(harness, prompt_session, out)
        else:
            out.print(f"Current model: {harness.config.model}")
    elif cmd == "effort":
        if not arg:
            out.print(f"Current effort: {harness.config.reasoning_effort or 'off'}. Usage: /effort <{'|'.join(EFFORT_CHOICES)}>")
            return True
        try:
            effort = parse_effort(arg)
        except ValueError as exc:
            out.print(f"[red]{exc}[/red]")
            return True
        harness.config.reasoning_effort = effort
        await harness.reset_sdk_session()
        out.print(f"Reasoning effort set to {effort or 'off'} (applies on next turn; conversation kept).")
    elif cmd == "skills":
        lines = format_skill_lines(provider, active_md)
        if not lines:
            out.print("No skills loaded. Start with --skills PATH or --skill-file SKILL.md.")
        for line in lines:
            out.print(line, markup=False, highlight=False)
    elif cmd == "sessions":
        sessions = list_sessions(harness.config.workdir, limit=10)
        if not sessions:
            out.print("No sessions recorded for this directory.")
        for line in format_session_lines(sessions, current=harness.session_dir):
            out.print(line, markup=False, highlight=False)
        if sessions:
            out.print("[dim]Resume one later with: agentopt --resume <id>[/dim]")
    elif cmd == "clear":
        new_dir = make_session_dir(harness.config.workdir)
        await harness.switch_session(new_dir)
        out.print(f"Started new session {new_dir.name}.")
    else:
        out.print(f"[red]Unknown command /{cmd}.[/red] {REPL_HELP}")
    return True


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
        profile=_profile_from_args(args),
        **_mcp_runtime_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args) or RuntimeConfig().shell,
    )
    out = Console()
    err = Console(stderr=True)
    prompt_session: PromptSession[str] = PromptSession()

    out.print(f"[bold]agentopt {__version__}[/bold] [dim](model={cfg.model}, session={session_dir.name})[/dim]")
    out.print(f"[dim]{REPL_HELP}. Ctrl+C interrupts a turn; Ctrl+D exits.[/dim]")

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
            except EOFError:
                break
            except KeyboardInterrupt:
                out.print("[dim](Ctrl+D or /exit to quit)[/dim]")
                continue
            text = user_input.strip()
            if not text:
                continue
            parsed = parse_repl_command(text)
            if parsed is not None:
                if not await handle_repl_command(
                    harness,
                    parsed[0],
                    parsed[1],
                    out=out,
                    prompt_session=prompt_session,
                    provider=provider,
                    active_md=active_md,
                ):
                    break
                continue

            res = await run_turn_interruptible(harness, text)
            out.print()
            if res is None:
                err.print("[yellow]Interrupted.[/yellow] [dim]Turn cancelled; back at the prompt.[/dim]")
                continue
            err.print(f"[dim]{harness.meter.format_line()}[/dim]")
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
        elif args.subcommand == "accounts":
            code = _cmd_accounts(args)
        elif args.subcommand == "models":
            code = asyncio.run(_cmd_models(args))
        elif args.subcommand == "quota":
            code = asyncio.run(_cmd_quota(args))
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
        elif args.subcommand == "distill":
            code = asyncio.run(_cmd_distill(args))
        elif args.subcommand == "envgen":
            code = asyncio.run(_cmd_envgen(args))
        elif args.subcommand == "bench":
            code = asyncio.run(_cmd_bench(args))
        elif args.subcommand == "mine":
            code = asyncio.run(_cmd_mine(args))
        elif args.subcommand == "mcp":
            code = run_mcp_command(args)
        elif args.subcommand == "adopt":
            code = _cmd_adopt(args)
        elif args.prompt is not None:
            code = asyncio.run(_cmd_headless(args))
        else:
            code = asyncio.run(_cmd_repl(args))
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        except Exception:
            pass
        finally:
            os.close(devnull)
        code = 0
    except KeyboardInterrupt:
        code = 130
    except McpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
