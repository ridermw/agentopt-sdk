"""CLI entrypoint for hammer."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hammer import __version__
from hammer.auth import (
    detect_auth_source, get_auth_status, get_quota, list_accounts, list_models,
    login_copilot, logout_copilot, switch_account,
)
from hammer.config import (
    RuntimeConfig,
    copilot_state_dir,
    default_account,
    default_permissions,
    default_sandbox,
    discover_mcp_config_path,
    find_latest_session,
    load_mcp_config,
    make_session_dir,
    resolve_session_dir,
)
from hammer.sandbox import SANDBOX_CHOICES
from hammer.distill import DEFAULT_MAX_FILE_CHARS, DEFAULT_MAX_TOTAL_CHARS, distill_skill, resolve_out_path
from hammer.eval_runner import run_eval_suite, write_suite_report
from hammer.evalopt import evolve_evaluator, load_preference_pairs
from hammer.evaluators import CopilotSdkTextCaller, EvaluatorSpec
from hammer.harness import HammerHarness
from hammer.mcp_bridge import McpError, add_mcp_arguments, run_mcp_command
from hammer.skillopt import optimize_skill
from hammer.skills import (
    SKILL_INSTALL_TARGETS,
    LocalSkillProvider,
    bundled_skill_path,
    install_bundled_skill,
)
from hammer.sleep import (
    adopt_staged_proposal,
    digests_to_tasks,
    find_latest_staged_proposal,
    harvest_sessions,
    stage_skill_proposal,
)
from hammer.repl import (
    REPL_HELP,
    _cmd_repl,
    format_model_choices,
    format_session_lines,
    format_skill_lines,
    handle_repl_command,
    parse_effort,
    parse_repl_command,
    resolve_model_choice,
    run_turn_interruptible,
)
from hammer.tasks import load_task_suite
from hammer.terminal import TerminalSanitizer, sanitize_terminal_text

# The interactive REPL lives in hammer.repl; these names stay importable from hammer.cli.
__all__ = [
    "REPL_HELP",
    "format_model_choices",
    "format_session_lines",
    "format_skill_lines",
    "handle_repl_command",
    "main",
    "parse_effort",
    "parse_repl_command",
    "resolve_model_choice",
    "run_turn_interruptible",
]


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return ivalue


def _nonneg_float(value: str) -> float:
    fvalue = float(value)
    if not math.isfinite(fvalue) or fvalue < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative finite number (got {value!r})")
    return fvalue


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
        "or powershell (default: HAMMER_SHELL or auto).",
    )


def _shell_from_args(args: argparse.Namespace) -> str | None:
    """Explicit --shell value, or None to fall back to HAMMER_SHELL / auto."""
    value = getattr(args, "shell", None)
    return str(value) if value else None


def _mcp_config_path_from_args(args: argparse.Namespace) -> Path | None:
    """Explicit --mcp-config, else $HAMMER_MCP_CONFIG, else ~/.hammer/mcp.json when present."""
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


_BUDGET_SPECS = (
    ("--max-turns", _positive_int, "N", "Stop a prompt cleanly after N model turns (default: unlimited)."),
    ("--max-tokens", _positive_int, "N", "Stop a prompt cleanly once input+output tokens reach N (default: unlimited)."),
)
_TIMING_SPECS = (
    ("--turn-timeout", _nonneg_float, "SECONDS", "Per-prompt timeout in seconds (0 = unlimited; default: HAMMER_TURN_TIMEOUT or 3600)."),
    ("--heartbeat", _nonneg_float, "SECONDS", "Tool execution heartbeat interval in seconds (0 = off; default: HAMMER_HEARTBEAT or 30)."),
)


def _add_option_specs(
    p: argparse.ArgumentParser,
    specs: tuple[tuple[str, Any, str, str], ...],
    *,
    default: Any = None,
) -> None:
    for flag, typ, metavar, help_text in specs:
        p.add_argument(flag, type=typ, default=default, metavar=metavar, help=help_text)


def _add_budget_args(p: argparse.ArgumentParser, *, default: Any = None) -> None:
    """--max-turns / --max-tokens: per-prompt budgets that stop a headless worker cleanly."""
    _add_option_specs(p, _BUDGET_SPECS, default=default)


def _budget_kwargs(args: argparse.Namespace) -> dict[str, int | None]:
    return {"max_turns": getattr(args, "max_turns", None), "max_tokens": getattr(args, "max_tokens", None)}


def _add_timing_args(p: argparse.ArgumentParser, *, default: Any = None) -> None:
    """--turn-timeout / --heartbeat: long-turn ceiling and universal tool progress heartbeats."""
    _add_option_specs(p, _TIMING_SPECS, default=default)


def _timing_kwargs(args: argparse.Namespace) -> dict[str, float]:
    out: dict[str, float] = {}
    if getattr(args, "turn_timeout", None) is not None:
        out["turn_timeout_s"] = float(args.turn_timeout)
    if getattr(args, "heartbeat", None) is not None:
        out["heartbeat_interval_s"] = float(args.heartbeat)
    return out


def _vision_kwargs(args: argparse.Namespace) -> dict[str, int]:
    if getattr(args, "max_inline_images", None) is not None:
        return {"max_inline_images": int(args.max_inline_images)}
    return {}


def _add_sandbox_args(p: argparse.ArgumentParser, *, subcommand: bool = False) -> None:
    """--sandbox / --sandbox-no-network / --sandbox-allow: Tier 1 native OS sandbox."""
    default_mode = argparse.SUPPRESS if subcommand else None
    default_flag = argparse.SUPPRESS if subcommand else False
    allow_dest = "command_sandbox_allow" if subcommand else "sandbox_allow"
    allow_default: Any = argparse.SUPPRESS if subcommand else []
    p.add_argument(
        "--sandbox",
        choices=list(SANDBOX_CHOICES),
        default=default_mode,
        help="Native OS sandbox for child shell commands: off (default) or os (Seatbelt/bwrap, fail-closed; env: HAMMER_SANDBOX).",
    )
    p.add_argument(
        "--sandbox-no-network",
        action="store_true",
        default=default_flag,
        help="With --sandbox os: block outbound network access for child shell commands.",
    )
    p.add_argument(
        "--sandbox-allow",
        dest=allow_dest,
        metavar="PATH",
        action="append",
        default=allow_default,
        help="With --sandbox os: allow extra read/write path outside workdir (repeatable).",
    )


def _sandbox_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mode = getattr(args, "sandbox", None)
    if mode is not None:
        out["sandbox"] = mode
    else:
        env_mode = default_sandbox()
        if env_mode != "off":
            out["sandbox"] = env_mode
    if getattr(args, "sandbox_no_network", False):
        out["sandbox_no_network"] = True
    allows = tuple(str(p) for p in (getattr(args, "sandbox_allow", None) or ()) if str(p).strip())
    if allows:
        out["sandbox_allow"] = allows
    return out


class _RootParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        # Argparse parses subcommands in a fresh namespace. Keep their skill
        # paths separate until both sides of the command have been parsed.
        parsed.skills = parsed.skills + vars(parsed).pop("command_skills", [])
        parsed.sandbox_allow = list(parsed.sandbox_allow) + list(vars(parsed).pop("command_sandbox_allow", []))
        return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = _RootParser(
        prog="hammer",
        description="Minimal Freehand-style coding agent harness built natively on the GitHub Copilot SDK.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"hammer {__version__}")
    parser.add_argument("-p", "--prompt", help="Run one task headlessly and print the final reply on stdout.")
    parser.add_argument("-c", "--continue", dest="continue_last", action="store_true", help="Resume last session in cwd.")
    parser.add_argument("--resume", metavar="SESSION_ID", help="Resume a specific session by ID or prefix.")
    parser.add_argument("--model", help="Copilot model ID (default: HAMMER_MODEL or 'auto').")
    parser.add_argument("--effort", choices=["low", "medium", "high"], help="Optional reasoning effort.")
    parser.add_argument(
        "--permissions",
        choices=["interactive", "auto", "deny"],
        default=None,
        help="Tool permission policy (default: HAMMER_PERMISSIONS or interactive in REPL, auto with -p).",
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Auto-approve tool calls (shorthand for --permissions auto; still respects enterprise managed approval).",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Default bash command timeout in seconds (default: 120).")
    parser.add_argument("--skills", action="append", type=Path, default=[], help="Skill directory or SKILL.md path (repeatable).")
    parser.add_argument("--skill-file", type=Path, help="Pin a single SKILL.md directly into the session prompt.")
    parser.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON result for headless -p runs.")
    parser.add_argument(
        "--stream-json", action="store_true",
        help="With -p: stream newline-delimited JSON events to stdout, ending with a 'result' event.",
    )
    _add_budget_args(parser)
    _add_timing_args(parser)
    parser.add_argument(
        "--mcp-config", type=Path,
        help="MCP servers JSON ({'mcpServers': {...}} or a direct mapping; default: ~/.hammer/mcp.json if present).",
    )
    parser.add_argument(
        "--mcp-native", action="store_true",
        help="Attach MCP servers to the SDK session as native tools instead of the 1-tool `hammer mcp` shell bridge.",
    )
    parser.add_argument(
        "--view-media", action="store_true",
        help="Opt in to a second tool, view_media, that shows image files (PNG/JPEG/GIF/WebP) natively to the model.",
    )
    parser.add_argument(
        "--max-inline-images", type=_positive_int, default=None, metavar="N",
        help="Keep at most N inline images in context, pruning older ones to on-disk paths (default: HAMMER_MAX_INLINE_IMAGES or unlimited).",
    )

    _add_shell_arg(parser)
    _add_sandbox_args(parser)
    sub = parser.add_subparsers(dest="subcommand", parser_class=argparse.ArgumentParser)

    p_sandbox = sub.add_parser("sandbox", help="Install or inspect the Windows OS sandbox executor.")
    sandbox_sub = p_sandbox.add_subparsers(dest="sandbox_action", required=True)
    sandbox_sub.add_parser("install", help="Download and verify the Microsoft MXC executor.")
    sandbox_sub.add_parser("status", help="Check MXC, PowerShell 7, and host support.")

    p_acp = sub.add_parser("acp", help="Serve Agent Client Protocol v1 over stdio.")
    p_acp.add_argument("--model", default=argparse.SUPPRESS, help="Copilot model ID.")
    _add_shell_arg(p_acp, default=argparse.SUPPRESS)
    _add_sandbox_args(p_acp, subcommand=True)
    p_acp.add_argument("--skills", dest="command_skills", metavar="SKILLS", action="append", type=Path, default=argparse.SUPPRESS,
                       help="Include local skills as prompt text (repeatable).")
    p_acp.add_argument("--skill-file", type=Path, default=argparse.SUPPRESS, help="Pin a skill into the prompt.")
    p_acp.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Copilot SDK state directory.")

    p_login = sub.add_parser("login", help="Sign in to GitHub Copilot using device-code OAuth.")
    p_login.add_argument("--allow-plaintext", action="store_true", help="Consent in advance to storing the sign-in file.")
    p_login.add_argument("--host", help="GitHub host (default: HAMMER_GITHUB_HOST, GH_HOST, or https://github.com).")
    p_login.add_argument("--no-browser", action="store_true", help="Print the verification URL without opening a browser.")
    p_login.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")

    p_accounts = sub.add_parser("accounts", help="List or select accounts known to the Copilot SDK.")
    p_accounts.add_argument("action", nargs="?", choices=["list", "use"], default="list")
    p_accounts.add_argument("selector", nargs="?")
    p_accounts.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS)
    p_accounts.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS)

    p_logout = sub.add_parser("logout", help="Sign out of the local Copilot SDK state directory.")
    p_logout.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")

    p_models = sub.add_parser("models", help="List models available on your GitHub Copilot subscription.")
    p_models.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")

    p_quota = sub.add_parser("quota", help="Show current GitHub Copilot quota usage.")
    p_quota.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="Print raw quota JSON.")
    p_quota.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")

    p_check = sub.add_parser("check", help="Run a live end-to-end check (auth, models, bash tool, meter).")
    p_check.add_argument("--model", default="auto", help="Model ID to test (default: auto).")
    p_check.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")

    p_eval = sub.add_parser("eval", help="Run a task suite on HammerHarness and score every trajectory.")
    p_eval.add_argument("--suite", required=True, type=Path, help="Path to tasks.jsonl or tasks.json.")
    p_eval.add_argument("--split", choices=["train", "dev", "test"], help="Filter tasks to one split.")
    p_eval.add_argument("--skills", dest="command_skills", metavar="SKILLS", action="append", type=Path, default=[], help="Skill directory or SKILL.md path (repeatable).")
    p_eval.add_argument("--skill-file", type=Path, help="Pin a single SKILL.md into every task prompt.")
    p_eval.add_argument("--judge", type=Path, help="Path to an EvalOpt EvaluatorSpec JSON file.")
    p_eval.add_argument("--model", default="auto", help="Executor model ID (default: auto).")
    p_eval.add_argument("--judge-model", help="Optional judge model ID override.")
    p_eval.add_argument("--no-isolate", action="store_true", help="Run tasks in cwd instead of fresh temp directories.")
    p_eval.add_argument("--out", type=Path, help="Write JSON report to this path.")
    p_eval.add_argument("--copilot-home", type=Path, default=argparse.SUPPRESS, help="Override Copilot SDK state directory.")
    _add_budget_args(p_eval, default=argparse.SUPPRESS)
    p_eval.add_argument(
        "--mcp-config", type=Path, default=argparse.SUPPRESS,
        help="MCP servers JSON ({'mcpServers': {...}} or a direct mapping).",
    )
    p_eval.add_argument(
        "--mcp-native", action="store_true", default=argparse.SUPPRESS,
        help="Attach MCP servers as native SDK tools instead of the `hammer mcp` shell bridge.",
    )
    p_eval.add_argument(
        "--view-media", action="store_true", default=argparse.SUPPRESS,
        help="Opt in to the view_media image tool for every task.",
    )
    p_eval.add_argument(
        "--max-inline-images", type=_positive_int, default=argparse.SUPPRESS, metavar="N",
        help="Keep at most N inline images in context during eval rollouts.",
    )
    _add_parallel_args(p_eval)

    _add_shell_arg(p_eval, default=argparse.SUPPRESS)
    _add_sandbox_args(p_eval, subcommand=True)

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
    _add_parallel_args(p_opt)

    _add_shell_arg(p_opt, default=argparse.SUPPRESS)
    _add_sandbox_args(p_opt, subcommand=True)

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

    p_envgen = sub.add_parser(
        "envgen", help="Build a failure behavior map and synthesize probed tasks with verifiers (EnvOpt-lite)."
    )
    src = p_envgen.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-report", type=Path, help="An `hammer eval --out` JSON report.")
    src.add_argument("--from-sessions", action="store_true", help="Harvest failures from local hammer sessions.")
    p_envgen.add_argument("--project", type=Path, help="With --from-sessions, only harvest sessions started in this path.")
    p_envgen.add_argument("--suite", type=Path, help="Optional suite used to attach task tags/prompts to report failures.")
    p_envgen.add_argument("--out", required=True, type=Path, help="Output tasks JSONL (behavior_map.json is written alongside).")
    p_envgen.add_argument("--count", type=int, default=6, help="Number of tasks to synthesize (default: 6).")
    p_envgen.add_argument("--model", default="auto", help="Model ID used for synthesis (default: auto).")
    p_envgen.add_argument("--append", action="store_true", help="Append to --out, skipping task IDs already present.")
    p_envgen.add_argument("--max-sessions", type=int, default=50, help="Max sessions to harvest (default: 50).")
    p_envgen.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")

    p_bench = sub.add_parser(
        "bench", help="SkillLens-style transfer matrix: baseline plus each skill variant on each model."
    )
    p_bench.add_argument("--suite", required=True, type=Path, help="Task suite JSONL/JSON.")
    p_bench.add_argument("--models", required=True, help="Comma-separated model IDs, e.g. M1,M2.")
    p_bench.add_argument("--skill-file", action="append", type=Path, default=[], help="Pinned SKILL.md variant (repeatable).")
    p_bench.add_argument("--skills", dest="command_skills", metavar="SKILLS", action="append", type=Path, default=[], help="SkillProvider directory variant (repeatable).")
    p_bench.add_argument("--split", choices=["train", "dev", "test"], default="dev", help="Suite split to evaluate (default: dev).")
    p_bench.add_argument("--judge", type=Path, help="Optional EvaluatorSpec JSON for open-ended scoring.")
    p_bench.add_argument("--out", type=Path, default=Path("bench.json"), help="Output JSON (default: bench.json).")
    p_bench.add_argument("--copilot-home", type=Path, help="Override Copilot SDK state directory.")
    _add_parallel_args(p_bench, default_workers=2)

    _add_shell_arg(p_bench, default=argparse.SUPPRESS)
    _add_sandbox_args(p_bench, subcommand=True)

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
    p_ing = mine_sub.add_parser("ingest", help="Unblind rater answers into PreferencePair JSONL.")
    p_ing.add_argument("--mining-dir", required=True, type=Path, help="Directory written by `mine select`.")
    p_ing.add_argument("--answers", required=True, type=Path, help="Rater answers JSON/JSONL ({question_id, rater, answer}).")
    p_ing.add_argument("--out", required=True, type=Path, help="Output pairs JSONL for `hammer evalopt --pairs`.")

    p_mcp = sub.add_parser(
        "mcp", help="Shell bridge to MCP servers: list, tools <server>, call <server> <tool> <json>."
    )
    add_mcp_arguments(p_mcp)

    p_adopt = sub.add_parser("adopt", help="Apply a staged skill proposal to its target SKILL.md (with .bak backup).")
    p_adopt.add_argument("--staged", type=Path, help="Proposal directory (default: latest under ~/.hammer/staged/).")

    p_skill = sub.add_parser("skill", help="Print the path to hammer's bundled agent skill, or install it for OpenCode/Copilot CLI.")
    p_skill.add_argument("--install", action="store_true", help="Install SKILL.md into local agent skill directories.")
    p_skill.add_argument(
        "--target",
        choices=("auto", *SKILL_INSTALL_TARGETS, "all"),
        default="auto",
        help="Destination for --install (default: auto-detect existing ~/.config/opencode, ~/.copilot, ~/.claude, ~/.agents).",
    )
    p_skill.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output.")

    for p in (parser, p_acp, p_logout, p_check, p_quota, p_models, p_eval, p_evalopt, p_opt, p_sleep, p_distill, p_envgen, p_bench, p_sel):
        p.add_argument("--account", metavar="SELECTOR", default=default_account() if p is parser else argparse.SUPPRESS,
                       help="Copilot account ID, unique login, or host:login (default: HAMMER_ACCOUNT).")
    for p in (p_acp, p_eval, p_bench, p_opt, p_sleep):
        _add_timing_args(p, default=argparse.SUPPRESS)

    return parser


def _safe(value: Any) -> str:
    """Untrusted text made safe for a rich console: no terminal escapes, no rich markup."""
    return escape(sanitize_terminal_text(str(value)))


STREAM_JSON_EVENTS = frozenset(
    {
        "reasoning_delta",
        "text_delta",
        "tool_start",
        "tool_heartbeat",
        "tool_done",
        "meter",
        "transcript_edit",
        "transcript_rollback",
        "error",
    }
)


def _emit_json_line(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _make_stream_json_observer() -> Any:
    """Observer for --stream-json: one JSON object per line on stdout as events happen."""

    def observe(kind: str, data: dict[str, Any]) -> None:
        if kind in STREAM_JSON_EVENTS:
            _emit_json_line({**data, "type": kind})

    return observe


def _make_observer(
    err_console: Console,
    *,
    stream_text_to: Console | None,
    thinking_state: dict[str, bool] | None = None,
) -> Any:
    sanitizer = TerminalSanitizer()
    thought_sanitizer = TerminalSanitizer()

    def _end_thought() -> None:
        if thinking_state and thinking_state.get("in_thought"):
            err_console.print()
            thinking_state["in_thought"] = False

    def observe(kind: str, data: dict[str, Any]) -> None:
        nonlocal sanitizer, thought_sanitizer
        if kind == "turn_start":
            _end_thought()
            sanitizer = TerminalSanitizer()
            thought_sanitizer = TerminalSanitizer()
        elif kind == "reasoning_delta":
            if thinking_state and thinking_state.get("enabled"):
                chunk = thought_sanitizer.feed(data["delta"])
                if chunk:
                    if not thinking_state.get("in_thought"):
                        err_console.print("[dim]thinking: [/dim]", end="")
                        thinking_state["in_thought"] = True
                    err_console.print(chunk, style="dim", end="", markup=False, highlight=False)
        elif kind == "text_delta" and stream_text_to is not None:
            _end_thought()
            stream_text_to.print(sanitizer.feed(data["delta"]), end="", markup=False, highlight=False)
        elif kind == "tool_start":
            _end_thought()
            desc = escape(sanitize_terminal_text(str(data.get("description") or data.get("command", ""))))
            if data.get("background_after_s"):
                limit = f"background after {data['background_after_s']}s"
            elif data.get("timeout_s"):
                limit = f"timeout {data['timeout_s']}s"
            else:
                limit = str(data.get("tool") or "tool")
            err_console.print(f"[cyan]$ {desc}[/cyan] [dim]({limit})[/dim]")
        elif kind == "tool_heartbeat":
            _end_thought()
            elapsed = float(data.get("elapsed_s") or 0)
            if data.get("background_after_s"):
                limit = f"background after {data['background_after_s']}s"
            elif data.get("timeout_s"):
                limit = f"timeout {data['timeout_s']}s"
            else:
                limit = str(data.get("tool") or "tool")
            err_console.print(f"[dim]  ... still running ({elapsed:.0f}s / {limit})[/dim]")
        elif kind == "tool_done":
            _end_thought()
            rc = data.get("exit_code")
            if data.get("backgrounded"):
                status = "running in background"
            else:
                status = "timeout" if data.get("timed_out") else f"exit {rc}"
            err_console.print(f"[dim]  -> {status} ({data.get('elapsed_s', 0):.2f}s)[/dim]")
        elif kind == "transcript_edit":
            _end_thought()
            if data.get("valid"):
                err_console.print(
                    f"[yellow][transcript][/yellow] adopted edit "
                    f"({data['items_before']} -> {data['items_after']} items)"
                )
            else:
                err_console.print(f"[red][transcript][/red] invalid edit ignored: {_safe(data.get('error'))}")
        elif kind == "transcript_rollback":
            _end_thought()
            err_console.print(f"[red][transcript][/red] rolled back edit: {_safe(data.get('error'))}")
        elif kind == "error":
            _end_thought()
            err_console.print(f"[red][error][/red] {_safe(data.get('message'))}")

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
            f"hammer runs the Copilot SDK runtime in isolated mode (keychain off), so your GitHub sign-in "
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
        host=args.host,
        allow_plaintext=allow,
        open_browser=not args.no_browser,
        on_device_code=show_code,
    )
    print(f"Signed in with GitHub Copilot as {status.login}.")
    return 0


async def _cmd_accounts(args: argparse.Namespace) -> int:
    state_dir = copilot_state_dir(args.copilot_home)
    if args.action == "use":
        if not args.selector:
            raise ValueError("Usage: hammer accounts use <selector>")
        selected = await switch_account(args.selector, state_dir)
        print(json.dumps(selected.to_dict(), indent=2) if args.as_json else f"Selected {selected.account_id} in the SDK session.")
    else:
        if args.selector is not None:
            raise ValueError("accounts list takes no selector.")
        accounts = await list_accounts(state_dir)
        if args.as_json:
            print(json.dumps([row.to_dict() for row in accounts], indent=2))
        else:
            table = Table("*", "accountId", "host", "login", "health")
            for row in accounts:
                table.add_row("*" if row.active else "", escape(row.account_id), escape(row.host),
                              escape(row.login), escape(row.health or "-"))
            Console().print(table)
    return 0


async def _cmd_logout(args: argparse.Namespace) -> int:
    await logout_copilot(copilot_state_dir(args.copilot_home), account=args.account)
    print("Signed out of GitHub Copilot.")
    return 0


async def _cmd_models(args: argparse.Namespace) -> int:
    models = await list_models(copilot_state_dir(args.copilot_home), account=args.account)
    for m in models:
        tag = " [reasoning_effort]" if m.supports_reasoning_effort else ""
        print(f"{m.id:32s} {m.name}{tag}")
    return 0


async def _cmd_quota(args: argparse.Namespace) -> int:
    snapshots = await get_quota(copilot_state_dir(args.copilot_home), account=args.account)
    if args.as_json:
        print(json.dumps(snapshots, indent=2))
    else:
        table = Table("Quota", "Remaining %", "Used / Entitlement", "Reset Date")
        for name, snapshot in sorted(snapshots.items()):
            entitlement = "unlimited" if snapshot["isUnlimitedEntitlement"] else snapshot["entitlementRequests"]
            reset = snapshot.get("resetDate")
            if reset is None and snapshot.get("resetDateEpochMs") is not None:
                reset = datetime.fromtimestamp(snapshot["resetDateEpochMs"] / 1000, timezone.utc).date().isoformat()
            table.add_row(
                escape(name), f"{snapshot['remainingPercentage']:g}%",
                f"{snapshot['usedRequests']} / {entitlement}", escape(reset or "-"),
            )
        Console().print(table)
    return 0


async def _cmd_check(args: argparse.Namespace) -> int:
    state_dir = copilot_state_dir(args.copilot_home)
    console = Console()
    passed, failed = "\u2713", "\u2717"
    try:
        (passed + failed).encode(console.encoding)
    except UnicodeEncodeError:
        passed, failed = "OK", "FAIL"
    console.print(f"hammer {__version__} check (state: {state_dir})")

    status = await get_auth_status(state_dir, account=args.account)
    if status.host or status.account_id:
        console.print(f"host: {status.host or '-'}  accountId: {status.account_id or '-'}", markup=False)
    if not status.authenticated:
        console.print(f"[red]{failed} auth:[/red] not signed in. Run `hammer login` (or set HAMMER_COPILOT_HOME).")
        return 1
    console.print(f"[green]{passed} auth:[/green] signed in as {escape(status.login)} (via {escape(detect_auth_source(state_dir))})")

    models = await list_models(state_dir, account=args.account)
    sample = ", ".join(m.id for m in models[:6])
    console.print(f"[green]{passed} models:[/green] {len(models)} listed ({sample})")

    cfg = RuntimeConfig(
        account=args.account,
        model=args.model,
        workdir=Path.cwd(),
        permission_mode="auto",
        copilot_home=state_dir,
        shell=_shell_from_args(args) or RuntimeConfig().shell,
    )
    async with HammerHarness(cfg, observer=_make_observer(Console(stderr=True), stream_text_to=None)) as harness:
        res = await harness.run(
            f"Use the {harness.shell_spec.tool_name} tool to run `echo hammer-check-ok` and then reply with "
            "only `hammer-check-ok`."
        )

    ok_tool = res.meter.get("tool_calls", 0) >= 1
    ok_reply = "hammer-check-ok" in res.reply
    ok_tokens = res.meter.get("input_tokens", 0) > 0
    console.print(f"[{'green' if ok_tool else 'red'}]{passed if ok_tool else failed} {harness.shell_spec.tool_name} tool:[/] calls={res.meter.get('tool_calls', 0)}")
    console.print(f"[{'green' if ok_reply else 'red'}]{passed if ok_reply else failed} reply:[/] {res.reply.strip()!r}")
    console.print(
        f"[{'green' if ok_tokens else 'red'}]{passed if ok_tokens else failed} meter:[/] "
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
        account=args.account,
        isolated_workdir=not args.no_isolate,
        observer=_make_observer(err, stream_text_to=None),
        workers=args.workers,
        rollouts_k=args.rollouts_k,
        **_mcp_runtime_kwargs(args),
        **_budget_kwargs(args),
        **_timing_kwargs(args),
        **_vision_kwargs(args),
        **_sandbox_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args),
    )

    table = Table(title=f"hammer eval ({report.passed}/{report.total} passed)")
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
        from hammer.provenance import config_digest

        mcp_kwargs = _mcp_runtime_kwargs(args)
        skills_fp = (
            {name: config_digest(entry.markdown) for name, entry in sorted(provider.skills.items())}
            if provider is not None
            else {}
        )
        write_suite_report(
            report,
            args.out,
            model=args.model,
            config={
                "suite": str(args.suite),
                "suite_digest": config_digest([t.to_dict() for t in tasks]),
                "split": args.split,
                "model": args.model,
                "judge_model": args.judge_model,
                "judge_digest": config_digest(judge_spec.to_dict()) if judge_spec is not None else None,
                "skills_digest": skills_fp,
                "active_skill_digest": config_digest(active_md) if active_md else None,
                "isolated_workdir": not args.no_isolate,
                "rollouts_k": args.rollouts_k,
                "shell": _shell_from_args(args),
                "view_media": bool(getattr(args, "view_media", False)),
                "mcp_mode": mcp_kwargs.get("mcp_mode"),
                "mcp_servers": sorted((mcp_kwargs.get("mcp_servers") or {}).keys()),
                **_budget_kwargs(args),
            },
        )
        out.print(f"Wrote report to {args.out}")
    return 0 if report.passed == report.total else 1


async def _cmd_evalopt(args: argparse.Namespace) -> int:
    seed = EvaluatorSpec.load(args.seed)
    pairs = load_preference_pairs(args.pairs)
    out = Console()
    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, account=args.account) as caller:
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
    err = Console(stderr=True)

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
        account=args.account,
        out_dir=args.out,
        observer=_make_observer(err, stream_text_to=None),
        workers=args.workers,
        rollouts_k=args.rollouts_k,
        shell=_shell_from_args(args),
        **_timing_kwargs(args),
        **_sandbox_kwargs(args),
    )

    table = Table(title="hammer optimize")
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
        out.print("No local hammer sessions found to harvest.")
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
    err = Console(stderr=True)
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
        account=args.account,
        observer=_make_observer(err, stream_text_to=None),
        **_timing_kwargs(args),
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
    out.print(f"Review {staged.candidate_skill_path} and run `hammer adopt` to apply.")
    return 0


async def _cmd_distill(args: argparse.Namespace) -> int:
    out_path = resolve_out_path(args.out)
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; pass --force to overwrite.", file=sys.stderr)
        return 1
    out = Console()
    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, account=args.account) as caller:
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
    from hammer.envgen import run_envgen, signals_from_report, signals_from_sessions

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

    async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, account=args.account) as caller:
        res = await run_envgen(
            signals, caller, out=args.out, source=source, count=args.count, model=args.model, append=args.append
        )

    table = Table(title=f"hammer envgen behavior map ({res.behavior_map.total_signals} signals)")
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
    from hammer.bench import (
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
        account=args.account,
        observer=_make_observer(err, stream_text_to=None),
        on_cell=on_cell,
        shell=_shell_from_args(args),
        **_timing_kwargs(args),
        **_sandbox_kwargs(args),
    )
    out.print(render_bench_table(result))
    out.print(render_efficiency_table(result))
    for c in result.negative_transfers:
        out.print(f"[red]negative transfer:[/red] {c.skill} on {c.model} ({c.delta_hard:+.3f} hard)")
    from hammer.provenance import config_digest

    def _variant_fingerprint(v: Any) -> dict[str, Any]:
        prov = v.provider()
        return {
            "name": v.name,
            "markdown_digest": config_digest(v.markdown) if v.markdown is not None else None,
            "provider_skills": (
                {n: config_digest(e.markdown) for n, e in sorted(prov.skills.items())}
                if prov is not None
                else {}
            ),
        }

    write_bench_result(
        result,
        args.out,
        config={
            "suite": str(args.suite),
            "suite_digest": config_digest([t.to_dict() for t in tasks]),
            "split": args.split,
            "models": models,
            "variants": [_variant_fingerprint(v) for v in variants],
            "judge_digest": config_digest(judge_spec.to_dict()) if judge_spec is not None else None,
            "rollouts_k": args.rollouts_k,
            "shell": _shell_from_args(args),
        },
    )
    out.print(f"Wrote bench results to {args.out}")
    return 0


async def _cmd_mine(args: argparse.Namespace) -> int:
    from hammer.mine import load_pool, run_ingest, run_select

    out = Console()
    if args.mine_command == "select":
        pool = load_pool(args.pool)
        judges = [EvaluatorSpec.load(p) for p in args.judge]
        if judges:
            async with CopilotSdkTextCaller(model=args.model, copilot_home=args.copilot_home, account=args.account) as caller:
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
        print("No staged skill proposals found under ~/.hammer/staged/.", file=sys.stderr)
        return 1
    target, backup = adopt_staged_proposal(proposal_dir)
    print(f"Adopted staged skill into {target}")
    if backup is not None:
        print(f"Backed up previous skill to {backup}")
    return 0


def _cmd_skill(args: argparse.Namespace) -> int:
    src = bundled_skill_path()
    if args.install:
        installed = install_bundled_skill(args.target)
        if args.as_json:
            print(json.dumps({"source": str(src), "installed": [str(p) for p in installed]}, indent=2))
        else:
            for dest in installed:
                print(f"Installed hammer skill to {dest}")
        return 0
    if args.as_json:
        print(json.dumps({"path": str(src)}, indent=2))
    else:
        print(src)
    return 0


def _wants_json(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "as_json", False) or getattr(args, "stream_json", False))


async def _cmd_acp(args: argparse.Namespace) -> int:
    from hammer.acp import AcpServer, serve_stdio

    cfg = RuntimeConfig(account=args.account, copilot_home=args.copilot_home, bash_timeout_s=args.timeout,
                        reasoning_effort=args.effort, **_budget_kwargs(args), **_timing_kwargs(args),
                        **_sandbox_kwargs(args))
    cfg.model = args.model or cfg.model
    cfg.shell = args.shell or cfg.shell
    provider, pinned = _load_skills_from_args(args)
    # Inline skills rather than exposing the SDK's additional skill tool.
    markdown = [entry.markdown for entry in provider.skills.values()] if provider else []
    if pinned:
        markdown.append(pinned)
    await serve_stdio(AcpServer(cfg, active_skill_markdown="\n\n".join(markdown)))
    return 0


def _resolve_permissions(args: argparse.Namespace, fallback: str) -> str:
    if getattr(args, "yolo", False):
        return "auto"
    if getattr(args, "permissions", None):
        return str(args.permissions)
    return default_permissions(fallback)


async def _cmd_headless(args: argparse.Namespace) -> int:
    cwd = Path.cwd()
    session_dir = _select_session(args, cwd)
    args.headless_session_dir = session_dir  # lets main() report it if the run fails
    provider, active_md = _load_skills_from_args(args)
    cfg = RuntimeConfig(
        account=args.account,
        model=args.model or RuntimeConfig().model,
        workdir=cwd,
        bash_timeout_s=args.timeout,
        permission_mode=_resolve_permissions(args, "auto"),
        reasoning_effort=args.effort,
        copilot_home=args.copilot_home,
        **_mcp_runtime_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args) or RuntimeConfig().shell,
        **_budget_kwargs(args),
        **_timing_kwargs(args),
        **_vision_kwargs(args),
        **_sandbox_kwargs(args),
    )
    err = Console(stderr=True)
    stream_json = bool(getattr(args, "stream_json", False))
    observer = _make_stream_json_observer() if stream_json else _make_observer(err, stream_text_to=None)
    async with HammerHarness(
        cfg,
        session_dir=session_dir,
        observer=observer,
        skill_provider=provider,
        active_skill_markdown=active_md,
    ) as harness:
        res = await harness.run(args.prompt)

    result = {
        "ok": True,
        "session_dir": str(res.session_dir),
        "reply": res.reply,
        "meter": res.meter,
        "reloads": res.reloads,
        "skills_read": res.skills_read,
        "errors": res.errors,
        "budget_exceeded": res.budget_exceeded,
    }
    if stream_json:
        _emit_json_line({"type": "result", **result})
    elif args.as_json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(sanitize_terminal_text(res.reply))
        err.print(f"[dim]{harness.meter.format_line()} | session {res.session_dir.name}[/dim]")
    return 0 if not res.errors else 1


def _emit_headless_json_error(args: argparse.Namespace, exc: BaseException) -> None:
    """Guarantee machine-readable output: a failed --json / --stream-json run still prints valid JSON."""
    message = str(exc) or type(exc).__name__
    if isinstance(exc, KeyboardInterrupt):
        message = "interrupted"
    session_dir = getattr(args, "headless_session_dir", None)
    payload = {"ok": False, "error": message, "session_dir": str(session_dir) if session_dir else None}
    try:
        if getattr(args, "stream_json", False):
            _emit_json_line({"type": "result", **payload, "errors": [message]})
        else:
            print(json.dumps(payload, indent=2), flush=True)
    except OSError:
        # The output stream is unavailable; preserve the original failure exit code.
        pass


def _cmd_sandbox(args: argparse.Namespace) -> int:
    from hammer.mxc import MxcError, get_mxc_status, install_mxc_executor

    if args.sandbox_action == "install":
        try:
            executable = install_mxc_executor()
        except MxcError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"Installed verified MXC executor: {executable}")
        return 0

    status = get_mxc_status()
    print(f"MXC version: {status.version}")
    print(f"Executor: {status.executable or 'not installed'}")
    if status.source:
        print(f"Source: {status.source}")
    print(f"Microsoft Authenticode: {status.signature}")
    print(f"Host probe: {status.probe}")
    print(f"PowerShell 7: {status.powershell_version or 'unavailable'}")
    if status.powershell:
        print(f"PowerShell executable: {status.powershell}")
    if status.error:
        print(f"error: {status.error}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    headless_json = args.subcommand is None and args.prompt is not None and _wants_json(args)
    try:
        if args.subcommand == "acp":
            code = asyncio.run(_cmd_acp(args))
        elif args.subcommand == "sandbox":
            code = _cmd_sandbox(args)
        elif args.subcommand == "login":
            code = asyncio.run(_cmd_login(args))
        elif args.subcommand == "accounts":
            code = asyncio.run(_cmd_accounts(args))
        elif args.subcommand == "logout":
            code = asyncio.run(_cmd_logout(args))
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
        elif args.subcommand == "skill":
            code = _cmd_skill(args)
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
    except KeyboardInterrupt as exc:
        if headless_json:
            _emit_headless_json_error(args, exc)
        code = 130
    except McpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    except Exception as exc:
        if headless_json:
            _emit_headless_json_error(args, exc)
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
