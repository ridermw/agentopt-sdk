"""Interactive REPL for agentopt: slash commands, the /model picker, and Ctrl+C-interruptible turns."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape

from agentopt import __version__
from agentopt.auth import ModelEntry
from agentopt.config import RuntimeConfig, SessionInfo, list_sessions, make_session_dir
from agentopt.harness import AgentOptHarness, RunResult
from agentopt.permissions import PermissionPolicy
from agentopt.skills import LocalSkillProvider
from agentopt.terminal import sanitize_terminal_text


REPL_HELP = (
    "Commands: /account [selector], /model [id], /effort <low|medium|high|off>, /skills, /sessions, /clear, "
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
    await asyncio.to_thread(harness.kill_running_processes)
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


async def _repl_account(harness: AgentOptHarness, selector: str, prompt_session: Any, out: Console) -> None:
    try:
        if not selector:
            rows = await harness.list_accounts()
            if not rows:
                out.print("No accounts known to the Copilot SDK.")
                return
            for i, row in enumerate(rows, 1):
                out.print(sanitize_terminal_text(f"{'*' if row.active else ' '} {i}. {row.account_id}  {row.host}  {row.login}"), markup=False)
            if prompt_session is None:
                return
            answer = await asyncio.to_thread(prompt_session.prompt, "Pick an account (number, Enter to cancel): ")
            if not answer.strip():
                return
            if not answer.strip().isdecimal() or not 1 <= int(answer) <= len(rows):
                raise ValueError(f"Pick a number between 1 and {len(rows)}.")
            selector = rows[int(answer) - 1].account_id
        selected = await harness.switch_account(selector)
        out.print(sanitize_terminal_text(f"Switched account to {selected.account_id} (conversation kept)."), markup=False)
    except (EOFError, KeyboardInterrupt):
        out.print("Cancelled.")
    except Exception as exc:
        out.print(sanitize_terminal_text(f"Could not switch account: {exc}"), markup=False)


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
        out.print(sanitize_terminal_text(line), markup=False, highlight=False)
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
    live = await harness.set_model(model_id)
    status = "live in-session" if live else "applies on next turn"
    out.print(f"Switched model to {model_id} ({status}).")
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
    elif cmd == "account":
        await _repl_account(harness, arg, prompt_session, out)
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
        live = await harness.set_model(reasoning_effort=effort)
        status = "live in-session" if live else "applies on next turn"
        out.print(f"Reasoning effort set to {effort or 'off'} ({status}; conversation kept).")
    elif cmd == "skills":
        lines = format_skill_lines(provider, active_md)
        if not lines:
            out.print("No skills loaded. Start with --skills PATH or --skill-file SKILL.md.")
        for line in lines:
            out.print(sanitize_terminal_text(line), markup=False, highlight=False)
    elif cmd == "sessions":
        sessions = list_sessions(harness.config.workdir, limit=10)
        if not sessions:
            out.print("No sessions recorded for this directory.")
        for line in format_session_lines(sessions, current=harness.session_dir):
            out.print(sanitize_terminal_text(line), markup=False, highlight=False)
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

    from agentopt.cli import (
        _budget_kwargs,
        _load_skills_from_args,
        _make_observer,
        _mcp_runtime_kwargs,
        _select_session,
        _shell_from_args,
    )

    cwd = Path.cwd()
    session_dir = _select_session(args, cwd)
    provider, active_md = _load_skills_from_args(args)
    cfg = RuntimeConfig(
        account=args.account,
        model=args.model or RuntimeConfig().model,
        workdir=cwd,
        bash_timeout_s=args.timeout,
        permission_mode=args.permissions or "interactive",
        reasoning_effort=args.effort,
        copilot_home=args.copilot_home,
        **_mcp_runtime_kwargs(args),
        enable_view_media=bool(getattr(args, "view_media", False)),
        shell=_shell_from_args(args) or RuntimeConfig().shell,
        **_budget_kwargs(args),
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
                err.print(f"[red]{escape(sanitize_terminal_text(str(e)))}[/red]")
    return 0
