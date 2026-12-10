"""Core Copilot-SDK-native Freehand harness.

Runs inside CopilotClient(mode="empty") with:
  1. A minimal ~200-word runtime prompt (mode="replace", all ambient discovery off).
  2. One custom shell tool (bash on POSIX, powershell on Windows) with model-chosen timeout_s, optional background_after_s
     handoff, and middle-truncation (plus an opt-in view_media image tool).
  3. Policy-compliant permissions.on_request + fetch_managed_settings=True.
  4. Hybrid SDK loop: stays inside one continuous SDK session across normal turns,
     and cleanly reloads via session.rpc.history.import_conversation whenever the
     model edits transcript.json on disk.
  5. Per-turn resource meter and structured JSONL trajectory logging.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, cast

from hammer.auth import (
    AccountSummary, configure_session_account, make_copilot_client, session_accounts, switch_session_account,
    temporary_session, to_model_entries,
)
from hammer.bash import (
    ShellSpec,
    current_user,
    kill_process_tree,
    resolve_shell,
    run_bash,
    shell_tool_schema,
    validate_bash_args,
)
from hammer.config import (
    MCP_CONFIG_ENV,
    MCP_MODES,
    RuntimeConfig,
    copilot_state_dir,
    make_session_dir,
    prepare_session_dir,
)
from hammer.locking import SessionBusyError, SessionLock
from hammer.meter import Meter
from hammer.permissions import PermissionPolicy
from hammer.sandbox import SandboxConfig, validate_sandbox
from hammer.trajectory import TrajectoryLogger
from hammer.transcript import IMAGE_PART_DOC, TranscriptStore, count_inline_images, items_to_sdk_events, prune_inline_images, write_json_atomic


# Shell commands can occupy every default executor worker while waiting for termination.
_TERMINATION_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shell-termination")
_UNSET = object()
PROMPT_TEMPLATE_PATH = Path(__file__).with_name("prompt.md")
BUDGET_ABORT_GRACE_S = 10.0
# 7 days: effectively unlimited for a single prompt while staying safely under 32-bit Windows timer limits.
UNLIMITED_TURN_TIMEOUT_S = 604_800.0

__all__ = [
    "HammerHarness",
    "RunResult",
    "SessionBusyError",
    "mcp_bridge_command",
    "mcp_cli_prompt_line",
    "render_system_prompt",
]


def render_system_prompt(
    transcript_path: Path,
    template_path: Path = PROMPT_TEMPLATE_PATH,
    *,
    skill_catalog_block: str = "",
    active_skill_markdown: str | None = None,
    shell_tool: str = "bash",
    extra_blocks: list[str] | None = None,
) -> str:
    raw = template_path.read_text(encoding="utf-8")
    has_inline_transcript = "{transcript_path}" in raw
    prompt = (
        raw.replace("{transcript_path}", str(transcript_path))
        .replace("{image_part}", IMAGE_PART_DOC)
        .replace("{shell_tool}", shell_tool)
    )
    if skill_catalog_block.strip():
        prompt = f"{prompt.rstrip()}\n\n{skill_catalog_block.strip()}\n"
    if active_skill_markdown and active_skill_markdown.strip():
        prompt = f"{prompt.rstrip()}\n\n## Active Skill\n{active_skill_markdown.strip()}\n"
    for block in extra_blocks or ():
        if block.strip():
            prompt = f"{prompt.rstrip()}\n\n{block.strip()}\n"
    # Keep the per-session transcript path at the very end so static prompt + skills
    # stay byte-identical across sessions for cross-session prompt caching.
    if not has_inline_transcript:
        prompt = f"{prompt.rstrip()}\n\nTranscript: {transcript_path}\n"
    return prompt


def _quote_for_shell(arg: str, *, powershell: bool) -> str:
    if powershell:
        # PowerShell also treats typographic single quotes as delimiters.
        escaped = re.sub(r"(['\u2018\u2019\u201a\u201b])", r"'\1", arg)
        return f"'{escaped}'"
    return shlex.quote(arg)


def mcp_bridge_command(*, powershell: bool = False) -> str:
    """Absolute command prefix that replaces ``hammer mcp`` in the model's shell.

    Login shells (macOS ``bash -lc``) rebuild PATH from profile files, so a bare ``hammer``
    may resolve to nothing or to a different install. Prefer the ``hammer`` script that sits
    next to the running interpreter, then one on PATH, then ``<python> -m hammer.mcp_bridge``.
    """
    scripts_dir = Path(sys.executable).parent
    names = ("hammer.exe", "hammer") if os.name == "nt" else ("hammer",)
    exe: str | None = next((str(scripts_dir / n) for n in names if (scripts_dir / n).is_file()), None)
    if exe is None:
        found = shutil.which("hammer")
        exe = str(Path(found).resolve()) if found else None
    if exe is not None:
        parts = [_quote_for_shell(exe, powershell=powershell), "mcp"]
    else:
        parts = [_quote_for_shell(sys.executable, powershell=powershell), "-m", "hammer.mcp_bridge"]
    if powershell:
        parts.insert(0, "&")  # PowerShell needs the call operator to run a quoted path
    return " ".join(parts)


def mcp_cli_prompt_line(server_names: list[str], command: str | None = None) -> str:
    """One compact system-prompt line pointing the model at the `hammer mcp` shell bridge."""
    run_as = f"run as `{command}`; " if command and command != "hammer mcp" else ""
    return (
        f"MCP servers reachable from the shell via `hammer mcp` ({run_as}list, tools <server>, "
        "call <server> <tool> '<json>' or --args-file F; stdout pipes to jq/python): "
        f"{', '.join(server_names)}."
    )


@dataclass
class BackgroundJob:
    """A shell command detached via ``background_after_s`` and still tracked by the harness."""

    pid: int
    description: str
    command: str
    log_path: Path | None
    proc: subprocess.Popen[str] | None
    _exit_code: int | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def start_reaper(self) -> None:
        """Reap the child asynchronously so finished background jobs never linger as zombies."""
        proc = self.proc
        if proc is None:
            return

        def _reap() -> None:
            rc = proc.wait()
            with self._lock:
                self._exit_code = rc
                self.proc = None

        threading.Thread(target=_reap, name=f"hammer-reap-{self.pid}", daemon=True).start()

    def _poll(self) -> int | None:
        with self._lock:
            if self._exit_code is not None:
                return self._exit_code
            proc = self.proc
            if proc is None:
                return 0
            rc = proc.poll()
            if rc is not None:
                self._exit_code = rc
                self.proc = None
            return rc

    @property
    def is_running(self) -> bool:
        return self._poll() is None

    @property
    def status(self) -> str:
        rc = self._poll()
        return "running" if rc is None else f"exited({rc})"


@dataclass
class RunResult:
    session_dir: Path
    reply: str
    meter: dict[str, Any]
    reloads: int = 0
    skills_read: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    budget_exceeded: str | None = None  # set when --max-turns/--max-tokens stopped the run early
    terminal_error: str | None = None


Observer = Callable[[str, dict[str, Any]], Any]


class HammerHarness:
    """Freehand-style coding agent running natively inside the GitHub Copilot SDK."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        session_dir: Path | None = None,
        observer: Observer | None = None,
        permission_policy: PermissionPolicy | None = None,
        skill_provider: Any | None = None,
        active_skill_markdown: str | None = None,
        client_factory: Callable[[Path], Any] | None = None,
        client: Any | None = None,
        sandbox_config: SandboxConfig | None = None,
        mcp_servers: dict[str, Any] | None = None,
        max_turns: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.config = config
        if mcp_servers is not None:
            config.mcp_servers = mcp_servers
        if max_turns is not None:
            config.max_turns = max_turns
        if max_tokens is not None:
            config.max_tokens = max_tokens
        self.session_dir = session_dir or make_session_dir(config.workdir)
        self.observer = observer
        self.permission_policy = permission_policy or PermissionPolicy(mode=config.permission_mode)
        self.skill_provider = skill_provider
        self.active_skill_markdown = active_skill_markdown
        self._client_factory = client_factory or make_copilot_client
        self._borrowed_client: Any | None = client
        self._owns_client: bool = client is None
        self.sandbox_config = sandbox_config or SandboxConfig(
            mode=getattr(config, "sandbox", "off"),
            no_network=bool(getattr(config, "sandbox_no_network", False)),
            allow_paths=tuple(Path(p) for p in (getattr(config, "sandbox_allow", ()) or ())),
        )

        self._client: Any | None = None
        self._session: Any | None = None
        self._active_state: _TurnState | None = None
        self._procs_lock = threading.Lock()
        self._running_procs: set[subprocess.Popen[str]] = set()
        self._background_jobs: list[BackgroundJob] = []
        self._cancel_epoch = 0
        self._session_inline_images = 0
        self._recent_media: list[dict[str, Any]] = []
        self.shell_spec: ShellSpec = resolve_shell(getattr(config, "shell", "auto"))
        mode = getattr(config, "mcp_mode", "cli") or "cli"
        if mode not in MCP_MODES:
            raise ValueError(f"unknown mcp_mode {mode!r}; expected one of: {', '.join(MCP_MODES)}")
        self._shell_env: dict[str, str] | None = None
        self._lock = SessionLock(self.session_dir)
        self._budget_base = (0, 0)
        self._init_session_state(self.session_dir)

    def _init_session_state(self, session_dir: Path) -> None:
        """(Re)initialize per-session state bound to session_dir."""
        prepare_session_dir(session_dir)
        transcript = TranscriptStore(session_dir)
        transcript.load_existing()
        trajectory = TrajectoryLogger(session_dir)
        catalog_block = (
            self.skill_provider.format_catalog_prompt()
            if self.skill_provider is not None and hasattr(self.skill_provider, "format_catalog_prompt")
            else ""
        )
        extra_blocks: list[str] = []
        if self.mcp_cli_enabled:
            extra_blocks.append(
                mcp_cli_prompt_line(
                    sorted(self.mcp_servers or {}),
                    command=mcp_bridge_command(powershell=self.shell_spec.is_powershell),
                )
            )
        prompt = render_system_prompt(
            transcript.path,
            skill_catalog_block=catalog_block,
            active_skill_markdown=self.active_skill_markdown,
            shell_tool=self.shell_spec.tool_name,
            extra_blocks=extra_blocks,
        )
        self.transcript = transcript
        self.trajectory = trajectory
        self.prompt = prompt
        self.meter = Meter()
        self._tool_call_seq = 0
        self._session_inline_images = 0
        self._recent_media = []

    @property
    def mcp_servers(self) -> dict[str, Any] | None:
        return self.config.mcp_servers or None

    @property
    def mcp_native_enabled(self) -> bool:
        return bool(self.mcp_servers) and getattr(self.config, "mcp_mode", "cli") == "native"

    @property
    def mcp_cli_enabled(self) -> bool:
        return bool(self.mcp_servers) and getattr(self.config, "mcp_mode", "cli") != "native"

    def _build_mcp_shell_env(self, session_dir: Path) -> dict[str, str] | None:
        """Shell env for cli-mode MCP: HAMMER_MCP_CONFIG -> the exact config, hammer on PATH."""
        if not self.mcp_cli_enabled:
            return None
        path = getattr(self.config, "mcp_config_path", None)
        if path is None:
            # Servers were passed programmatically; persist them so the shell bridge sees the same set.
            path = session_dir / ".state" / "mcp.json"
            write_json_atomic(path, {"mcpServers": self.mcp_servers})
        env = os.environ.copy()
        env[MCP_CONFIG_ENV] = str(Path(path).expanduser().resolve())
        scripts_dir = str(Path(sys.executable).parent)
        parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        if scripts_dir not in parts:
            env["PATH"] = os.pathsep.join([scripts_dir, *parts])
        return env

    def _emit(self, kind: str, **data: Any) -> None:
        if self.observer is not None:
            with contextlib.suppress(Exception):
                self.observer(kind, data)

    async def start(self) -> None:
        if self._client is not None:
            return
        # Fail closed before starting the SDK if an unsupported OS sandbox was requested.
        validate_sandbox(self.sandbox_config)
        # Advisory lock: a second process driving the same session fails fast with SessionBusyError.
        self._lock.acquire()
        try:
            self._shell_env = self._build_mcp_shell_env(self.session_dir)
            if self._borrowed_client is not None:
                self._client = self._borrowed_client
            else:
                state_dir = copilot_state_dir(self.config.copilot_home)
                self._client = self._client_factory(state_dir)
                await self._client.start()
            self.trajectory.record(
                "session_start",
                session_dir=str(self.session_dir),
                config=self.config.to_dict(),
            )
        except BaseException:
            try:
                if self._client is not None and self._owns_client:
                    with contextlib.suppress(Exception):
                        await self._client.stop()
            finally:
                self._client = None
                self._shell_env = None
                self._lock.release()
            raise

    # ------------------------------------------------------------------ #
    # Interactive controls (cancel, reset, switch session, list models)
    # ------------------------------------------------------------------ #

    def _track_process(self, proc: subprocess.Popen[str], epoch: int) -> None:
        with self._procs_lock:
            if epoch == self._cancel_epoch:
                self._running_procs.add(proc)
                return
        # The worker spawned its child after cancellation took the process snapshot.
        kill_process_tree(proc)

    def _untrack_process(self, proc: subprocess.Popen[str]) -> None:
        with self._procs_lock:
            self._running_procs.discard(proc)

    def running_process_count(self) -> int:
        with self._procs_lock:
            return sum(1 for p in self._running_procs if p.poll() is None)

    def background_jobs(self) -> list[BackgroundJob]:
        with self._procs_lock:
            return list(self._background_jobs)

    def kill_background_job(self, pid: int) -> bool:
        """Terminate a detached background job by PID. Returns True if found."""
        with self._procs_lock:
            job = next((j for j in self._background_jobs if j.pid == pid), None)
        if job is None:
            return False
        with job._lock:
            proc = job.proc
        if proc is not None and proc.poll() is None:
            kill_process_tree(proc)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
            job._poll()
        return True

    def kill_running_processes(self) -> int:
        """Kill the process tree of every shell command still running. Returns the number killed."""
        with self._procs_lock:
            procs = list(self._running_procs)
        signalled = []
        for proc in procs:
            if proc.poll() is not None:
                continue
            kill_process_tree(proc)
            signalled.append(proc)
        # Sending the signal does not guarantee the shell has exited yet.
        killed = 0
        for proc in signalled:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1)
                killed += 1
        return killed

    def _interrupt_shell(self) -> int:
        with self._procs_lock:
            self._cancel_epoch += 1
        return self.kill_running_processes()

    async def terminate_running_processes(self) -> int:
        return await asyncio.get_running_loop().run_in_executor(_TERMINATION_EXECUTOR, self.kill_running_processes)

    async def cancel(self, note: str = "[harness] turn interrupted by the user (Ctrl+C).", *, failed: bool = False) -> int:
        """Cancel an in-flight turn: kill bash subprocesses, abort the SDK session, and repair the transcript.

        The SDK session is discarded afterwards so the next turn re-imports the repaired
        transcript.json and stays consistent with what is on disk. Returns the number of
        killed bash processes.
        """
        if self._client is None:
            # Startup did not complete: we do not own the session lock.
            return 0
        with self._procs_lock:
            self._cancel_epoch += 1
        killed = await self.terminate_running_processes()
        state = self._active_state
        if state is not None:
            state.flush_pending_assistant_to_transcript()
        self._active_state = None
        if self._session is not None:
            with contextlib.suppress(Exception):
                await self._session.abort()
        await self._destroy_session()
        self.transcript.close_dangling_tool_calls("[turn failed before completion]" if failed else "[cancelled by user before completion]")
        if note:
            self.transcript.append_assistant(note)
        self.transcript.save(mark_good=True)
        self.trajectory.record("turn_failed" if failed else "user_interrupt", killed_processes=killed)
        self._emit("interrupted", killed_processes=killed)
        return killed

    async def set_model(
        self, model: str | None = None, *, reasoning_effort: str | None | object = _UNSET
    ) -> bool:
        """Update the next turn's settings. Return True if the session switched in place.

        Omit effort to keep the configured value; pass None for no explicit SDK override.
        """
        if model is not None:
            self.config.model = model
        if reasoning_effort is not _UNSET:
            self.config.reasoning_effort = cast(str | None, reasoning_effort)
        if self._session is None:
            return False
        if reasoning_effort is None:
            # The switch RPC omits null effort and would retain the previous override.
            await self.reset_sdk_session()
            return False
        try:
            await self._session.set_model(self.config.model, reasoning_effort=self.config.reasoning_effort)
        except Exception:
            # Older sessions may not support switching. Re-import history on the next turn.
            await self.reset_sdk_session()
            return False
        return True

    async def reset_sdk_session(self) -> None:
        """Drop the live SDK session; the next turn recreates it (importing transcript.json)."""
        await self._destroy_session()

    async def switch_session(self, session_dir: Path) -> None:
        """Start using a different (typically brand-new) session directory."""
        old_lock = self._lock
        same = Path(session_dir).resolve() == self.session_dir.resolve()
        new_lock = old_lock if same else SessionLock(session_dir)
        if self._client is not None and not same:
            new_lock.acquire()  # raises SessionBusyError before anything changes
        try:
            env = self._build_mcp_shell_env(session_dir) if self._client is not None else None
            await self._destroy_session()
            self._init_session_state(session_dir)
        except BaseException:
            if not same:
                new_lock.release()
            raise
        self._shell_env = env
        self.session_dir = session_dir
        self._lock = new_lock
        if not same:
            old_lock.release()
        if self._client is not None:
            self.trajectory.record("session_start", session_dir=str(self.session_dir), config=self.config.to_dict())

    @contextlib.asynccontextmanager
    async def _control_session(self, *, apply_account: bool = True) -> AsyncIterator[Any]:
        if self._session is not None:
            yield self._session
        else:
            await self.start()
            async with temporary_session(self._client) as session:
                if apply_account:
                    await configure_session_account(self._client, session, self.config.account)
                yield session

    async def list_accounts(self) -> list[AccountSummary]:
        async with self._control_session() as session:
            return await session_accounts(self._client, session)

    async def switch_account(self, selector: str) -> AccountSummary:
        async with self._control_session(apply_account=False) as session:
            selected = await switch_session_account(self._client, session, selector)
        self.config.account = selected.account_id
        await self.reset_sdk_session()
        return selected

    async def list_models(self) -> list[Any]:
        """List models via the already-running client (falls back to a fresh auth client)."""
        from hammer.auth import list_models as _list_models

        if self.config.account:
            async with self._control_session() as session:
                return to_model_entries((await session.rpc.model.list()).list)

        if self._client is not None and hasattr(self._client, "list_models"):
            return to_model_entries(await self._client.list_models())
        return await _list_models(copilot_state_dir(self.config.copilot_home))

    async def close(self) -> None:
        try:
            await self._destroy_session()
        finally:
            try:
                if self._client is not None and self._owns_client:
                    with contextlib.suppress(Exception):
                        await self._client.stop()
            finally:
                self._client = None
                self._lock.release()

    async def __aenter__(self) -> "HammerHarness":
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    def _build_bash_tool(self) -> Any:
        from copilot.tools import Tool, ToolResult

        tool_name = self.shell_spec.tool_name
        schema = shell_tool_schema(self.shell_spec, user=current_user(), workdir=self.config.workdir)

        async def handler(invocation: Any) -> Any:
            state = self._active_state
            epoch = self._cancel_epoch
            raw_args = invocation.arguments if hasattr(invocation, "arguments") else invocation.get("arguments")
            call_id = str(
                getattr(invocation, "tool_call_id", "") or f"call-{self._tool_call_seq + 1}"
            )
            skipped = self._skip_tool_for_budget(state, call_id)
            if skipped is not None:
                return skipped
            validated = validate_bash_args(raw_args, default_timeout_s=self.config.bash_timeout_s)
            if isinstance(validated, str):
                self.trajectory.record("tool_error", tool=tool_name, error=validated)
                return ToolResult(
                    text_result_for_llm=validated,
                    result_type="failure",
                    skip_large_output_processing=True,
                )

            command, description, timeout_s, background_after_s = validated
            self._tool_call_seq += 1
            self.meter.tool_calls += 1
            suffix = "log" if background_after_s else "txt"
            output_file = (
                self.session_dir / "log" / "outputs" / f"t{self.meter.turns:03d}_c{self._tool_call_seq}.{suffix}"
            )
            self._emit(
                "tool_start",
                call_id=call_id,
                tool=tool_name,
                command=command,
                description=description,
                timeout_s=timeout_s,
                background_after_s=background_after_s,
            )

            # Ensure transcript.json exists and reflects everything up to this tool call before bash runs.
            if state is not None:
                state.flush_pending_assistant_to_transcript()
            self.transcript.save(mark_good=True)

            heartbeat_task: asyncio.Task[None] | None = None
            interval = float(getattr(self.config, "heartbeat_interval_s", 30.0) or 0.0)
            if interval > 0:
                started_at = time.monotonic()
                limit_label = (
                    f"background after {background_after_s}s"
                    if background_after_s
                    else f"timeout {timeout_s}s"
                )
                label = description or tool_name

                async def _heartbeat() -> None:
                    while True:
                        await asyncio.sleep(interval)
                        elapsed = round(time.monotonic() - started_at, 1)
                        report = getattr(invocation, "report_progress", None)
                        if callable(report):
                            with contextlib.suppress(Exception):
                                await report(f"{label}: still running ({elapsed:.0f}s / {limit_label})")
                        self._emit(
                            "tool_heartbeat",
                            call_id=call_id,
                            tool=tool_name,
                            description=description,
                            elapsed_s=elapsed,
                            timeout_s=timeout_s,
                            background_after_s=background_after_s,
                        )

                heartbeat_task = asyncio.create_task(_heartbeat())

            try:
                execution = await run_bash(
                    command,
                    workdir=self.config.workdir,
                    timeout_s=timeout_s,
                    max_chars=self.config.tool_output_max_chars,
                    output_file=output_file,
                    description=description,
                    on_process=lambda proc: self._track_process(proc, epoch),
                    background_after_s=background_after_s,
                    shell=self.shell_spec,
                    env=self._shell_env,
                    sandbox=self.sandbox_config,
                    session_dir=self.session_dir,
                    copilot_home=copilot_state_dir(self.config.copilot_home),
                )
            finally:
                if heartbeat_task is not None:
                    heartbeat_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await heartbeat_task
            if execution.pid is not None:
                with self._procs_lock:
                    proc_handle = next((p for p in self._running_procs if p.pid == execution.pid), None)
                    self._running_procs = {p for p in self._running_procs if p.pid != execution.pid}
                    if execution.backgrounded and proc_handle is not None:
                        job = BackgroundJob(
                            pid=execution.pid,
                            description=description or command[:80],
                            command=command,
                            log_path=execution.output_file,
                            proc=proc_handle,
                        )
                        self._background_jobs.append(job)
                        job.start_reaper()
            if epoch != self._cancel_epoch:
                # Cancellation or a budget stop owns transcript repair for this turn.
                return ToolResult(
                    text_result_for_llm="[turn cancelled]",
                    result_type="failure",
                    skip_large_output_processing=True,
                )
            self.trajectory.record(
                "tool_call",
                tool=tool_name,
                call_id=call_id,
                command=command,
                description=description,
                timeout_s=timeout_s,
                exit_code=execution.exit_code,
                timed_out=execution.timed_out,
                elapsed_s=execution.elapsed_s,
                output_chars=len(execution.raw_output),
                output_file=str(execution.output_file) if execution.output_file else None,
                background_after_s=background_after_s,
                backgrounded=execution.backgrounded,
                pid=execution.pid,
            )
            self._emit(
                "tool_done",
                call_id=call_id,
                tool=tool_name,
                description=description,
                exit_code=execution.exit_code,
                timed_out=execution.timed_out,
                elapsed_s=execution.elapsed_s,
                backgrounded=execution.backgrounded,
            )

            self._refresh_transcript_stats()
            meter_line = self.meter.format_line()
            result_text = f"{execution.llm_output}\n{meter_line}"
            self.transcript.append_tool_result(call_id, result_text, success=not execution.timed_out)
            if state is not None:
                state.mark_tool_result_recorded(call_id)

            edit = self.transcript.detect_and_adopt_edit()
            if edit.edited:
                if edit.valid:
                    self.meter.transcript_edits += 1
                    archive_note = f" Pre-edit history archived at {edit.archive_path}." if edit.archive_path else ""
                    note = (
                        f"[harness] loaded your edited transcript.json "
                        f"({edit.items_before} -> {edit.items_after} items"
                        f"{f'; kept {edit.tail_kept} current-turn items' if edit.tail_kept else ''})."
                        f"{archive_note} Native reasoning resets on reload; keep derived facts in notes or transcript."
                    )
                    self.trajectory.record(
                        "transcript_edit",
                        valid=True,
                        items_before=edit.items_before,
                        items_after=edit.items_after,
                        tail_kept=edit.tail_kept,
                        **({"archive_path": str(edit.archive_path)} if edit.archive_path else {}),
                    )
                    self._emit(
                        "transcript_edit",
                        valid=True,
                        items_before=edit.items_before,
                        items_after=edit.items_after,
                        **({"archive_path": str(edit.archive_path)} if edit.archive_path else {}),
                    )
                    self.transcript.save(mark_good=False)
                    if state is not None:
                        state.reload_note = f"{note}\n{meter_line}"
                        state.reload_requested = True
                else:
                    err_note = (
                        f"[harness] transcript.json was edited but could not be loaded ({edit.error}); "
                        "keeping the previous transcript."
                    )
                    self.trajectory.record("transcript_edit", valid=False, error=edit.error)
                    self._emit("transcript_edit", valid=False, error=edit.error)
                    result_text = f"{result_text}\n{err_note}"
                    self.transcript.items[-1]["content"] = result_text
                    self.transcript.save(mark_good=True)
            else:
                self.transcript.save(mark_good=True)

            result_type = "timeout" if execution.timed_out else "success"
            return ToolResult(
                text_result_for_llm=result_text,
                result_type=result_type,
                skip_large_output_processing=True,
            )

        return Tool(
            name=schema["name"],
            description=schema["description"],
            parameters=schema["parameters"],
            handler=handler,
            defer="never",
            overrides_built_in_tool=True,
        )

    def _build_view_media_tool(self) -> Any:
        """Opt-in image viewer (RuntimeConfig.enable_view_media); returns a native ToolBinaryResult."""
        from copilot.tools import Tool

        from hammer.media import view_media_result, view_media_tool_schema

        schema = view_media_tool_schema()

        async def handler(invocation: Any) -> Any:
            state = self._active_state
            raw_args = invocation.arguments if hasattr(invocation, "arguments") else invocation.get("arguments")
            call_id = str(getattr(invocation, "tool_call_id", "") or f"call-{self._tool_call_seq + 1}")
            skipped = self._skip_tool_for_budget(state, call_id)
            if skipped is not None:
                return skipped
            self._tool_call_seq += 1
            self.meter.tool_calls += 1
            path = raw_args.get("path") if isinstance(raw_args, dict) else None
            self._emit("tool_start", tool="view_media", command=str(path), description=f"View {path}")
            if state is not None:
                state.flush_pending_assistant_to_transcript()
            result = await asyncio.to_thread(view_media_result, raw_args, workdir=self.config.workdir)
            ok = result.result_type == "success"
            binaries = result.binary_results_for_llm or []
            self.trajectory.record(
                "tool_call",
                tool="view_media",
                call_id=call_id,
                path=path,
                success=ok,
                mime_type=binaries[0].mime_type if binaries else None,
                error=result.error,
            )
            self._emit("tool_done", tool="view_media", exit_code=0 if ok else 1, timed_out=False, elapsed_s=0.0)
            self._refresh_transcript_stats()
            meter_line = self.meter.format_line()
            result.text_result_for_llm = f"{result.text_result_for_llm}\n{meter_line}"
            self.transcript.append_tool_result(call_id, result.text_result_for_llm, success=ok)
            if state is not None:
                state.mark_tool_result_recorded(call_id)
            self.transcript.save(mark_good=True)

            max_imgs = self.config.max_inline_images
            if ok and binaries and max_imgs is not None and max_imgs >= 1:
                for b in binaries:
                    self._session_inline_images += 1
                    self._recent_media.append(
                        {
                            "type": "blob",
                            "data": b.data,
                            "mimeType": b.mime_type,
                            "displayName": b.description or Path(str(path or "image")).name,
                        }
                    )
                if len(self._recent_media) > max_imgs:
                    self._recent_media = self._recent_media[-max_imgs:]
                if self._session_inline_images > max_imgs and state is not None:
                    state.reload_attachments = list(self._recent_media[-max_imgs:])
                    state.is_image_prune_reload = True
                    state.reload_note = (
                        f"[harness] pruned older inline images (kept newest {max_imgs} inline; "
                        f"earlier file paths remain in transcript.json and on disk).\n{meter_line}"
                    )
                    state.reload_requested = True
            return result

        return Tool(
            name=schema["name"],
            description=schema["description"],
            parameters=schema["parameters"],
            handler=handler,
            defer="never",
        )

    # ------------------------------------------------------------------ #
    # Headless worker budgets (--max-turns / --max-tokens) and meter stats
    # ------------------------------------------------------------------ #

    def _refresh_transcript_stats(self) -> None:
        try:
            size = self.transcript.path.stat().st_size
        except OSError:
            size = 0
        self.meter.update_transcript_stats(len(self.transcript.items), size)

    @property
    def budgets_enabled(self) -> bool:
        return self.config.max_turns is not None or self.config.max_tokens is not None

    def _budget_exceeded(self) -> str | None:
        """Describe the first exhausted per-prompt budget, or None while within budget."""
        turns = self.meter.turns - self._budget_base[0]
        tokens = self.meter.input_tokens + self.meter.output_tokens - self._budget_base[1]
        max_turns, max_tokens = self.config.max_turns, self.config.max_tokens
        if max_turns is not None and turns >= max_turns:
            return f"max_turns={max_turns} reached after {turns} turns"
        if max_tokens is not None and tokens >= max_tokens:
            return f"max_tokens={max_tokens} reached after {tokens} tokens"
        return None

    def _skip_tool_for_budget(self, state: "_TurnState | None", call_id: str) -> Any:
        """When the budget is spent, answer the tool call without running it and stop the turn."""
        if state is None or not state.budget_reason:
            return None
        from copilot.tools import ToolResult

        state.request_budget_stop()
        state.flush_pending_assistant_to_transcript()
        text = f"[harness] not run: budget exceeded ({state.budget_reason})."
        self.transcript.append_tool_result(call_id, text, success=False)
        state.mark_tool_result_recorded(call_id)
        self.transcript.save(mark_good=True)
        return ToolResult(text_result_for_llm=text, result_type="failure", skip_large_output_processing=True)

    async def _send_and_wait(
        self,
        state: "_TurnState",
        prompt: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        raw_timeout = float(getattr(self.config, "turn_timeout_s", 3600.0))
        if timeout_s is not None:
            effective_timeout = timeout_s
        else:
            effective_timeout = raw_timeout if raw_timeout > 0 else UNLIMITED_TURN_TIMEOUT_S

        async def send() -> Any:
            kwargs: dict[str, Any] = {"timeout": effective_timeout}
            if attachments:
                kwargs["attachments"] = attachments
            try:
                return await self._session.send_and_wait(prompt, **kwargs)
            except TypeError as exc:
                if "timeout" in kwargs and "timeout" in str(exc):
                    del kwargs["timeout"]
                    return await self._session.send_and_wait(prompt, **kwargs)
                raise

        if not self.budgets_enabled:
            return await send()
        # With a budget, never wait on an aborted SDK call forever: race it against the stop signal.
        task = asyncio.ensure_future(send())
        stop = asyncio.ensure_future(state.stop_event.wait())
        try:
            done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return task.result()
            try:
                return await asyncio.wait_for(task, timeout=BUDGET_ABORT_GRACE_S)
            except asyncio.TimeoutError:
                return None
        finally:
            stop.cancel()
            if not task.done():
                task.cancel()

    def _tool_setup(self) -> tuple[list[Any], list[str]]:
        """Tool definitions and allowlist. Default is strictly the single shell tool (bash or powershell)."""
        definitions = [self._build_bash_tool()]
        available_tools = [f"custom:{self.shell_spec.tool_name}"]
        if self.config.enable_view_media:
            definitions.append(self._build_view_media_tool())
            available_tools.append("custom:view_media")
        if self.skill_provider is not None:
            available_tools.append("skill")
        return definitions, available_tools

    async def _create_sdk_session(
        self,
        *,
        import_items: list[dict[str, Any]] | None = None,
        reserve_inline_images: int = 0,
    ) -> Any:
        assert self._client is not None
        definitions, available_tools = self._tool_setup()
        skills_cfg: dict[str, Any] = (
            {"enabled": True, "provider": self.skill_provider}
            if self.skill_provider is not None
            else {"enabled": False}
        )
        # Default cli mode keeps the strict 1-tool allowlist; MCP is reached via `hammer mcp`.
        mcp_servers = self.mcp_servers if self.mcp_native_enabled else None
        if mcp_servers:
            # In mode="empty" the allowlist covers MCP tools too; per-server "tools" lists
            # still narrow which tools each server exposes.
            available_tools.append("mcp:*")
        params: dict[str, Any] = {
            "model": self.config.model,
            "system_message": {"mode": "replace", "content": self.prompt},
            "tools": {"definitions": definitions, "available_tools": available_tools},
            "permissions": {"on_request": self.permission_policy},
            "enable_config_discovery": False,
            "instructions": {"skip_custom_instructions": True},
            "hooks": {"enable_repository_hooks": False, "enable_host_hooks": False},
            "state": {
                "infinite_sessions": {"enabled": False},
                "memory": {"enabled": False},
                "enable_cross_session_store": False,
                "skip_embedding_retrieval": True,
            },
            "skills": skills_cfg,
            "github": {"fetch_managed_settings": self.config.fetch_managed_settings},
            "events": {"streaming": True},
        }
        if mcp_servers:
            params["mcp"] = {"servers": mcp_servers}
        if self.config.reasoning_effort:
            params["inference"] = {"reasoning_effort": self.config.reasoning_effort}

        session = await self._client.create_session(**params)
        self._session_inline_images = 0
        if reserve_inline_images == 0:
            self._recent_media = []
        try:
            await configure_session_account(self._client, session, self.config.account)
            if import_items:
                items_for_sdk = import_items
                max_imgs = self.config.max_inline_images
                if max_imgs is not None and max_imgs >= 1:
                    history_budget = max(0, max_imgs - max(0, reserve_inline_images))
                    items_for_sdk, _ = prune_inline_images(import_items, history_budget)
                await self._import_transcript(session, items_for_sdk)
                self._session_inline_images = count_inline_images(items_for_sdk)
        except BaseException:
            await self._dispose_session(session)
            raise
        return session

    async def _import_transcript(self, session: Any, items: list[dict[str, Any]]) -> None:
        import copilot.rpc as sdk

        events = items_to_sdk_events(items)
        req = sdk.SessionHistoryImportConversationRequest.from_dict({"events": events})
        await session.rpc.history.import_conversation(req)

    async def _destroy_session(self) -> None:
        if self._session is None:
            return
        old = self._session
        self._session = None
        await self._dispose_session(old)

    async def _dispose_session(self, old: Any) -> None:
        try:
            with contextlib.suppress(Exception):
                await old.disconnect()
        finally:
            with contextlib.suppress(Exception):
                if self._client is not None:
                    await self._client.delete_session(old.session_id)

    async def run(self, user_prompt: str) -> RunResult:
        """Run one user prompt through the native Copilot SDK agent loop."""
        await self.start()
        reloads = 0
        transcript_reloads = 0
        errors: list[str] = []
        budget_reason: str | None = None
        self._budget_base = (self.meter.turns, self.meter.input_tokens + self.meter.output_tokens)

        # Adopt any external/manual edit made between user prompts.
        pre_edit = self.transcript.detect_and_adopt_edit()
        prior_items = list(self.transcript.items)
        need_import = bool(prior_items) and (self._session is None or pre_edit.edited)
        if pre_edit.edited and not pre_edit.valid:
            errors.append(f"Ignored invalid pre-turn transcript.json edit: {pre_edit.error}")

        self.transcript.append_user(user_prompt)
        self.transcript.save(mark_good=not self.transcript.edited_pending)
        self.trajectory.record("user", text=user_prompt)

        pending_prompt = user_prompt
        pending_attachments: list[dict[str, Any]] | None = None
        items_to_import: list[dict[str, Any]] | None = prior_items if need_import else None
        final_reply = ""
        terminal_error = None
        raw_timeout = float(getattr(self.config, "turn_timeout_s", 3600.0))
        deadline: float | None = None

        while True:
            state = _TurnState(self)
            self._active_state = state
            if self._session is None or items_to_import is not None:
                await self._destroy_session()
                reserve_imgs = len(pending_attachments) if pending_attachments else 0
                try:
                    self._session = await self._create_sdk_session(
                        import_items=items_to_import,
                        reserve_inline_images=reserve_imgs,
                    )
                except Exception as exc:
                    if self.transcript.edited_pending and self.transcript.rollback_last_good():
                        errors.append(f"Edited transcript rejected by SDK ({exc}); rolled back to last good state.")
                        self.trajectory.record("transcript_rollback", error=str(exc))
                        self._emit("transcript_rollback", error=str(exc))
                        self._session = await self._create_sdk_session(
                            import_items=list(self.transcript.items),
                            reserve_inline_images=reserve_imgs,
                        )
                        pending_prompt = (
                            f"[harness] Your edited transcript.json was rejected ({exc}); "
                            "restored the previous transcript. Please continue."
                        )
                    else:
                        raise
                items_to_import = None

            unsubscribe = self._session.on(state.on_event)
            res = None
            if pending_attachments:
                self._session_inline_images += len(pending_attachments)
            remaining_timeout: float | None = None
            if raw_timeout > 0:
                if deadline is None:
                    deadline = time.monotonic() + raw_timeout
                    remaining_timeout = raw_timeout
                else:
                    remaining_timeout = deadline - time.monotonic()
                    if remaining_timeout <= 0:
                        unsubscribe()
                        raise TimeoutError(f"Turn timed out after {raw_timeout:g}s")
            try:
                res = await self._send_and_wait(
                    state,
                    pending_prompt,
                    attachments=pending_attachments,
                    timeout_s=remaining_timeout,
                )
            except Exception:
                if not (state.reload_requested or state.budget_stop):
                    raise
            finally:
                unsubscribe()
            pending_attachments = None

            state.flush_pending_assistant_to_transcript()
            if state.errors:
                errors.extend(state.errors)

            if state.budget_stop:
                budget_reason = state.budget_reason or "budget exceeded"
                await self._stop_for_budget(budget_reason, errors)
                break

            if state.reload_requested:
                reloads += 1
                if not state.is_image_prune_reload:
                    transcript_reloads += 1
                    if transcript_reloads > self.config.max_reloads:
                        terminal_error = f"Exceeded max transcript reloads ({self.config.max_reloads})."
                        errors.append(terminal_error)
                        break
                # Next loop creates a fresh SDK session importing the edited transcript.json,
                # then sends the harness reload note as the continuation trigger.
                items_to_import = list(self.transcript.items)
                pending_prompt = state.reload_note or "[harness] loaded your edited transcript.json. Continue."
                pending_attachments = state.reload_attachments or None
                self.transcript.append_user(pending_prompt)
                continue

            if self.transcript.edited_pending:
                self.transcript.mark_edit_accepted()
            else:
                self.transcript.save(mark_good=True)

            if state.errors:
                terminal_error = state.errors[-1]
            if state.final_text:
                final_reply = state.final_text
            elif res is not None and hasattr(res, "data") and getattr(res.data, "content", None):
                final_reply = str(res.data.content)
            break

        self._active_state = None
        self._refresh_transcript_stats()
        skills_read = (
            self.skill_provider.skills_read()
            if self.skill_provider is not None and hasattr(self.skill_provider, "skills_read")
            else []
        )
        self.trajectory.record(
            "run_complete",
            reply_chars=len(final_reply),
            meter=self.meter.to_dict(),
            reloads=reloads,
            skills_read=skills_read,
        )
        return RunResult(
            session_dir=self.session_dir,
            reply=final_reply,
            meter=self.meter.to_dict(),
            reloads=reloads,
            skills_read=skills_read,
            errors=errors,
            budget_exceeded=budget_reason,
            terminal_error=terminal_error,
        )

    async def _stop_for_budget(self, reason: str, errors: list[str]) -> None:
        """Record a clean budget stop: repair the transcript, log it, and drop the aborted SDK session."""
        await self._destroy_session()
        self.transcript.close_dangling_tool_calls("[harness] not run: budget exceeded.")
        self.transcript.append_assistant(f"[harness] stopped early: budget exceeded ({reason}).")
        if self.transcript.edited_pending:
            self.transcript.mark_edit_accepted()
        self.transcript.save(mark_good=True)
        message = f"budget_exceeded: {reason}"
        errors.append(message)
        self.trajectory.record(
            "budget_exceeded",
            reason=reason,
            max_turns=self.config.max_turns,
            max_tokens=self.config.max_tokens,
            meter=self.meter.to_dict(),
        )
        self._emit("error", message=message, error_kind="budget_exceeded")


class _TurnState:
    """Per-send_and_wait event state bridging SDK callbacks to the harness."""

    def __init__(self, harness: HammerHarness) -> None:
        self.harness = harness
        self.reload_requested = False
        self.reload_note = ""
        self.reload_attachments: list[dict[str, Any]] = []
        self.is_image_prune_reload = False
        self.final_text = ""
        self.errors: list[str] = []
        self._pending_assistant: tuple[str, list[dict[str, Any]]] | None = None
        self._pending_tool_calls: set[str] = set()
        self._recorded_tool_results: set[str] = set()
        self._abort_scheduled = False
        self.budget_reason: str | None = None
        self._message_requested_tools = False
        self.budget_stop = False
        self.stop_event = asyncio.Event()

    def mark_tool_result_recorded(self, call_id: str) -> None:
        if call_id:
            self._recorded_tool_results.add(call_id)

    def _schedule_abort(self) -> None:
        if self._abort_scheduled or self.harness._session is None:
            return
        self._abort_scheduled = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop to schedule the SDK abort; the budget stop still takes effect.
            return
        loop.create_task(self.harness._session.abort())

    def request_budget_stop(self) -> None:
        """Stop the turn: the budget is spent and the model asked for more work."""
        if self.budget_stop:
            return
        self.budget_stop = True
        self.harness._interrupt_shell()
        self._schedule_abort()
        self.stop_event.set()

    def flush_pending_assistant_to_transcript(self) -> None:
        if self._pending_assistant is None:
            return
        text, tool_calls = self._pending_assistant
        self._pending_assistant = None
        self.harness.transcript.append_assistant(text, tool_calls or None)

    def _on_usage(self, data: dict[str, Any]) -> None:
        self.harness.meter.record_usage(data)
        nano_aiu = (data.get("copilotUsage") or {}).get("totalNanoAiu")
        if self.budget_reason is None:
            budget_fn = getattr(self.harness, "_budget_exceeded", None)
            if callable(budget_fn):
                self.budget_reason = budget_fn()
        if self.budget_reason and self._message_requested_tools:
            self.request_budget_stop()
        extra = {}
        if nano_aiu is not None:
            extra["total_nano_aiu"] = nano_aiu
        if data.get("cost") is not None:
            extra["cost"] = data.get("cost")
        self.harness.trajectory.record(
            "usage",
            model=data.get("responseModel") or data.get("model"),
            input_tokens=data.get("inputTokens") or 0,
            output_tokens=data.get("outputTokens") or 0,
            cache_read_tokens=data.get("cacheReadTokens") or 0,
            cache_write_tokens=data.get("cacheWriteTokens") or 0,
            max_prompt_tokens=data.get("maxPromptTokens") or 0,
            finish_reason=data.get("finishReason"),
            **extra,
        )
        refresh_fn = getattr(self.harness, "_refresh_transcript_stats", None)
        if callable(refresh_fn):
            refresh_fn()
        self.harness._emit("meter", line=self.harness.meter.format_line(), meter=self.harness.meter.to_dict())

    def _on_assistant_message(self, data: dict[str, Any]) -> None:
        content = str(data.get("content") or "")
        raw_calls = data.get("toolRequests") or []
        tool_calls = [
            {
                "id": str(c.get("toolCallId") or ""),
                "type": "function",
                "function": {
                    "name": str(c.get("name") or ""),
                    "arguments": json.dumps(c.get("arguments") or {}),
                },
            }
            for c in raw_calls
        ]
        self._message_requested_tools = bool(tool_calls)
        self._pending_tool_calls.update(c["id"] for c in tool_calls if c["id"])
        self._pending_assistant = (content, tool_calls)
        if not tool_calls and content:
            self.final_text = content
        self.harness.trajectory.record(
            "assistant",
            text=content,
            tool_calls=[c["function"]["name"] for c in tool_calls],
        )
        if tool_calls and self.budget_reason:
            self.request_budget_stop()

    def _on_session_error(self, data: dict[str, Any]) -> None:
        # Ignore abort errors triggered intentionally by our own transcript-reload handoff.
        if self.reload_requested or self.budget_stop:
            return
        msg = str(data.get("message") or data.get("errorType") or "Unknown SDK session error")
        self.errors.append(msg)
        self.harness.trajectory.record("error", message=msg, error_type=data.get("errorType"))
        self.harness._emit("error", message=msg)

    def _emit_delta(self, event_name: str, data: dict[str, Any]) -> None:
        delta = str(data.get("deltaContent") or "")
        if delta:
            self.harness._emit(event_name, delta=delta)

    def on_event(self, event: Any) -> None:
        ev = event if isinstance(event, dict) else event.to_dict()
        kind = ev.get("type")
        data = ev.get("data") or {}
        if ev.get("agentId") or data.get("agentId"):
            return
        if kind == "assistant.turn_start":
            self.harness._emit("turn_start")
            self._message_requested_tools = False
        elif kind == "assistant.message_delta":
            self._emit_delta("text_delta", data)
        elif kind == "assistant.reasoning_delta":
            self._emit_delta("reasoning_delta", data)
        elif kind == "assistant.usage":
            self._on_usage(data)
        elif kind == "assistant.message":
            self._on_assistant_message(data)
        elif kind == "tool.execution_complete":
            cid = str(data.get("toolCallId") or "")
            if cid:
                if cid in self._pending_tool_calls and cid not in self._recorded_tool_results:
                    self.flush_pending_assistant_to_transcript()
                    res_obj = data.get("result")
                    if isinstance(res_obj, dict):
                        res_text = str(res_obj.get("content") or res_obj.get("detailedContent") or "")
                    elif res_obj is not None:
                        res_text = str(res_obj)
                    else:
                        err = data.get("error")
                        res_text = str(err.get("message") if isinstance(err, dict) else (err or ""))
                    ok = bool(data.get("success", True))
                    self.harness.transcript.append_tool_result(cid, res_text, success=ok)
                    self._recorded_tool_results.add(cid)
                self._pending_tool_calls.discard(cid)
            if self.reload_requested and not self._pending_tool_calls:
                # Abort the current SDK session after all pending sibling tools complete
                # so the outer loop reloads a clean transcript with no unanswered calls.
                self._schedule_abort()
        elif kind == "session.error":
            self._on_session_error(data)
