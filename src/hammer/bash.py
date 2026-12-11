"""Single shell tool (bash on POSIX, PowerShell on Windows) with model-set timeouts and middle truncation."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import getpass
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from hammer.sandbox import SandboxConfig, sanitize_sandbox_env, wrap_shell_argv


logger = logging.getLogger(__name__)


def current_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "the current user"


SHELL_CHOICES = ("auto", "bash", "pwsh", "powershell")

POWERSHELL_FLAGS = ("-NoLogo", "-NoProfile", "-NonInteractive", "-Command")

# Prepended to PowerShell commands so piped output decodes as UTF-8 and progress
# bars do not leak CLIXML noise into the captured output.
POWERSHELL_PRELUDE = (
    "$ProgressPreference = 'SilentlyContinue'; "
    "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
    "$OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }"
)


POWERSHELL_EPILOGUE = (
    "$__hammer_ok = $?; $__hammer_code = $LASTEXITCODE; "
    "if (-not $__hammer_ok) { if ($__hammer_code) { exit $__hammer_code } else { exit 1 } }"
)

_WINDOWS_ERROR_MODE_LOCK = threading.Lock()
_WINDOWS_ERROR_MODE_FLAGS = 0x0001 | 0x0002 | 0x8000


@contextlib.contextmanager
def _windows_error_mode_for_child():
    if sys.platform != "win32":
        yield
        return
    with _WINDOWS_ERROR_MODE_LOCK:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_error_mode = kernel32.GetErrorMode
        get_error_mode.restype = ctypes.c_uint
        set_error_mode = kernel32.SetErrorMode
        set_error_mode.argtypes = [ctypes.c_uint]
        set_error_mode.restype = ctypes.c_uint
        previous = get_error_mode()
        set_error_mode(previous | _WINDOWS_ERROR_MODE_FLAGS)
        try:
            yield
        finally:
            set_error_mode(previous)


@dataclass(frozen=True)
class ShellSpec:
    """Which shell runs tool commands and what the single model-facing tool is called."""

    kind: str  # "bash" | "powershell"
    executable: str
    tool_name: str  # "bash" | "powershell"

    @property
    def is_powershell(self) -> bool:
        return self.kind == "powershell"

    @property
    def display_name(self) -> str:
        """Bare executable name (e.g. ``pwsh``) for prompts, independent of the host path style."""
        name = self.executable.replace("\\", "/").rsplit("/", 1)[-1]
        return name[:-4] if name.lower().endswith(".exe") else name

    def argv(self, command: str) -> list[str]:
        """Exact argv used to run *command* with this shell."""
        if self.is_powershell:
            return [self.executable, *POWERSHELL_FLAGS, command]
        return [self.executable, "-lc", command]

    def wrap(self, command: str) -> str:
        """Command text actually passed to the shell.

        For PowerShell this adds a UTF-8 prelude and an epilogue that propagates a
        failing native command's exit code (``-Command`` alone collapses it to 0/1).
        """
        if not self.is_powershell:
            return command
        return f"{POWERSHELL_PRELUDE}\n{command}\n{POWERSHELL_EPILOGUE}"


def _powershell_spec(name: str, *, secure_search: bool = False) -> ShellSpec:
    if secure_search:
        from hammer.mxc import _windows_powershell_path, _which_absolute_path

        if name == "pwsh":
            exe = _which_absolute_path("pwsh.exe") or "pwsh"
        else:
            exe = _windows_powershell_path() or "powershell.exe"
        return ShellSpec(kind="powershell", executable=exe, tool_name="powershell")
    if name == "pwsh":
        exe = shutil.which("pwsh") or "pwsh"
    else:
        exe = shutil.which("powershell") or "powershell.exe"
    return ShellSpec(kind="powershell", executable=exe, tool_name="powershell")


def resolve_shell(
    shell: "str | ShellSpec | None" = "auto",
    platform: str | None = None,
    *,
    secure_search: bool = False,
) -> ShellSpec:
    """Resolve a shell choice (auto|bash|pwsh|powershell) to a concrete ShellSpec.

    ``auto`` picks PowerShell on Windows (``pwsh`` if installed, else Windows
    PowerShell) and bash everywhere else. When *platform* is not given, a
    non-auto ``HAMMER_SHELL`` environment variable overrides ``auto``.
    """
    if isinstance(shell, ShellSpec):
        return shell
    choice = (shell or "auto").strip().lower()
    if choice == "auto" and platform is None:
        env_choice = (os.environ.get("HAMMER_SHELL") or "").strip().lower()
        if env_choice and env_choice != "auto":
            choice = env_choice
    plat = platform or sys.platform
    if choice == "auto":
        if plat == "win32":
            if secure_search:
                from hammer.mxc import _which_absolute_path

                pwsh = _which_absolute_path("pwsh.exe")
            else:
                pwsh = shutil.which("pwsh")
            if pwsh:
                return ShellSpec(kind="powershell", executable=pwsh, tool_name="powershell")
            return _powershell_spec("powershell", secure_search=secure_search)
        return ShellSpec(kind="bash", executable="bash", tool_name="bash")
    if choice == "bash":
        return ShellSpec(kind="bash", executable="bash", tool_name="bash")
    if choice in ("pwsh", "powershell"):
        return _powershell_spec(choice, secure_search=secure_search)
    raise ValueError(f"unknown shell {shell!r}; expected one of: {', '.join(SHELL_CHOICES)}")


def popen_platform_kwargs(platform: str | None = None) -> dict[str, Any]:
    """Popen kwargs that put the child in its own process group/session for tree kills."""
    if (platform or sys.platform) == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def kill_process_tree(proc: Any, platform: str | None = None) -> None:
    """Kill *proc* and all of its descendants.

    POSIX: SIGKILL the whole process group (the child was started in its own session).
    Windows: ``taskkill /PID <pid> /T /F`` (errors ignored), falling back to ``proc.kill()``.
    """
    if (platform or sys.platform) == "win32":
        ok = False
        system_root = os.environ.get("SystemRoot")
        taskkill = Path(system_root) / "System32" / "taskkill.exe" if system_root else None
        if taskkill is not None and taskkill.is_absolute() and taskkill.is_file():
            try:
                res = subprocess.run(
                    [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=30,
                    **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}),
                )
                ok = res.returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
        if not ok:
            with contextlib.suppress(Exception):
                proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # type: ignore[attr-defined]
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        with contextlib.suppress(Exception):
            proc.kill()


def shell_tool_schema(
    spec: ShellSpec | None = None, user: str | None = None, workdir: Path | None = None
) -> dict[str, Any]:
    """Return the Freehand-style single shell tool JSON schema (bash or powershell)."""
    spec = spec or ShellSpec(kind="bash", executable="bash", tool_name="bash")
    account = user or current_user()
    cwd_note = f" in {workdir}" if workdir else ""
    if spec.is_powershell:
        description = (
            f"Run a PowerShell command ({spec.display_name} -NoProfile -Command) as {account}{cwd_note}. "
            "Returns combined output and the exit code; the process tree is killed after timeout_s seconds "
            "(default 120). For a job that should keep running, set background_after_s: if still running after "
            "that many seconds it keeps running in the background (not killed) and you get its pid and log "
            "file to read later."
        )
        command_desc = "PowerShell command to run."
        timeout_desc = "Seconds before the process tree is killed."
    else:
        description = (
            f"Run a bash command (bash -lc) as {account}{cwd_note}. Returns combined stdout+stderr and the "
            "exit code; the process group is killed after timeout_s seconds (default 120). For a job that "
            "should keep running, set background_after_s: if still running after that many seconds it keeps "
            "running in the background (not killed) and you get its pid and log file to read later."
        )
        command_desc = "Shell command to run with bash -lc."
        timeout_desc = "Seconds before the process group is killed."
    return {
        "name": spec.tool_name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": command_desc},
                "timeout_s": {
                    "type": "integer",
                    "description": timeout_desc,
                },
                "background_after_s": {
                    "type": "integer",
                    "description": (
                        "Optional. Seconds to wait before handing the still-running command off to the "
                        "background (replaces timeout_s; output goes to a log file)."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "Brief active-voice description of what this command does (5-10 words).",
                },
            },
            "required": ["command", "description"],
            "additionalProperties": False,
        },
    }


def bash_tool_schema(user: str | None = None, workdir: Path | None = None) -> dict[str, Any]:
    """Return the Freehand-style single bash tool JSON schema (backwards-compatible)."""
    return shell_tool_schema(ShellSpec(kind="bash", executable="bash", tool_name="bash"), user=user, workdir=workdir)


def truncate_middle(text: str, limit: int, full_path: Path | None = None) -> str:
    """Keep the start and end of oversized output, pointing to the full log file."""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - head - tail
    where = f"; full output: {full_path}" if full_path else ""
    return text[:head] + f"\n...[{removed} chars truncated{where}]...\n" + text[-tail:]


@dataclass
class BashExecution:
    command: str
    description: str
    timeout_s: int
    exit_code: int | None
    timed_out: bool
    elapsed_s: float
    raw_output: str
    llm_output: str
    output_file: Path | None
    pid: int | None = None
    backgrounded: bool = False


def _parse_positive_int(raw: Any, name: str) -> int | str:
    if isinstance(raw, bool):
        return f"bash: {name} must be a positive integer; nothing was run"
    if isinstance(raw, (int, float)):
        value = int(raw)
    elif isinstance(raw, str) and raw.strip().isdigit():
        value = int(raw.strip())
    else:
        return f"bash: {name} must be a positive integer; nothing was run"
    if value <= 0:
        return f"bash: {name} must be greater than 0; nothing was run"
    return value


def validate_bash_args(args: Any, default_timeout_s: int = 120) -> tuple[str, str, int, int | None] | str:
    """Validate tool arguments.

    Returns (command, description, timeout_s, background_after_s) or an error string.
    ``background_after_s`` is None unless the model asked for a background handoff.
    """
    if not isinstance(args, dict):
        return "bash: arguments must be a JSON object; nothing was run"
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return "bash: missing or invalid argument 'command'; nothing was run"
    description = str(args.get("description") or "").strip()
    raw_timeout = args.get("timeout_s")
    if raw_timeout is None:
        timeout_s = default_timeout_s
    else:
        parsed = _parse_positive_int(raw_timeout, "timeout_s")
        if isinstance(parsed, str):
            return parsed
        timeout_s = parsed
    raw_bg = args.get("background_after_s")
    background_after_s: int | None = None
    if raw_bg is not None:
        parsed = _parse_positive_int(raw_bg, "background_after_s")
        if isinstance(parsed, str):
            return parsed
        background_after_s = parsed
    return command, description, timeout_s, background_after_s


def run_bash_sync(
    command: str,
    *,
    workdir: Path,
    timeout_s: int = 120,
    max_chars: int = 40_000,
    output_file: Path | None = None,
    description: str = "",
    on_process: Callable[[subprocess.Popen[str]], Any] | None = None,
    background_after_s: int | None = None,
    shell: "str | ShellSpec | None" = "auto",
    env: dict[str, str] | None = None,
    sandbox: SandboxConfig | None = None,
    session_dir: Path | None = None,
    copilot_home: Path | None = None,
) -> BashExecution:
    """Execute a shell command (bash or PowerShell) synchronously with process-group timeout enforcement.

    *on_process* (optional) receives the live Popen right after spawn so callers can
    track and kill the process group on user cancellation.

    When *background_after_s* is set, output goes straight to a log file and the
    command is never killed: if it is still running after that many seconds it is
    left running detached and a ``backgrounded=True`` result is returned instead.
    """
    mxc_sandbox = sandbox is not None and sandbox.enabled and sys.platform == "win32"
    spec = resolve_shell(shell, secure_search=mxc_sandbox)
    effective_env = sanitize_sandbox_env(env) if (sandbox is not None and sandbox.enabled) else env
    policy_dir = (session_dir or workdir) / "sandbox"
    command_temp_dir = _create_mxc_command_temp_dir(policy_dir=policy_dir) if mxc_sandbox else None
    policy_path: Path | None = None
    defer_mxc_cleanup = False
    proc: subprocess.Popen[str] | None = None
    try:
        argv = wrap_shell_argv(
            spec.argv(spec.wrap(command)),
            config=sandbox,
            workdir=workdir,
            session_dir=session_dir,
            command_temp_dir=command_temp_dir,
            copilot_home=copilot_home,
            env=effective_env,
        )
        if mxc_sandbox:
            policy_path = Path(argv[1])
            if command_temp_dir is not None:
                _record_mxc_policy_path(command_temp_dir, policy_path)
        if background_after_s is not None and background_after_s > 0:
            result = _run_bash_with_handoff(
                command,
                workdir=workdir,
                background_after_s=background_after_s,
                max_chars=max_chars,
                output_file=output_file,
                description=description,
                on_process=on_process,
                spec=spec,
                env=effective_env,
                argv=argv,
                mxc_sandbox=mxc_sandbox,
                mxc_command_temp_dir=command_temp_dir,
                mxc_policy_path=policy_path,
            )
            defer_mxc_cleanup = result.backgrounded
            return result

        t0 = time.monotonic()
        mode_context = _windows_error_mode_for_child() if mxc_sandbox else contextlib.nullcontext()
        with mode_context:
            proc = subprocess.Popen(
                argv,
                cwd=str(workdir),
                env=effective_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **popen_platform_kwargs(),
            )
        if mxc_sandbox and command_temp_dir is not None:
            _record_mxc_executor_pid(command_temp_dir, proc.pid, policy_path)
        if on_process is not None:
            on_process(proc)
        timed_out = False
        try:
            stdout, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            kill_process_tree(proc)
            try:
                stdout, _ = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired as killed_exc:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=1)
                stdout = killed_exc.output or exc.output
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")

        elapsed_s = round(time.monotonic() - t0, 3)
        exit_code = None if timed_out else proc.returncode
        raw_output = (stdout or "").removeprefix("\ufeff")  # Windows PowerShell may emit a UTF-8 BOM

        saved_path: Path | None = None
        if output_file is not None and (len(raw_output) > max_chars or timed_out):
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(raw_output, encoding="utf-8")
            saved_path = output_file

        body = truncate_middle(raw_output, max_chars, saved_path)
        if timed_out:
            header = f"[timed out after {timeout_s}s; process group killed]"
        else:
            header = f"[exit_code={exit_code} elapsed={elapsed_s:.2f}s]"

        llm_output = f"{header}\n{body}" if body else header
        return BashExecution(
            command=command,
            description=description,
            timeout_s=timeout_s,
            exit_code=exit_code,
            timed_out=timed_out,
            elapsed_s=elapsed_s,
            raw_output=raw_output,
            llm_output=llm_output,
            output_file=saved_path,
            pid=proc.pid,
        )
    finally:
        if command_temp_dir is not None and not defer_mxc_cleanup:
            if proc is not None and proc.returncode is None:
                defer_mxc_cleanup = True
                _start_mxc_cleanup_after_process_exit(proc, command_temp_dir, policy_path)
            else:
                _cleanup_mxc_command_files(command_temp_dir, policy_path)


def _run_bash_with_handoff(
    command: str,
    *,
    workdir: Path,
    background_after_s: int,
    max_chars: int,
    output_file: Path | None,
    description: str,
    on_process: Callable[[subprocess.Popen[str]], Any] | None,
    spec: ShellSpec | None = None,
    env: dict[str, str] | None = None,
    argv: list[str] | None = None,
    mxc_sandbox: bool = False,
    mxc_command_temp_dir: Path | None = None,
    mxc_policy_path: Path | None = None,
) -> BashExecution:
    """Run with stdout+stderr in a log file; detach instead of killing after background_after_s."""
    if output_file is None:
        fd, tmp_name = tempfile.mkstemp(prefix="hammer-bash-", suffix=".log")
        os.close(fd)
        log_path = Path(tmp_name)
    else:
        log_path = output_file
        log_path.parent.mkdir(parents=True, exist_ok=True)

    spec = spec or resolve_shell("auto")
    cmd_argv = argv if argv is not None else spec.argv(spec.wrap(command))
    t0 = time.monotonic()
    # The parent's handle to the log is closed as soon as the child is spawned (the
    # child keeps its own inherited handle), so on Windows the log can be read, and
    # deleted once the child exits, without sharing violations from this process.
    with open(log_path, "wb") as log_fh:
        mode_context = _windows_error_mode_for_child() if mxc_sandbox else contextlib.nullcontext()
        with mode_context:
            proc = subprocess.Popen(
                cmd_argv,
                cwd=str(workdir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                close_fds=True,
                **popen_platform_kwargs(),
            )
    if mxc_sandbox and mxc_command_temp_dir is not None:
        _record_mxc_executor_pid(mxc_command_temp_dir, proc.pid, mxc_policy_path)
    if on_process is not None:
        on_process(proc)  # type: ignore[arg-type]

    backgrounded = False
    try:
        proc.wait(timeout=background_after_s)
    except subprocess.TimeoutExpired:
        backgrounded = True

    if backgrounded and mxc_sandbox and mxc_command_temp_dir is not None:
        _start_mxc_cleanup_after_process_exit(proc, mxc_command_temp_dir, mxc_policy_path)

    elapsed_s = round(time.monotonic() - t0, 3)
    raw_output = _read_log(log_path)
    body = truncate_middle(raw_output, max_chars, log_path)
    if backgrounded:
        header = f"[running in background pid={proc.pid} after {background_after_s}s; log={log_path}]"
        exit_code = None
    else:
        exit_code = proc.returncode
        header = f"[exit_code={exit_code} elapsed={elapsed_s:.2f}s]"
    llm_output = f"{header}\n{body}" if body else header
    return BashExecution(
        command=command,
        description=description,
        timeout_s=background_after_s,
        exit_code=exit_code,
        timed_out=False,
        elapsed_s=elapsed_s,
        raw_output=raw_output,
        llm_output=llm_output,
        output_file=log_path,
        pid=proc.pid,
        backgrounded=backgrounded,
    )


def _cleanup_mxc_after_process_exit(
    proc: subprocess.Popen[str], command_temp_dir: Path, policy_path: Path | None
) -> None:
    try:
        proc.wait()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Unable to wait for the background MXC process; temp data remains at %s: %s", command_temp_dir, exc)
        return
    _cleanup_mxc_command_files(command_temp_dir, policy_path)


def _start_mxc_cleanup_after_process_exit(
    proc: subprocess.Popen[str], command_temp_dir: Path, policy_path: Path | None
) -> None:
    try:
        threading.Thread(
            target=_cleanup_mxc_after_process_exit,
            args=(proc, command_temp_dir, policy_path),
            name="hammer-mxc-cleanup",
            daemon=True,
        ).start()
    except RuntimeError as exc:
        logger.warning(
            "Unable to start MXC cleanup worker; stale temp data remains at %s: %s",
            command_temp_dir,
            exc,
        )


def _cleanup_mxc_command_files(command_temp_dir: Path, policy_path: Path | None) -> None:
    if policy_path is not None:
        try:
            policy_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Unable to remove MXC policy file %s: %s", policy_path, exc)
    try:
        shutil.rmtree(command_temp_dir)
    except FileNotFoundError:
        _remove_mxc_owner_marker(command_temp_dir)
    except OSError as exc:
        logger.warning("Unable to remove MXC command temp directory %s: %s", command_temp_dir, exc)
    else:
        _remove_mxc_owner_marker(command_temp_dir)


def _mxc_owner_marker(command_temp_dir: Path) -> Path:
    return command_temp_dir.with_name(f"{command_temp_dir.name}.owner")


def _create_mxc_command_temp_dir(*, policy_dir: Path | None = None) -> Path:
    _cleanup_stale_mxc_temp_dirs(policy_dir=policy_dir)
    command_temp_dir = Path(tempfile.mkdtemp(prefix="hammer-mxc-"))
    try:
        _write_mxc_owner_marker(command_temp_dir, "pending", os.getpid())
    except OSError:
        shutil.rmtree(command_temp_dir, ignore_errors=True)
        raise
    return command_temp_dir


def _write_mxc_owner_marker(
    command_temp_dir: Path, state: str, pid: int, policy_path: Path | None = None
) -> None:
    marker = _mxc_owner_marker(command_temp_dir)
    marker.write_text(
        json.dumps(
            {
                "state": state,
                "pid": pid,
                "policy_path": str(policy_path) if policy_path is not None else None,
            }
        ),
        encoding="utf-8",
    )


def _record_mxc_policy_path(command_temp_dir: Path, policy_path: Path) -> None:
    try:
        _write_mxc_owner_marker(command_temp_dir, "pending", os.getpid(), policy_path)
    except OSError as exc:
        logger.warning("Unable to record MXC policy ownership for %s: %s", command_temp_dir, exc)


def _record_mxc_executor_pid(
    command_temp_dir: Path, pid: int, policy_path: Path | None = None
) -> None:
    try:
        _write_mxc_owner_marker(command_temp_dir, "executor", pid, policy_path)
    except OSError as exc:
        logger.warning("Unable to record MXC executor ownership for %s: %s", command_temp_dir, exc)


def _remove_mxc_owner_marker(command_temp_dir: Path) -> None:
    try:
        _mxc_owner_marker(command_temp_dir).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Unable to remove MXC temp owner marker for %s: %s", command_temp_dir, exc)


def _mxc_pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel32.OpenProcess
            open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            open_process.restype = ctypes.c_void_p
            handle = open_process(0x00100000, False, pid)  # SYNCHRONIZE
        except OSError as exc:
            logger.warning("Unable to check MXC executor process %s: %s", pid, exc)
            return True
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:  # ERROR_INVALID_PARAMETER: no process has this PID.
                return False
            logger.warning("Unable to open MXC executor process %s for a liveness check (error %s)", pid, error)
            return True

        try:
            wait_for_single_object = kernel32.WaitForSingleObject
            wait_for_single_object.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            wait_for_single_object.restype = ctypes.c_uint32
            result = wait_for_single_object(handle, 0)
            if result == 0x00000102:  # WAIT_TIMEOUT
                return True
            if result == 0x00000000:  # WAIT_OBJECT_0
                return False
            logger.warning(
                "Unable to check MXC executor process %s state (wait result 0x%08x)",
                pid,
                result,
            )
            return True
        finally:
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int
            close_handle(handle)

    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except ProcessLookupError:
        return False
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        logger.warning("Unable to check MXC executor process %s: %s", pid, exc)
        return True
    return True


def _cleanup_stale_mxc_temp_dirs(
    temp_root: Path | None = None, *, policy_dir: Path | None = None
) -> None:
    root = temp_root or Path(tempfile.gettempdir())
    try:
        markers = root.glob("hammer-mxc-*.owner")
        for marker in markers:
            try:
                owner = json.loads(marker.read_text(encoding="utf-8"))
                if not isinstance(owner, dict):
                    raise ValueError("owner marker must contain a JSON object")
                status = owner.get("state")
                pid = int(owner.get("pid", 0))
                policy_value = owner.get("policy_path")
            except (OSError, ValueError) as exc:
                logger.warning("Unable to read MXC temp owner marker %s: %s", marker, exc)
                continue
            if status != "executor" or pid <= 0 or _mxc_pid_is_running(pid):
                continue
            can_remove_temp = True
            if isinstance(policy_value, str) and policy_dir is not None:
                policy_path = Path(policy_value)
                if (
                    policy_path.is_absolute()
                    and policy_path.parent.resolve(strict=False) == policy_dir.resolve(strict=False)
                    and policy_path.name.startswith("policy-")
                    and policy_path.suffix == ".json"
                ):
                    try:
                        policy_path.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Unable to remove stale MXC policy file %s: %s", policy_path, exc)
                        can_remove_temp = False
            if not can_remove_temp:
                continue
            command_temp_dir = marker.with_suffix("")
            if not command_temp_dir.name.startswith("hammer-mxc-"):
                continue
            try:
                if command_temp_dir.is_symlink():
                    command_temp_dir.unlink()
                elif command_temp_dir.exists():
                    shutil.rmtree(command_temp_dir)
                marker.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Unable to remove stale MXC temp directory %s: %s", command_temp_dir, exc)
    except OSError as exc:
        logger.warning("Unable to scan for stale MXC temp directories in %s: %s", root, exc)


def _read_log(path: Path) -> str:
    """Read a (possibly still being written) log file without holding it open."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return ""
    return data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


async def run_bash(
    command: str,
    *,
    workdir: Path,
    timeout_s: int = 120,
    max_chars: int = 40_000,
    output_file: Path | None = None,
    description: str = "",
    on_process: Callable[[subprocess.Popen[str]], Any] | None = None,
    background_after_s: int | None = None,
    shell: "str | ShellSpec | None" = "auto",
    env: dict[str, str] | None = None,
    sandbox: SandboxConfig | None = None,
    session_dir: Path | None = None,
    copilot_home: Path | None = None,
) -> BashExecution:
    """Async wrapper running the shell in a worker thread so the SDK event loop stays responsive."""
    return await asyncio.to_thread(
        run_bash_sync,
        command,
        workdir=workdir,
        timeout_s=timeout_s,
        max_chars=max_chars,
        output_file=output_file,
        description=description,
        on_process=on_process,
        background_after_s=background_after_s,
        shell=shell,
        env=env,
        sandbox=sandbox,
        session_dir=session_dir,
        copilot_home=copilot_home,
    )
