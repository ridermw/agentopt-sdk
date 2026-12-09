"""Single bash tool implementation with model-set timeouts and middle truncation."""

from __future__ import annotations

import asyncio
import getpass
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def current_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "the current user"


def bash_tool_schema(user: str | None = None, workdir: Path | None = None) -> dict[str, Any]:
    """Return the Freehand-style single bash tool JSON schema."""
    account = user or current_user()
    cwd_note = f" in {workdir}" if workdir else ""
    return {
        "name": "bash",
        "description": (
            f"Run a bash command (bash -lc) as {account}{cwd_note}. Returns combined stdout+stderr and the "
            "exit code; the process group is killed after timeout_s seconds (default 120). For a job that "
            "should keep running, set background_after_s: if still running after that many seconds it keeps "
            "running in the background (not killed) and you get its pid and log file to read later."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run with bash -lc."},
                "timeout_s": {
                    "type": "integer",
                    "description": "Seconds before the process group is killed.",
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
) -> BashExecution:
    """Execute a bash command synchronously with process-group timeout enforcement.

    *on_process* (optional) receives the live Popen right after spawn so callers can
    track and kill the process group on user cancellation.

    When *background_after_s* is set, output goes straight to a log file and the
    command is never killed: if it is still running after that many seconds it is
    left running detached and a ``backgrounded=True`` result is returned instead.
    """
    if background_after_s is not None and background_after_s > 0:
        return _run_bash_with_handoff(
            command,
            workdir=workdir,
            background_after_s=background_after_s,
            max_chars=max_chars,
            output_file=output_file,
            description=description,
            on_process=on_process,
        )
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(workdir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    if on_process is not None:
        on_process(proc)
    timed_out = False
    try:
        stdout, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        partial = exc.output
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        rest, _ = proc.communicate()
        stdout = (partial or "") + (rest or "")

    elapsed_s = round(time.monotonic() - t0, 3)
    exit_code = None if timed_out else proc.returncode
    raw_output = stdout or ""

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


def _run_bash_with_handoff(
    command: str,
    *,
    workdir: Path,
    background_after_s: int,
    max_chars: int,
    output_file: Path | None,
    description: str,
    on_process: Callable[[subprocess.Popen[str]], Any] | None,
) -> BashExecution:
    """Run with stdout+stderr in a log file; detach instead of killing after background_after_s."""
    if output_file is None:
        fd, tmp_name = tempfile.mkstemp(prefix="agentopt-bash-", suffix=".log")
        os.close(fd)
        log_path = Path(tmp_name)
    else:
        log_path = output_file
        log_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with open(log_path, "wb") as log_fh:
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(workdir),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if on_process is not None:
        on_process(proc)  # type: ignore[arg-type]

    backgrounded = False
    try:
        proc.wait(timeout=background_after_s)
    except subprocess.TimeoutExpired:
        backgrounded = True

    elapsed_s = round(time.monotonic() - t0, 3)
    raw_output = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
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
) -> BashExecution:
    """Async wrapper running bash in a worker thread so the SDK event loop stays responsive."""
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
    )
