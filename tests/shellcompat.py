"""Shell-neutral command builders so the suite runs natively on bash (POSIX) and PowerShell (Windows).

The active shell is whatever ``resolve_shell()`` picks for this machine: PowerShell on
Windows, bash elsewhere, or an explicit ``AGENTOPT_SHELL`` override (for example,
``AGENTOPT_SHELL=pwsh pytest`` exercises the PowerShell path on macOS or Linux).
"""

from __future__ import annotations

import sys
from pathlib import Path

from agentopt.bash import resolve_shell

SHELL = resolve_shell()
TOOL = SHELL.tool_name
IS_PS = SHELL.is_powershell
PY = sys.executable


def _q(text: str) -> str:
    """Single-quote a literal for bash or PowerShell (both treat '...' as literal)."""
    if IS_PS:
        return "'" + text.replace("'", "''") + "'"
    return "'" + text.replace("'", "'\"'\"'") + "'"


def run_python_file(script: Path, *args: str) -> str:
    """Command that runs *script* with the current interpreter."""
    parts = " ".join(_q(a) for a in (str(script), *args))
    return f"& {_q(PY)} {parts}" if IS_PS else f"{_q(PY)} {parts}"


def python_cmd(code: str, tmp_dir: Path, name: str = "snippet.py") -> str:
    """Write *code* to a script under *tmp_dir* and return a command that runs it."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    script = tmp_dir / name
    script.write_text(code, encoding="utf-8")
    return run_python_file(script)


def echo(text: str) -> str:
    return f"Write-Output {_q(text)}" if IS_PS else f"echo {_q(text)}"


def echo_stderr(text: str) -> str:
    return f"[Console]::Error.WriteLine({_q(text)})" if IS_PS else f"echo {_q(text)} >&2"


def sleep(seconds: float) -> str:
    return f"Start-Sleep -Milliseconds {int(seconds * 1000)}" if IS_PS else f"sleep {seconds:g}"


def exit_with(code: int) -> str:
    return f"exit {code}"


def seq(*commands: str) -> str:
    """Run commands one after another (';' separates statements in both shells)."""
    return "; ".join(commands)


def write_file(name: str, text: str) -> str:
    """Write *text* plus a newline to *name* as UTF-8 (no BOM) in the cwd."""
    if IS_PS:
        return (
            f"[System.IO.File]::WriteAllText((Join-Path (Get-Location) {_q(name)}), {_q(text)} + [char]10)"
        )
    return f"printf '%s\\n' {_q(text)} > {_q(name)}"


def file_has_line(name: str, text: str) -> str:
    """Verifier command: exit 0 only if *name* exists and has an exact line *text*."""
    if IS_PS:
        return (
            f"if ((Test-Path {_q(name)}) -and ((Get-Content {_q(name)}) -contains {_q(text)})) "
            "{ exit 0 } else { exit 1 }"
        )
    return f"grep -qx {_q(text)} {_q(name)}"


def ticker(count: int, interval_s: float) -> str:
    """Print 'started' then 'tick<i>' every *interval_s* seconds, *count* times."""
    if IS_PS:
        return (
            f"Write-Output started; foreach ($i in 1..{count}) "
            f"{{ Start-Sleep -Milliseconds {int(interval_s * 1000)}; Write-Output ('tick' + $i) }}"
        )
    seqs = " ".join(str(i) for i in range(1, count + 1))
    return f"echo started; for i in {seqs}; do sleep {interval_s:g}; echo tick$i; done"
