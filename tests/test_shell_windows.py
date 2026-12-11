"""Native Windows + PowerShell support, exercised offline on any OS.

Platform-specific branches are simulated (``platform="win32"`` arguments, patched
``sys``/``subprocess``/``os`` hooks) so these tests run on ubuntu-latest, macOS, and
windows-latest alike, with zero live Copilot calls.
"""

from __future__ import annotations

import asyncio
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import shellcompat as sh

from hammer import bash as bash_mod
from hammer.bash import (
    POWERSHELL_FLAGS,
    ShellSpec,
    bash_tool_schema,
    kill_process_tree,
    popen_platform_kwargs,
    resolve_shell,
    run_bash_sync,
    shell_tool_schema,
)
from hammer.cli import _build_parser, run_turn_interruptible
from hammer.config import RuntimeConfig, make_session_dir
from hammer.evaluators import score_deterministic
from hammer.harness import PROMPT_TEMPLATE_PATH, HammerHarness, render_system_prompt
from hammer.permissions import PermissionPolicy
from hammer.tasks import EvalTask
from test_harness import FakeClient

PWSH_PATH = r"C:\Program Files\PowerShell\7\pwsh.exe"
WINPS_PATH = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAMMER_HOME", str(tmp_path / "home"))


def _which(available: dict[str, str]) -> Any:
    return lambda name, *a, **k: available.get(name)


# --------------------------------------------------------------------------- #
# resolve_shell
# --------------------------------------------------------------------------- #


def test_auto_on_win32_prefers_pwsh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": PWSH_PATH, "powershell": WINPS_PATH}))
    spec = resolve_shell("auto", platform="win32")
    assert spec == ShellSpec(kind="powershell", executable=PWSH_PATH, tool_name="powershell")
    assert spec.is_powershell and spec.display_name == "pwsh"


def test_auto_on_win32_falls_back_to_windows_powershell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"powershell": WINPS_PATH}))
    spec = resolve_shell("auto", platform="win32")
    assert (spec.kind, spec.executable, spec.tool_name) == ("powershell", WINPS_PATH, "powershell")
    assert spec.display_name == "powershell"


def test_auto_on_win32_without_any_powershell_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({}))
    spec = resolve_shell("auto", platform="win32")
    assert (spec.kind, spec.executable, spec.tool_name) == ("powershell", "powershell.exe", "powershell")


@pytest.mark.parametrize("plat", ["linux", "darwin", "freebsd14"])
def test_auto_on_posix_is_bash(plat: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": "/usr/bin/pwsh"}))
    assert resolve_shell("auto", platform=plat) == ShellSpec(kind="bash", executable="bash", tool_name="bash")
    assert resolve_shell(None, platform=plat).tool_name == "bash"


@pytest.mark.parametrize("plat", ["win32", "linux"])
def test_explicit_choices(plat: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": PWSH_PATH, "powershell": WINPS_PATH}))
    assert resolve_shell("bash", platform=plat) == ShellSpec("bash", "bash", "bash")
    assert resolve_shell("pwsh", platform=plat) == ShellSpec("powershell", PWSH_PATH, "powershell")
    assert resolve_shell("powershell", platform=plat) == ShellSpec("powershell", WINPS_PATH, "powershell")
    assert resolve_shell(" PWSH ", platform=plat).executable == PWSH_PATH


def test_explicit_powershell_names_without_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({}))
    assert resolve_shell("pwsh", platform="win32").executable == "pwsh"
    assert resolve_shell("powershell", platform="win32").executable == "powershell.exe"


def test_resolve_shell_rejects_unknown_and_passes_specs_through() -> None:
    with pytest.raises(ValueError, match="unknown shell"):
        resolve_shell("zsh", platform="linux")
    spec = ShellSpec("powershell", "pwsh", "powershell")
    assert resolve_shell(spec) is spec


def test_hammer_shell_env_overrides_auto_only_without_explicit_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": PWSH_PATH}))
    monkeypatch.setenv("HAMMER_SHELL", "pwsh")
    assert resolve_shell("auto").tool_name == "powershell"
    assert resolve_shell("bash").tool_name == "bash"  # explicit choice wins
    assert resolve_shell("auto", platform="linux").tool_name == "bash"  # simulated platform ignores env
    monkeypatch.setenv("HAMMER_SHELL", "auto")
    assert resolve_shell("auto", platform="win32").tool_name == "powershell"


def test_runtime_config_shell_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAMMER_SHELL", raising=False)
    assert RuntimeConfig().shell == "auto"
    monkeypatch.setenv("HAMMER_SHELL", "powershell")
    cfg = RuntimeConfig()
    assert cfg.shell == "powershell"
    assert cfg.to_dict()["shell"] == "powershell"
    assert RuntimeConfig(shell="bash").shell == "bash"


# --------------------------------------------------------------------------- #
# argv construction and Popen flags
# --------------------------------------------------------------------------- #


def test_powershell_argv_construction() -> None:
    spec = ShellSpec("powershell", PWSH_PATH, "powershell")
    assert POWERSHELL_FLAGS == ("-NoLogo", "-NoProfile", "-NonInteractive", "-Command")
    assert spec.argv("Get-ChildItem") == [PWSH_PATH, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "Get-ChildItem"]
    wrapped = spec.wrap("Write-Output hi")
    assert "Write-Output hi" in wrapped
    assert "UTF8" in wrapped and "$LASTEXITCODE" in wrapped


def test_bash_argv_construction_is_unchanged() -> None:
    spec = ShellSpec("bash", "bash", "bash")
    assert spec.argv("echo hi") == ["bash", "-lc", "echo hi"]
    assert spec.wrap("echo hi") == "echo hi"


def test_popen_platform_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    assert popen_platform_kwargs("win32") == {"creationflags": 0x08000200}
    assert popen_platform_kwargs("linux") == {"start_new_session": True}


class _FakePopen:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def __init__(self, argv: list[str], **kwargs: Any) -> None:
        type(self).calls.append((argv, kwargs))
        self.pid = 4242
        self.returncode = 0
        stdout = kwargs.get("stdout")
        if hasattr(stdout, "write"):
            stdout.write(b"logged\r\n")

    def communicate(self, timeout: float | None = None) -> tuple[str, None]:
        return "hello\n", None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def poll(self) -> int:
        return 0


def _simulate_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(bash_mod.subprocess, "Popen", _FakePopen)
    _FakePopen.calls = []


def test_run_bash_sync_on_win32_uses_powershell_argv_and_creationflags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _simulate_win32(monkeypatch)
    monkeypatch.delenv("HAMMER_SHELL", raising=False)
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": PWSH_PATH}))
    res = run_bash_sync("Get-Date", workdir=tmp_path, timeout_s=5, shell="auto")
    assert res.exit_code == 0 and res.raw_output == "hello\n"
    argv, kwargs = _FakePopen.calls[0]
    assert argv[:5] == [PWSH_PATH, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command"]
    assert argv[5].splitlines()[1] == "Get-Date"
    assert kwargs["creationflags"] == 0x08000200
    assert "start_new_session" not in kwargs


def test_background_handoff_on_win32_uses_creationflags_and_releases_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _simulate_win32(monkeypatch)
    log = tmp_path / "bg.log"
    res = run_bash_sync("Start-Sleep 1", workdir=tmp_path, background_after_s=2, output_file=log, shell="powershell")
    _, kwargs = _FakePopen.calls[0]
    assert kwargs["creationflags"] == 0x08000200
    assert "start_new_session" not in kwargs
    assert kwargs["stdout"].closed  # parent handle closed right after spawn
    assert res.raw_output == "logged\n"  # CRLF normalized
    log.unlink()  # nothing in this process still holds the log open
    assert not log.exists()


# --------------------------------------------------------------------------- #
# kill_process_tree
# --------------------------------------------------------------------------- #


class _Proc:
    def __init__(self, pid: int = 1234) -> None:
        self.pid = pid
        self.killed = 0

    def kill(self) -> None:
        self.killed += 1


def test_kill_process_tree_win32_uses_taskkill(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []
    taskkill = tmp_path / "System32" / "taskkill.exe"
    taskkill.parent.mkdir()
    taskkill.write_text("")
    monkeypatch.setenv("SystemRoot", str(tmp_path))

    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    def no_killpg(*_a: Any) -> None:
        raise AssertionError("os.killpg must not be used on Windows")

    monkeypatch.setattr(bash_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(bash_mod.os, "killpg", no_killpg, raising=False)
    proc = _Proc(777)
    kill_process_tree(proc, platform="win32")
    assert calls == [[str(taskkill), "/PID", "777", "/T", "/F"]]
    assert proc.killed == 0


@pytest.mark.parametrize("outcome", ["nonzero", "missing"])
def test_kill_process_tree_win32_falls_back_to_proc_kill(outcome: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        if outcome == "missing":
            raise FileNotFoundError("taskkill")
        return SimpleNamespace(returncode=128)

    monkeypatch.setattr(bash_mod.subprocess, "run", fake_run)
    proc = _Proc()
    kill_process_tree(proc, platform="win32")  # errors are ignored
    assert proc.killed == 1


def test_kill_process_tree_posix_uses_killpg(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(bash_mod.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(bash_mod.os, "killpg", lambda pid, sig: calls.append((pid, sig)), raising=False)
    proc = _Proc(55)
    kill_process_tree(proc, platform="linux")
    assert calls == [(55, 9)] and proc.killed == 0

    def gone(pid: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(bash_mod.os, "killpg", gone, raising=False)
    kill_process_tree(proc, platform="linux")
    assert proc.killed == 1


async def test_harness_kill_running_processes_uses_kill_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hammer import harness as harness_mod

    killed: list[int] = []
    monkeypatch.setattr(harness_mod, "kill_process_tree", lambda proc: killed.append(proc.pid))
    h = HammerHarness(
        RuntimeConfig(workdir=tmp_path, permission_mode="auto"),
        session_dir=make_session_dir(tmp_path),
        client_factory=lambda _: FakeClient([]),
    )
    class P:
        def __init__(self, pid: int, rc: int | None) -> None:
            self.pid, self.rc = pid, rc

        def poll(self) -> int | None:
            return self.rc

        def wait(self, timeout: float) -> int:
            assert self.pid in killed and timeout > 0
            self.rc = 1
            return self.rc

    live, done = P(11, None), P(12, 0)
    h._running_procs = {live, done}  # type: ignore[assignment]
    assert h.kill_running_processes() == 1
    assert killed == [11]
    assert h.running_process_count() == 0


# --------------------------------------------------------------------------- #
# Tool schema, prompt, and harness tool allowlist
# --------------------------------------------------------------------------- #


def test_powershell_tool_schema() -> None:
    schema = shell_tool_schema(ShellSpec("powershell", PWSH_PATH, "powershell"), user="someone", workdir=Path("w"))
    assert schema["name"] == "powershell"
    desc = schema["description"]
    assert "PowerShell" in desc and "pwsh" in desc and "background_after_s" in desc and "timeout_s" in desc
    assert "bash -lc" not in desc and "nohup" not in desc
    props = schema["parameters"]["properties"]
    assert set(props) == {"command", "timeout_s", "background_after_s", "description"}
    assert "PowerShell" in props["command"]["description"]
    assert schema["parameters"]["required"] == ["command", "description"]


def test_bash_tool_schema_is_backwards_compatible() -> None:
    schema = bash_tool_schema(user="someone")
    assert schema["name"] == "bash"
    assert "bash -lc" in schema["description"]
    assert schema == shell_tool_schema(None, user="someone")


def test_prompt_template_renders_shell_tool(tmp_path: Path) -> None:
    raw = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "Tool: {shell_tool}." in raw
    ps = render_system_prompt(tmp_path / "transcript.json", shell_tool="powershell")
    assert "Tool: powershell." in ps and "{shell_tool}" not in ps and "Tool: bash." not in ps
    default = render_system_prompt(tmp_path / "transcript.json")
    assert "Tool: bash." in default and "{shell_tool}" not in default


@pytest.mark.parametrize("shell, tool", [("powershell", "powershell"), ("pwsh", "powershell"), ("bash", "bash")])
async def test_harness_exposes_single_shell_tool(
    shell: str, tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bash_mod.shutil, "which", _which({"pwsh": PWSH_PATH, "powershell": WINPS_PATH}))
    fake = FakeClient([[{"reply": "ok"}]])
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto", shell=shell)
    async with HammerHarness(
        cfg,
        session_dir=tmp_path / "sess",
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
    ) as harness:
        res = await harness.run("hi")
    assert res.reply == "ok"
    params = fake.sessions[0].params
    assert params["tools"]["available_tools"] == [f"custom:{tool}"]
    assert [t.name for t in params["tools"]["definitions"]] == [tool]
    assert f"Tool: {tool}." in params["system_message"]["content"]
    assert harness.shell_spec.tool_name == tool


async def test_harness_powershell_tool_runs_commands_and_records_tool_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive a full tool call through the harness with a stubbed runner (no real shell needed)."""
    from hammer import harness as harness_mod

    seen: dict[str, Any] = {}

    async def fake_run_bash(command: str, **kwargs: Any) -> Any:
        seen["command"], seen["shell"] = command, kwargs.get("shell")
        return bash_mod.BashExecution(
            command=command, description="", timeout_s=5, exit_code=0, timed_out=False, elapsed_s=0.1,
            raw_output="hi\n", llm_output="[exit_code=0 elapsed=0.10s]\nhi\n", output_file=None, pid=None,
        )

    monkeypatch.setattr(harness_mod, "run_bash", fake_run_bash)
    fake = FakeClient([[{"command": "Write-Output hi", "description": "Say hi", "call_id": "c1"}, {"reply": "done"}]])
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", shell="powershell")
    async with HammerHarness(cfg, session_dir=tmp_path / "s", client_factory=lambda _: fake) as harness:
        res = await harness.run("go")
    assert res.reply == "done"
    assert seen["command"] == "Write-Output hi"
    assert isinstance(seen["shell"], ShellSpec) and seen["shell"].is_powershell
    call = next(e for e in harness.trajectory.read_all() if e["kind"] == "tool_call")
    assert call["tool"] == "powershell"


# --------------------------------------------------------------------------- #
# Verifiers route through the configured shell
# --------------------------------------------------------------------------- #


def test_shell_verifier_routes_shell_and_powershell_variant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hammer import evaluators as ev

    calls: list[tuple[str, Any]] = []

    def fake_run(cmd: str, **kwargs: Any) -> Any:
        calls.append((cmd, kwargs.get("shell")))
        return SimpleNamespace(timed_out=False, exit_code=0, raw_output="")

    monkeypatch.setattr(ev, "run_bash_sync", fake_run)
    verifier = {"type": "shell", "command": "test -f x", "command_powershell": "Test-Path x", "shell": "powershell"}
    assert score_deterministic(EvalTask(id="a", prompt="p", verifier=verifier), reply="", workdir=tmp_path).hard == 1.0
    no_shell = {"type": "shell", "command": "test -f x"}
    score_deterministic(EvalTask(id="b", prompt="p", verifier=no_shell), reply="", workdir=tmp_path)
    as_bash = {**verifier, "shell": "bash"}
    score_deterministic(EvalTask(id="c", prompt="p", verifier=as_bash), reply="", workdir=tmp_path)
    assert calls == [("Test-Path x", "powershell"), ("test -f x", "auto"), ("test -f x", "bash")]


def test_envgen_probe_routes_verifier_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from hammer import envgen as eg

    shells: list[Any] = []

    def fake_run(cmd: str, **kwargs: Any) -> Any:
        shells.append(kwargs.get("shell"))
        return SimpleNamespace(timed_out=False, exit_code=0, raw_output="")

    monkeypatch.setattr(eg, "run_bash_sync", fake_run)
    task = EvalTask(
        id="t", prompt="p", setup_cmd="New-Item seed.txt",
        verifier={"type": "contains", "required": ["zzz"], "shell": "pwsh"},
        metadata={"reference_solution_cmd": "Write-Output zzz"},
    )
    eg.probe_task(task)
    assert shells == ["pwsh", "pwsh"]


def test_envgen_synthesis_prompt_names_the_shell() -> None:
    from hammer.envgen import BehaviorMap, build_synthesis_prompt

    bmap = BehaviorMap(source="report", total_signals=0, modes=[])
    assert "with PowerShell" in build_synthesis_prompt(bmap, 2, shell="powershell")
    assert "with bash" in build_synthesis_prompt(bmap, 2, shell="bash")


# --------------------------------------------------------------------------- #
# CLI --shell
# --------------------------------------------------------------------------- #


def test_cli_shell_flag_on_top_level_and_subcommands() -> None:
    parser = _build_parser()
    assert parser.parse_args([]).shell is None
    assert parser.parse_args(["--shell", "pwsh"]).shell == "pwsh"
    assert parser.parse_args(["eval", "--suite", "s.jsonl", "--shell", "powershell"]).shell == "powershell"
    assert parser.parse_args(["bench", "--suite", "s", "--models", "m", "--shell", "bash"]).shell == "bash"
    assert parser.parse_args(["optimize", "--suite", "s", "--out", "o", "--shell", "auto"]).shell == "auto"
    # A top-level --shell survives a subcommand that does not repeat it.
    assert parser.parse_args(["--shell", "pwsh", "eval", "--suite", "s"]).shell == "pwsh"
    with pytest.raises(SystemExit):
        parser.parse_args(["--shell", "zsh"])


# --------------------------------------------------------------------------- #
# Ctrl+C on Windows: add_signal_handler raises NotImplementedError
# --------------------------------------------------------------------------- #


async def test_sigint_falls_back_to_signal_signal_when_loop_handler_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()

    def unsupported(*_a: Any, **_k: Any) -> None:
        raise NotImplementedError  # what Windows ProactorEventLoop does

    removed: list[Any] = []
    monkeypatch.setattr(loop, "add_signal_handler", unsupported)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: removed.append(sig))

    fake = FakeClient([[{"command": sh.sleep(30), "call_id": "c1"}, {"reply": "never"}]])
    h = HammerHarness(
        RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto"),
        session_dir=make_session_dir(tmp_path),
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
    )
    previous = signal.getsignal(signal.SIGINT)
    installed: list[Any] = []

    async def press_ctrl_c() -> None:
        for _ in range(500):
            if h.running_process_count():
                break
            await asyncio.sleep(0.02)
        installed.append(signal.getsignal(signal.SIGINT))
        if h.running_process_count():  # only press Ctrl+C while the turn is really in flight
            signal.raise_signal(signal.SIGINT)

    async with h:
        sender = loop.create_task(press_ctrl_c())
        res = await asyncio.wait_for(run_turn_interruptible(h, "long job"), timeout=30)
        await sender
    assert res is None  # interrupted turn returns to the prompt instead of exiting
    assert installed and installed[0] is not previous and callable(installed[0])
    assert h.running_process_count() == 0
    assert fake.sessions[0].aborted
    assert signal.getsignal(signal.SIGINT) == previous  # restored in finally
    assert removed == []  # the loop API was never installed, so never removed


async def test_sigint_fallback_restores_handler_after_normal_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *a, **k: (_ for _ in ()).throw(NotImplementedError()))
    installed: list[Any] = []
    real_signal = signal.signal

    def recording_signal(sig: int, handler: Any) -> Any:
        installed.append(handler)
        return real_signal(sig, handler)

    monkeypatch.setattr(signal, "signal", recording_signal)
    previous = signal.getsignal(signal.SIGINT)
    h = HammerHarness(
        RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto"),
        session_dir=make_session_dir(tmp_path),
        client_factory=lambda _: FakeClient([[{"reply": "done"}]]),
    )
    async with h:
        res = await run_turn_interruptible(h, "quick")
    assert res is not None and res.reply == "done"
    assert len(installed) == 2 and callable(installed[0]) and installed[1] is previous
    assert signal.getsignal(signal.SIGINT) == previous


def test_tool_called_verifier_treats_bash_and_powershell_as_the_shell_tool(tmp_path: Path) -> None:
    task = EvalTask(id="t", prompt="p", verifier={"type": "tool_called", "tools": ["bash"]})
    events = [{"kind": "tool_call", "tool": "powershell"}]
    assert score_deterministic(task, reply="", workdir=tmp_path, trajectory_events=events).hard == 1.0
    assert score_deterministic(task, reply="", workdir=tmp_path, trajectory_events=[]).hard == 0.0
