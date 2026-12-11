"""Tests for the single shell tool execution, timeouts, and middle truncation (bash or PowerShell)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shellcompat as sh

from hammer import bash as bash_mod
from hammer import mxc as mxc_mod
from hammer.bash import bash_tool_schema, kill_process_tree, run_bash_sync, truncate_middle, validate_bash_args
from hammer.sandbox import SandboxConfig, SandboxError


def test_validate_bash_args_defaults_and_errors() -> None:
    assert validate_bash_args({"command": "echo hi", "description": "Print hi"}) == ("echo hi", "Print hi", 120, None)
    assert validate_bash_args({"command": "echo hi", "description": "Print hi", "timeout_s": 5}) == (
        "echo hi",
        "Print hi",
        5,
        None,
    )
    assert isinstance(validate_bash_args("not a dict"), str)
    assert isinstance(validate_bash_args({"description": "missing cmd"}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": 0}), str)
    assert isinstance(validate_bash_args({"command": "echo hi", "timeout_s": True}), str)


def test_validate_bash_args_background_after_s() -> None:
    ok = validate_bash_args({"command": "make", "description": "Build", "background_after_s": 30})
    assert ok == ("make", "Build", 120, 30)
    assert validate_bash_args({"command": "make", "background_after_s": "7"}) == ("make", "", 120, 7)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows executable lookup only")
def test_sandbox_shell_lookup_ignores_executables_in_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_pwsh = tmp_path / "pwsh.exe"
    fake_pwsh.write_bytes(b"not an executable")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ".")

    spec = bash_mod.resolve_shell("pwsh", secure_search=True)

    assert spec.executable != str(fake_pwsh)
    assert not Path(spec.executable).is_absolute()


def test_windows_tree_kill_uses_absolute_system_taskkill_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    system_dir = tmp_path / "System32"
    system_dir.mkdir()
    taskkill = system_dir / "taskkill.exe"
    taskkill.write_bytes(b"system tool")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        bash_mod.subprocess,
        "run",
        lambda argv, **kwargs: captured.update(argv=argv) or type("Result", (), {"returncode": 0})(),
    )
    process = type("Process", (), {"pid": 123, "kill": lambda self: pytest.fail("taskkill should succeed")})()

    kill_process_tree(process, platform="win32")

    assert captured["argv"][0] == str(taskkill)
    for bad in (0, -1, True, "soon", 1.5j):
        assert isinstance(validate_bash_args({"command": "make", "background_after_s": bad}), str)


def test_bash_tool_schema_exposes_optional_background_after_s() -> None:
    schema = bash_tool_schema(user="someone")
    props = schema["parameters"]["properties"]
    assert props["background_after_s"]["type"] == "integer"
    assert "background_after_s" not in schema["parameters"]["required"]


def test_truncate_middle_preserves_head_and_tail(tmp_path: Path) -> None:
    text = "A" * 500 + "B" * 500
    out_file = tmp_path / "full.txt"
    truncated = truncate_middle(text, 200, out_file)
    assert truncated.startswith("A" * 100)
    assert truncated.endswith("B" * 100)
    assert "800 chars truncated" in truncated
    assert str(out_file) in truncated


def test_run_bash_sync_captures_stdout_stderr_and_exit_code(tmp_path: Path) -> None:
    cmd = sh.seq(sh.echo("out"), sh.echo_stderr("err"), sh.exit_with(3))
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=30)
    assert res.exit_code == 3
    assert not res.timed_out
    assert "out" in res.raw_output
    assert "err" in res.raw_output
    assert "[exit_code=3" in res.llm_output


def test_run_bash_sync_kills_process_group_on_timeout(tmp_path: Path) -> None:
    out_file = tmp_path / "timeout.txt"
    cmd = sh.seq(sh.echo("before"), sh.sleep(30))
    t0 = time.monotonic()
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=3, output_file=out_file)
    assert time.monotonic() - t0 < 25
    assert res.timed_out
    assert res.exit_code is None
    assert "timed out after 3s" in res.llm_output
    assert out_file.exists()


def test_run_bash_sync_bounds_wait_after_killing_timed_out_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class Process:
        pid = 123
        returncode = None

        def __init__(self):
            self.timeouts: list[int | None] = []
            self.killed = False

        def communicate(self, timeout=None):
            self.timeouts.append(timeout)
            output = "partial output" if len(self.timeouts) == 1 else "complete output"
            raise bash_mod.subprocess.TimeoutExpired("fake", timeout, output=output)

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.returncode = -9
            return self.returncode

    process = Process()
    monkeypatch.setattr(
        bash_mod,
        "resolve_shell",
        lambda shell, **kwargs: bash_mod.ShellSpec(kind="bash", executable="bash", tool_name="bash"),
    )
    monkeypatch.setattr(bash_mod.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(bash_mod, "kill_process_tree", lambda proc: None)

    result = run_bash_sync("sleep", workdir=tmp_path, timeout_s=1)

    assert process.timeouts == [1, 10]
    assert process.killed
    assert result.timed_out
    assert result.raw_output == "complete output"


def test_stale_mxc_temp_cleanup_removes_only_dead_executor_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stale_dir = tmp_path / "hammer-mxc-stale"
    pending_dir = tmp_path / "hammer-mxc-pending"
    active_dir = tmp_path / "hammer-mxc-active"
    for path in (stale_dir, pending_dir, active_dir):
        path.mkdir()
    stale_policy = tmp_path / "session" / "sandbox" / "policy-stale.json"
    active_policy = tmp_path / "session" / "sandbox" / "policy-active.json"
    for path in (stale_policy, active_policy):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    (tmp_path / "hammer-mxc-stale.owner").write_text(
        json.dumps({"state": "executor", "pid": 123, "policy_path": str(stale_policy)}), encoding="ascii"
    )
    (tmp_path / "hammer-mxc-pending.owner").write_text(
        json.dumps({"state": "pending", "pid": 456, "policy_path": None}), encoding="ascii"
    )
    (tmp_path / "hammer-mxc-active.owner").write_text(
        json.dumps({"state": "executor", "pid": 789, "policy_path": str(active_policy)}), encoding="ascii"
    )
    monkeypatch.setattr(bash_mod, "_mxc_pid_is_running", lambda pid: pid == 789)

    bash_mod._cleanup_stale_mxc_temp_dirs(tmp_path, policy_dir=stale_policy.parent)

    assert not stale_dir.exists()
    assert not (tmp_path / "hammer-mxc-stale.owner").exists()
    assert not stale_policy.exists()
    assert pending_dir.exists()
    assert (tmp_path / "hammer-mxc-pending.owner").exists()
    assert active_dir.exists()
    assert (tmp_path / "hammer-mxc-active.owner").exists()
    assert active_policy.exists()


def test_stale_mxc_cleanup_does_not_remove_policy_outside_known_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    command_temp_dir = tmp_path / "hammer-mxc-stale"
    command_temp_dir.mkdir()
    unrelated_policy = tmp_path / "other-session" / "sandbox" / "policy-valuable.json"
    unrelated_policy.parent.mkdir(parents=True)
    unrelated_policy.write_text("keep", encoding="utf-8")
    (tmp_path / "hammer-mxc-stale.owner").write_text(
        json.dumps(
            {"state": "executor", "pid": 123, "policy_path": str(unrelated_policy)}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bash_mod, "_mxc_pid_is_running", lambda pid: False)

    bash_mod._cleanup_stale_mxc_temp_dirs(tmp_path)

    assert unrelated_policy.read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process liveness only")
def test_windows_mxc_pid_check_does_not_send_a_console_signal(monkeypatch: pytest.MonkeyPatch):
    child = bash_mod.subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        stdin=bash_mod.subprocess.DEVNULL,
        stdout=bash_mod.subprocess.DEVNULL,
        stderr=bash_mod.subprocess.DEVNULL,
    )
    try:
        with monkeypatch.context() as context:
            context.setattr(
                bash_mod.os,
                "kill",
                lambda *args: pytest.fail("Windows liveness checks must not send os.kill signals"),
            )
            assert bash_mod._mxc_pid_is_running(child.pid)
        assert child.poll() is None
        child.terminate()
        child.wait(timeout=5)
        assert not bash_mod._mxc_pid_is_running(child.pid)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)


def test_run_bash_sync_spills_oversized_output_to_file(tmp_path: Path) -> None:
    out_file = tmp_path / "big.txt"
    cmd = sh.python_cmd("print('x' * 2000)\n", tmp_path / "scripts")
    res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=30, max_chars=200, output_file=out_file)
    assert res.exit_code == 0
    assert res.output_file == out_file
    assert out_file.exists()
    assert len(out_file.read_text(encoding="utf-8")) >= 2000
    assert "chars truncated" in res.llm_output


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MXC only")
def test_run_bash_sync_uses_mxc_policy_and_probes_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    shell_dir = tmp_path / "powershell"
    executor_dir = tmp_path / "mxc"
    for path in (workdir, session_dir, shell_dir, executor_dir):
        path.mkdir()
    executor = executor_dir / "wxc-exec.exe"
    pwsh = shell_dir / "pwsh.exe"
    events: list[str] = []
    launched: dict[str, object] = {}

    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executor, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: events.append("signature"))
    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", lambda path, **kwargs: events.append("probe") or "supported")
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: (str(pwsh), "7.6.1", None))
    monkeypatch.setattr(mxc_mod, "_which_absolute_path", lambda name, **kwargs: str(pwsh))

    class Process:
        pid = 123
        returncode = 0

        def communicate(self, timeout=None):
            return "contained output", None

    def fake_popen(argv, **kwargs):
        events.append("launch")
        launched["argv"] = argv
        launched["policy"] = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        launched["env"] = kwargs["env"]
        return Process()

    monkeypatch.setattr(bash_mod.subprocess, "Popen", fake_popen)
    result = run_bash_sync(
        "Write-Output 'inside MXC'",
        workdir=workdir,
        shell="pwsh",
        sandbox=SandboxConfig(mode="os"),
        session_dir=session_dir,
        env={"SystemRoot": str(tmp_path), "PATH": "", "HAMMER_TEST": "kept", "GH_TOKEN": "secret"},
    )

    assert events == ["signature", "probe", "launch"]
    argv = launched["argv"]
    assert argv == [str(executor), argv[1]]
    policy_path = Path(argv[1])
    policy = launched["policy"]
    assert str(policy_path.parent.resolve()) in policy["filesystem"]["deniedPaths"]
    assert not policy_path.exists()
    assert policy["process"]["cwd"] == str(workdir.resolve())
    child_env = dict(item.split("=", 1) for item in policy["process"]["env"])
    command_temp = Path(child_env["TEMP"])
    assert not sandbox_is_within(command_temp, session_dir)
    assert not command_temp.exists()
    assert not command_temp.with_name(f"{command_temp.name}.owner").exists()
    assert child_env["HAMMER_TEST"] == "kept"
    assert "GH_TOKEN" not in child_env
    assert "GH_TOKEN" not in launched["env"]
    assert result.exit_code == 0
    assert "contained output" in result.raw_output


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MXC only")
def test_mxc_timeout_defers_temp_cleanup_until_executor_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading

    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    executor_dir = tmp_path / "mxc"
    for path in (workdir, session_dir, executor_dir):
        path.mkdir()
    executor = executor_dir / "wxc-exec.exe"
    pwsh = tmp_path / "pwsh.exe"
    completed = threading.Event()
    cleanup_started = threading.Event()
    launched_policy: dict[str, object] = {}
    real_remove_marker = bash_mod._remove_mxc_owner_marker

    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executor, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", lambda path, **kwargs: "supported")
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: (str(pwsh), "7.6.1", None))
    monkeypatch.setattr(mxc_mod, "_which_absolute_path", lambda name, **kwargs: str(pwsh))

    class Process:
        pid = 123
        returncode = None

        def communicate(self, timeout=None):
            raise bash_mod.subprocess.TimeoutExpired("wxc-exec.exe", timeout, output="partial")

        def kill(self):
            pass

        def wait(self, timeout=None):
            if timeout is not None or not completed.wait(5):
                raise bash_mod.subprocess.TimeoutExpired("wxc-exec.exe", timeout)
            self.returncode = -9
            return self.returncode

        def poll(self):
            return self.returncode

    def fake_popen(argv, **kwargs):
        launched_policy["policy_path"] = argv[1]
        launched_policy["policy"] = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        return Process()

    def recording_remove_marker(path):
        result = real_remove_marker(path)
        cleanup_started.set()
        return result

    monkeypatch.setattr(bash_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(bash_mod, "kill_process_tree", lambda proc: None)
    monkeypatch.setattr(bash_mod, "_remove_mxc_owner_marker", recording_remove_marker)
    result = run_bash_sync(
        "Start-Sleep -Seconds 30",
        workdir=workdir,
        shell="pwsh",
        sandbox=SandboxConfig(mode="os"),
        session_dir=session_dir,
        env={"SystemRoot": str(tmp_path), "PATH": ""},
        timeout_s=1,
    )

    child_env = dict(item.split("=", 1) for item in launched_policy["policy"]["process"]["env"])
    command_temp = Path(child_env["TEMP"])
    policy_path = Path(str(launched_policy["policy_path"]))
    owner_marker = command_temp.with_name(f"{command_temp.name}.owner")
    assert result.timed_out
    assert command_temp.exists()
    assert policy_path.exists()
    assert json.loads(owner_marker.read_text(encoding="utf-8"))["state"] == "executor"

    completed.set()
    assert cleanup_started.wait(5)
    assert not command_temp.exists()
    assert not policy_path.exists()
    assert not owner_marker.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MXC only")
def test_mxc_background_temp_is_removed_after_job_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading

    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    executor_dir = tmp_path / "mxc"
    for path in (workdir, session_dir, executor_dir):
        path.mkdir()
    executor = executor_dir / "wxc-exec.exe"
    pwsh = tmp_path / "pwsh.exe"
    completed = threading.Event()
    cleanup_started = threading.Event()
    launched_policy: dict[str, object] = {}
    real_remove_marker = bash_mod._remove_mxc_owner_marker

    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executor, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", lambda path, **kwargs: "supported")
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: (str(pwsh), "7.6.1", None))
    monkeypatch.setattr(mxc_mod, "_which_absolute_path", lambda name, **kwargs: str(pwsh))

    class Process:
        pid = 123
        returncode = None

        def wait(self, timeout=None):
            if completed.wait(timeout):
                self.returncode = 0
                return 0
            raise bash_mod.subprocess.TimeoutExpired("wxc-exec.exe", timeout)

    def fake_popen(argv, **kwargs):
        launched_policy["policy_path"] = argv[1]
        launched_policy["policy"] = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        return Process()

    def recording_remove_marker(path):
        result = real_remove_marker(path)
        cleanup_started.set()
        return result

    monkeypatch.setattr(bash_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(bash_mod, "_remove_mxc_owner_marker", recording_remove_marker)
    result = run_bash_sync(
        "Start-Sleep -Seconds 30",
        workdir=workdir,
        shell="pwsh",
        sandbox=SandboxConfig(mode="os"),
        session_dir=session_dir,
        env={"SystemRoot": str(tmp_path), "PATH": ""},
        background_after_s=1,
    )

    child_env = dict(item.split("=", 1) for item in launched_policy["policy"]["process"]["env"])
    command_temp = Path(child_env["TEMP"])
    assert result.backgrounded
    assert not sandbox_is_within(command_temp, session_dir)
    assert command_temp.exists()
    owner_marker = command_temp.with_name(f"{command_temp.name}.owner")
    assert json.loads(owner_marker.read_text(encoding="utf-8")) == {
        "state": "executor",
        "pid": 123,
        "policy_path": str(Path(launched_policy["policy_path"])),
    }

    completed.set()
    assert cleanup_started.wait(5)
    assert not command_temp.exists()
    assert not owner_marker.exists()


def sandbox_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MXC only")
def test_run_bash_sync_does_not_launch_after_mxc_probe_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workdir = tmp_path / "work"
    executor_dir = tmp_path / "mxc"
    workdir.mkdir()
    executor_dir.mkdir()
    executor = executor_dir / "wxc-exec.exe"
    pwsh = str(tmp_path / "pwsh.exe")
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executor, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: (pwsh, "7.6.1", None))
    monkeypatch.setattr(mxc_mod, "_which_absolute_path", lambda name, **kwargs: pwsh)

    def failed_probe(path: Path, **kwargs) -> str:
        raise mxc_mod.MxcError("host probe failed")

    def unexpected_popen(*args, **kwargs):
        raise AssertionError("workload must not start when the MXC host probe fails")

    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", failed_probe)
    monkeypatch.setattr(bash_mod.subprocess, "Popen", unexpected_popen)

    with pytest.raises(SandboxError, match="host probe failed"):
        run_bash_sync(
            "Write-Output nope",
            workdir=workdir,
            shell="pwsh",
            sandbox=SandboxConfig(mode="os"),
            env={"SystemRoot": str(tmp_path), "PATH": ""},
        )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process error mode only")
def test_mxc_error_mode_is_restored_after_child_creation(monkeypatch: pytest.MonkeyPatch):
    calls: list[int] = []
    state = {"value": 0x20}

    class Function:
        def __init__(self, callback):
            self.callback = callback

        def __call__(self, *args):
            return self.callback(*args)

    class Kernel:
        GetErrorMode = Function(lambda: state["value"])

        @staticmethod
        def set_error_mode(value: int) -> int:
            previous = state["value"]
            state["value"] = value
            calls.append(value)
            return previous

        SetErrorMode = Function(set_error_mode)

    monkeypatch.setattr(bash_mod.ctypes, "WinDLL", lambda *args, **kwargs: Kernel())

    with bash_mod._windows_error_mode_for_child():
        assert state["value"] == 0x8023
    assert state["value"] == 0x20
    assert calls == [0x8023, 0x20]


def test_run_bash_sync_background_fast_completion_returns_normally(tmp_path: Path) -> None:
    log = tmp_path / "log" / "outputs" / "t001_c1.log"
    cmd = sh.seq(sh.echo("quick"), sh.echo_stderr("oops"), sh.exit_with(4))
    res = run_bash_sync(cmd, workdir=tmp_path, background_after_s=30, output_file=log)
    assert not res.backgrounded
    assert not res.timed_out
    assert res.exit_code == 4
    assert res.llm_output.startswith("[exit_code=4")
    assert "quick" in res.raw_output and "oops" in res.raw_output
    assert res.output_file == log
    assert "quick" in log.read_text(encoding="utf-8")


def test_run_bash_sync_background_handoff_keeps_process_running(tmp_path: Path) -> None:
    log = tmp_path / "bg.log"
    # Long enough that the process is certainly still running when the handoff fires,
    # even with slow PowerShell startup on Windows runners.
    cmd = sh.ticker(40, 0.5)
    res = None
    try:
        t0 = time.monotonic()
        res = run_bash_sync(cmd, workdir=tmp_path, timeout_s=1, background_after_s=4, output_file=log)
        assert time.monotonic() - t0 < 10
        assert res.backgrounded
        assert not res.timed_out
        assert res.exit_code is None
        assert res.pid is not None
        assert res.output_file == log
        assert res.llm_output.startswith(f"[running in background pid={res.pid} after 4s; log={log}]")
        # The process was not killed: it keeps appending to the log after we returned.
        before = log.read_text(encoding="utf-8")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and log.read_text(encoding="utf-8") == before:
            time.sleep(0.1)
        after = log.read_text(encoding="utf-8")
        assert len(after) > len(before)
        assert "started" in after
        assert "tick" in after
    finally:
        if res is not None and res.pid is not None:
            # Kill the whole tree (killpg on POSIX, taskkill /T on Windows) so the
            # child releases its log handle before tmp_path cleanup.
            kill_process_tree(SimpleNamespace(pid=res.pid, kill=lambda: None))
            _reap(res.pid)


def _reap(pid: int) -> None:
    import os

    # os.waitpid takes a process handle (not a pid) on Windows, so only reap on POSIX.
    if os.name != "nt":
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, OSError):
            pass
