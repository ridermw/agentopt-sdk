"""Live MXC enforcement tests for configured Windows hosts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import urllib.error
from pathlib import Path

import pytest

from hammer.bash import ShellSpec, run_bash_sync
from hammer.mxc import (
    MxcError,
    _detect_powershell7,
    probe_mxc_executor,
    resolve_mxc_executor,
    verify_authenticode,
)
from hammer.sandbox import SandboxConfig, build_mxc_argv, sanitize_sandbox_env


pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("HAMMER_RUN_MXC_INTEGRATION") != "1",
    reason="set HAMMER_RUN_MXC_INTEGRATION=1 on Windows to run MXC enforcement tests",
)


@pytest.fixture(scope="module")
def mxc_runtime() -> tuple[Path, str]:
    executable, _ = resolve_mxc_executor()
    if executable is None:
        pytest.skip("MXC executor is not installed; run `hammer sandbox install`.")
    try:
        verify_authenticode(executable)
    except MxcError as exc:
        pytest.fail(f"Installed MXC executor has an invalid signature: {exc}")
    try:
        probe_mxc_executor(executable)
    except MxcError as exc:
        pytest.skip(f"Windows host does not support MXC ProcessContainer: {exc}")

    powershell, _, error = _detect_powershell7()
    if error or powershell is None:
        pytest.skip(error or "PowerShell 7 is unavailable.")
    return executable, powershell


def _powershell_quote(value: Path | str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run_isolated(
    *,
    executable: Path,
    powershell: str,
    command: str,
    workdir: Path,
    session_dir: Path,
    home: Path,
    command_temp_dir: Path,
    env: dict[str, str],
    no_network: bool = False,
    policy_capture: list[dict[str, object]] | None = None,
) -> subprocess.CompletedProcess[str]:
    shell = ShellSpec(kind="powershell", executable=powershell, tool_name="powershell")
    argv = build_mxc_argv(
        shell.argv(shell.wrap(command)),
        mxc_executable=executable,
        workdir=workdir,
        config=SandboxConfig(mode="os", no_network=no_network),
        session_dir=session_dir,
        command_temp_dir=command_temp_dir,
        copilot_home=home / ".hammer" / "copilot-sdk",
        home=home,
        env=env,
    )
    try:
        if policy_capture is not None:
            policy_capture.append(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        return subprocess.run(
            argv,
            cwd=workdir,
            env=sanitize_sandbox_env(env),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
    finally:
        Path(argv[1]).unlink(missing_ok=True)
        shutil.rmtree(command_temp_dir)


def _make_fixture_tree(root: Path) -> tuple[Path, Path, Path, Path]:
    workdir = root / "work"
    session_dir = root / "session"
    outside = root / "outside"
    home = root / "fake-home"
    for path in (workdir, session_dir, outside, home, home / ".ssh"):
        path.mkdir(parents=True, exist_ok=True)
    (home / ".ssh" / "id_rsa").write_text("fake private key", encoding="utf-8")
    protected_files = (
        home / "AppData" / "Roaming" / "GitHub CLI" / "hosts.yml",
        home / ".git-credentials",
        home / "_netrc",
        home / ".npmrc",
        home / ".pypirc",
        home / ".docker" / "config.json",
        home / ".cargo" / "credentials.toml",
        home / "AppData" / "Roaming" / "NuGet" / "NuGet.Config",
        home / "AppData" / "Roaming" / "Microsoft" / "Credentials" / "fake.dat",
        home / "AppData" / "Roaming" / "Microsoft" / "Protect" / "fake.dat",
        home / "AppData" / "Roaming" / "Microsoft" / "Vault" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Credentials" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Protect" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Vault" / "fake.dat",
    )
    for path in protected_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake credential", encoding="utf-8")
    (home / "ordinary.txt").write_text("profile-readable", encoding="utf-8")
    return workdir, session_dir, outside, home


def test_mxc_enforces_filesystem_environment_and_path(
    tmp_path: Path, mxc_runtime: tuple[Path, str]
):
    executable, powershell = mxc_runtime
    workdir, session_dir, outside, home = _make_fixture_tree(tmp_path)
    env = os.environ.copy()
    appdata = home / "AppData" / "Roaming"
    env.update(
        {
            "HOME": str(home),
            "APPDATA": str(appdata),
            "LOCALAPPDATA": str(home / "AppData" / "Local"),
            "DOCKER_CONFIG": str(home / ".docker"),
            "GH_TOKEN": "fake-auth-token",
        }
    )

    inside_file = workdir / "inside.txt"
    result = _run_isolated(
        executable=executable,
        powershell=powershell,
        command=f"Set-Content -LiteralPath {_powershell_quote(inside_file)} -Value 'inside'; 'WRITE_INSIDE_OK'",
        workdir=workdir,
        session_dir=session_dir,
        home=home,
        command_temp_dir=tmp_path / "command-temp-inside",
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WRITE_INSIDE_OK" in result.stdout
    assert inside_file.read_text(encoding="utf-8").strip() == "inside"

    outside_file = outside / "blocked.txt"
    temp_sibling_secret = outside / "temp-sibling-secret.txt"
    temp_sibling_secret.write_text("temporary secret", encoding="utf-8")
    read_secret = home / ".ssh" / "id_rsa"
    secret_dir = home / ".ssh"
    profile_file = home / "ordinary.txt"
    policy_dir = session_dir / "sandbox"
    credential_files = (
        home / "AppData" / "Roaming" / "GitHub CLI" / "hosts.yml",
        home / ".git-credentials",
        home / ".npmrc",
        home / ".pypirc",
        home / ".docker" / "config.json",
        home / ".cargo" / "credentials.toml",
        home / "AppData" / "Roaming" / "NuGet" / "NuGet.Config",
        home / "_netrc",
        home / "AppData" / "Roaming" / "Microsoft" / "Credentials" / "fake.dat",
        home / "AppData" / "Roaming" / "Microsoft" / "Protect" / "fake.dat",
        home / "AppData" / "Roaming" / "Microsoft" / "Vault" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Credentials" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Protect" / "fake.dat",
        home / "AppData" / "Local" / "Microsoft" / "Vault" / "fake.dat",
    )
    captured_policy: list[dict[str, object]] = []
    command = "\n".join(
        (
            f"try {{ Set-Content -LiteralPath {_powershell_quote(outside_file)} -Value 'no' -ErrorAction Stop; 'WRITE_ALLOWED' }} catch {{ 'WRITE_DENIED' }}",
            f"try {{ Get-Content -LiteralPath {_powershell_quote(read_secret)} -ErrorAction Stop | Out-Null; 'SECRET_READ_ALLOWED' }} catch {{ 'SECRET_READ_DENIED' }}",
            f"try {{ Get-ChildItem -LiteralPath {_powershell_quote(secret_dir)} -ErrorAction Stop | Out-Null; 'SECRET_LIST_ALLOWED' }} catch {{ 'SECRET_LIST_DENIED' }}",
            *(
                f"try {{ Get-Content -LiteralPath {_powershell_quote(path)} -ErrorAction Stop | Out-Null; "
                f"'WINDOWS_CREDENTIAL_{index}_READ_ALLOWED' }} catch "
                f"{{ 'WINDOWS_CREDENTIAL_{index}_READ_DENIED' }}"
                for index, path in enumerate(credential_files)
            ),
            f"try {{ Get-Content -LiteralPath {_powershell_quote(temp_sibling_secret)} -ErrorAction Stop | Out-Null; 'TEMP_SIBLING_READ_ALLOWED' }} catch {{ 'TEMP_SIBLING_READ_DENIED' }}",
            f"try {{ Get-ChildItem -LiteralPath {_powershell_quote(policy_dir)} -ErrorAction Stop | Out-Null; 'POLICY_LIST_ALLOWED' }} catch {{ 'POLICY_LIST_DENIED' }}",
            f"try {{ Set-Content -LiteralPath {_powershell_quote(policy_dir / 'escape.txt')} -Value 'no' -ErrorAction Stop; 'POLICY_WRITE_ALLOWED' }} catch {{ 'POLICY_WRITE_DENIED' }}",
            f"Get-Content -LiteralPath {_powershell_quote(profile_file)}",
            "if ($env:GH_TOKEN) { 'AUTH_ENV_PRESENT' } else { 'AUTH_ENV_STRIPPED' }",
            "Set-Content -LiteralPath (Join-Path $env:TEMP 'temp-write.txt') -Value 'temp'; 'TEMP_WRITE_OK'",
            "python --version",
        )
    )
    result = _run_isolated(
        executable=executable,
        powershell=powershell,
        command=command,
        workdir=workdir,
        session_dir=session_dir,
        home=home,
        command_temp_dir=tmp_path / "command-temp-checks",
        env=env,
        policy_capture=captured_policy,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WRITE_DENIED" in result.stdout
    assert "SECRET_READ_DENIED" in result.stdout
    assert "SECRET_LIST_DENIED" in result.stdout
    for index in range(len(credential_files)):
        assert f"WINDOWS_CREDENTIAL_{index}_READ_DENIED" in result.stdout
    assert "TEMP_SIBLING_READ_DENIED" in result.stdout
    assert "POLICY_LIST_DENIED" in result.stdout
    assert "POLICY_WRITE_DENIED" in result.stdout
    assert "profile-readable" in result.stdout
    assert "AUTH_ENV_STRIPPED" in result.stdout
    policy_env = captured_policy[0]["process"]["env"]
    assert all(not entry.upper().startswith("GH_TOKEN=") for entry in policy_env)
    assert "TEMP_WRITE_OK" in result.stdout
    assert "Python " in result.stdout
    assert not outside_file.exists()
    assert not (policy_dir / "escape.txt").exists()


def test_mxc_blocks_reparse_point_escape(tmp_path: Path, mxc_runtime: tuple[Path, str]):
    executable, powershell = mxc_runtime
    workdir, session_dir, outside, home = _make_fixture_tree(tmp_path)
    link = workdir / "outside-link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create a directory symlink on this Windows host: {exc}")

    escaped_file = outside / "reparse-escape.txt"
    result = _run_isolated(
        executable=executable,
        powershell=powershell,
        command=(
            f"try {{ Set-Content -LiteralPath {_powershell_quote(link / escaped_file.name)} "
            "-Value 'no' -ErrorAction Stop; 'REPARSE_WRITE_ALLOWED' } "
            "catch { 'REPARSE_WRITE_DENIED' }"
        ),
        workdir=workdir,
        session_dir=session_dir,
        home=home,
        command_temp_dir=tmp_path / "command-temp-reparse",
        env=os.environ.copy(),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "REPARSE_WRITE_DENIED" in result.stdout
    assert not escaped_file.exists()


def test_mxc_no_network_blocks_reachable_endpoint(
    tmp_path: Path, mxc_runtime: tuple[Path, str]
):
    try:
        with urllib.request.urlopen("https://example.com", timeout=8) as response:
            response.read(1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        pytest.skip(f"Host cannot reach the network test endpoint: {exc}")

    executable, powershell = mxc_runtime
    workdir, session_dir, _, home = _make_fixture_tree(tmp_path)
    command = (
        "try { Invoke-WebRequest -Uri 'https://example.com' -TimeoutSec 8 | Out-Null; "
        "'NETWORK_ALLOWED' } catch { 'NETWORK_BLOCKED' }"
    )
    result = _run_isolated(
        executable=executable,
        powershell=powershell,
        command=command,
        workdir=workdir,
        session_dir=session_dir,
        home=home,
        command_temp_dir=tmp_path / "command-temp-network-allow",
        env=os.environ.copy(),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NETWORK_ALLOWED" in result.stdout

    result = _run_isolated(
        executable=executable,
        powershell=powershell,
        command=command,
        workdir=workdir,
        session_dir=session_dir,
        home=home,
        command_temp_dir=tmp_path / "command-temp-network",
        env=os.environ.copy(),
        no_network=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NETWORK_BLOCKED" in result.stdout


def test_mxc_timeout_kills_contained_process_tree(
    tmp_path: Path, mxc_runtime: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
):
    executable, _ = mxc_runtime
    workdir, session_dir, _, home = _make_fixture_tree(tmp_path)
    child_pid_file = workdir / "child.pid"
    env = os.environ.copy()
    env["HOME"] = str(home)
    monkeypatch.setenv("USERPROFILE", str(home))
    result = run_bash_sync(
        (
            f"$child = Start-Process -FilePath 'pwsh.exe' -ArgumentList "
            f"'-NoLogo -NoProfile -Command Start-Sleep -Seconds 60' -PassThru; "
            f"Set-Content -LiteralPath {_powershell_quote(child_pid_file)} -Value $child.Id; "
            "Start-Sleep -Seconds 60"
        ),
        workdir=workdir,
        timeout_s=5,
        shell="pwsh",
        sandbox=SandboxConfig(mode="os"),
        session_dir=session_dir,
        copilot_home=home / ".hammer" / "copilot-sdk",
        env=env,
    )
    assert result.timed_out
    assert child_pid_file.exists()
    child_pid = child_pid_file.read_text(encoding="utf-8").strip()
    task_list = subprocess.run(
        ["tasklist.exe", "/FI", f"PID eq {child_pid}", "/NH"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )
    assert child_pid not in task_list.stdout, task_list.stdout
