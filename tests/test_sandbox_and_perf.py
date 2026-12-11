"""Tests for Tier 1 native OS sandboxing (v0.5.2) and cross-session cache/client perf wins."""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from hammer import bash as bash_mod
from hammer import eval_runner as eval_runner_mod
from hammer import mxc as mxc_mod
from hammer import sandbox as sandbox_mod
from hammer.cli import _build_parser, _sandbox_kwargs
from hammer.config import RuntimeConfig
from hammer.harness import HammerHarness, render_system_prompt
from hammer.sandbox import (
    SandboxConfig,
    SandboxError,
    build_bwrap_argv,
    build_seatbelt_profile,
    default_sandbox,
    sanitize_sandbox_env,
    validate_sandbox,
    wrap_shell_argv,
)
from hammer.tasks import EvalTask
from test_harness import FakeClient


def test_sandbox_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HAMMER_SANDBOX", raising=False)
    assert default_sandbox() == "off"
    assert SandboxConfig().enabled is False

    monkeypatch.setenv("HAMMER_SANDBOX", "os")
    assert default_sandbox() == "os"
    cfg = RuntimeConfig()
    assert cfg.sandbox == "os"

    monkeypatch.setenv("HAMMER_SANDBOX", "bogus")
    assert default_sandbox() == "off"

    with pytest.raises(ValueError, match="unknown sandbox mode"):
        SandboxConfig(mode="docker")


def test_validate_sandbox_fails_closed(monkeypatch: pytest.MonkeyPatch):
    # Off always passes on every platform.
    assert validate_sandbox(SandboxConfig(mode="off"), platform="win32") is None

    # Windows fails closed with a recovery path when MXC is not installed.
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (None, None))
    with pytest.raises(SandboxError, match="hammer sandbox install"):
        validate_sandbox(SandboxConfig(mode="os"), platform="win32")

    # Linux without bwrap fails closed.
    monkeypatch.setattr(sandbox_mod.shutil, "which", lambda name: None)
    with pytest.raises(SandboxError, match="bwrap"):
        validate_sandbox(SandboxConfig(mode="os"), platform="linux")

    # Darwin without sandbox-exec fails closed.
    monkeypatch.setattr(sandbox_mod.os.path, "isfile", lambda p: False)
    with pytest.raises(SandboxError, match="sandbox-exec"):
        validate_sandbox(SandboxConfig(mode="os"), platform="darwin")


def test_validate_sandbox_rejects_invalid_mxc_signature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    executable = tmp_path / "wxc-exec.exe"
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executable, "HAMMER_MXC_EXEC"))

    def reject_signature(path: Path) -> None:
        raise mxc_mod.MxcError("invalid Microsoft signature")

    monkeypatch.setattr(mxc_mod, "verify_authenticode", reject_signature)
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: ("pwsh", "7.6.1", None))
    with pytest.raises(SandboxError, match="Microsoft signature"):
        validate_sandbox(SandboxConfig(mode="os"), platform="win32")


def test_validate_sandbox_requires_powershell_7(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    executable = tmp_path / "wxc-exec.exe"
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executable, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", lambda path: "supported")
    monkeypatch.setattr(
        mxc_mod,
        "_detect_powershell7",
        lambda: (None, None, "PowerShell 7 is required; install it with `winget install Microsoft.PowerShell`."),
    )

    with pytest.raises(SandboxError, match="winget install Microsoft.PowerShell"):
        validate_sandbox(SandboxConfig(mode="os"), platform="win32")


def test_validate_sandbox_rejects_windows_powershell_51(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    executable = tmp_path / "wxc-exec.exe"
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executable, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", lambda path: "supported")
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: ("pwsh.exe", "7.6.1", None))

    with pytest.raises(SandboxError, match="PowerShell 7"):
        wrap_shell_argv(
            ["powershell.exe", "-NoProfile", "-Command", "Write-Output ok"],
            config=SandboxConfig(mode="os"),
            workdir=tmp_path,
            platform="win32",
        )


def test_validate_sandbox_rejects_failed_mxc_host_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    executable = tmp_path / "wxc-exec.exe"
    monkeypatch.setattr(mxc_mod, "resolve_mxc_executor", lambda **kwargs: (executable, "HAMMER_MXC_EXEC"))
    monkeypatch.setattr(mxc_mod, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc_mod, "_detect_powershell7", lambda: ("pwsh.exe", "7.6.1", None))

    def failed_probe(path: Path) -> str:
        raise mxc_mod.MxcError("ProcessContainer host probe failed")

    monkeypatch.setattr(mxc_mod, "probe_mxc_executor", failed_probe)
    with pytest.raises(SandboxError, match="ProcessContainer host probe failed"):
        validate_sandbox(SandboxConfig(mode="os"), platform="win32")


def test_build_mxc_policy_restricts_paths_and_sanitizes_environment(tmp_path: Path):
    home = tmp_path / "home"
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    copilot_home = tmp_path / "copilot-state"
    command_temp = tmp_path / "command-temp"
    system_root = tmp_path / "windows"
    tool_dir = tmp_path / "tools"
    shell_dir = tmp_path / "powershell"
    for path in (home, workdir, session_dir, copilot_home, command_temp, system_root, tool_dir, shell_dir):
        path.mkdir()

    policy_dir = session_dir / "sandbox"
    env = {
        "SystemRoot": str(system_root),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "TEMP": str(tmp_path / "host-temp"),
        "TMP": str(tmp_path / "host-temp"),
        "PATH": os.pathsep.join((str(tool_dir), "relative-path")),
        "HAMMER_MODEL": "auto",
        "GH_TOKEN": "ghp-secret",
        "CUSTOM_PASSWORD": "hidden",
    }

    policy = sandbox_mod.build_mxc_policy(
        workdir=workdir,
        config=SandboxConfig(mode="os"),
        command_temp_dir=command_temp,
        session_dir=session_dir,
        copilot_home=copilot_home,
        home=home,
        env=env,
        shell_executable=shell_dir / "pwsh.exe",
        command_line='"C:\\Program Files\\PowerShell\\7\\pwsh.exe" -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A',
    )

    assert policy["version"] == "1.0.0"
    assert policy["containment"] == "processcontainer"
    assert policy["filesystem"]["readwritePaths"] == [
        str(workdir.resolve()),
        str(session_dir.resolve()),
        str(command_temp.resolve()),
    ]
    assert str(home.resolve()) in policy["filesystem"]["readonlyPaths"]
    assert str(system_root.resolve()) in policy["filesystem"]["readonlyPaths"]
    assert str(tool_dir.resolve()) in policy["filesystem"]["readonlyPaths"]
    assert str(shell_dir.resolve()) in policy["filesystem"]["readonlyPaths"]
    assert "relative-path" not in policy["filesystem"]["readonlyPaths"]
    assert str(copilot_home.resolve()) in policy["filesystem"]["deniedPaths"]
    assert str(policy_dir.resolve()) in policy["filesystem"]["deniedPaths"]
    assert policy["network"] == {
        "egress": {"default": "allow"},
        "ingress": {"default": "deny", "hostLoopback": "deny"},
    }
    assert policy["ui"] == {"disable": False, "clipboard": "none", "injection": False}
    assert policy["process"]["cwd"] == str(workdir.resolve())
    assert policy["process"]["commandLine"].startswith('"C:\\Program Files\\PowerShell\\7\\pwsh.exe"')
    assert policy["process"]["timeout"] == 0

    child_env = dict(item.split("=", 1) for item in policy["process"]["env"])
    assert child_env["SystemRoot"] == str(system_root)
    assert child_env["LOCALAPPDATA"] == str(command_temp.resolve())
    assert child_env["TEMP"] == str(command_temp.resolve())
    assert child_env["TMP"] == str(command_temp.resolve())
    assert child_env["HAMMER_MODEL"] == "auto"
    assert "GH_TOKEN" not in child_env
    assert "CUSTOM_PASSWORD" not in child_env


def test_build_mxc_policy_denies_egress_and_grants_verified_allow_paths(tmp_path: Path):
    home = tmp_path / "home"
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    extra = tmp_path / "extra"
    for path in (home, workdir, session_dir, command_temp, extra):
        path.mkdir()

    policy = sandbox_mod.build_mxc_policy(
        workdir=workdir,
        config=SandboxConfig(mode="os", no_network=True, allow_paths=(extra,)),
        command_temp_dir=command_temp,
        session_dir=session_dir,
        home=home,
        env={"SystemRoot": str(tmp_path), "PATH": ""},
        command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
    )

    assert policy["network"]["egress"] == {"default": "deny"}
    assert str(extra.resolve()) in policy["filesystem"]["readwritePaths"]


def test_build_mxc_policy_denies_windows_credentials_and_host_temp(tmp_path: Path):
    home = tmp_path / "home"
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    system_root = tmp_path / "windows"
    roaming = tmp_path / "roaming-profile"
    localappdata = tmp_path / "local-profile"
    docker_config = tmp_path / "docker-profile"
    for path in (home, workdir, session_dir, command_temp, system_root, roaming, localappdata, docker_config):
        path.mkdir()

    policy = sandbox_mod.build_mxc_policy(
        workdir=workdir,
        config=SandboxConfig(mode="os"),
        command_temp_dir=command_temp,
        session_dir=session_dir,
        home=home,
        env={
            "SystemRoot": str(system_root),
            "APPDATA": str(roaming),
            "LOCALAPPDATA": str(localappdata),
            "DOCKER_CONFIG": str(docker_config),
            "PATH": "",
        },
        command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
    )

    denied = set(policy["filesystem"]["deniedPaths"])
    readwrite = set(policy["filesystem"]["readwritePaths"])
    protected = (
        home / "AppData" / "Roaming" / "GitHub CLI",
        home / ".git-credentials",
        home / "_netrc",
        home / ".npmrc",
        home / ".pypirc",
        home / ".docker",
        home / ".cargo" / "credentials.toml",
        home / "AppData" / "Roaming" / "NuGet" / "NuGet.Config",
        roaming / "GitHub CLI",
        roaming / "NuGet" / "NuGet.Config",
        roaming / "Microsoft" / "Credentials",
        roaming / "Microsoft" / "Protect",
        docker_config,
        localappdata / "Microsoft" / "Credentials",
        localappdata / "Microsoft" / "Vault",
    )
    assert all(str(path.resolve()) in denied for path in protected)
    assert str(Path(tempfile.gettempdir()).resolve()) in denied
    assert str(command_temp.resolve()) in readwrite


def test_build_mxc_policy_rejects_workdir_overlapping_credentials(tmp_path: Path):
    home = tmp_path / "home"
    workdir = home / ".docker" / "project"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    system_root = tmp_path / "windows"
    for path in (workdir, session_dir, command_temp, system_root):
        path.mkdir(parents=True)

    with pytest.raises(SandboxError, match="credential"):
        sandbox_mod.build_mxc_policy(
            workdir=workdir,
            config=SandboxConfig(mode="os"),
            command_temp_dir=command_temp,
            session_dir=session_dir,
            home=home,
            env={"SystemRoot": str(system_root), "PATH": ""},
            command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
        )


def test_build_mxc_policy_rejects_broad_allow_path_covering_credentials(tmp_path: Path):
    home = tmp_path / "home"
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    system_root = tmp_path / "windows"
    for path in (home, workdir, session_dir, command_temp, system_root):
        path.mkdir()

    with pytest.raises(SandboxError, match="credential"):
        sandbox_mod.build_mxc_policy(
            workdir=workdir,
            config=SandboxConfig(mode="os", allow_paths=(home,)),
            command_temp_dir=command_temp,
            session_dir=session_dir,
            home=home,
            env={"SystemRoot": str(system_root), "PATH": ""},
            command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
        )


def test_build_mxc_policy_rejects_writable_path_covering_executor(tmp_path: Path):
    workdir = tmp_path / "work"
    executor_dir = workdir / "mxc"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    home = tmp_path / "home"
    system_root = tmp_path / "windows"
    for path in (executor_dir, session_dir, command_temp, home, system_root):
        path.mkdir(parents=True)

    with pytest.raises(SandboxError, match="executor"):
        sandbox_mod.build_mxc_policy(
            workdir=workdir,
            config=SandboxConfig(mode="os"),
            command_temp_dir=command_temp,
            session_dir=session_dir,
            home=home,
            env={"SystemRoot": str(system_root), "PATH": ""},
            mxc_executable=executor_dir / "wxc-exec.exe",
            command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
        )


@pytest.mark.parametrize("overlap_target", ("workdir", "allow", "allow_parent"))
def test_build_mxc_policy_rejects_exact_host_temp_root_grant(
    tmp_path: Path, overlap_target: str, monkeypatch: pytest.MonkeyPatch
):
    temp_parent = tmp_path / "host-temp-parent"
    temp_parent.mkdir()
    temp_root = temp_parent / "host-temp"
    temp_root.mkdir()
    monkeypatch.setattr(sandbox_mod.tempfile, "gettempdir", lambda: str(temp_root))
    workdir = temp_root if overlap_target == "workdir" else tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    system_root = tmp_path / "windows"
    for path in (session_dir, command_temp, system_root):
        path.mkdir()
    if workdir != temp_root:
        workdir.mkdir()
    allow_paths = (
        (temp_root,) if overlap_target == "allow" else (temp_parent,) if overlap_target == "allow_parent" else ()
    )

    with pytest.raises(SandboxError, match="host temp root"):
        sandbox_mod.build_mxc_policy(
            workdir=workdir,
            config=SandboxConfig(mode="os", allow_paths=allow_paths),
            command_temp_dir=command_temp,
            session_dir=session_dir,
            home=Path.home(),
            env={"SystemRoot": str(system_root), "PATH": ""},
            command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
        )


def test_build_mxc_policy_requires_system_root_environment(tmp_path: Path):
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    for path in (workdir, session_dir, command_temp):
        path.mkdir()
    with pytest.raises(SandboxError, match="SystemRoot"):
        sandbox_mod.build_mxc_policy(
            workdir=workdir,
            config=SandboxConfig(mode="os"),
            command_temp_dir=command_temp,
            session_dir=session_dir,
            home=tmp_path,
            env={"PATH": ""},
            command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
        )


def test_build_mxc_policy_skips_path_entries_that_cannot_be_inspected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    system_root = tmp_path / "windows"
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    command_temp = tmp_path / "command-temp"
    for path in (system_root, workdir, session_dir, command_temp):
        path.mkdir()
    inaccessible = tmp_path / "restricted-path"
    original_is_dir = Path.is_dir

    def is_dir(path: Path) -> bool:
        if path == inaccessible:
            raise PermissionError("access denied")
        return original_is_dir(path)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    policy = sandbox_mod.build_mxc_policy(
        workdir=workdir,
        config=SandboxConfig(mode="os"),
        command_temp_dir=command_temp,
        session_dir=session_dir,
        home=tmp_path,
        env={"SystemRoot": str(system_root), "PATH": str(inaccessible)},
        command_line="pwsh.exe -NoProfile -NonInteractive -EncodedCommand ZQBoAG8A",
    )

    assert str(inaccessible.resolve()) not in policy["filesystem"]["readonlyPaths"]


def test_build_mxc_argv_stores_encoded_command_in_denied_policy(tmp_path: Path):
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    powershell_dir = tmp_path / "powershell"
    executor_dir = tmp_path / "mxc"
    home = tmp_path / "home"
    system_root = tmp_path / "windows"
    for path in (workdir, session_dir, powershell_dir, executor_dir, home, system_root):
        path.mkdir()
    executor = executor_dir / "wxc-exec.exe"
    shell_executable = powershell_dir / "pwsh.exe"
    shell_argv = [
        str(shell_executable),
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Write-Output 'hello from Hammer'",
    ]

    argv = sandbox_mod.build_mxc_argv(
        shell_argv,
        mxc_executable=executor,
        workdir=workdir,
        config=SandboxConfig(mode="os"),
        session_dir=session_dir,
        command_temp_dir=tmp_path / "command-temp",
        home=home,
        env={"SystemRoot": str(system_root), "PATH": ""},
    )

    assert argv[0] == str(executor)
    policy_path = Path(argv[1])
    assert policy_path.parent == session_dir / "sandbox"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    command_line = policy["process"]["commandLine"]
    encoded = command_line.split("-EncodedCommand ", 1)[1]
    decoded = base64.b64decode(encoded).decode("utf-16le")
    assert "Write-Output 'hello from Hammer'" in decoded
    assert str(policy_path.parent.resolve()) in policy["filesystem"]["deniedPaths"]
    assert str(executor_dir.resolve()) in policy["filesystem"]["deniedPaths"]


def test_build_mxc_argv_uses_a_fresh_temp_directory_for_each_command(tmp_path: Path):
    workdir = tmp_path / "work"
    session_dir = tmp_path / "session"
    executor_dir = tmp_path / "mxc"
    home = tmp_path / "home"
    system_root = tmp_path / "windows"
    for path in (workdir, executor_dir, home, system_root):
        path.mkdir()
    session_dir.mkdir()
    shell_argv = ["pwsh.exe", "-NoProfile", "-NonInteractive", "-Command", "Write-Output ok"]
    config = SandboxConfig(mode="os")
    env = {"SystemRoot": str(system_root), "PATH": ""}

    policies = []
    for index in range(2):
        argv = sandbox_mod.build_mxc_argv(
            shell_argv,
            mxc_executable=executor_dir / "wxc-exec.exe",
            workdir=workdir,
            config=config,
            session_dir=session_dir,
            command_temp_dir=tmp_path / f"command-temp-{index}",
            home=home,
            env=env,
        )
        policies.append(json.loads(Path(argv[1]).read_text(encoding="utf-8")))

    local_appdata = [
        dict(item.split("=", 1) for item in policy["process"]["env"])["LOCALAPPDATA"]
        for policy in policies
    ]
    assert local_appdata[0] != local_appdata[1]
    assert all(not sandbox_mod._is_within(Path(path), session_dir) for path in local_appdata)
    assert all(Path(path).is_dir() for path in local_appdata)
    assert str(executor_dir.resolve()) in policies[0]["filesystem"]["deniedPaths"]


def test_seatbelt_profile_structure_and_escape_hatch(tmp_path: Path):
    home = tmp_path / "home"
    wd = tmp_path / "work"
    sess = home / ".hammer" / "sessions" / "s1"
    extra = tmp_path / "cache"
    custom_copilot = tmp_path / "custom-copilot"
    for p in (home, wd, sess, extra, custom_copilot):
        p.mkdir(parents=True)

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(extra,))
    profile = build_seatbelt_profile(
        workdir=wd,
        config=cfg,
        session_dir=sess,
        copilot_home=custom_copilot,
        home=home,
    )
    assert "(deny file-write*)" in profile
    assert sandbox_mod._sbpl_quote(wd.resolve()) in profile
    assert sandbox_mod._sbpl_quote(sess.resolve()) in profile
    assert sandbox_mod._sbpl_quote(extra.resolve()) in profile
    assert sandbox_mod._sbpl_quote((home / ".ssh").resolve()) in profile
    assert sandbox_mod._sbpl_quote(custom_copilot.resolve()) in profile
    assert "(deny network*)" in profile

    # Explicitly allowing ~/.ssh removes it from deny clauses.
    cfg_allow_ssh = SandboxConfig(mode="os", no_network=False, allow_paths=(home / ".ssh",))
    profile2 = build_seatbelt_profile(workdir=wd, config=cfg_allow_ssh, home=home)
    assert "(deny network*)" not in profile2
    deny_block = profile2.split("(deny file-read*", 1)[1]
    assert ".ssh" not in deny_block

    # Reject control characters in paths.
    with pytest.raises(SandboxError, match="control character"):
        build_seatbelt_profile(workdir=Path("/tmp/bad\npath"), config=SandboxConfig(mode="os"), home=home)


def test_bwrap_argv_construction(tmp_path: Path):
    home = tmp_path / "home"
    wd = tmp_path / "work"
    sess = tmp_path / "sess"
    extra = tmp_path / "extra"
    ssh_dir = home / ".ssh"
    netrc = home / ".netrc"
    for p in (wd, sess, extra, ssh_dir):
        p.mkdir(parents=True)
    netrc.write_text("machine example\n", encoding="utf-8")

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(extra,))
    argv = build_bwrap_argv(
        ["bash", "-lc", "echo hi"],
        bwrap_exe="/usr/bin/bwrap",
        workdir=wd,
        config=cfg,
        session_dir=sess,
        home=home,
    )
    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-pid" in argv
    assert argv.index("--unshare-pid") < argv.index("--proc")
    assert "--ro-bind" in argv
    assert "--unshare-net" in argv
    assert "--bind" in argv and str(wd.resolve()) in argv
    assert str(sess.resolve()) in argv
    assert str(extra.resolve()) in argv
    assert "--tmpfs" in argv and str(ssh_dir.resolve()) in argv
    assert str(netrc.resolve()) in argv
    assert argv[-4:] == ["--", "bash", "-lc", "echo hi"]

    # Narrow child exception inside ~/.ssh must be bound AFTER --tmpfs ~/.ssh so sibling secrets stay masked.
    known_hosts = ssh_dir / "known_hosts"
    known_hosts.write_text("github.com ssh-ed25519 AAA\n", encoding="utf-8")
    cfg_narrow = SandboxConfig(mode="os", allow_paths=(known_hosts,))
    argv_narrow = build_bwrap_argv(
        ["bash", "-lc", "cat ~/.ssh/known_hosts"],
        bwrap_exe="/usr/bin/bwrap",
        workdir=wd,
        config=cfg_narrow,
        home=home,
    )
    tmpfs_idx = argv_narrow.index(str(ssh_dir.resolve()))
    known_idx = argv_narrow.index(str(known_hosts.resolve()))
    assert tmpfs_idx < known_idx


def test_sandbox_env_sanitization_and_symlink_retarget_rejection(tmp_path: Path):
    cleaned = sanitize_sandbox_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/user",
            "COPILOT_GITHUB_TOKEN": "ghu_secret",
            "GH_TOKEN": "ghp_secret",
            "GITHUB_TOKEN": "ghs_secret",
            "AWS_SECRET_ACCESS_KEY": "aws_secret",
            "CUSTOM_API_KEY": "sk-secret",
            "UV_INDEX_FOO_PASSWORD": "pw",
            "HAMMER_MODEL": "auto",
        }
    )
    assert cleaned == {"PATH": "/usr/bin", "HOME": "/home/user", "HAMMER_MODEL": "auto"}

    # Pinning prevents symlink retargeting of an absent allow_path.
    wd = tmp_path / "work"
    wd.mkdir()
    target_home = tmp_path / "fake_home"
    target_home.mkdir()
    absent_cache = wd / "cache"
    cfg = SandboxConfig(mode="os", allow_paths=(absent_cache,))
    assert cfg.verify_allow_targets() == (absent_cache.resolve(strict=False),)

    # Simulate model creating a symlink from absent_cache -> target_home.
    try:
        absent_cache.symlink_to(target_home)
    except OSError:
        pytest.skip("symlinks unavailable on this platform/runner")
    with pytest.raises(SandboxError, match="retargeted"):
        cfg.verify_allow_targets()
    with pytest.raises(SandboxError, match="retargeted"):
        build_seatbelt_profile(workdir=wd, config=cfg, home=target_home)
    with pytest.raises(SandboxError, match="retargeted"):
        build_bwrap_argv(["bash", "-lc", "id"], bwrap_exe="/usr/bin/bwrap", workdir=wd, config=cfg, home=target_home)


def test_seatbelt_narrow_child_exception_inside_sensitive_dir(tmp_path: Path):
    home = tmp_path / "home"
    ssh_dir = home / ".ssh"
    ssh_dir.mkdir(parents=True)
    known = ssh_dir / "known_hosts"
    known.write_text("known\n", encoding="utf-8")
    wd = tmp_path / "work"
    wd.mkdir()

    cfg = SandboxConfig(mode="os", allow_paths=(known,))
    profile = build_seatbelt_profile(workdir=wd, config=cfg, home=home)
    deny_pos = profile.index("(deny file-read*")
    allow_narrow_pos = profile.index(f"(subpath {sandbox_mod._sbpl_quote(known.resolve())})", deny_pos)
    assert deny_pos < allow_narrow_pos
    assert f"(literal {sandbox_mod._sbpl_quote(ssh_dir.resolve())})" in profile[deny_pos:]


async def test_eval_runner_propagates_sandbox_to_setup_and_composite_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen_sandboxes: list[SandboxConfig | None] = []
    orig_run_bash_sync = bash_mod.run_bash_sync

    def spy_run_bash_sync(command: str, **kwargs: Any):
        seen_sandboxes.append(kwargs.get("sandbox"))
        kwargs["sandbox"] = None  # don't invoke real OS sandbox in cross-platform unit test
        return orig_run_bash_sync(command, **kwargs)

    monkeypatch.setattr(eval_runner_mod, "run_bash_sync", spy_run_bash_sync)
    monkeypatch.setattr(eval_runner_mod, "validate_sandbox", lambda cfg, **kw: ("seatbelt", "/usr/bin/sandbox-exec"))
    from hammer import evaluators as evaluators_mod
    from hammer import harness as harness_mod

    monkeypatch.setattr(evaluators_mod, "run_bash_sync", spy_run_bash_sync)
    monkeypatch.setattr(harness_mod, "validate_sandbox", lambda cfg, **kw: None)

    task = EvalTask(
        id="sandbox-prop",
        prompt="done",
        setup_cmd="echo setup > setup.txt",
        verifier={
            "type": "composite",
            "checks": [
                {"type": "shell", "command": "echo verify"},
                {"type": "contains", "expected": "ok"},
            ],
        },
    )
    client = FakeClient([[{"reply": "ok"}]])
    report = await eval_runner_mod.run_eval_suite(
        [task],
        isolated_workdir=False,
        base_workdir=tmp_path,
        client_factory=lambda _: client,
        sandbox="os",
        sandbox_no_network=True,
    )
    assert report.passed == 1
    assert len(seen_sandboxes) == 2
    assert all(s is not None and s.enabled and s.no_network for s in seen_sandboxes)


def test_wrap_shell_argv_passthrough_when_off(tmp_path: Path):
    orig = ["bash", "-lc", "echo hi"]
    assert wrap_shell_argv(orig, config=None, workdir=tmp_path) == orig
    assert wrap_shell_argv(orig, config=SandboxConfig(mode="off"), workdir=tmp_path) == orig


@pytest.mark.skipif(sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"), reason="macOS Seatbelt only")
def test_real_macos_seatbelt_enforcement(tmp_path: Path):
    wd = tmp_path / "workspace"
    outside = tmp_path / "outside"
    secret_dir = tmp_path / "secret-copilot"
    allowed_dir = tmp_path / "allowed-extra"
    for p in (wd, outside, secret_dir, allowed_dir):
        p.mkdir()
    secret_file = secret_dir / "token.txt"
    secret_file.write_text("TOP_SECRET_TOKEN\n", encoding="utf-8")
    (allowed_dir / "ok.txt").write_text("ALLOWED_OK\n", encoding="utf-8")

    cfg = SandboxConfig(mode="os", no_network=True, allow_paths=(allowed_dir,))

    # 1. Write inside workdir succeeds.
    r_ok = bash_mod.run_bash_sync(
        "echo inside > ok.txt && cat ok.txt",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_ok.exit_code == 0 and "inside" in r_ok.raw_output

    # 2. Write outside workdir fails (use a directory outside $TMPDIR since $TMPDIR is writable).
    outside_home = Path.home() / f".hammer-sandbox-test-{os.getpid()}"
    r_write_out = bash_mod.run_bash_sync(
        f"echo bad > '{outside_home}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_write_out.exit_code != 0
    assert not outside_home.exists()

    # 3. Reading copilot_home secret file is blocked.
    r_secret = bash_mod.run_bash_sync(
        f"cat '{secret_file}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_secret.exit_code != 0
    assert "TOP_SECRET_TOKEN" not in r_secret.raw_output

    # 4. Reading/writing explicitly allowed path succeeds.
    r_allow = bash_mod.run_bash_sync(
        f"cat '{allowed_dir / 'ok.txt'}' && echo wrote > '{allowed_dir / 'new.txt'}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_allow.exit_code == 0 and "ALLOWED_OK" in r_allow.raw_output
    assert (allowed_dir / "new.txt").read_text(encoding="utf-8").strip() == "wrote"

    # 5. Outbound network is blocked when no_network=True.
    # Bind a local listener to ensure the failure is Seatbelt denial, not unreachable internet.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        r_net = bash_mod.run_bash_sync(
            f"{sys.executable} -c \"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=2)\"",
            workdir=wd,
            shell="bash",
            sandbox=cfg,
            copilot_home=secret_dir,
        )
    finally:
        srv.close()
    assert r_net.exit_code != 0

    # 6. Sensitive environment tokens are stripped in both foreground and background-handoff paths.
    env_with_secret = {**os.environ, "COPILOT_GITHUB_TOKEN": "ghu_leaked_secret", "GH_TOKEN": "ghp_leaked_secret"}
    r_env_fg = bash_mod.run_bash_sync(
        'echo "FG:${COPILOT_GITHUB_TOKEN:-empty}:${GH_TOKEN:-empty}"',
        workdir=wd,
        shell="bash",
        env=env_with_secret,
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_env_fg.exit_code == 0 and "FG:empty:empty" in r_env_fg.raw_output
    assert "leaked_secret" not in r_env_fg.raw_output

    r_env_bg = bash_mod.run_bash_sync(
        'echo "BG:${COPILOT_GITHUB_TOKEN:-empty}:${GH_TOKEN:-empty}"',
        workdir=wd,
        shell="bash",
        env=env_with_secret,
        background_after_s=5,
        sandbox=cfg,
        copilot_home=secret_dir,
    )
    assert r_env_bg.exit_code == 0 and "BG:empty:empty" in r_env_bg.raw_output
    assert "leaked_secret" not in r_env_bg.raw_output

    # 7. Narrow child exception inside a denied sensitive dir allows that child while keeping sibling blocked.
    narrow_file = secret_dir / "allowed_child.txt"
    narrow_file.write_text("NARROW_CHILD_OK\n", encoding="utf-8")
    cfg_narrow = SandboxConfig(mode="os", allow_paths=(narrow_file,))
    r_narrow_ok = bash_mod.run_bash_sync(
        f"cat '{narrow_file}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg_narrow,
        copilot_home=secret_dir,
    )
    assert r_narrow_ok.exit_code == 0 and "NARROW_CHILD_OK" in r_narrow_ok.raw_output
    r_sibling_denied = bash_mod.run_bash_sync(
        f"cat '{secret_file}'",
        workdir=wd,
        shell="bash",
        sandbox=cfg_narrow,
        copilot_home=secret_dir,
    )
    assert r_sibling_denied.exit_code != 0 and "TOP_SECRET_TOKEN" not in r_sibling_denied.raw_output


async def test_harness_start_fails_closed_when_sandbox_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sandbox_mod, "detect_sandbox_backend", lambda platform=None: None)
    client = FakeClient([[{"reply": "should not run"}]])
    cfg = RuntimeConfig(workdir=tmp_path, sandbox="os")
    h = HammerHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client)
    with pytest.raises(SandboxError):
        await h.start()
    assert not client.started


def test_system_prompt_keeps_dynamic_transcript_path_at_end(tmp_path: Path):
    skill = "# My Reusable Skill\nFollow step A then step B."
    catalog = "## Available Skills\n- demo: Demo skill"
    mcp_hint = "MCP servers reachable from the shell via `hammer mcp`: kusto."

    p1 = render_system_prompt(
        tmp_path / "sess-001" / "transcript.json",
        skill_catalog_block=catalog,
        active_skill_markdown=skill,
        extra_blocks=[mcp_hint],
    )
    p2 = render_system_prompt(
        tmp_path / "sess-002" / "transcript.json",
        skill_catalog_block=catalog,
        active_skill_markdown=skill,
        extra_blocks=[mcp_hint],
    )
    # Everything before the final Transcript line is byte-identical across sessions.
    prefix1, tail1 = p1.rsplit("\n\nTranscript: ", 1)
    prefix2, tail2 = p2.rsplit("\n\nTranscript: ", 1)
    assert prefix1 == prefix2
    assert "My Reusable Skill" in prefix1
    assert "Available Skills" in prefix1
    assert "hammer mcp" in prefix1
    assert str(tmp_path / "sess-001" / "transcript.json") in tail1
    assert str(tmp_path / "sess-002" / "transcript.json") in tail2

    # Custom templates with inline {transcript_path} remain backwards-compatible.
    custom = tmp_path / "custom_prompt.md"
    custom.write_text("Tool: {shell_tool}\nFile: {transcript_path}\n", encoding="utf-8")
    rendered = render_system_prompt(tmp_path / "t.json", template_path=custom)
    assert rendered.count(str(tmp_path / "t.json")) == 1
    assert "\n\nTranscript: " not in rendered


async def test_shared_warm_client_reused_across_eval_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    created: list[Any] = []

    class CountingClient(FakeClient):
        def __init__(self, scripts):
            super().__init__(scripts)
            self.start_count = 0
            self.stop_count = 0

        async def start(self) -> None:
            self.start_count += 1
            await super().start()

        async def stop(self) -> None:
            self.stop_count += 1
            await super().stop()

    def fake_make_client(_state_dir: Path) -> CountingClient:
        c = CountingClient([[{"reply": "a"}], [{"reply": "b"}], [{"reply": "c"}]])
        created.append(c)
        return c

    monkeypatch.setattr(eval_runner_mod, "make_copilot_client", fake_make_client)

    tasks = [EvalTask(id=f"t{i}", prompt=f"say {i}") for i in range(3)]
    report = await eval_runner_mod.run_eval_suite(tasks, isolated_workdir=False, base_workdir=tmp_path)
    assert report.passed == 3
    # One shared CopilotClient started once and stopped once across all 3 tasks.
    assert len(created) == 1
    assert created[0].start_count == 1
    assert created[0].stop_count == 1
    assert len(created[0].sessions) == 3


def test_cli_sandbox_flags_parse_across_commands(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HAMMER_SANDBOX", raising=False)
    parser = _build_parser()

    a1 = parser.parse_args(["-p", "hi", "--sandbox", "os", "--sandbox-no-network", "--sandbox-allow", "/tmp/a", "--sandbox-allow", "/tmp/b"])
    assert _sandbox_kwargs(a1) == {"sandbox": "os", "sandbox_no_network": True, "sandbox_allow": ("/tmp/a", "/tmp/b")}

    a2 = parser.parse_args(["eval", "--suite", "s.jsonl", "--sandbox", "os", "--sandbox-allow", "/tmp/x"])
    assert _sandbox_kwargs(a2) == {"sandbox": "os", "sandbox_allow": ("/tmp/x",)}

    a3 = parser.parse_args(["bench", "--suite", "s.jsonl", "--models", "m1", "--sandbox", "os", "--sandbox-no-network"])
    assert _sandbox_kwargs(a3) == {"sandbox": "os", "sandbox_no_network": True}

    a4 = parser.parse_args(["optimize", "--suite", "s.jsonl", "--out", "o", "--sandbox", "os"])
    assert _sandbox_kwargs(a4) == {"sandbox": "os"}

    a5 = parser.parse_args(["acp", "--sandbox", "os", "--sandbox-allow", "/tmp/c"])
    assert _sandbox_kwargs(a5) == {"sandbox": "os", "sandbox_allow": ("/tmp/c",)}

    # Default is off (empty kwargs).
    a6 = parser.parse_args(["-p", "hi"])
    assert _sandbox_kwargs(a6) == {}
