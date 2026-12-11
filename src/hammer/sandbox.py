"""Tier 1 native OS sandboxing (macOS Seatbelt / Linux bubblewrap) with zero Docker dependency.

Default is OFF so everyday workflows (gh, git push, uv, az, local caches) run unobstructed.
When ``mode="os"`` is requested, execution fails closed if no supported OS sandbox backend
is available on the host: hammer never silently falls back to running unsandboxed.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import shutil
import sys
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


SANDBOX_CHOICES = ("off", "os")

MXC_PACKAGE_VERSION = "1.1.0"
MXC_PACKAGE_INTEGRITY = (
    "sha512-tSOPZ14ddCiXHc4hVNQp5Yi22HSQEfXh58Z4O/tLzERi+23rfRmMrJoxVK5jZYhlll68u4eF/UlQSaXWyUMj4w=="
)

# Sensitive credential and token locations relative to $HOME that sandboxed child
# shells should neither read nor write unless explicitly inside workdir or allow_paths.
DEFAULT_DENY_HOME_RELATIVE: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".azure",
    ".gnupg",
    ".kube",
    ".config/gh",
    ".netrc",
    ".copilot",
    ".freehand",
    ".hammer/copilot-sdk",
)

# Exact environment variable names stripped from sandboxed child shells.
SENSITIVE_ENV_NAMES: frozenset[str] = frozenset(
    {
        "COPILOT_GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GH_ENTERPRISE_TOKEN",
        "GITHUB_ENTERPRISE_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AZURE_CLIENT_SECRET",
        "AZURE_ACCESS_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "NPM_TOKEN",
        "PYPI_API_TOKEN",
        "TWINE_PASSWORD",
        "UV_PUBLISH_TOKEN",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "NETRC",
    }
)

# Uppercase suffixes indicating credential/secret env vars stripped from sandboxed children.
SENSITIVE_ENV_SUFFIXES: tuple[str, ...] = (
    "_TOKEN",
    "_SECRET",
    "_API_KEY",
    "_PASSWORD",
    "_PRIVATE_KEY",
    "_CREDENTIAL",
    "_CREDENTIALS",
)


class SandboxError(RuntimeError):
    """Raised when an OS sandbox was requested but cannot be enforced safely."""


def normalize_sandbox_mode(value: str | None) -> str:
    mode = (value or "off").strip().lower()
    if mode not in SANDBOX_CHOICES:
        raise ValueError(f"unknown sandbox mode {value!r}; expected one of: {', '.join(SANDBOX_CHOICES)}")
    return mode


def default_sandbox(fallback: str = "off") -> str:
    """Default sandbox mode from HAMMER_SANDBOX (off|os), or *fallback*."""
    raw = (os.environ.get("HAMMER_SANDBOX") or "").strip().lower()
    if raw in SANDBOX_CHOICES:
        return raw
    return fallback


def is_sensitive_env_var(name: str) -> bool:
    upper = name.upper()
    return upper in SENSITIVE_ENV_NAMES or upper.endswith(SENSITIVE_ENV_SUFFIXES)


def sanitize_sandbox_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of *env* (or ``os.environ``) with auth/credential variables removed."""
    source = os.environ if env is None else env
    return {k: v for k, v in source.items() if not is_sensitive_env_var(k)}


@dataclass(frozen=True)
class SandboxConfig:
    """Native OS sandbox policy for child shell commands.

    Allowance paths are resolved once at construction time so a sandboxed command
    cannot later plant a symlink at an absent allowance path to escalate privileges.
    """

    mode: str = "off"  # "off" | "os"
    no_network: bool = False
    allow_paths: tuple[Path, ...] = ()
    _pinned_allow_targets: tuple[tuple[Path, Path], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", normalize_sandbox_mode(self.mode))
        normalized = tuple(Path(p).expanduser() for p in self.allow_paths if str(p).strip())
        object.__setattr__(self, "allow_paths", normalized)
        pinned = tuple((p, p.resolve(strict=False)) for p in normalized)
        object.__setattr__(self, "_pinned_allow_targets", pinned)

    @property
    def enabled(self) -> bool:
        return self.mode == "os"

    def verify_allow_targets(self) -> tuple[Path, ...]:
        """Re-check every configured allow path against its trusted initial target."""
        verified: list[Path] = []
        for raw, pinned in self._pinned_allow_targets:
            current = raw.resolve(strict=False)
            if current != pinned:
                raise SandboxError(
                    f"Sandbox allow path {raw} was retargeted ({pinned} -> {current}); "
                    "refusing to expand privileges."
                )
            verified.append(pinned)
        return tuple(verified)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "no_network": self.no_network,
            "allow_paths": [str(p) for p in self.allow_paths],
        }


def detect_sandbox_backend(platform: str | None = None) -> tuple[str, str] | None:
    """Return ``(backend_name, executable_path)`` or ``None`` if unavailable."""
    plat = platform or sys.platform
    if plat == "darwin":
        exe = "/usr/bin/sandbox-exec" if os.path.isfile("/usr/bin/sandbox-exec") else shutil.which("sandbox-exec")
        return ("seatbelt", exe) if exe else None
    if plat.startswith("linux"):
        exe = shutil.which("bwrap")
        return ("bwrap", exe) if exe else None
    if plat == "win32":
        from hammer.mxc import MxcError, resolve_mxc_executor

        try:
            exe, _ = resolve_mxc_executor()
        except MxcError as exc:
            raise SandboxError(str(exc)) from exc
        return ("mxc", str(exe)) if exe else None
    return None


def validate_sandbox(
    config: SandboxConfig | None,
    *,
    platform: str | None = None,
    shell_argv: Sequence[str] | None = None,
) -> tuple[str, str] | None:
    """Verify that *config* can be enforced on this platform, raising SandboxError if not."""
    if config is None or not config.enabled:
        return None
    plat = platform or sys.platform
    if plat == "win32":
        backend = detect_sandbox_backend(plat)
        if backend is None:
            raise SandboxError(
                "OS sandbox (--sandbox os) on Windows requires the MXC executor; run `hammer sandbox install` "
                "or set HAMMER_MXC_EXEC to its path. Refusing to run unsandboxed."
            )
        _, executable = backend
        if shell_argv:
            shell_name = Path(shell_argv[0]).name.lower()
            if shell_name not in {"pwsh", "pwsh.exe"}:
                raise SandboxError(
                    "Windows OS sandbox requires PowerShell 7 (`pwsh`); run `winget install Microsoft.PowerShell`. "
                    "Windows PowerShell 5.1 is not supported."
                )
        from hammer.mxc import MxcError, _detect_powershell7, probe_mxc_executor, verify_authenticode

        powershell, _, powershell_error = _detect_powershell7()
        if powershell_error:
            raise SandboxError(powershell_error)
        if shell_argv and powershell and Path(shell_argv[0]).name.lower() not in {
            Path(powershell).name.lower(),
            "pwsh",
            "pwsh.exe",
        }:
            raise SandboxError(
                "Windows OS sandbox requires the PowerShell 7 executable found on PATH; "
                "select `pwsh` with `--shell pwsh`."
            )
        if shell_argv and powershell:
            shell_path = Path(shell_argv[0])
            if not shell_path.is_absolute() or os.path.normcase(str(shell_path.resolve())) != os.path.normcase(
                str(Path(powershell).resolve())
            ):
                raise SandboxError(
                    "Windows OS sandbox requires the verified PowerShell 7 executable found on PATH; "
                    "select `pwsh` with `--shell pwsh`."
                )
        try:
            verify_authenticode(Path(executable))
            probe_mxc_executor(Path(executable))
        except MxcError as exc:
            raise SandboxError(str(exc)) from exc
        return backend

    backend = detect_sandbox_backend(plat)
    if backend is not None:
        return backend
    if plat.startswith("linux"):
        raise SandboxError(
            "OS sandbox (--sandbox os) requires bubblewrap ('bwrap') on Linux, but 'bwrap' was not found on PATH."
        )
    if plat == "darwin":
        raise SandboxError(
            "OS sandbox (--sandbox os) requires /usr/bin/sandbox-exec on macOS, but it was not found."
        )
    raise SandboxError(
        f"OS sandbox (--sandbox os) is not supported on platform {plat!r}; refusing to run unsandboxed."
    )


def _path_variants(path: Path) -> list[Path]:
    """Return both raw expanded path and resolved realpath (deduplicated) for symlinked OS dirs."""
    raw = Path(path).expanduser()
    out: list[Path] = []
    for candidate in (raw, raw.resolve(strict=False)):
        if candidate not in out:
            out.append(candidate)
    return out


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def _sbpl_quote(path: Path) -> str:
    text = str(path)
    if "\x00" in text or "\n" in text or "\r" in text:
        raise SandboxError(f"Unsupported control character in sandbox path: {text!r}")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _collect_sensitive_paths(
    *,
    allowed_roots: Sequence[Path],
    copilot_home: Path | None = None,
    home: Path | None = None,
) -> list[Path]:
    """Return sensitive credential paths that are NOT explicitly covered by *allowed_roots*."""
    base_home = (home or Path.home()).expanduser()
    candidates: list[Path] = [base_home / rel for rel in DEFAULT_DENY_HOME_RELATIVE]
    if copilot_home is not None:
        candidates.append(Path(copilot_home).expanduser())

    denied: list[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        if any(_is_within(cand, root) for root in allowed_roots):
            continue
        for variant in _path_variants(cand):
            key = str(variant)
            if key not in seen:
                seen.add(key)
                denied.append(variant)
    return denied


def _collect_mxc_sensitive_paths(
    *,
    home: Path,
    copilot_home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[Path]:
    candidates = _collect_sensitive_paths(allowed_roots=(), copilot_home=copilot_home, home=home)
    candidates.extend(
        home / relative
        for relative in (
            "AppData/Roaming/GitHub CLI",
            "AppData/Roaming/NuGet/NuGet.Config",
            "AppData/Roaming/npm/etc/npmrc",
            "AppData/Roaming/pip/pip.ini",
            "AppData/Roaming/Cargo/credentials.toml",
            "AppData/Roaming/Microsoft/Credentials",
            "AppData/Roaming/Microsoft/Protect",
            "AppData/Roaming/Microsoft/Vault",
            "AppData/Local/Microsoft/Credentials",
            "AppData/Local/Microsoft/Protect",
            "AppData/Local/Microsoft/Vault",
            ".git-credentials",
            "_netrc",
            ".npmrc",
            ".pypirc",
            ".docker",
            ".cargo/credentials",
            ".cargo/credentials.toml",
            ".nuget/NuGet/NuGet.Config",
        )
    )
    env_paths = {key.upper(): value for key, value in (env or {}).items()}
    roaming = env_paths.get("APPDATA")
    if roaming:
        roaming_path = Path(roaming).expanduser()
        candidates.extend(
            roaming_path / relative
            for relative in (
                "GitHub CLI",
                "NuGet/NuGet.Config",
                "npm/etc/npmrc",
                "pip/pip.ini",
                "Cargo/credentials.toml",
                "Microsoft/Credentials",
                "Microsoft/Protect",
                "Microsoft/Vault",
            )
        )
    local_appdata = env_paths.get("LOCALAPPDATA")
    if local_appdata:
        local_appdata_path = Path(local_appdata).expanduser()
        candidates.extend(
            local_appdata_path / relative
            for relative in (
                "Microsoft/Credentials",
                "Microsoft/Protect",
                "Microsoft/Vault",
            )
        )
    for key in ("DOCKER_CONFIG", "CARGO_HOME"):
        value = env_paths.get(key)
        if value:
            config_home = Path(value).expanduser()
            candidates.append(config_home if key == "DOCKER_CONFIG" else config_home / "credentials")
            candidates.append(config_home / "credentials.toml")
    for key in ("NPM_CONFIG_USERCONFIG", "PIP_CONFIG_FILE"):
        value = env_paths.get(key)
        if value:
            candidates.append(Path(value).expanduser())

    denied: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        for variant in _path_variants(candidate):
            key = str(variant)
            if key not in seen:
                seen.add(key)
                denied.append(variant)
    return denied


def build_mxc_policy(
    *,
    workdir: Path,
    config: SandboxConfig,
    command_temp_dir: Path,
    session_dir: Path | None = None,
    copilot_home: Path | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
    shell_executable: Path | None = None,
    mxc_executable: Path | None = None,
    command_line: str,
) -> dict[str, Any]:
    """Build an MXC 1.0.0 ProcessContainer request for one PowerShell command."""
    if not command_line.strip() or "\x00" in command_line:
        raise SandboxError("MXC requires a non-empty PowerShell command line.")

    wd = workdir.expanduser().resolve(strict=False)
    session_root = (session_dir or workdir).expanduser().resolve(strict=False)
    command_temp = command_temp_dir.expanduser().resolve(strict=False)
    policy_dir = session_root / "sandbox"
    profile = (home or Path.home()).expanduser().resolve(strict=False)
    verified_allows = config.verify_allow_targets()
    writable_roots = [wd, session_root, *verified_allows]
    host_temp_root = Path(tempfile.gettempdir()).expanduser().resolve(strict=False)
    if any(path == host_temp_root or _is_within(host_temp_root, path) for path in writable_roots):
        raise SandboxError(f"MXC cannot grant the denied host temp root: {host_temp_root}")
    if any(_is_within(command_temp, root) or _is_within(root, command_temp) for root in writable_roots):
        raise SandboxError(f"MXC command temp path must be separate from writable paths: {command_temp}")
    try:
        if not command_temp.is_dir():
            raise SandboxError(f"MXC command temp path is not an existing directory: {command_temp}")
    except OSError as exc:
        raise SandboxError(f"Unable to inspect MXC command temp path {command_temp}: {exc}") from exc
    sanitized_env = sanitize_sandbox_env(env)
    system_root_value = next((value for key, value in sanitized_env.items() if key.upper() == "SYSTEMROOT"), None)
    if not system_root_value:
        raise SandboxError("Windows MXC requires SystemRoot in the host environment; refusing to run unsandboxed.")
    system_root = Path(system_root_value).expanduser().resolve(strict=False)
    try:
        system_root_is_dir = system_root.is_dir()
    except OSError as exc:
        raise SandboxError(f"Unable to inspect Windows SystemRoot {system_root}: {exc}") from exc
    if not system_root_is_dir:
        raise SandboxError(f"Windows SystemRoot is not an existing directory: {system_root}")

    sensitive_paths = _collect_mxc_sensitive_paths(
        home=profile,
        copilot_home=copilot_home,
        env=sanitized_env,
    )
    for sensitive_path in sensitive_paths:
        if any(
            _is_within(sensitive_path, root) or _is_within(root, sensitive_path)
            for root in (wd, session_root)
        ):
            raise SandboxError(
                f"MXC writable path overlaps a protected credential location: {sensitive_path}"
            )
        if any(_is_within(sensitive_path, root) for root in verified_allows):
            raise SandboxError(
                f"MXC allow path covers a protected credential location: {sensitive_path}"
            )

    executor_dir = None
    if mxc_executable is not None:
        executor_dir = Path(mxc_executable).expanduser().resolve(strict=False).parent
        if any(
            _is_within(executor_dir, root) or _is_within(root, executor_dir)
            for root in (*writable_roots, command_temp)
        ):
            raise SandboxError(f"MXC writable path overlaps the executor directory: {executor_dir}")

    child_env = {
        key: value
        for key, value in sanitized_env.items()
        if key.upper() not in {"SYSTEMROOT", "LOCALAPPDATA", "TEMP", "TMP"}
    }
    child_env.update(
        {
            "SystemRoot": str(system_root),
            "LOCALAPPDATA": str(command_temp),
            "TEMP": str(command_temp),
            "TMP": str(command_temp),
        }
    )

    readonly_paths: list[Path] = [profile, system_root]
    if shell_executable is not None:
        shell_path = Path(shell_executable).expanduser()
        if shell_path.is_absolute():
            try:
                shell_parent_exists = shell_path.parent.is_dir()
            except OSError as exc:
                raise SandboxError(f"Unable to inspect PowerShell directory {shell_path.parent}: {exc}") from exc
            if shell_parent_exists:
                readonly_paths.append(shell_path.parent.resolve(strict=False))
    path_value = next((value for key, value in sanitized_env.items() if key.upper() == "PATH"), "")
    for raw_path in path_value.split(os.pathsep):
        if raw_path:
            path = Path(raw_path).expanduser()
            if path.is_absolute():
                try:
                    if path.is_dir():
                        readonly_paths.append(path.resolve(strict=False))
                except OSError:
                    continue

    readwrite_paths: list[Path] = [wd, session_root, command_temp, *verified_allows]
    denied_paths = [*sensitive_paths, host_temp_root, policy_dir]
    if executor_dir is not None:
        denied_paths.append(executor_dir)

    def path_strings(paths: Sequence[Path]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for path in paths:
            value = str(path.expanduser().resolve(strict=False))
            if value not in seen:
                seen.add(value)
                result.append(value)
        return result

    return {
        "version": "1.0.0",
        "containment": "processcontainer",
        "filesystem": {
            "readwritePaths": path_strings(readwrite_paths),
            "readonlyPaths": path_strings(readonly_paths),
            "deniedPaths": path_strings(denied_paths),
        },
        "network": {
            "egress": {"default": "deny" if config.no_network else "allow"},
            "ingress": {"default": "deny", "hostLoopback": "deny"},
        },
        "ui": {"disable": False, "clipboard": "none", "injection": False},
        "process": {
            "commandLine": command_line,
            "cwd": str(wd),
            "env": [f"{key}={value}" for key, value in child_env.items()],
            "timeout": 0,
        },
    }


def build_mxc_argv(
    shell_argv: Sequence[str],
    *,
    mxc_executable: Path,
    workdir: Path,
    config: SandboxConfig,
    session_dir: Path | None = None,
    command_temp_dir: Path | None = None,
    copilot_home: Path | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Write a one-shot MXC policy and return the executor command line."""
    if len(shell_argv) < 2 or shell_argv[-2].lower() != "-command":
        raise SandboxError("Windows MXC requires a PowerShell command; refusing to run unsandboxed.")
    shell_executable = Path(shell_argv[0]).expanduser()
    command = shell_argv[-1]
    encoded_command = base64.b64encode(command.encode("utf-16le")).decode("ascii")
    command_line = subprocess.list2cmdline(
        [
            str(shell_executable),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-EncodedCommand",
            encoded_command,
        ]
    )
    session_root = (session_dir or workdir).expanduser().resolve(strict=False)
    command_temp: Path | None = None
    owns_command_temp = command_temp_dir is None
    policy_dir = session_root / "sandbox"
    policy_path: Path | None = None
    try:
        session_root.mkdir(parents=True, exist_ok=True)
        if command_temp_dir is None:
            command_temp = Path(tempfile.mkdtemp(prefix="hammer-mxc-"))
        else:
            command_temp = command_temp_dir.expanduser().resolve(strict=False)
            command_temp.mkdir(parents=True, exist_ok=True)
        policy = build_mxc_policy(
            workdir=workdir,
            config=config,
            command_temp_dir=command_temp,
            session_dir=session_dir,
            copilot_home=copilot_home,
            home=home,
            env=env,
            shell_executable=shell_executable,
            mxc_executable=mxc_executable,
            command_line=command_line,
        )
        policy_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="policy-",
            suffix=".json",
            dir=policy_dir,
            delete=False,
        ) as policy_file:
            policy_path = Path(policy_file.name)
            json.dump(policy, policy_file, ensure_ascii=False)
    except OSError as exc:
        if policy_path is not None:
            with contextlib.suppress(OSError):
                policy_path.unlink()
        if owns_command_temp and command_temp is not None:
            shutil.rmtree(command_temp, ignore_errors=True)
        raise SandboxError(f"Unable to write the MXC policy file: {exc}") from exc
    except SandboxError:
        if owns_command_temp and command_temp is not None:
            shutil.rmtree(command_temp, ignore_errors=True)
        raise
    assert policy_path is not None
    return [str(mxc_executable), str(policy_path)]


def _narrow_allow_exceptions(
    allow_paths: Sequence[Path], denied_paths: Sequence[Path]
) -> tuple[list[Path], list[Path]]:
    """Split *allow_paths* into paths nested inside a denied sensitive dir and ancestors needed to traverse them."""
    narrow: list[Path] = []
    ancestors: list[Path] = []
    seen_narrow: set[str] = set()
    seen_anc: set[str] = set()
    for allow in allow_paths:
        containing = [d for d in denied_paths if _is_within(allow, d)]
        if not containing:
            continue
        for variant in _path_variants(allow):
            key = str(variant)
            if key not in seen_narrow:
                seen_narrow.add(key)
                narrow.append(variant)
        for denied_root in containing:
            cur = allow.resolve(strict=False).parent
            root_resolved = denied_root.resolve(strict=False)
            while True:
                if _is_within(cur, root_resolved):
                    for variant in _path_variants(cur):
                        key = str(variant)
                        if key not in seen_anc:
                            seen_anc.add(key)
                            ancestors.append(variant)
                if cur == root_resolved or cur == cur.parent:
                    break
                cur = cur.parent
    return narrow, ancestors


def build_seatbelt_profile(
    *,
    workdir: Path,
    config: SandboxConfig,
    session_dir: Path | None = None,
    copilot_home: Path | None = None,
    home: Path | None = None,
) -> str:
    """Build a macOS Seatbelt (SBPL) profile enforcing workspace-scoped writes and secret isolation."""
    verified_allows = config.verify_allow_targets()
    explicit_allows: list[Path] = [workdir, *verified_allows]
    write_roots: list[Path] = [workdir, *verified_allows]
    if session_dir is not None:
        write_roots.append(session_dir)

    tmp_roots = [Path("/tmp"), Path("/private/tmp"), Path(tempfile.gettempdir())]
    write_clauses: list[str] = []
    seen_writes: set[str] = set()
    for root in (*write_roots, *tmp_roots):
        for variant in _path_variants(root):
            key = str(variant)
            if key not in seen_writes:
                seen_writes.add(key)
                write_clauses.append(f"  (subpath {_sbpl_quote(variant)})")

    for dev in ("/dev/null", "/dev/tty", "/dev/stdout", "/dev/stderr", "/dev/dtracehelper"):
        write_clauses.append(f'  (literal "{dev}")')
    write_clauses.append('  (regex #"^/dev/fd/")')

    denied_paths = _collect_sensitive_paths(
        allowed_roots=explicit_allows,
        copilot_home=copilot_home,
        home=home,
    )
    deny_clauses = [f"  (subpath {_sbpl_quote(p)})" for p in denied_paths]
    narrow_allows, narrow_ancestors = _narrow_allow_exceptions(verified_allows, denied_paths)

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write*",
        *write_clauses,
        ")",
    ]
    if deny_clauses:
        lines.extend(["(deny file-read*", *deny_clauses, ")"])
        lines.extend(["(deny file-write*", *deny_clauses, ")"])
    if narrow_allows:
        if narrow_ancestors:
            lines.extend(
                [
                    "(allow file-read-metadata",
                    *(f"  (literal {_sbpl_quote(a)})" for a in narrow_ancestors),
                    ")",
                ]
            )
        narrow_clauses = [f"  (subpath {_sbpl_quote(p)})" for p in narrow_allows]
        lines.extend(["(allow file-read*", *narrow_clauses, ")"])
        lines.extend(["(allow file-write*", *narrow_clauses, ")"])
    if config.no_network:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


def build_bwrap_argv(
    shell_argv: Sequence[str],
    *,
    bwrap_exe: str,
    workdir: Path,
    config: SandboxConfig,
    session_dir: Path | None = None,
    copilot_home: Path | None = None,
    home: Path | None = None,
) -> list[str]:
    """Build a Linux bubblewrap (`bwrap`) argv wrapping *shell_argv*."""
    wd = workdir.expanduser().resolve(strict=False)
    verified_allows = config.verify_allow_targets()
    explicit_allows: list[Path] = [wd, *verified_allows]
    denied = _collect_sensitive_paths(allowed_roots=explicit_allows, copilot_home=copilot_home, home=home)
    narrow_set = {str(p.resolve(strict=False)) for p in verified_allows if any(_is_within(p, d) for d in denied)}

    cmd: list[str] = [
        bwrap_exe,
        "--die-with-parent",
        "--unshare-pid",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
    ]
    if config.no_network:
        cmd.append("--unshare-net")

    bound: set[str] = set()
    bind_targets: list[Path] = [wd, *(p for p in verified_allows if str(p.resolve(strict=False)) not in narrow_set)]
    if session_dir is not None:
        bind_targets.append(session_dir)
    for target in bind_targets:
        resolved = target.expanduser().resolve(strict=False)
        key = str(resolved)
        if key not in bound and resolved.exists():
            bound.add(key)
            cmd.extend(["--bind", key, key])

    # Mask existing sensitive credential directories with empty tmpfs mounts or /dev/null.
    masked: set[str] = set()
    for secret in denied:
        resolved = secret.resolve(strict=False)
        key = str(resolved)
        if key in masked or not resolved.exists():
            continue
        masked.add(key)
        if resolved.is_dir():
            cmd.extend(["--tmpfs", key])
        elif resolved.is_file():
            cmd.extend(["--ro-bind", "/dev/null", key])

    # Re-bind narrow child allowances AFTER parent sensitive dirs are masked so sibling secrets stay hidden.
    for target in verified_allows:
        resolved = target.resolve(strict=False)
        key = str(resolved)
        if key in narrow_set and key not in bound and resolved.exists():
            bound.add(key)
            cmd.extend(["--bind", key, key])

    cmd.extend(["--chdir", str(wd), "--", *shell_argv])
    return cmd


def wrap_shell_argv(
    shell_argv: Sequence[str],
    *,
    config: SandboxConfig | None,
    workdir: Path,
    session_dir: Path | None = None,
    command_temp_dir: Path | None = None,
    copilot_home: Path | None = None,
    platform: str | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Wrap *shell_argv* in the requested OS sandbox, or return it unchanged when off."""
    if config is None or not config.enabled:
        return list(shell_argv)
    backend = validate_sandbox(config, platform=platform, shell_argv=shell_argv)
    assert backend is not None
    kind, exe = backend
    if kind == "seatbelt":
        profile = build_seatbelt_profile(
            workdir=workdir,
            config=config,
            session_dir=session_dir,
            copilot_home=copilot_home,
            home=home,
        )
        return [exe, "-p", profile, "--", *shell_argv]
    if kind == "bwrap":
        return build_bwrap_argv(
            shell_argv,
            bwrap_exe=exe,
            workdir=workdir,
            config=config,
            session_dir=session_dir,
            copilot_home=copilot_home,
            home=home,
        )
    if kind == "mxc":
        return build_mxc_argv(
            shell_argv,
            mxc_executable=Path(exe),
            workdir=workdir,
            config=config,
            session_dir=session_dir,
            command_temp_dir=command_temp_dir,
            copilot_home=copilot_home,
            home=home,
            env=env,
        )
    raise SandboxError(f"Unsupported sandbox backend: {kind!r}")
