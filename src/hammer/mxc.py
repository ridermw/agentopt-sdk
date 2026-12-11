"""Install and inspect the pinned Microsoft Execution Containers executor."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import platform as platform_module
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import httpx

from hammer.config import hammer_home
from hammer.sandbox import MXC_PACKAGE_INTEGRITY, MXC_PACKAGE_VERSION, sanitize_sandbox_env


MXC_PACKAGE_URL = f"https://registry.npmjs.org/@microsoft/mxc-sdk/-/mxc-sdk-{MXC_PACKAGE_VERSION}.tgz"


class MxcError(RuntimeError):
    """Raised when the MXC executor cannot be installed or verified."""


@dataclass(frozen=True)
class MxcStatus:
    executable: Path | None
    source: str | None
    version: str
    signature: str
    probe: str
    powershell: str | None
    powershell_version: str | None
    error: str | None

    @property
    def available(self) -> bool:
        return self.error is None


def _architecture_name(machine: str | None = None) -> str:
    value = (machine or platform_module.machine()).strip().lower()
    if value in {"x64", "amd64", "x86_64"}:
        return "x64"
    if value in {"arm64", "aarch64"}:
        return "arm64"
    raise MxcError(f"Unsupported Windows architecture {value!r}; MXC supports x64 or arm64.")


def resolve_mxc_executor(
    *,
    home: Path | None = None,
    architecture: str | None = None,
    machine: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path | None, str | None]:
    override = (os.environ if env is None else env).get("HAMMER_MXC_EXEC")
    if override:
        return Path(override).expanduser().resolve(strict=False), "HAMMER_MXC_EXEC"
    arch = architecture or _architecture_name(machine)
    candidate = (home or hammer_home()) / "mxc" / MXC_PACKAGE_VERSION / arch / "wxc-exec.exe"
    if candidate.is_file():
        return candidate, "hammer sandbox install"
    return None, None


def _download_archive(destination: Path) -> None:
    try:
        with httpx.stream("GET", MXC_PACKAGE_URL, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with destination.open("wb") as archive_file:
                for chunk in response.iter_bytes():
                    archive_file.write(chunk)
    except (httpx.HTTPError, OSError) as exc:
        raise MxcError(f"Unable to download the pinned MXC package: {exc}") from exc


def _verify_archive_integrity(archive_path: Path, *, expected_integrity: str | None = None) -> None:
    expected_integrity = expected_integrity or MXC_PACKAGE_INTEGRITY
    try:
        algorithm, expected_digest = expected_integrity.split("-", 1)
    except ValueError as exc:
        raise MxcError("The pinned MXC package integrity value is invalid.") from exc
    if algorithm != "sha512":
        raise MxcError(f"Unsupported MXC package integrity algorithm: {algorithm}")
    digest = hashlib.sha512()
    try:
        with archive_path.open("rb") as archive_file:
            for chunk in iter(lambda: archive_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise MxcError(f"Unable to read the downloaded MXC package: {exc}") from exc
    actual_digest = base64.b64encode(digest.digest()).decode("ascii")
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise MxcError("The downloaded MXC package failed its pinned SHA512 integrity check.")


def _extract_executor(archive_path: Path, architecture: str) -> bytes:
    if architecture not in {"x64", "arm64"}:
        raise MxcError("MXC executor architecture must be x64 or arm64.")
    wanted = f"package/bin/{architecture}/wxc-exec.exe"
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            matches = [member for member in archive.getmembers() if member.name == wanted]
            if len(matches) != 1 or not matches[0].isfile():
                raise MxcError(f"The pinned MXC package does not contain a regular {wanted} file.")
            executable = archive.extractfile(matches[0])
            if executable is None:
                raise MxcError(f"Unable to read {wanted} from the MXC package.")
            content = executable.read()
    except (OSError, tarfile.TarError) as exc:
        raise MxcError(f"Unable to read the MXC package archive: {exc}") from exc
    if not content:
        raise MxcError(f"The MXC package contains an empty {wanted} file.")
    return content


def _which_absolute_path(executable_name: str, *, path: str | None = None) -> str | None:
    search_path = os.environ.get("PATH", "") if path is None else path
    for entry in search_path.split(os.pathsep):
        entry = entry.strip().strip('"')
        if not entry:
            continue
        directory = Path(entry).expanduser()
        if not directory.is_absolute():
            continue
        candidate = directory / executable_name
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _windows_powershell_path() -> str | None:
    system_root = os.environ.get("SystemRoot")
    if not system_root:
        return None
    executable = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(executable.resolve()) if executable.is_file() else None


def verify_authenticode(executable: Path) -> None:
    if sys.platform != "win32":
        raise MxcError("MXC Authenticode verification is available only on Windows.")
    powershell = _windows_powershell_path()
    if not powershell:
        raise MxcError("Windows PowerShell in System32 is required to verify Microsoft Authenticode signatures.")
    script = (
        "$ErrorActionPreference='Stop'; "
        "$s=Get-AuthenticodeSignature -LiteralPath $env:HAMMER_MXC_CHECK_PATH; "
        "$publisher=''; if ($s.SignerCertificate) { "
        "$publisher=$s.SignerCertificate.GetNameInfo("
        "[System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName,$false) }; "
        "@{status=[string]$s.Status;publisher=$publisher}|ConvertTo-Json -Compress"
    )
    # An inherited PowerShell 7 PSModulePath stops Windows PowerShell from loading its security module.
    env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    env["HAMMER_MXC_CHECK_PATH"] = str(executable)
    try:
        result = subprocess.run(
            [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            env=env,
            **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MxcError(f"Unable to verify the Microsoft Authenticode signature of {executable}: {exc}") from exc
    if result.returncode != 0:
        raise MxcError(f"Authenticode verification failed for {executable}: {result.stderr.strip()}")
    try:
        signature = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MxcError(f"PowerShell returned invalid Authenticode data for {executable}.") from exc
    if signature.get("status") != "Valid" or signature.get("publisher") != "Microsoft Corporation":
        raise MxcError(f"{executable} does not have a valid Microsoft Corporation Authenticode signature.")


def probe_mxc_executor(
    executable: Path,
    *,
    timeout_s: int = 30,
    env: Mapping[str, str] | None = None,
) -> str:
    try:
        result = subprocess.run(
            [str(executable), "--probe"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            env=sanitize_sandbox_env(env),
            **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MxcError(f"Unable to probe MXC ProcessContainer support: {exc}") from exc
    output = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
    if result.returncode != 0:
        details = f": {output}" if output else ""
        raise MxcError(f"MXC ProcessContainer host probe failed with exit code {result.returncode}{details}")
    # Without a request policy, `wxc-exec --probe` exits 0 even when ProcessContainer is unavailable;
    # the JSON diagnostics carry the result.
    try:
        diagnostics = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MxcError(f"MXC ProcessContainer host probe returned invalid diagnostics: {output}") from exc
    if not isinstance(diagnostics, dict):
        raise MxcError(f"MXC ProcessContainer host probe returned invalid diagnostics: {output}")
    if diagnostics.get("error"):
        raise MxcError(f"MXC ProcessContainer is not available on this host: {diagnostics['error']}")
    if diagnostics.get("tier") != "base-container":
        raise MxcError(f"MXC ProcessContainer host probe did not report a supported tier: {output}")
    return output


def _detect_powershell7() -> tuple[str | None, str | None, str | None]:
    executable = _which_absolute_path("pwsh.exe")
    if not executable:
        return None, None, "PowerShell 7 is required; install it with `winget install Microsoft.PowerShell`."
    # PATH can include sandbox-writable directories, so verify pwsh.exe before running it on the host.
    try:
        verify_authenticode(Path(executable))
    except MxcError as exc:
        return None, None, f"PowerShell 7 at `{executable}` failed verification: {exc}"
    try:
        result = subprocess.run(
            [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "$PSVersionTable.PSVersion.ToString()"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, None, f"Unable to check PowerShell 7: {exc}"
    version = result.stdout.strip()
    if result.returncode != 0 or not version:
        return None, None, f"Unable to check PowerShell 7 version: {result.stderr.strip() or 'pwsh returned no version'}"
    if version.split(".", 1)[0] != "7":
        return None, version, f"PowerShell 7 is required, but `{executable}` reports version {version}."
    return executable, version, None


def get_mxc_status(
    *,
    home: Path | None = None,
    architecture: str | None = None,
    platform: str | None = None,
    machine: str | None = None,
    env: Mapping[str, str] | None = None,
) -> MxcStatus:
    plat = platform or sys.platform
    if plat != "win32":
        return MxcStatus(None, None, MXC_PACKAGE_VERSION, "not checked", "not checked", None, None, "MXC is available only on Windows.")

    powershell, powershell_version, powershell_error = _detect_powershell7()
    try:
        executable, source = resolve_mxc_executor(home=home, architecture=architecture, machine=machine, env=env)
    except MxcError as exc:
        return MxcStatus(
            None, None, MXC_PACKAGE_VERSION, "not checked", "not checked",
            powershell, powershell_version, str(exc)
        )
    if executable is None:
        return MxcStatus(
            None,
            None,
            MXC_PACKAGE_VERSION,
            "not installed",
            "not run",
            powershell,
            powershell_version,
            "MXC executor is not installed; run `hammer sandbox install`.",
        )

    try:
        verify_authenticode(executable)
    except MxcError as exc:
        return MxcStatus(
            executable, source, MXC_PACKAGE_VERSION, "invalid", "not run",
            powershell, powershell_version, str(exc)
        )

    try:
        probe = probe_mxc_executor(executable)
    except MxcError as exc:
        return MxcStatus(
            executable, source, MXC_PACKAGE_VERSION, "valid", "failed",
            powershell, powershell_version, str(exc)
        )

    return MxcStatus(
        executable,
        source,
        MXC_PACKAGE_VERSION,
        "valid",
        probe or "passed",
        powershell,
        powershell_version,
        powershell_error,
    )


def install_mxc_executor(
    *,
    home: Path | None = None,
    architecture: str | None = None,
    platform: str | None = None,
) -> Path:
    plat = platform or sys.platform
    if plat != "win32":
        raise MxcError("The MXC sandbox executor can be installed only on Windows.")
    arch = architecture or _architecture_name()
    if arch not in {"x64", "arm64"}:
        raise MxcError("MXC executor architecture must be x64 or arm64.")
    install_home = (home or hammer_home()).expanduser()
    destination_dir = install_home / "mxc" / MXC_PACKAGE_VERSION / arch
    destination = destination_dir / "wxc-exec.exe"
    destination_dir.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        try:
            verify_authenticode(destination)
        except MxcError:
            pass
        else:
            return destination

    staged_executable: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="hammer-mxc-") as temp_dir:
            archive_path = Path(temp_dir) / "mxc-sdk.tgz"
            _download_archive(archive_path)
            _verify_archive_integrity(archive_path)
            executable_bytes = _extract_executor(archive_path, arch)
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".wxc-exec-", suffix=".tmp", dir=destination_dir, delete=False) as staged:
            staged_executable = Path(staged.name)
            staged.write(executable_bytes)
        verify_authenticode(staged_executable)
        os.replace(staged_executable, destination)
        staged_executable = None
    except OSError as exc:
        raise MxcError(f"Unable to install the MXC executor at {destination}: {exc}") from exc
    finally:
        if staged_executable is not None:
            with contextlib.suppress(OSError):
                staged_executable.unlink()
    return destination
