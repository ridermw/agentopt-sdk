"""Tests for the verified Microsoft Execution Containers executor."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from hammer import mxc


def _write_archive(path: Path, members: dict[str, bytes]) -> bytes:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return path.read_bytes()


def test_archive_integrity_rejects_mismatch(tmp_path: Path):
    archive_path = tmp_path / "mxc.tgz"
    archive_path.write_bytes(b"not the pinned package")

    with pytest.raises(mxc.MxcError, match="integrity"):
        mxc._verify_archive_integrity(archive_path, expected_integrity="sha512-invalid")


def test_extract_executor_selects_only_the_requested_architecture(tmp_path: Path):
    archive_path = tmp_path / "mxc.tgz"
    _write_archive(
        archive_path,
        {
            "package/bin/x64/wxc-exec.exe": b"x64 executable",
            "package/bin/arm64/wxc-exec.exe": b"arm executable",
            "package/README.md": b"not an executable",
        },
    )

    assert mxc._extract_executor(archive_path, "x64") == b"x64 executable"


@pytest.mark.parametrize(
    ("members", "message"),
    [
        ({"package/bin/arm64/wxc-exec.exe": b"other architecture"}, "does not contain"),
        ({"package/bin/x64/../../outside.exe": b"traversal"}, "does not contain"),
    ],
)
def test_extract_executor_rejects_missing_or_traversal_member(tmp_path: Path, members: dict[str, bytes], message: str):
    archive_path = tmp_path / "mxc.tgz"
    _write_archive(archive_path, members)

    with pytest.raises(mxc.MxcError, match=message):
        mxc._extract_executor(archive_path, "x64")


def test_install_verifies_hash_and_signature_before_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    archive_path = tmp_path / "fixture.tgz"
    archive_bytes = _write_archive(
        archive_path,
        {"package/bin/x64/wxc-exec.exe": b"verified test executable"},
    )
    digest = "sha512-" + base64.b64encode(hashlib.sha512(archive_bytes).digest()).decode("ascii")
    monkeypatch.setattr(mxc, "MXC_PACKAGE_INTEGRITY", digest)

    downloads: list[Path] = []
    signatures: list[Path] = []
    replacements: list[tuple[Path, Path]] = []

    def download(destination: Path) -> None:
        downloads.append(destination)
        destination.write_bytes(archive_bytes)

    def verify_signature(executable: Path) -> None:
        signatures.append(executable)

    real_replace = mxc.os.replace

    def replace(source: str | bytes | Path, destination: str | bytes | Path) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(mxc, "_download_archive", download)
    monkeypatch.setattr(mxc, "verify_authenticode", verify_signature)
    monkeypatch.setattr(mxc.os, "replace", replace)

    install_home = tmp_path / ".hammer"
    installed = mxc.install_mxc_executor(home=install_home, architecture="x64", platform="win32")

    assert installed == install_home / "mxc" / mxc.MXC_PACKAGE_VERSION / "x64" / "wxc-exec.exe"
    assert installed.read_bytes() == b"verified test executable"
    assert len(downloads) == 1
    assert len(signatures) == 1
    assert replacements == [(signatures[0], installed)]
    assert not signatures[0].exists()


def test_install_reuses_a_valid_existing_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "mxc" / mxc.MXC_PACKAGE_VERSION / "x64" / "wxc-exec.exe"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing executor")
    downloads: list[Path] = []
    signatures: list[Path] = []
    monkeypatch.setattr(mxc, "_download_archive", lambda destination: downloads.append(destination))
    monkeypatch.setattr(mxc, "verify_authenticode", lambda path: signatures.append(path))

    assert mxc.install_mxc_executor(home=tmp_path, architecture="x64", platform="win32") == target
    assert downloads == []
    assert signatures == [target]


def test_install_rejects_invalid_signature_without_installing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    archive_path = tmp_path / "fixture.tgz"
    archive_bytes = _write_archive(
        archive_path,
        {"package/bin/x64/wxc-exec.exe": b"untrusted test executable"},
    )
    digest = "sha512-" + base64.b64encode(hashlib.sha512(archive_bytes).digest()).decode("ascii")
    monkeypatch.setattr(mxc, "MXC_PACKAGE_INTEGRITY", digest)
    monkeypatch.setattr(mxc, "_download_archive", lambda destination: destination.write_bytes(archive_bytes))

    def reject_signature(path: Path) -> None:
        raise mxc.MxcError(f"invalid signature for {path}")

    monkeypatch.setattr(mxc, "verify_authenticode", reject_signature)

    with pytest.raises(mxc.MxcError, match="signature"):
        mxc.install_mxc_executor(home=tmp_path, architecture="x64", platform="win32")

    target = tmp_path / "mxc" / mxc.MXC_PACKAGE_VERSION / "x64" / "wxc-exec.exe"
    assert not target.exists()
    assert list(target.parent.glob("*.tmp")) == []


def test_install_rejects_unsupported_architecture(tmp_path: Path):
    with pytest.raises(mxc.MxcError, match="x64 or arm64"):
        mxc.install_mxc_executor(home=tmp_path, architecture="x86", platform="win32")


def test_status_reports_missing_executor_with_recovery_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HAMMER_MXC_EXEC", raising=False)

    status = mxc.get_mxc_status(home=tmp_path, architecture="x64", platform="win32")

    assert not status.available
    assert status.executable is None
    assert "hammer sandbox install" in (status.error or "")


def test_status_reports_unsupported_architecture_without_raising(tmp_path: Path):
    status = mxc.get_mxc_status(
        home=tmp_path,
        platform="win32",
        machine="x86",
        env={},
    )

    assert not status.available
    assert status.executable is None
    assert "Unsupported Windows architecture" in (status.error or "")


def test_status_reports_verified_executor_and_powershell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    executable = tmp_path / "wxc-exec.exe"
    executable.write_bytes(b"test")
    monkeypatch.setattr(mxc, "verify_authenticode", lambda path: None)
    monkeypatch.setattr(mxc, "probe_mxc_executor", lambda path: "ProcessContainer supported")
    monkeypatch.setattr(
        mxc,
        "_detect_powershell7",
        lambda: ("C:\\Program Files\\PowerShell\\7\\pwsh.exe", "7.6.1", None),
    )

    status = mxc.get_mxc_status(
        home=tmp_path,
        architecture="x64",
        platform="win32",
        machine="AMD64",
        env={"HAMMER_MXC_EXEC": str(executable)},
    )

    assert status.available
    assert status.executable == executable
    assert status.source == "HAMMER_MXC_EXEC"
    assert status.signature == "valid"
    assert status.probe == "ProcessContainer supported"
    assert status.powershell == "C:\\Program Files\\PowerShell\\7\\pwsh.exe"
    assert status.powershell_version == "7.6.1"


def test_status_reports_powershell_when_executor_is_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mxc.sys, "platform", "win32")
    monkeypatch.setattr(mxc, "resolve_mxc_executor", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        mxc,
        "_detect_powershell7",
        lambda: ("C:\\Program Files\\PowerShell\\7\\pwsh.exe", "7.6.1", None),
    )

    status = mxc.get_mxc_status()

    assert status.executable is None
    assert status.powershell == "C:\\Program Files\\PowerShell\\7\\pwsh.exe"
    assert status.powershell_version == "7.6.1"
    assert status.error and "executor is not installed" in status.error


def test_authenticode_check_passes_executor_path_without_command_interpolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    executable = tmp_path / "folder with spaces" / "wxc-exec.exe"
    captured: dict[str, object] = {}
    monkeypatch.setenv("PSModulePath", str(tmp_path / "pwsh7-modules"))
    monkeypatch.setattr(mxc.sys, "platform", "win32")
    monkeypatch.setattr(mxc, "_windows_powershell_path", lambda: str(tmp_path / "powershell.exe"))

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"status": "Valid", "publisher": "Microsoft Corporation"}),
            stderr="",
        )

    monkeypatch.setattr(mxc.subprocess, "run", fake_run)

    mxc.verify_authenticode(executable)

    assert str(executable) not in captured["argv"]
    assert captured["env"]["HAMMER_MXC_CHECK_PATH"] == str(executable)
    assert not any(key.upper() == "PSMODULEPATH" for key in captured["env"])


def test_authenticode_check_never_runs_powershell_from_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mxc.sys, "platform", "win32")
    monkeypatch.setattr(mxc, "_windows_powershell_path", lambda: None)
    monkeypatch.setattr(mxc, "_which_absolute_path", lambda name, **kwargs: str(tmp_path / name))
    monkeypatch.setattr(
        mxc.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("PATH PowerShell must not run on the host"),
    )

    with pytest.raises(mxc.MxcError, match="Windows PowerShell"):
        mxc.verify_authenticode(tmp_path / "wxc-exec.exe")


def test_powershell7_detection_verifies_signature_before_running_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    planted = tmp_path / ".venv" / "Scripts" / "pwsh.exe"
    monkeypatch.setattr(mxc, "_which_absolute_path", lambda name, **kwargs: str(planted))

    def reject_signature(path: Path) -> None:
        raise mxc.MxcError(f"{path} does not have a valid Microsoft Corporation Authenticode signature.")

    monkeypatch.setattr(mxc, "verify_authenticode", reject_signature)
    monkeypatch.setattr(
        mxc.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("An unverified pwsh.exe must not run on the host"),
    )

    executable, version, error = mxc._detect_powershell7()

    assert executable is None
    assert version is None
    assert error and "Authenticode" in error


def _fake_probe(monkeypatch: pytest.MonkeyPatch, payload: str, returncode: int = 0) -> None:
    monkeypatch.setattr(
        mxc.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=returncode, stdout=payload, stderr=""),
    )


@pytest.mark.parametrize(
    "payload",
    [
        json.dumps({"warnings": [], "probes": {}, "error": "PSEC is not available on this host"}),
        json.dumps({"warnings": [], "probes": {}}),
        json.dumps({"tier": "other", "warnings": [], "probes": {}}),
        "not json",
        json.dumps(["base-container"]),
    ],
)
def test_probe_rejects_unsupported_or_malformed_diagnostics_with_zero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
):
    _fake_probe(monkeypatch, payload)

    with pytest.raises(mxc.MxcError, match="ProcessContainer"):
        mxc.probe_mxc_executor(tmp_path / "wxc-exec.exe")


def test_probe_accepts_base_container_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = json.dumps({"tier": "base-container", "needsDaclAugmentation": False, "warnings": [], "probes": {}})
    _fake_probe(monkeypatch, payload)

    assert mxc.probe_mxc_executor(tmp_path / "wxc-exec.exe") == payload


@pytest.mark.skipif(mxc.sys.platform != "win32", reason="Windows executable lookup only")
def test_mxc_powershell_lookup_ignores_executables_in_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_powershell = tmp_path / "powershell.exe"
    fake_pwsh = tmp_path / "pwsh.exe"
    fake_powershell.write_bytes(b"not an executable")
    fake_pwsh.write_bytes(b"not an executable")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ".")
    monkeypatch.setattr(mxc, "_windows_powershell_path", lambda: None)
    monkeypatch.setattr(
        mxc.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("A current-directory PowerShell binary must not run"),
    )

    executable, version, error = mxc._detect_powershell7()

    assert executable is None
    assert version is None
    assert error and "PowerShell 7 is required" in error
    with pytest.raises(mxc.MxcError, match="Windows PowerShell in System32 is required"):
        mxc.verify_authenticode(tmp_path / "wxc-exec.exe")
