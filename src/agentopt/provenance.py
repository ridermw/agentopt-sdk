"""Reproducible run provenance: meta.json stamps and append-only costs.csv logging."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentopt import __version__
from agentopt.transcript import write_json_atomic

COST_COLUMNS = (
    "timestamp_utc",
    "kind",
    "label",
    "model",
    "passed",
    "total",
    "mean_hard",
    "mean_soft",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "premium_cost",
    "nano_aiu",
)


def _installed_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_state(workdir: Path | None) -> tuple[str | None, bool | None]:
    cwd = str(workdir) if workdir is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if sha.returncode != 0 or not sha.stdout.strip():
            return None, None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return sha.stdout.strip(), dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def config_digest(payload: Any) -> str:
    """Short deterministic SHA-256 digest of a JSON-serializable run configuration."""
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def collect_run_metadata(kind: str, *, workdir: Path | None = None, **extra: Any) -> dict[str, Any]:
    """Build a reproducible metadata record for an eval, bench, or optimize output."""
    git_commit, git_dirty = _git_state(workdir)
    meta: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "agentopt_version": __version__,
        "copilot_sdk_version": _installed_version("microsoft-copilot-sdk"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    meta.update(extra)
    return meta


def write_run_meta(meta_path: Path, meta: dict[str, Any]) -> Path:
    write_json_atomic(meta_path, meta)
    return meta_path


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process blocking advisory lock protecting shared append-only CSV writes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append_cost_row(csv_path: Path, row: dict[str, Any]) -> Path:
    """Append one summary cost row to *csv_path*, writing the header on creation."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
    with _exclusive_file_lock(lock_path):
        write_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(COST_COLUMNS), extrasaction="ignore")
            if write_header:
                writer.writeheader()
            normalized = {col: row.get(col, "") for col in COST_COLUMNS}
            if not normalized["timestamp_utc"]:
                normalized["timestamp_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            writer.writerow(normalized)
    return csv_path
