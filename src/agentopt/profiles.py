"""Named multi-account GitHub / GHE / EMU profile management."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentopt.config import agentopt_home

PROFILE_ENV = "AGENTOPT_PROFILE"
DEFAULT_GITHUB_HOST = "https://github.com"
_PROFILE_NAME_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")


class ProfileNotFoundError(KeyError, ValueError):
    """Raised when a named profile does not exist in profiles.json."""

    def __str__(self) -> str:
        return Exception.__str__(self)


@dataclass
class ProfileEntry:
    """Metadata and isolated state directory for one named Copilot profile."""

    name: str
    host: str
    login: str
    created_at: float
    state_dir: Path
    active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "active": self.active,
            "host": self.host,
            "login": self.login,
            "created_at": self.created_at,
            "state_dir": str(self.state_dir),
        }


def validate_profile_name(name: str) -> str:
    """Validate a profile name (1-64 ASCII alphanumeric, hyphen, or underscore chars)."""
    if not isinstance(name, str) or not _PROFILE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid profile name {name!r}: must be 1-64 characters using only A-Z, a-z, 0-9, '-', or '_'."
        )
    return name.lower()


def ensure_secure_dir(path: Path) -> Path:
    """Create *path* and enforce 0700 permissions on POSIX systems."""
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    if os.name != "nt":
        with contextlib.suppress(OSError):
            path.chmod(0o700)
    return path


def profiles_file() -> Path:
    """Path to <AGENTOPT_HOME>/profiles.json."""
    return agentopt_home() / "profiles.json"


def profiles_root() -> Path:
    """Directory containing per-profile isolated state directories."""
    return agentopt_home() / "profiles"


def profile_dir(name: str) -> Path:
    """Return <AGENTOPT_HOME>/profiles/<name>, guarding against path traversal."""
    valid = validate_profile_name(name)
    root = profiles_root().resolve()
    candidate = (profiles_root() / valid).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Profile path escaped profiles root: {name!r}") from exc
    if candidate == root:
        raise ValueError(f"Invalid profile name: {name!r}")
    return profiles_root() / valid


def profile_state_dir(name: str, *, create: bool = False) -> Path:
    """Return <AGENTOPT_HOME>/profiles/<name>/copilot-sdk (creating with 0700 perms if requested)."""
    pdir = profile_dir(name)
    sdir = pdir / "copilot-sdk"
    if create:
        ensure_secure_dir(profiles_root())
        ensure_secure_dir(pdir)
        ensure_secure_dir(sdir)
    return sdir


def load_profiles_store() -> dict[str, Any]:
    """Load ~/.agentopt/profiles.json, returning an empty store when absent or invalid."""
    path = profiles_file()
    if not path.is_file():
        return {"active": None, "profiles": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active": None, "profiles": {}}
    if not isinstance(raw, dict):
        return {"active": None, "profiles": {}}
    profiles = raw.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    clean_profiles: dict[str, dict[str, Any]] = {}
    for k, v in profiles.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            continue
        try:
            k = validate_profile_name(k)
        except ValueError:
            continue
        clean_profiles[k] = {
            "host": str(v.get("host") or DEFAULT_GITHUB_HOST),
            "login": str(v.get("login") or ""),
            "created_at": float(v.get("created_at") or 0.0),
        }
    active = raw.get("active")
    if not isinstance(active, str):
        active = None
    else:
        try:
            active = validate_profile_name(active)
        except ValueError:
            active = None
        if active not in clean_profiles:
            active = None
    return {"active": active, "profiles": clean_profiles}


def save_profiles_store(store: dict[str, Any]) -> Path:
    """Persist ~/.agentopt/profiles.json with restrictive permissions on POSIX."""
    path = profiles_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active": store.get("active"),
        "profiles": store.get("profiles") or {},
    }
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".profiles-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return path


def _entry_from_store(name: str, meta: dict[str, Any], active_name: str | None) -> ProfileEntry:
    return ProfileEntry(
        name=name,
        host=str(meta.get("host") or DEFAULT_GITHUB_HOST),
        login=str(meta.get("login") or ""),
        created_at=float(meta.get("created_at") or 0.0),
        state_dir=profile_state_dir(name, create=False),
        active=(name == active_name),
    )


def list_profiles() -> list[ProfileEntry]:
    """Return all saved profiles in creation/insertion order."""
    store = load_profiles_store()
    active_name = store.get("active")
    return [
        _entry_from_store(name, meta, active_name)
        for name, meta in store["profiles"].items()
    ]


def get_profile(name: str) -> ProfileEntry | None:
    """Look up one saved profile by name, or return None if not registered."""
    valid = validate_profile_name(name)
    store = load_profiles_store()
    meta = store["profiles"].get(valid)
    if meta is None:
        return None
    return _entry_from_store(valid, meta, store.get("active"))


def get_active_profile() -> ProfileEntry | None:
    """Return the active profile from profiles.json if set and valid, else None."""
    store = load_profiles_store()
    active = store.get("active")
    if not active:
        return None
    meta = store["profiles"].get(active)
    if meta is None:
        return None
    return _entry_from_store(active, meta, active)


@contextlib.contextmanager
def _store_lock() -> Iterator[None]:
    """Serialize registry mutations using a stable lock file (released on close)."""
    path = profiles_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def save_profile(
    name: str,
    *,
    host: str = DEFAULT_GITHUB_HOST,
    login: str = "",
    set_active: bool | None = None,
) -> ProfileEntry:
    """Create or update a profile in profiles.json and initialize its 0700 state directory.

    When *set_active* is True, marks *name* as active. When *set_active* is None,
    marks *name* as active automatically if no active profile currently exists.
    """
    from agentopt.auth import normalize_github_host

    valid = validate_profile_name(name)
    normalized_host = normalize_github_host(host)
    with _store_lock():
        sdir = profile_state_dir(valid, create=True)
        store = load_profiles_store()
        existing = store["profiles"].get(valid)
        created_at = float(existing["created_at"]) if existing and existing.get("created_at") else round(time.time(), 3)
        saved_login = str(login) if login else str((existing or {}).get("login") or "")
        store["profiles"][valid] = {
            "host": normalized_host,
            "login": saved_login,
            "created_at": created_at,
        }
        if set_active is True or (set_active is None and not store.get("active")):
            store["active"] = valid
        elif set_active is False and store.get("active") == valid:
            store["active"] = None
        save_profiles_store(store)
        return ProfileEntry(
            name=valid,
            host=normalized_host,
            login=saved_login,
            created_at=created_at,
            state_dir=sdir,
            active=(store.get("active") == valid),
        )


def use_profile(name: str) -> ProfileEntry:
    """Switch the active default profile in profiles.json to *name*."""
    valid = validate_profile_name(name)
    with _store_lock():
        store = load_profiles_store()
        if valid not in store["profiles"]:
            raise ProfileNotFoundError(f"Profile {valid!r} not found. Run 'agentopt accounts list' to see saved profiles.")
        store["active"] = valid
        save_profiles_store(store)
        profile_state_dir(valid, create=True)
        return _entry_from_store(valid, store["profiles"][valid], valid)


def remove_profile(name: str, *, purge: bool = False) -> ProfileEntry:
    """Remove *name* from profiles.json (and delete its state dir when *purge* is True)."""
    valid = validate_profile_name(name)
    with _store_lock():
        store = load_profiles_store()
        meta = store["profiles"].get(valid)
        if meta is None:
            raise ProfileNotFoundError(f"Profile {valid!r} not found.")
        entry = _entry_from_store(valid, meta, store.get("active"))
        del store["profiles"][valid]
        if store.get("active") == valid:
            store["active"] = None
        save_profiles_store(store)
        if purge:
            pdir = profile_dir(valid)
            if pdir.exists():
                shutil.rmtree(pdir)
        return entry


def resolve_effective_profile(
    override: str | Path | None = None,
    profile: str | None = None,
) -> ProfileEntry | None:
    """Return the effective ProfileEntry under the standard resolution precedence, or None."""
    if override is not None:
        return None
    if profile:
        valid = validate_profile_name(profile)
        found = get_profile(valid)
        if found is not None:
            return found
        return ProfileEntry(
            name=valid,
            host=DEFAULT_GITHUB_HOST,
            login="",
            created_at=0.0,
            state_dir=profile_state_dir(valid, create=False),
            active=False,
        )
    if os.environ.get("AGENTOPT_COPILOT_HOME"):
        return None
    env_profile = os.environ.get(PROFILE_ENV)
    if env_profile:
        valid = validate_profile_name(env_profile)
        found = get_profile(valid)
        if found is not None:
            return found
        return ProfileEntry(
            name=valid,
            host=DEFAULT_GITHUB_HOST,
            login="",
            created_at=0.0,
            state_dir=profile_state_dir(valid, create=False),
            active=False,
        )
    return get_active_profile()
