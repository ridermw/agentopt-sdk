"""Configuration and session directory layout for hammer."""

from __future__ import annotations

import contextlib
import json
import math
import os
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hammer.sandbox import SANDBOX_CHOICES, default_sandbox


PRIVATE_DIR_MODE = 0o700


def _mkdir_private(path: Path) -> None:
    # Path.mkdir(parents=True) does not apply the supplied mode to missing parents.
    try:
        path.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    except FileNotFoundError:
        if path == path.parent:
            raise
        _mkdir_private(path.parent)
        path.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)


def ensure_private_dir(path: Path, *, create: bool = True) -> Path:
    """Restrict *path* to the current user (0700) on POSIX, creating it first when *create* is set.

    State directories hold auth tokens, transcripts, and tool output, so they should not be
    group- or world-readable. Windows relies on per-user profile ACLs, so chmod is skipped there.
    Failures (read-only or foreign-owned locations) are ignored rather than breaking callers.
    """
    with contextlib.suppress(OSError):
        if create:
            _mkdir_private(path)
        if os.name != "nt" and path.is_dir():
            os.chmod(path, PRIVATE_DIR_MODE)
    return path


def hammer_home() -> Path:
    """Root state directory (HAMMER_HOME or ~/.hammer); tightened to 0700 on POSIX when it exists."""
    env = os.environ.get("HAMMER_HOME")
    return ensure_private_dir(Path(env).expanduser() if env else Path.home() / ".hammer", create=False)


def _private_home_child(name: str) -> Path:
    home = hammer_home()
    if not home.exists():
        ensure_private_dir(home)
    return ensure_private_dir(home / name)


def copilot_state_dir(override: str | Path | None = None) -> Path:
    """State directory for the isolated Copilot SDK runtime (created private, 0700 on POSIX)."""
    if override is not None:
        return ensure_private_dir(Path(override).expanduser())
    env = os.environ.get("HAMMER_COPILOT_HOME")
    if env:
        return ensure_private_dir(Path(env).expanduser())
    return _private_home_child("copilot-sdk")


def sessions_root() -> Path:
    """Directory holding every session (created private, 0700 on POSIX)."""
    return _private_home_child("sessions")


def is_recognized_session_dir(path: Path) -> bool:
    """Return True when *path* already holds hammer session state markers."""
    return (
        (path / "session.json").is_file()
        or (path / "transcript.json").is_file()
        or (path / ".state").is_dir()
    )


def _assert_private_posix(path: Path, label: str) -> None:
    if os.name == "nt":
        return
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"Refusing to use non-private {label} {path} (mode {oct(mode)}). "
            "Create a private (0700) directory or fix permissions."
        )


def prepare_session_dir(session_dir: Path) -> Path:
    """Ensure *session_dir* and its ``.state`` dir are private (0700 on POSIX).

    - Non-existent paths are created privately from inception.
    - Existing recognized session directories (containing ``session.json``,
      ``transcript.json``, or ``.state``) are tightened to 0700.
    - Existing unrecognized directories that are group- or world-accessible on
      POSIX are rejected without modifying their permissions so shared caller
      directories are never silently chmod'd.
    - On POSIX, verifies both *session_dir* and ``.state`` are actually private
      after any creation or chmod attempt, rejecting foreign-owned or unwritable
      directories whose permissions could not be tightened.
    """
    path = Path(session_dir)
    if not path.exists():
        _mkdir_private(path)
        if os.name != "nt":
            os.chmod(path, PRIVATE_DIR_MODE)
    elif is_recognized_session_dir(path):
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(path, PRIVATE_DIR_MODE)
    else:
        _assert_private_posix(path, "directory")

    _assert_private_posix(path, "session directory")
    state_dir = path / ".state"
    if not state_dir.exists():
        _mkdir_private(state_dir)
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.chmod(state_dir, PRIVATE_DIR_MODE)
    _assert_private_posix(state_dir, "session state directory")
    return path


def make_session_dir(cwd: Path, session_id: str | None = None) -> Path:
    """Create and initialize a new private session directory under ~/.hammer/sessions/."""
    sid = session_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    root = ensure_private_dir(sessions_root() / sid)
    for sub in (root / "log", root / "log" / "outputs", root / ".state"):
        ensure_private_dir(sub)
    meta = {
        "id": sid,
        "cwd": str(cwd.resolve()),
        "created_at": round(time.time(), 3),
    }
    (root / "session.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return root


@dataclass
class SessionInfo:
    """Lightweight metadata for one stored session."""

    id: str
    path: Path
    cwd: str
    created_at: float
    items: int = 0
    preview: str = ""


def _session_preview(session_dir: Path) -> tuple[int, str]:
    path = session_dir / "transcript.json"
    if not path.exists():
        return 0, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, ""
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return 0, ""
    preview = ""
    for item in items:
        if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str):
            preview = " ".join(item["content"].split())[:80]
            break
    return len(items), preview


def list_sessions(cwd: Path | None = None, *, limit: int | None = None) -> list[SessionInfo]:
    """Return stored sessions (newest first), optionally filtered to those started in *cwd*."""
    root = sessions_root()
    if not root.exists():
        return []
    target = str(cwd.resolve()) if cwd is not None else None
    found: list[SessionInfo] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / "session.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if target is not None and meta.get("cwd") != target:
            continue
        found.append(
            SessionInfo(
                id=str(meta.get("id") or entry.name),
                path=entry,
                cwd=str(meta.get("cwd") or ""),
                created_at=float(meta.get("created_at") or entry.stat().st_mtime),
            )
        )
    found.sort(key=lambda info: info.created_at, reverse=True)
    if limit is not None:
        found = found[:limit]
    for info in found:
        info.items, info.preview = _session_preview(info.path)
    return found


def find_latest_session(cwd: Path) -> Path | None:
    """Return the most recent session directory whose cwd matches *cwd*."""
    matches = list_sessions(cwd, limit=1)
    return matches[0].path if matches else None


def resolve_session_dir(session_id: str) -> Path:
    """Locate an existing session by full ID, prefix, or path."""
    direct = Path(session_id).expanduser()
    if direct.is_dir() and (direct / "session.json").exists():
        return direct
    root = sessions_root()
    exact = root / session_id
    if exact.is_dir():
        return exact
    if root.exists():
        candidates = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(session_id))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            names = ", ".join(p.name for p in candidates[:5])
            raise ValueError(f"Ambiguous session prefix {session_id!r}: matches {names}")
    raise FileNotFoundError(f"Session not found: {session_id}")


def default_account() -> str | None:
    return os.environ.get("HAMMER_ACCOUNT") or None


def default_permissions(fallback: str = "interactive") -> str:
    """Default permission mode from HAMMER_PERMISSIONS (interactive|auto|deny), or *fallback*."""
    value = (os.environ.get("HAMMER_PERMISSIONS") or "").strip().lower()
    if value in ("interactive", "auto", "deny"):
        return value
    return fallback


def _env_nonneg_float(name: str, fallback: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return fallback
    try:
        val = float(raw)
    except ValueError:
        return fallback
    return val if math.isfinite(val) and val >= 0 else fallback


def default_turn_timeout(fallback: float = 3600.0) -> float:
    """Default per-prompt turn timeout in seconds from HAMMER_TURN_TIMEOUT (0 = unlimited)."""
    return _env_nonneg_float("HAMMER_TURN_TIMEOUT", fallback)


def default_heartbeat_interval(fallback: float = 30.0) -> float:
    """Default tool execution heartbeat interval in seconds from HAMMER_HEARTBEAT (0 = off)."""
    return _env_nonneg_float("HAMMER_HEARTBEAT", fallback)


def default_max_inline_images() -> int | None:
    """Default inline image cap from HAMMER_MAX_INLINE_IMAGES (positive int, or None = unlimited)."""
    raw = (os.environ.get("HAMMER_MAX_INLINE_IMAGES") or "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= 1 else None


@dataclass
class RuntimeConfig:
    """Settings for a Freehand-on-Copilot-SDK run."""

    model: str = field(default_factory=lambda: os.environ.get("HAMMER_MODEL", "auto"))
    workdir: Path = field(default_factory=Path.cwd)
    bash_timeout_s: int = 120
    turn_timeout_s: float = field(default_factory=default_turn_timeout)
    heartbeat_interval_s: float = field(default_factory=default_heartbeat_interval)
    tool_output_max_chars: int = 40_000
    permission_mode: str = "interactive"
    reasoning_effort: str | None = None
    copilot_home: Path | None = None
    max_reloads: int = 100
    fetch_managed_settings: bool = True
    mcp_servers: dict[str, Any] | None = None
    # How configured MCP servers reach the model: "cli" (default) keeps the single shell tool and
    # points the model at the `hammer mcp` shell bridge; "native" passes servers to the SDK session.
    mcp_mode: str = "cli"
    mcp_config_path: Path | None = None  # config file the `hammer mcp` bridge should read in cli mode
    enable_view_media: bool = False  # opt-in second tool: native image viewer (view_media)
    max_inline_images: int | None = field(default_factory=default_max_inline_images)
    # Shell behind the single tool: auto (PowerShell on Windows, bash elsewhere) | bash | pwsh | powershell.
    shell: str = field(default_factory=lambda: os.environ.get("HAMMER_SHELL") or "auto")
    # Tier 1 native OS sandbox for child shell commands (default: off; os = Seatbelt/bwrap, fail-closed).
    sandbox: str = field(default_factory=default_sandbox)
    sandbox_no_network: bool = False
    sandbox_allow: tuple[str, ...] = ()
    # Optional per-prompt budgets for headless workers: stop cleanly once this many model turns
    # (LLM calls) or input+output tokens have been used. None means unlimited.
    max_turns: int | None = None
    max_tokens: int | None = None
    account: str | None = field(default_factory=default_account)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "account": self.account,
            "workdir": str(self.workdir.resolve()),
            "bash_timeout_s": self.bash_timeout_s,
            "tool_output_max_chars": self.tool_output_max_chars,
            "permission_mode": self.permission_mode,
            "reasoning_effort": self.reasoning_effort,
            "fetch_managed_settings": self.fetch_managed_settings,
            "mcp_servers": sorted(self.mcp_servers) if self.mcp_servers else [],
            "mcp_mode": self.mcp_mode,
            "enable_view_media": self.enable_view_media,
            "shell": self.shell,
            "sandbox": self.sandbox,
            "sandbox_no_network": self.sandbox_no_network,
            "sandbox_allow": list(self.sandbox_allow),
            "max_turns": self.max_turns,
            "max_tokens": self.max_tokens,
        }


def normalize_mcp_servers(data: Any) -> dict[str, Any]:
    """Normalize an MCP config into the Copilot SDK ``mcp.servers`` mapping.

    Accepts either ``{"mcpServers": {...}}`` (the common client config layout),
    ``{"servers": {...}}``, or a direct ``{name: server_config}`` mapping. Every
    server must be a JSON object; a missing ``tools`` allowlist defaults to
    ``["*"]`` (all tools of that server), since the SDK treats ``[]`` as none.
    """
    if not isinstance(data, dict):
        raise ValueError("MCP config must be a JSON object.")
    if isinstance(data.get("mcpServers"), dict):
        data = data["mcpServers"]
    elif isinstance(data.get("servers"), dict) and all(isinstance(v, dict) for v in data["servers"].values()):
        data = data["servers"]
    servers: dict[str, Any] = {}
    for name, cfg in data.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"MCP server {name!r} must be a JSON object.")
        if not cfg.get("command") and not cfg.get("url"):
            raise ValueError(f"MCP server {name!r} needs a 'command' (stdio) or 'url' (http/sse).")
        entry = dict(cfg)
        if "tools" not in entry:
            entry["tools"] = ["*"]
        servers[str(name)] = entry
    return servers


def load_mcp_config(path: Path) -> dict[str, Any]:
    """Load and normalize an MCP server config JSON file (see normalize_mcp_servers)."""
    return normalize_mcp_servers(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))


MCP_CONFIG_ENV = "HAMMER_MCP_CONFIG"
MCP_MODES = ("cli", "native")


def default_mcp_config_path() -> Path:
    """Default MCP config location: <HAMMER_HOME or ~/.hammer>/mcp.json."""
    return hammer_home() / "mcp.json"


def discover_mcp_config_path(explicit: str | Path | None = None) -> Path | None:
    """Resolve the MCP config file: *explicit*, then $HAMMER_MCP_CONFIG, then the default if it exists."""
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get(MCP_CONFIG_ENV)
    if env:
        return Path(env).expanduser()
    default = default_mcp_config_path()
    return default if default.is_file() else None


def load_mcp_servers(path: str | Path | None = None) -> dict[str, Any]:
    """Load normalized MCP servers from *path* or the discovered config; ``{}`` when none is configured."""
    resolved = discover_mcp_config_path(path)
    if resolved is None:
        return {}
    if not resolved.is_file():
        raise FileNotFoundError(f"MCP config not found: {resolved}")
    return load_mcp_config(resolved)
