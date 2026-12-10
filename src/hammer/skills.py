"""Skill catalog and Copilot SDK SkillProvider implementation.

Loads standard SKILL.md files (directory trees, Resource2Skill-style skill folders,
or single markdown files) as well as in-memory candidate skills for SkillOpt
optimization loops.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass(frozen=True)
class SkillEntry:
    """One skill artifact (SKILL.md content plus catalog metadata)."""

    name: str
    description: str
    markdown: str
    directory: Path | None = None
    source_path: Path | None = None
    version: str | None = None
    argument_hint: str | None = None
    disable_model_invocation: bool = False
    user_invocable: bool = True

    def to_descriptor(self) -> Any:
        from copilot import SkillProviderDescriptor

        return SkillProviderDescriptor(
            name=self.name,
            description=self.description,
            argument_hint=self.argument_hint,
            directory=str(self.directory.resolve()) if self.directory is not None else None,
            disable_model_invocation=self.disable_model_invocation,
            user_invocable=self.user_invocable,
        )


def parse_frontmatter(markdown: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML frontmatter (key: value lines) without external dependencies."""
    match = _FRONTMATTER_RE.match(markdown)
    if not match:
        return {}, markdown
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        meta[key.strip()] = val
    return meta, markdown[match.end() :]


def _as_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    low = val.strip().lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
        return False
    return default


def load_skill_file(path: Path) -> SkillEntry:
    """Load one SKILL.md (or standalone .md) file into a SkillEntry."""
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    default_name = path.parent.name if path.name.lower() == "skill.md" else path.stem
    name = meta.get("name") or default_name
    description = meta.get("description") or _first_nonempty_line(body) or f"Skill {name}"
    directory = path.parent if path.name.lower() == "skill.md" else None
    return SkillEntry(
        name=name,
        description=description,
        markdown=raw,
        directory=directory,
        source_path=path,
        version=meta.get("version"),
        argument_hint=meta.get("argument-hint") or meta.get("argument_hint"),
        disable_model_invocation=_as_bool(meta.get("disable-model-invocation"), False),
        user_invocable=_as_bool(meta.get("user-invocable"), True),
    )


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        clean = line.strip().lstrip("#").strip()
        if clean:
            return clean[:160]
    return ""


def discover_skills(paths: list[Path]) -> list[SkillEntry]:
    """Discover skills from directories (containing */SKILL.md or SKILL.md) or .md files."""
    found: dict[str, SkillEntry] = {}
    for raw_path in paths:
        p = raw_path.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Skill path not found: {p}")
        if p.is_file():
            entry = load_skill_file(p)
            found[entry.name] = entry
            continue
        direct = p / "SKILL.md"
        if direct.is_file():
            entry = load_skill_file(direct)
            found[entry.name] = entry
            continue
        for skill_md in sorted(p.rglob("SKILL.md")):
            entry = load_skill_file(skill_md)
            found[entry.name] = entry
        if not found:
            for md in sorted(p.glob("*.md")):
                if md.name.lower() == "readme.md":
                    continue
                entry = load_skill_file(md)
                found[entry.name] = entry
    return list(found.values())


@dataclass
class LocalSkillProvider:
    """Concurrency-safe Copilot SDK SkillProvider backed by local or in-memory skills.

    Tracks which skill names the runtime actually read so evaluators and SkillOpt
    can measure skill activation during trajectories.
    """

    skills: dict[str, SkillEntry] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _read_log: list[str] = field(default_factory=list, repr=False)

    @classmethod
    def from_paths(cls, paths: list[Path]) -> "LocalSkillProvider":
        entries = discover_skills(paths)
        return cls(skills={e.name: e for e in entries})

    @classmethod
    def from_entries(cls, entries: list[SkillEntry]) -> "LocalSkillProvider":
        return cls(skills={e.name: e for e in entries})

    def put(self, entry: SkillEntry) -> None:
        """Add or replace a skill in memory (used by SkillOpt rollouts)."""
        with self._lock:
            self.skills[entry.name] = entry

    def list_skills(self) -> list[Any]:
        with self._lock:
            entries = list(self.skills.values())
        return [e.to_descriptor() for e in entries]

    def read_skill(self, name: str) -> str | None:
        with self._lock:
            entry = self.skills.get(name)
            if entry is not None:
                self._read_log.append(name)
                return entry.markdown
            return None

    def skills_read(self) -> list[str]:
        """Return unique skill names read during this provider's lifetime, in order."""
        with self._lock:
            seen: set[str] = set()
            ordered: list[str] = []
            for name in self._read_log:
                if name not in seen:
                    seen.add(name)
                    ordered.append(name)
            return ordered

    def reset_read_log(self) -> None:
        with self._lock:
            self._read_log.clear()

    def format_catalog_prompt(self) -> str:
        """Compact skill catalog hint appended to the prompt when skills are attached."""
        with self._lock:
            visible = [e for e in self.skills.values() if not e.disable_model_invocation]
        if not visible:
            return ""
        lines = [
            "Available skills (load a skill with the `skill` tool when relevant to the task):"
        ]
        for e in visible:
            lines.append(f"- {e.name}: {e.description}")
        return "\n".join(lines)


SKILL_INSTALL_TARGETS = ("opencode", "copilot", "claude", "agents")


def bundled_skill_path() -> Path:
    """Path to the packaged hammer SKILL.md for OpenCode, Copilot CLI, and other agents."""
    return Path(__file__).resolve().parent / "skill" / "SKILL.md"


def _skill_target_dirs(home: Path) -> dict[str, tuple[Path, Path]]:
    """Map target name -> (detect_root, destination_SKILL_md_path)."""
    return {
        "opencode": (home / ".config" / "opencode", home / ".config" / "opencode" / "skills" / "hammer" / "SKILL.md"),
        "copilot": (home / ".copilot", home / ".copilot" / "skills" / "hammer" / "SKILL.md"),
        "claude": (home / ".claude", home / ".claude" / "skills" / "hammer" / "SKILL.md"),
        "agents": (home / ".agents", home / ".agents" / "skills" / "hammer" / "SKILL.md"),
    }


def _replace_file(src: Path, dest: Path) -> None:
    """Atomically replace *dest* with *src*, retrying transient WinError 5 on concurrent Windows writes."""
    for attempt in range(10):
        try:
            os.replace(src, dest)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 9:
                raise
            time.sleep(0.02 * (attempt + 1))


def install_bundled_skill(target: str = "auto", *, home: Path | None = None) -> list[Path]:
    """Install hammer's bundled SKILL.md into one or more local agent skill directories.

    Uses atomic file copies rather than symlinks so installations work on Windows without
    developer-mode symlink privileges and survive `uv tool install --reinstall`.
    """
    src = bundled_skill_path()
    if not src.is_file():
        raise FileNotFoundError(f"Bundled skill not found at {src}")

    base_home = (home or Path.home()).expanduser()
    targets = _skill_target_dirs(base_home)
    if target == "all":
        selected = [dest for _, dest in targets.values()]
    elif target == "auto":
        selected = [dest for root, dest in targets.values() if root.exists()]
        if not selected:
            selected = [targets["agents"][1]]
    elif target in targets:
        selected = [targets[target][1]]
    else:
        valid = ", ".join(("auto", *SKILL_INSTALL_TARGETS, "all"))
        raise ValueError(f"Unknown skill target {target!r}; expected one of: {valid}")

    payload = src.read_bytes()
    installed: list[Path] = []
    for dest in selected:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent, prefix=".SKILL-", suffix=".tmp", delete=False
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
            _replace_file(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        installed.append(dest)
    return installed
