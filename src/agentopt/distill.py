"""Resource2Skill-style distiller: turn local docs and source files into a SKILL.md.

Reads one or more local files or directories (bounded by a character budget, skipping
VCS/virtualenv/cache folders and binary files), asks a Copilot SDK text caller to distill
them under the SkillLens quality rubric, and normalizes the reply into a SKILL.md with
valid YAML frontmatter (``name`` and ``description``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agentopt.skillopt import SKILLLENS_META_SKILL
from agentopt.skills import parse_frontmatter


DEFAULT_MAX_TOTAL_CHARS = 120_000
DEFAULT_MAX_FILE_CHARS = 24_000
DEFAULT_MAX_FILES = 200

SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        ".idea",
        ".vscode",
    }
)

TEXT_SUFFIXES = frozenset(
    {
        ".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc",
        ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
        ".go", ".rs", ".java", ".kt", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift",
        ".sh", ".bash", ".zsh", ".ps1", ".sql",
        ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env.example",
        ".html", ".css", ".scss", ".xml",
    }
)
TEXT_FILENAMES = frozenset({"Makefile", "Dockerfile", "Justfile", "README", "LICENSE", "CHANGELOG"})

_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FENCE_RE = re.compile(r"\A\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*\Z", re.DOTALL)


class TextCaller(Protocol):
    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str: ...


@dataclass
class ResourceDoc:
    """One local resource included in the distillation context."""

    path: Path
    text: str
    truncated: bool = False


@dataclass
class DistillResult:
    name: str
    description: str
    markdown: str
    sources: list[Path] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    total_chars: int = 0
    out_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "sources": [str(p) for p in self.sources],
            "skipped": list(self.skipped),
            "total_chars": self.total_chars,
            "out_path": str(self.out_path) if self.out_path else None,
        }


# --------------------------------------------------------------------------- #
# Resource collection
# --------------------------------------------------------------------------- #

def is_text_candidate(path: Path) -> bool:
    if path.name in TEXT_FILENAMES:
        return True
    return path.suffix.lower() in TEXT_SUFFIXES


def _iter_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    out: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name in SKIP_DIRS or entry.name.endswith(".egg-info"):
                    continue
                subdirs.append(entry)
            elif entry.is_file() and is_text_candidate(entry):
                out.append(entry)
        stack.extend(reversed(subdirs))
    return out


def _read_text(path: Path, limit: int) -> tuple[str, bool] | None:
    try:
        with path.open("rb") as fh:
            raw = fh.read(limit * 4 + 1)
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None
    text = raw.decode("utf-8", errors="replace")
    truncated = len(text) > limit
    if not truncated and path.stat().st_size > len(raw):
        truncated = True
    return (text[:limit], truncated)


def collect_resources(
    paths: list[Path],
    *,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
    max_files: int = DEFAULT_MAX_FILES,
) -> tuple[list[ResourceDoc], list[str]]:
    """Read local resources within a bounded budget. Returns (docs, skipped_reasons)."""
    if max_total_chars <= 0 or max_file_chars <= 0:
        raise ValueError("max_total_chars and max_file_chars must be positive")
    docs: list[ResourceDoc] = []
    skipped: list[str] = []
    seen: set[Path] = set()
    budget = max_total_chars
    for raw in paths:
        root = raw.expanduser()
        if not root.exists():
            raise FileNotFoundError(f"Resource path not found: {root}")
        for f in _iter_files(root):
            resolved = f.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if len(docs) >= max_files:
                skipped.append(f"{f}: max file count ({max_files}) reached")
                continue
            if budget <= 0:
                skipped.append(f"{f}: total character budget exhausted")
                continue
            read = _read_text(f, min(max_file_chars, budget))
            if read is None:
                skipped.append(f"{f}: unreadable or binary")
                continue
            text, truncated = read
            if not text.strip():
                skipped.append(f"{f}: empty")
                continue
            docs.append(ResourceDoc(path=f, text=text, truncated=truncated))
            budget -= len(text)
    return docs, skipped


# --------------------------------------------------------------------------- #
# Prompting and normalization
# --------------------------------------------------------------------------- #

def normalize_skill_name(name: str) -> str:
    """Convert an arbitrary label into a kebab-case skill name."""
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        raise ValueError(f"Invalid skill name: {name!r}")
    return slug[:64].strip("-")


DISTILL_SYSTEM_PROMPT = f"""\
You are a skill distiller. You turn human-written resources (docs, READMEs, runbooks,
source code) into one compact, executable agent skill file (SKILL.md) that a coding
agent with only a bash tool can follow.

{SKILLLENS_META_SKILL}
Additional requirements:
- Ground every rule in the provided resources. Do not invent APIs, flags, or file paths.
- Prefer exact commands, file locations, formats, and verification steps over prose.
- Include a "Do not" section listing high-risk actions (destructive commands, secrets
  handling, irreversible operations) that the resources warn about or imply.
- Never copy credentials, tokens, internal hostnames, or personal data into the skill.
- Keep the whole skill under about 900 words.

Output format: reply with ONLY the SKILL.md content, starting with YAML frontmatter:
---
name: <skill-name>
description: <one sentence: what the skill does and when to use it>
---
followed by markdown sections: "# <Title>", "## When to use", "## Procedure",
"## Failure modes" (trigger -> cause -> fix), "## Do not", and "## Verify".
"""


def build_distill_prompt(name: str, docs: list[ResourceDoc], *, goal: str = "") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for distilling *docs* into skill *name*."""
    parts = [f"Skill name: {name}"]
    if goal.strip():
        parts.append(f"Target use / goal: {goal.strip()}")
    parts.append(f"Resources ({len(docs)} files):")
    for doc in docs:
        note = " (truncated)" if doc.truncated else ""
        parts.append(f"\n=== FILE: {doc.path.as_posix()}{note} ===\n{doc.text.rstrip()}\n=== END FILE ===")
    parts.append(f"\nWrite the SKILL.md now. Use exactly `name: {name}` in the frontmatter.")
    return DISTILL_SYSTEM_PROMPT, "\n".join(parts)


def _yaml_scalar(value: str) -> str:
    """Render a single-line YAML scalar, quoting when needed."""
    clean = " ".join(str(value).split())
    if clean and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,.()/_+'-]*", clean) and ": " not in clean:
        return clean
    return json.dumps(clean, ensure_ascii=False)


def strip_code_fence(raw: str) -> str:
    text = (raw or "").strip()
    match = _FENCE_RE.match(text)
    return match.group(1).strip() if match else text


def _first_prose_line(body: str) -> str:
    for line in body.splitlines():
        clean = line.strip().lstrip("#").strip()
        if clean and not clean.startswith(("-", "*", "`", "|")):
            return clean[:200]
    return ""


def finalize_skill_markdown(raw: str, name: str, *, fallback_description: str = "") -> tuple[str, str]:
    """Normalize a model reply into SKILL.md with valid frontmatter. Returns (markdown, description)."""
    text = strip_code_fence(raw)
    # Some models prepend chatter before the frontmatter; start from the first '---' line.
    idx = text.find("---\n")
    if idx > 0 and text[:idx].strip() and "\n---" in text[idx + 4 :]:
        text = text[idx:]
    meta, body = parse_frontmatter(text)
    body = body.strip()
    if not body:
        raise ValueError("Distilled skill has an empty body.")
    description = (meta.get("description") or "").strip() or fallback_description.strip() or _first_prose_line(body)
    if not description:
        description = f"Skill {name}"
    description = " ".join(description.split())[:400]
    lines = ["---", f"name: {name}", f"description: {_yaml_scalar(description)}"]
    for key, val in meta.items():
        if key in ("name", "description") or not val:
            continue
        lines.append(f"{key}: {_yaml_scalar(val)}")
    lines.append("---")
    markdown = "\n".join(lines) + "\n\n" + body + "\n"
    return markdown, description


def validate_skill_markdown(markdown: str) -> list[str]:
    """Return a list of problems with a SKILL.md (empty list means valid)."""
    problems: list[str] = []
    if not markdown.startswith("---\n"):
        problems.append("missing YAML frontmatter")
        return problems
    meta, body = parse_frontmatter(markdown)
    name = meta.get("name", "")
    if not name:
        problems.append("frontmatter missing 'name'")
    elif not _NAME_RE.match(name):
        problems.append(f"name {name!r} is not kebab-case")
    if not meta.get("description"):
        problems.append("frontmatter missing 'description'")
    if not body.strip():
        problems.append("empty skill body")
    return problems


def resolve_out_path(out: Path) -> Path:
    """--out may be a .md file path or a directory (SKILL.md is written inside it)."""
    return out if out.suffix.lower() == ".md" else out / "SKILL.md"


async def distill_skill(
    paths: list[Path],
    name: str,
    caller: TextCaller,
    *,
    goal: str = "",
    out: Path | None = None,
    model: str | None = None,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> DistillResult:
    """Collect resources, distill them via *caller*, validate, and optionally write SKILL.md."""
    skill_name = normalize_skill_name(name)
    docs, skipped = collect_resources(paths, max_total_chars=max_total_chars, max_file_chars=max_file_chars)
    if not docs:
        raise ValueError("No readable text resources found in the given paths.")
    system_prompt, user_prompt = build_distill_prompt(skill_name, docs, goal=goal)
    raw = await caller.complete(system_prompt, user_prompt, model=model)
    if not (raw or "").strip():
        raise RuntimeError("Distillation model returned an empty reply.")
    markdown, description = finalize_skill_markdown(raw, skill_name, fallback_description=goal)
    problems = validate_skill_markdown(markdown)
    if problems:
        raise ValueError(f"Distilled skill is invalid: {'; '.join(problems)}")

    out_path: Path | None = None
    if out is not None:
        out_path = resolve_out_path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")

    return DistillResult(
        name=skill_name,
        description=description,
        markdown=markdown,
        sources=[d.path for d in docs],
        skipped=skipped,
        total_chars=sum(len(d.text) for d in docs),
        out_path=out_path,
    )
