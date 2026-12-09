"""Local session harvesting, secret redaction, and staged skill adoption (sleep/adopt)."""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentopt.config import agentopt_home, sessions_root
from agentopt.tasks import EvalTask


_SECRET_PATTERNS = [
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\b(github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bsk-or-v1-[0-9a-f]{64}\b"),  # OpenRouter
    # OpenAI/Anthropic-style keys: sk-proj-..., sk-ant-..., sk-svcacct-..., sk-admin-..., or a legacy
    # sk-<20+ alphanumerics>. Ordinary hyphenated prose such as "sk-not-a-secret" is left alone.
    re.compile(
        r"\b(sk-(?:proj|ant|svcacct|admin)-[A-Za-z0-9_-]{20,}"
        r"|sk-[A-Za-z0-9]{20,}[A-Za-z0-9_-]*)"
    ),
    re.compile(r"\b(AIza[0-9A-Za-z_-]{30,})\b"),
    re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._~+/-]{20,}=*)"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?)([^\s'\"`]{12,})"),
]

_FEEDBACK_RE = re.compile(
    r"\b(wrong|incorrect|didn't work|did not work|fails|failed|fix that|instead|don't|do not|never)\b",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Defense-in-depth redaction for common token/API-key patterns before mining."""
    out = text or ""
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 2:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


@dataclass
class SessionDigest:
    """Compact, redacted summary of one local agentopt session."""

    session_id: str
    cwd: str
    intent: str
    follow_ups: list[str] = field(default_factory=list)
    feedback_signals: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    skills_used: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    final_reply: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "cwd": self.cwd,
            "intent": self.intent,
            "follow_ups": self.follow_ups,
            "feedback_signals": self.feedback_signals,
            "tools_used": self.tools_used,
            "skills_used": self.skills_used,
            "errors": self.errors,
            "final_reply": self.final_reply,
        }


def _find_session_dirs(root: Path, target_cwd: str | None) -> list[tuple[Path, dict[str, Any]]]:
    candidates: list[tuple[float, Path, dict[str, Any]]] = []
    for entry in root.iterdir():
        meta_path = entry / "session.json"
        if not entry.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if target_cwd is not None and str(meta.get("cwd") or "") != target_cwd:
            continue
        ts = float(meta.get("created_at") or entry.stat().st_mtime)
        candidates.append((ts, entry, meta))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(entry, meta) for _, entry, meta in candidates]


def _extract_item_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, list):
        raw = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    else:
        raw = str(content or "")
    return redact_secrets(raw).strip()


def _read_transcript_messages(transcript_path: Path) -> tuple[list[str], str]:
    if not transcript_path.exists():
        return [], ""
    try:
        tdata = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], ""
    items = tdata.get("items") if isinstance(tdata, dict) else tdata
    user_msgs: list[str] = []
    final_reply = ""
    for item in items or []:
        if not isinstance(item, dict):
            continue
        text = _extract_item_text(item)
        if not text or text.startswith("[harness]"):
            continue
        role = item.get("role")
        if role == "user":
            user_msgs.append(text)
        elif role == "assistant" and not item.get("tool_calls"):
            final_reply = text
    return user_msgs, final_reply


def _read_journal_summary(journal_path: Path) -> tuple[set[str], set[str], list[str]]:
    tools_used: set[str] = set()
    skills_used: set[str] = set()
    errors: list[str] = []
    if not journal_path.exists():
        return tools_used, skills_used, errors
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("kind")
        if kind == "tool_call" and ev.get("tool"):
            tools_used.add(str(ev["tool"]))
        elif kind == "run_complete":
            skills_used.update(str(sk) for sk in (ev.get("skills_read") or []))
        elif (kind in ("error", "tool_error") and ev.get("message")) or ev.get("error"):
            errors.append(redact_secrets(str(ev.get("message") or ev.get("error"))))
    return tools_used, skills_used, errors


def harvest_sessions(
    *,
    sessions_dir: Path | None = None,
    project: Path | None = None,
    max_sessions: int = 20,
) -> list[SessionDigest]:
    """Read local agentopt sessions (read-only) and return redacted SessionDigests."""
    root = sessions_dir or sessions_root()
    if not root.exists():
        return []

    target_cwd = str(project.resolve()) if project is not None else None
    digests: list[SessionDigest] = []
    for sdir, meta in _find_session_dirs(root, target_cwd)[:max_sessions]:
        user_msgs, final_reply = _read_transcript_messages(sdir / "transcript.json")
        if not user_msgs:
            continue
        tools_used, skills_used, errors = _read_journal_summary(sdir / "log" / "journal.jsonl")
        follow_ups = user_msgs[1:]
        feedback = [msg for msg in follow_ups if _FEEDBACK_RE.search(msg)]
        digests.append(
            SessionDigest(
                session_id=str(meta.get("id") or sdir.name),
                cwd=str(meta.get("cwd") or ""),
                intent=user_msgs[0][:1000],
                follow_ups=[m[:500] for m in follow_ups[:5]],
                feedback_signals=[m[:500] for m in feedback[:5]],
                tools_used=sorted(tools_used),
                skills_used=sorted(skills_used),
                errors=errors[:5],
                final_reply=final_reply[:1000],
            )
        )
    return digests


def digests_to_tasks(digests: list[SessionDigest]) -> list[EvalTask]:
    """Convert harvested SessionDigests into train/dev EvalTasks for sleep replay."""
    tasks: list[EvalTask] = []
    for idx, d in enumerate(digests):
        split = "dev" if idx % 3 == 2 else "train"
        prompt = d.intent
        if d.follow_ups:
            constraints = "\n".join(f"- {f}" for f in d.follow_ups[:3])
            prompt = f"{prompt}\n\nAdditional user constraints observed in session:\n{constraints}"
        tasks.append(
            EvalTask(
                id=f"harvest-{d.session_id}",
                prompt=prompt,
                split=split,
                metadata={
                    "source_session": d.session_id,
                    "feedback_signals": d.feedback_signals,
                    "errors": d.errors,
                    "skills_used": d.skills_used,
                },
            )
        )
    return tasks


def staged_root() -> Path:
    return agentopt_home() / "staged"


@dataclass
class StagedProposal:
    proposal_dir: Path
    target_skill_path: Path
    candidate_skill_path: Path
    summary_path: Path


def stage_skill_proposal(
    target_skill_path: Path,
    candidate_markdown: str,
    *,
    metadata: dict[str, Any],
    base_dir: Path | None = None,
) -> StagedProposal:
    """Write a proposed skill update to ~/.agentopt/staged/ without touching live files."""
    root = base_dir or staged_root()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    pdir = root / f"proposal-{stamp}"
    pdir.mkdir(parents=True, exist_ok=True)

    cand_path = pdir / "candidate_skill.md"
    cand_path.write_text(candidate_markdown, encoding="utf-8")

    summary_path = pdir / "proposal.json"
    payload = {
        "created_at": round(time.time(), 3),
        "target_skill_path": str(target_skill_path.resolve()),
        "candidate_skill_path": str(cand_path.resolve()),
        **metadata,
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return StagedProposal(
        proposal_dir=pdir,
        target_skill_path=target_skill_path.resolve(),
        candidate_skill_path=cand_path.resolve(),
        summary_path=summary_path.resolve(),
    )


def find_latest_staged_proposal(base_dir: Path | None = None) -> Path | None:
    root = base_dir or staged_root()
    if not root.exists():
        return None
    candidates = sorted(
        (p for p in root.iterdir() if p.is_dir() and (p / "proposal.json").exists()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def adopt_staged_proposal(proposal_dir: Path) -> tuple[Path, Path | None]:
    """Apply a staged proposal to its target SKILL.md, backing up any existing file."""
    meta = json.loads((proposal_dir / "proposal.json").read_text(encoding="utf-8"))
    target = Path(meta["target_skill_path"])
    candidate = Path(meta["candidate_skill_path"])
    if not candidate.exists():
        raise FileNotFoundError(f"Staged candidate skill not found: {candidate}")

    backup: Path | None = None
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup = target.with_suffix(target.suffix + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copyfile(target, backup)

    target.write_text(candidate.read_text(encoding="utf-8"), encoding="utf-8")
    meta["adopted_at"] = round(time.time(), 3)
    if backup is not None:
        meta["backup_path"] = str(backup)
    (proposal_dir / "proposal.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return target, backup
