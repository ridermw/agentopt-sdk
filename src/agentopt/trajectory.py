"""Structured JSONL trajectory logger for offline inspection, EvalOpt, and SkillOpt."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentopt.config import ensure_private_dir


class TrajectoryLogger:
    """Appends structured events to log/journal.jsonl inside a session directory."""

    def __init__(self, session_dir: Path) -> None:
        self.path = session_dir / "log" / "journal.jsonl"
        ensure_private_dir(self.path.parent)

    def record(self, kind: str, **fields: Any) -> None:
        entry = {"ts": round(time.time(), 3), "kind": kind, **fields}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out
