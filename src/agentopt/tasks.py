"""Task suite schema and loader for evaluation and SkillOpt loops."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalTask:
    """One evaluable task in a benchmark or skill-optimization suite."""

    id: str
    prompt: str
    split: str = "dev"  # "train" | "dev" | "test"
    reference: str | None = None
    verifier: dict[str, Any] | None = None
    setup_cmd: str | None = None
    timeout_s: int | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> "EvalTask":
        tid = str(data.get("id") or f"task-{index + 1:03d}")
        prompt = str(data.get("prompt") or data.get("task") or "").strip()
        if not prompt:
            raise ValueError(f"Task {tid} is missing a 'prompt' field.")
        return cls(
            id=tid,
            prompt=prompt,
            split=str(data.get("split") or "dev"),
            reference=data.get("reference"),
            verifier=data.get("verifier"),
            setup_cmd=data.get("setup_cmd"),
            timeout_s=int(data["timeout_s"]) if data.get("timeout_s") is not None else None,
            tags=list(data.get("tags") or []),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "prompt": self.prompt,
            "split": self.split,
        }
        if self.reference is not None:
            out["reference"] = self.reference
        if self.verifier is not None:
            out["verifier"] = self.verifier
        if self.setup_cmd is not None:
            out["setup_cmd"] = self.setup_cmd
        if self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        if self.tags:
            out["tags"] = self.tags
        if self.metadata:
            out["metadata"] = self.metadata
        return out


def load_task_suite(path: Path, *, split: str | None = None) -> list[EvalTask]:
    """Load tasks from a JSONL file or a JSON file containing a list or {'tasks': [...]}."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw)
        items = parsed["tasks"] if isinstance(parsed, dict) and "tasks" in parsed else parsed
        if not isinstance(items, list):
            raise ValueError("JSON task suite must be a list or {'tasks': [...]}.")
        records = items
    else:
        for line in raw.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))

    tasks = [EvalTask.from_dict(rec, idx) for idx, rec in enumerate(records)]
    if split is not None:
        tasks = [t for t in tasks if t.split == split]
    return tasks
