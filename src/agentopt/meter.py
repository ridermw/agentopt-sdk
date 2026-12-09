"""Per-turn resource meter for context size, tokens, cache hit rate, and elapsed time."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Meter:
    """Tracks cumulative usage and formats the one-line status meter shown to the model."""

    started_at: float = field(default_factory=time.monotonic)
    turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    last_context_tokens: int = 0
    max_prompt_tokens: int = 0
    last_model: str = ""
    transcript_edits: int = 0
    premium_cost: float = 0.0
    total_nano_aiu: float = 0.0
    transcript_items: int | None = None  # None until the harness reports transcript.json stats
    transcript_bytes: int = 0

    def record_usage(self, data: dict[str, Any]) -> None:
        """Update counters from a Copilot SDK assistant.usage event payload."""
        self.turns += 1
        inp = int(data.get("inputTokens") or 0)
        out = int(data.get("outputTokens") or 0)
        cache_read = int(data.get("cacheReadTokens") or 0)
        cache_write = int(data.get("cacheWriteTokens") or 0)
        max_prompt = int(data.get("maxPromptTokens") or 0)
        model = str(data.get("responseModel") or data.get("model") or "")

        self.premium_cost += float(data.get("cost") or 0)
        self.total_nano_aiu += float((data.get("copilotUsage") or {}).get("totalNanoAiu") or 0)
        self.input_tokens += inp
        self.output_tokens += out
        self.cache_read_tokens += cache_read
        self.cache_write_tokens += cache_write
        if inp > 0:
            self.last_context_tokens = inp
        if max_prompt > 0:
            self.max_prompt_tokens = max_prompt
        if model:
            self.last_model = model

    def update_transcript_stats(self, items: int, size_bytes: int) -> None:
        """Record transcript.json size so the meter shows when it is worth pruning."""
        self.transcript_items = max(0, int(items))
        self.transcript_bytes = max(0, int(size_bytes))

    @property
    def transcript_kb(self) -> float:
        return round(self.transcript_bytes / 1024, 1)

    @property
    def elapsed_s(self) -> float:
        return round(time.monotonic() - self.started_at, 1)

    @property
    def cache_hit_pct(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return round(100.0 * self.cache_read_tokens / self.input_tokens, 1)

    def format_line(self) -> str:
        """Format the concise one-line status meter appended after each turn."""
        if self.max_prompt_tokens > 0:
            pct = round(100.0 * self.last_context_tokens / self.max_prompt_tokens, 1)
            ctx = f"{self.last_context_tokens:,}/{self.max_prompt_tokens:,} ({pct}%)"
        else:
            ctx = f"{self.last_context_tokens:,}"

        parts = [
            f"turn {self.turns}",
            f"context {ctx} tok",
            f"total in={self.input_tokens:,} (cached {self.cache_hit_pct:.0f}%) out={self.output_tokens:,}",
            f"elapsed {self.elapsed_s:.1f}s",
        ]
        if self.transcript_items is not None:
            parts.append(f"transcript {self.transcript_items} items ({self.transcript_kb:.1f} KB)")
        if self.last_model:
            parts.append(f"model {self.last_model}")
        if self.premium_cost > 0:
            parts.append(f"cost={self.premium_cost:g}x")
        return "[meter] " + " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "premium_cost": self.premium_cost,
            "total_nano_aiu": self.total_nano_aiu,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "last_context_tokens": self.last_context_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "cache_hit_pct": self.cache_hit_pct,
            "elapsed_s": self.elapsed_s,
            "last_model": self.last_model,
            "transcript_edits": self.transcript_edits,
            "transcript_items": self.transcript_items,
            "transcript_kb": self.transcript_kb,
        }
