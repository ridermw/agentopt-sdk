"""Tests for the per-turn resource meter."""

from __future__ import annotations

from agentopt.meter import Meter


def test_meter_accumulates_usage_and_formats_line() -> None:
    m = Meter(started_at=100.0)
    m.record_usage(
        {
            "inputTokens": 1000,
            "outputTokens": 200,
            "cacheReadTokens": 500,
            "cacheWriteTokens": 100,
            "maxPromptTokens": 200_000,
            "responseModel": "gpt-test",
        }
    )
    m.record_usage(
        {
            "inputTokens": 2000,
            "outputTokens": 300,
            "cacheReadTokens": 1000,
            "maxPromptTokens": 200_000,
            "responseModel": "gpt-test",
        }
    )

    assert m.turns == 2
    assert m.input_tokens == 3000
    assert m.output_tokens == 500
    assert m.cache_read_tokens == 1500
    assert m.cache_hit_pct == 50.0
    assert m.last_context_tokens == 2000

    line = m.format_line()
    assert line.startswith("[meter] turn 2")
    assert "2,000/200,000 (1.0%)" in line
    assert "cached 50%" in line
    assert "model gpt-test" in line
