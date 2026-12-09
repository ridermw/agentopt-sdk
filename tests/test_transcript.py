"""Tests for editable transcript.json persistence, edit adoption, SDK conversion, and rollback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentopt.transcript import TranscriptError, TranscriptStore, items_to_sdk_events


def test_items_to_sdk_events_handles_text_tools_and_inline_images() -> None:
    items = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this image:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ],
        },
        {
            "role": "assistant",
            "content": "Running bash.",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "ls", "description": "List files"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "README.md", "success": True},
    ]
    events = items_to_sdk_events(items)
    assert [e["type"] for e in events] == [
        "user.message",
        "assistant.message",
        "tool.execution_start",
        "tool.execution_complete",
    ]
    assert events[0]["data"]["attachments"][0]["mimeType"] == "image/png"
    assert events[1]["data"]["toolRequests"][0]["toolCallId"] == "call-1"
    assert events[3]["data"]["result"]["content"] == "README.md"


def test_items_to_sdk_events_rejects_remote_image_url() -> None:
    with pytest.raises(TranscriptError, match="inline data URLs"):
        items_to_sdk_events(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]
        )


def test_transcript_detects_edit_preserves_tail_and_supports_rollback(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path)
    store.append_user("first task")
    store.append_assistant("working")
    store.save(mark_good=True)

    # Simulate an in-turn item appended after save, while bash edited transcript.json on disk.
    store.append_tool_result("call-9", "edited file")
    store.path.write_text(json.dumps({"items": [{"role": "user", "content": "pruned summary"}]}), encoding="utf-8")

    check = store.detect_and_adopt_edit()
    assert check.edited and check.valid
    assert check.items_before == 2
    assert check.items_after == 1
    assert check.tail_kept == 1
    assert len(store.items) == 2
    assert store.items[0]["content"] == "pruned summary"
    assert store.items[1]["tool_call_id"] == "call-9"
    assert store.edited_pending

    # Rollback restores the last accepted snapshot.
    assert store.rollback_last_good()
    assert len(store.items) == 2
    assert store.items[0]["content"] == "first task"
    assert not store.edited_pending


def test_transcript_rejects_invalid_json_edit_without_corrupting_memory(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path)
    store.append_user("hello")
    store.save(mark_good=True)

    store.path.write_text("{broken json", encoding="utf-8")
    check = store.detect_and_adopt_edit()
    assert check.edited and not check.valid
    assert store.items == [{"role": "user", "content": "hello"}]
