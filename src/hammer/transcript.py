"""Editable transcript.json store and conversion to Copilot SDK history events."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_ARCHIVE_NAME_RE = re.compile(r"^transcript-edit-(\d+)\.json$")


IMAGE_PART_DOC = '{"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json_atomic(path: Path, data: Any) -> bytes:
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return raw


@dataclass
class EditCheck:
    edited: bool
    valid: bool
    items_before: int
    items_after: int
    tail_kept: int = 0
    error: str = ""
    archive_path: Path | None = None


class TranscriptError(ValueError):
    """Raised when a transcript cannot be converted to valid SDK history events."""


def _extract_content_and_attachments(index: int, content: Any) -> tuple[str, list[dict[str, Any]]]:
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise TranscriptError(f"Item {index} content must be a string or list of parts.")
    text_parts: list[str] = []
    attachments: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            raise TranscriptError(f"Item {index} has a non-object content part.")
        ptype = part.get("type")
        if ptype in ("text", "input_text", "output_text"):
            text_parts.append(str(part.get("text") or ""))
        elif ptype in ("image_url", "input_image"):
            raw_url = part.get("image_url")
            url = raw_url.get("url", "") if isinstance(raw_url, dict) else str(raw_url or "")
            if not url.startswith("data:") or ";base64," not in url:
                raise TranscriptError(
                    "Copilot image inputs must be inline data URLs (data:<mime>;base64,...)."
                )
            head, b64 = url.split(";base64,", 1)
            attachments.append({"type": "blob", "mimeType": head[5:], "data": b64, "displayName": "image"})
        else:
            raise TranscriptError(f"Unsupported content part type: {ptype!r}")
    return "".join(text_parts), attachments


def _parse_tool_calls(index: int, raw_calls: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for call in raw_calls or []:
        if not isinstance(call, dict):
            raise TranscriptError(f"Item {index} has an invalid tool_call entry.")
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError as exc:
                raise TranscriptError(f"Item {index} tool_call arguments are invalid JSON: {exc}") from exc
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        calls.append({"toolCallId": str(call["id"]), "name": str(fn["name"]), "arguments": parsed_args})
    return calls


def _assistant_events(index: int, content_str: str, raw_calls: Any) -> list[dict[str, Any]]:
    calls = _parse_tool_calls(index, raw_calls)
    events: list[dict[str, Any]] = [
        {
            "type": "assistant.message",
            "data": {"messageId": f"hammer-{index}", "content": content_str, "toolRequests": calls},
        }
    ]
    for call in calls:
        events.append(
            {
                "type": "tool.execution_start",
                "data": {"toolCallId": call["toolCallId"], "toolName": call["name"], "arguments": call["arguments"]},
            }
        )
    return events


def count_inline_images(items: list[dict[str, Any]]) -> int:
    """Count inline image_url/input_image parts across transcript *items*."""
    total = 0
    for item in items:
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                total += 1
    return total


def prune_inline_images(items: list[dict[str, Any]], max_inline_images: int) -> tuple[list[dict[str, Any]], int]:
    """Keep only the newest *max_inline_images* inline image parts; replace older ones with text notes.

    Does not mutate *items*. Older image blobs stay recoverable from disk or pre-edit archives.
    ``max_inline_images=0`` prunes all inline image parts.
    """
    if max_inline_images < 0:
        raise ValueError("max_inline_images must be >= 0")
    positions: list[tuple[int, int]] = []
    for item_idx, item in enumerate(items):
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image"):
                positions.append((item_idx, part_idx))

    drop_count = len(positions) - max_inline_images
    if drop_count <= 0:
        return list(items), 0

    to_drop = set(positions[:drop_count])
    pruned: list[dict[str, Any]] = []
    for item_idx, item in enumerate(items):
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list) or not any(item_idx == i for i, _ in to_drop):
            pruned.append(item)
            continue
        new_parts: list[Any] = []
        for part_idx, part in enumerate(content):
            if (item_idx, part_idx) in to_drop:
                new_parts.append(
                    {
                        "type": "text",
                        "text": "[older inline image pruned to stay within max_inline_images; original remains on disk]",
                    }
                )
            else:
                new_parts.append(part)
        pruned.append({**item, "content": new_parts})
    return pruned, drop_count


def items_to_sdk_events(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert editable Chat-Completions-shaped transcript items to SDK import_conversation events."""
    events: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TranscriptError(f"Item {index} must be a JSON object.")
        role = item.get("role")
        content_str, attachments = _extract_content_and_attachments(index, item.get("content"))

        if role == "user":
            events.append({"type": "user.message", "data": {"content": content_str, "attachments": attachments}})
        elif role == "assistant":
            events.extend(_assistant_events(index, content_str, item.get("tool_calls")))
        elif role == "tool":
            tool_call_id = item.get("tool_call_id")
            if not tool_call_id:
                raise TranscriptError(f"Item {index} with role='tool' is missing tool_call_id.")
            events.append(
                {
                    "type": "tool.execution_complete",
                    "data": {
                        "toolCallId": str(tool_call_id),
                        "success": bool(item.get("success", True)),
                        "result": {"content": content_str},
                    },
                }
            )
        else:
            raise TranscriptError(f"Unsupported transcript role {role!r}; expected user, assistant, or tool.")
    return events


class TranscriptStore:
    """Maintains transcript.json on disk, detects model edits, and supports rollback."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir
        self.path = session_dir / "transcript.json"
        self.last_good_path = session_dir / ".state" / "transcript.last_good.json"
        self.items: list[dict[str, Any]] = []
        self.saved_sha: str = ""
        self.saved_len: int = 0
        self.edited_pending: bool = False

    def load_existing(self) -> bool:
        """Load transcript.json from disk if present. Returns True if loaded."""
        if not self.path.exists():
            return False
        raw = self.path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        items = data["items"] if isinstance(data, dict) and "items" in data else data
        if not isinstance(items, list):
            raise TranscriptError("transcript.json must contain a list or {'items': [...]}")
        self.items = items
        self.saved_sha = sha256_bytes(raw)
        self.saved_len = len(self.items)
        return True

    def save(self, *, mark_good: bool = True) -> None:
        """Write current items to transcript.json and optionally snapshot last_good."""
        raw = write_json_atomic(self.path, {"items": self.items})
        self.saved_sha = sha256_bytes(raw)
        self.saved_len = len(self.items)
        if mark_good and not self.edited_pending:
            self.last_good_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.path, self.last_good_path)

    def append_user(self, content: str) -> None:
        self.items.append({"role": "user", "content": content})

    def append_assistant(self, content: str, tool_calls: list[dict[str, Any]] | None = None) -> None:
        entry: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            entry["tool_calls"] = tool_calls
        self.items.append(entry)

    def append_tool_result(self, tool_call_id: str, content: str, *, success: bool = True) -> None:
        self.items.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
                "success": success,
            }
        )

    def close_dangling_tool_calls(self, content: str) -> int:
        """Append a failed tool result for every assistant tool call that has no result yet.

        Used after a user interrupt so the transcript stays a valid tool-call sequence.
        Returns the number of synthetic results appended.
        """
        answered = {str(it.get("tool_call_id")) for it in self.items if it.get("role") == "tool"}
        added = 0
        for idx in range(len(self.items) - 1, -1, -1):
            item = self.items[idx]
            if item.get("role") == "user":
                break
            if item.get("role") != "assistant":
                continue
            for call in item.get("tool_calls") or []:
                cid = str(call.get("id") or "")
                if cid and cid not in answered:
                    self.append_tool_result(cid, content, success=False)
                    answered.add(cid)
                    added += 1
        return added

    def _archive_pre_edit_snapshot(self, before_items: list[dict[str, Any]]) -> Path:
        """Archive the pre-edit transcript under log/outputs/ so pruned facts stay re-observable."""
        outputs_dir = self.session_dir / "log" / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        highest = 0
        for entry in outputs_dir.iterdir():
            match = _ARCHIVE_NAME_RE.match(entry.name)
            if match:
                highest = max(highest, int(match.group(1)))
        archive = outputs_dir / f"transcript-edit-{highest + 1:03d}.json"
        write_json_atomic(archive, {"items": before_items})
        return archive

    def detect_and_adopt_edit(self) -> EditCheck:
        """Check if transcript.json changed on disk; adopt valid edits while keeping in-turn tail."""
        if not self.path.exists():
            return EditCheck(edited=False, valid=True, items_before=len(self.items), items_after=len(self.items))
        raw = self.path.read_bytes()
        current_sha = sha256_bytes(raw)
        if current_sha == self.saved_sha:
            return EditCheck(edited=False, valid=True, items_before=len(self.items), items_after=len(self.items))

        before_items = list(self.items[: self.saved_len])
        tail = self.items[self.saved_len :]
        before_count = self.saved_len
        try:
            data = json.loads(raw.decode("utf-8-sig"))
            edited_items = data["items"] if isinstance(data, dict) and "items" in data else data
            if not isinstance(edited_items, list) or not all(isinstance(i, dict) for i in edited_items):
                raise TranscriptError('expected {"items": [{...}, ...]}')
            # Validate SDK conversion up front so broken edits are rejected before reloading the session.
            items_to_sdk_events(edited_items + tail)
        except Exception as exc:
            self.saved_sha = current_sha
            return EditCheck(
                edited=True,
                valid=False,
                items_before=before_count,
                items_after=before_count,
                tail_kept=len(tail),
                error=str(exc),
            )

        archive_path = self._archive_pre_edit_snapshot(before_items)
        self.items = edited_items + tail
        self.saved_sha = current_sha
        self.edited_pending = True
        return EditCheck(
            edited=True,
            valid=True,
            items_before=before_count,
            items_after=len(edited_items),
            tail_kept=len(tail),
            archive_path=archive_path,
        )

    def mark_edit_accepted(self) -> None:
        self.edited_pending = False
        self.save(mark_good=True)

    def rollback_last_good(self) -> bool:
        """Restore the last accepted transcript snapshot after an API rejection."""
        if not self.last_good_path.exists():
            return False
        data = json.loads(self.last_good_path.read_text(encoding="utf-8"))
        self.items = data["items"] if isinstance(data, dict) else data
        self.edited_pending = False
        self.save(mark_good=False)
        return True
