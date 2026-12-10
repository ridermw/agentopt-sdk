"""Opt-in native multimodal image viewer for the Copilot SDK (``view_media`` tool).

Disabled by default so the harness stays a strict 1-tool (bash) Freehand loop. When
``RuntimeConfig.enable_view_media`` is set, the harness registers one extra tool that
returns the image as a ``copilot.tools.ToolBinaryResult`` (base64 ``data``, ``mime_type``,
``type="image"``, ``description``) so the model sees it natively on its next turn.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_MEDIA_BYTES = 4 * 1024 * 1024  # 4 MiB

SUPPORTED_MIME_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")


class MediaError(ValueError):
    """Raised when a file cannot be returned as an image."""


def detect_image_mime(head: bytes) -> str | None:
    """Detect PNG, JPEG, GIF, or WebP from magic bytes (extension is ignored)."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


@dataclass
class LoadedMedia:
    path: Path
    mime_type: str
    size_bytes: int
    data_b64: str


def load_image(path: str | Path, *, workdir: Path | None = None, max_bytes: int = DEFAULT_MAX_MEDIA_BYTES) -> LoadedMedia:
    """Read, validate, and base64-encode an image. Relative paths resolve against *workdir*."""
    p = Path(path).expanduser()
    if not p.is_absolute() and workdir is not None:
        p = workdir / p
    if not p.exists():
        raise MediaError(f"file not found: {p}")
    if not p.is_file():
        raise MediaError(f"not a regular file: {p}")
    size = p.stat().st_size
    if size > max_bytes:
        raise MediaError(f"file is {size:,} bytes, over the {max_bytes:,} byte limit: {p}")
    raw = p.read_bytes()
    mime = detect_image_mime(raw[:16])
    if mime is None:
        raise MediaError(f"not a supported image (PNG, JPEG, GIF, WebP): {p}")
    return LoadedMedia(path=p, mime_type=mime, size_bytes=len(raw), data_b64=base64.b64encode(raw).decode("ascii"))


def images_to_blob_attachments(
    paths: Iterable[str | Path],
    *,
    workdir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load image files into Copilot SDK BlobAttachment dicts plus content-hashed descriptors."""
    attachments: list[dict[str, Any]] = []
    descriptors: list[dict[str, Any]] = []
    for raw_path in paths:
        media = load_image(raw_path, workdir=workdir, max_bytes=max_bytes)
        attachments.append(
            {
                "type": "blob",
                "data": media.data_b64,
                "mimeType": media.mime_type,
                "displayName": media.path.name,
            }
        )
        descriptors.append(
            {
                "name": media.path.name,
                "path": str(media.path),
                "mime_type": media.mime_type,
                "sha256": hashlib.sha256(media.data_b64.encode("ascii")).hexdigest()[:16],
            }
        )
    return attachments, descriptors


def view_media_tool_schema() -> dict[str, Any]:
    return {
        "name": "view_media",
        "description": "Show an image file (PNG, JPEG, GIF, WebP; max 4 MiB) to yourself so you can see it.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Image path (absolute or relative to the working directory)."},
                "description": {"type": "string", "description": "Optional short note on what to look for."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    }


def view_media_result(
    args: Any,
    *,
    workdir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> Any:
    """Validate tool args and return a ``ToolResult`` carrying one ``ToolBinaryResult`` image."""
    from copilot.tools import ToolBinaryResult, ToolResult

    def _fail(msg: str) -> Any:
        return ToolResult(text_result_for_llm=f"view_media: {msg}", result_type="failure", error=msg,
                          skip_large_output_processing=True)

    if not isinstance(args, dict):
        return _fail("arguments must be a JSON object")
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        return _fail("missing or invalid argument 'path'")
    description = str(args.get("description") or "").strip()
    try:
        media = load_image(path.strip(), workdir=workdir, max_bytes=max_bytes)
    except MediaError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"could not read {path}: {exc}")
    text = f"[image {media.mime_type} {media.size_bytes:,} bytes from {media.path}]"
    return ToolResult(
        text_result_for_llm=text,
        result_type="success",
        binary_results_for_llm=[
            ToolBinaryResult(
                data=media.data_b64,
                mime_type=media.mime_type,
                type="image",
                description=description or media.path.name,
            )
        ],
        skip_large_output_processing=True,
    )
