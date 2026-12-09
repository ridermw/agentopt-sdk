"""Offline tests for the opt-in native multimodal view_media tool."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from copilot.tools import ToolBinaryResult, ToolInvocation, ToolResult

import shellcompat as sh

from agentopt.cli import _build_parser
from agentopt.config import RuntimeConfig
from agentopt.harness import AgentOptHarness
from agentopt.media import (
    DEFAULT_MAX_MEDIA_BYTES,
    MediaError,
    detect_image_mime,
    load_image,
    view_media_result,
    view_media_tool_schema,
)
from agentopt.permissions import PermissionPolicy

SAMPLES = {
    "png": (b"\x89PNG\r\n\x1a\n" + b"\x00" * 24, "image/png"),
    "jpg": (b"\xff\xd8\xff\xe0" + b"\x00" * 24, "image/jpeg"),
    "gif": (b"GIF89a" + b"\x00" * 24, "image/gif"),
    "webp": (b"RIFF\x18\x00\x00\x00WEBPVP8 " + b"\x00" * 16, "image/webp"),
}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))


@pytest.mark.parametrize("ext", sorted(SAMPLES))
def test_valid_images_return_native_binary_result(tmp_path: Path, ext: str) -> None:
    raw, mime = SAMPLES[ext]
    # Misleading extension: detection must use magic bytes, not the suffix.
    path = tmp_path / f"pic.{ext}.bin"
    path.write_bytes(raw)
    assert detect_image_mime(raw) == mime

    res = view_media_result({"path": path.name, "description": "a test image"}, workdir=tmp_path)
    assert isinstance(res, ToolResult)
    assert res.result_type == "success"
    assert mime in res.text_result_for_llm
    assert res.binary_results_for_llm is not None and len(res.binary_results_for_llm) == 1
    b = res.binary_results_for_llm[0]
    assert isinstance(b, ToolBinaryResult)
    assert b.type == "image"
    assert b.mime_type == mime
    assert b.description == "a test image"
    assert base64.b64decode(b.data) == raw


def test_missing_file_is_failure(tmp_path: Path) -> None:
    res = view_media_result({"path": "nope.png"}, workdir=tmp_path)
    assert res.result_type == "failure"
    assert "not found" in res.text_result_for_llm
    assert not res.binary_results_for_llm


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "big.png"
    path.write_bytes(SAMPLES["png"][0] + b"\x00" * 100)
    with pytest.raises(MediaError, match="limit"):
        load_image(path, max_bytes=64)
    res = view_media_result({"path": str(path)}, max_bytes=64)
    assert res.result_type == "failure" and "limit" in res.text_result_for_llm
    assert DEFAULT_MAX_MEDIA_BYTES == 4 * 1024 * 1024


def test_non_image_binary_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fake.png"
    path.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(range(64)))
    res = view_media_result({"path": str(path)})
    assert res.result_type == "failure"
    assert "not a supported image" in res.text_result_for_llm
    assert detect_image_mime(b"RIFF\x00\x00\x00\x00WAVE") is None


def test_invalid_args_are_failures(tmp_path: Path) -> None:
    assert view_media_result("x").result_type == "failure"
    assert view_media_result({"path": ""}).result_type == "failure"
    assert view_media_result({"path": str(tmp_path)}).result_type == "failure"  # directory


def test_schema_is_tiny() -> None:
    schema = view_media_tool_schema()
    assert schema["name"] == "view_media"
    assert set(schema["parameters"]["properties"]) == {"path", "description"}
    assert schema["parameters"]["required"] == ["path"]


class _Session:
    def __init__(self, params: dict[str, Any]) -> None:
        self.session_id = "s-1"
        self.params = params

    def on(self, fn: Any) -> Any:
        return lambda: None

    async def send_and_wait(self, prompt: str) -> Any:
        return None

    async def disconnect(self) -> None:
        pass


class _Client:
    def __init__(self) -> None:
        self.sessions: list[_Session] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def create_session(self, **params: Any) -> _Session:
        sess = _Session(params)
        self.sessions.append(sess)
        return sess

    async def delete_session(self, session_id: str) -> None:
        pass


async def _session_params(tmp_path: Path, **cfg_kwargs: Any) -> dict[str, Any]:
    client = _Client()
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto", **cfg_kwargs)
    async with AgentOptHarness(
        cfg,
        session_dir=tmp_path / "sess",
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: client,
    ) as harness:
        await harness.run("hi")
    return client.sessions[0].params


async def test_default_harness_is_strictly_one_tool(tmp_path: Path) -> None:
    assert RuntimeConfig().enable_view_media is False
    params = await _session_params(tmp_path)
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]
    assert [t.name for t in params["tools"]["definitions"]] == [sh.TOOL]


async def test_enable_view_media_adds_one_tool_and_handler_works(tmp_path: Path) -> None:
    params = await _session_params(tmp_path, enable_view_media=True)
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}", "custom:view_media"]
    tools = {t.name: t for t in params["tools"]["definitions"]}
    assert set(tools) == {sh.TOOL, "view_media"}

    raw = SAMPLES["png"][0]
    (tmp_path / "shot.png").write_bytes(raw)
    inv = ToolInvocation(session_id="s-1", tool_call_id="v1", tool_name="view_media", arguments={"path": "shot.png"})
    res = await tools["view_media"].handler(inv)
    assert res.result_type == "success"
    assert res.binary_results_for_llm[0].mime_type == "image/png"
    assert base64.b64decode(res.binary_results_for_llm[0].data) == raw


def test_cli_view_media_flags() -> None:
    parser = _build_parser()
    assert parser.parse_args([]).view_media is False
    assert parser.parse_args(["--view-media"]).view_media is True
    assert parser.parse_args(["eval", "--suite", "s.jsonl", "--view-media"]).view_media is True
    assert parser.parse_args(["--view-media", "eval", "--suite", "s.jsonl"]).view_media is True
    assert parser.parse_args(["eval", "--suite", "s.jsonl"]).view_media is False
