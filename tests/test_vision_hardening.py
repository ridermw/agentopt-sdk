"""Tests for v0.5.1 vision loop hardening: bounded inline images and multimodal judge attachments."""

from __future__ import annotations

import asyncio
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from copilot.tools import ToolInvocation

from hammer import cli
from hammer.config import RuntimeConfig, default_max_inline_images
from hammer.eval_runner import run_eval_suite
from hammer.evaluators import CopilotJudge, CopilotSdkTextCaller, EvaluatorSpec, ObservationField, ScoringRule
from hammer.harness import HammerHarness
from hammer.media import images_to_blob_attachments
from hammer.tasks import EvalTask
from hammer.transcript import items_to_sdk_events, prune_inline_images
from test_harness import FakeClient


def _write_png(path: Path, rgb: tuple[int, int, int]) -> Path:
    r, g, b = rgb
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes([r, g, b]) * 4 for _ in range(4))
    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def test_prune_inline_images_keeps_newest_and_does_not_mutate():
    items = [
        {"role": "user", "content": [{"type": "text", "text": "s1"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
        {"role": "assistant", "content": "ok 1"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}]},
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,CCC"}]},
    ]
    pruned, dropped = prune_inline_images(items, 2)
    assert dropped == 1
    # Original input is untouched.
    assert items[0]["content"][1]["type"] == "image_url"
    assert pruned[0]["content"][1]["type"] == "text"
    assert "pruned" in pruned[0]["content"][1]["text"]
    assert pruned[2]["content"][0]["type"] == "image_url"
    assert pruned[3]["content"][0]["type"] == "input_image"

    # Valid SDK events with exactly 2 blob attachments remaining.
    events = items_to_sdk_events(pruned)
    blob_count = sum(len(e["data"].get("attachments") or []) for e in events if e["type"] == "user.message")
    assert blob_count == 2

    unchanged, dropped2 = prune_inline_images(items, 5)
    assert dropped2 == 0 and len(unchanged) == len(items)

    with pytest.raises(ValueError):
        prune_inline_images(items, 0)


async def test_view_media_prunes_older_inline_images_on_reload(tmp_path: Path):
    shots = [
        _write_png(tmp_path / "shot1.png", (255, 0, 0)),
        _write_png(tmp_path / "shot2.png", (0, 255, 0)),
        _write_png(tmp_path / "shot3.png", (0, 0, 255)),
    ]
    sent_attachments: list[list[dict[str, Any]] | None] = []

    class MediaClient(FakeClient):
        async def create_session(self, **params: Any) -> Any:
            session = await super().create_session(**params)
            tools = {t.name: t for t in params["tools"]["definitions"]}

            async def custom_send(prompt: str, *, attachments: list[dict[str, Any]] | None = None, **kwargs: Any) -> Any:
                session.prompts_received.append(prompt)
                sent_attachments.append(attachments)
                while session._script and not session.aborted:
                    step = session._script.pop(0)
                    session._emit("assistant.turn_start", {})
                    if "view" in step:
                        cid = step["call_id"]
                        args = {"path": str(step["view"])}
                        session._emit(
                            "assistant.message",
                            {"content": "", "toolRequests": [{"toolCallId": cid, "name": "view_media", "arguments": args}]},
                        )
                        inv = ToolInvocation(session_id=session.session_id, tool_call_id=cid, tool_name="view_media", arguments=args)
                        res = await tools["view_media"].handler(inv)
                        session._emit("tool.execution_complete", {"toolCallId": cid, "success": res.result_type == "success"})
                        await asyncio.sleep(0)
                        if session.aborted:
                            raise RuntimeError("Session aborted for image pruning reload")
                    else:
                        session._emit("assistant.message", {"content": step["reply"], "toolRequests": []})
                        return SimpleNamespace(data=SimpleNamespace(content=step["reply"]))
                return None

            session.send_and_wait = custom_send
            return session

    client = MediaClient(
        [
            [
                {"view": shots[0], "call_id": "v1"},
                {"view": shots[1], "call_id": "v2"},
                {"view": shots[2], "call_id": "v3"},
            ],
            [{"reply": "saw shot2 and shot3"}],
        ]
    )
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", enable_view_media=True, max_inline_images=2)
    async with HammerHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client) as harness:
        res = await harness.run("inspect 3 shots")

    assert res.reply == "saw shot2 and shot3"
    assert res.reloads == 1
    assert len(client.sessions) == 2
    assert sent_attachments[0] is None
    assert sent_attachments[1] is not None
    assert [a["displayName"] for a in sent_attachments[1]] == ["shot2.png", "shot3.png"]
    assert "pruned older inline images (kept newest 2 inline" in client.sessions[1].prompts_received[0]


async def test_multimodal_caller_and_judge_cache_invalidation_and_eval_runner(tmp_path: Path):
    img = _write_png(tmp_path / "ui.png", (10, 20, 30))
    attachments, descriptors = images_to_blob_attachments([img])
    assert attachments[0]["type"] == "blob" and attachments[0]["mimeType"] == "image/png"
    assert descriptors[0]["name"] == "ui.png" and len(descriptors[0]["sha256"]) == 16

    seen_calls: list[dict[str, Any]] = []

    class JudgeFakeSession:
        session_id = "judge-s1"

        async def send_and_wait(self, prompt: str, *, attachments=None, response_schema=None, timeout=300.0):
            seen_calls.append({"prompt": prompt, "attachments": attachments})
            reply = json.dumps({"observations": {"visual_quality": "good"}, "evidence": {"visual_quality": "crisp"}})
            return SimpleNamespace(data=SimpleNamespace(content=reply))

        async def disconnect(self) -> None:
            return None

    class JudgeFakeClient:
        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def create_session(self, **params: Any) -> Any:
            return JudgeFakeSession()

        async def delete_session(self, sid: str) -> None:
            return None

    spec = EvaluatorSpec(
        domain="ui",
        observations=[ObservationField("visual_quality", "layout legibility", ["poor", "good"])],
        scoring_rules=[ScoringRule("visual_quality", {"poor": 0.0, "good": 1.0})],
        pass_threshold=0.5,
    )
    async with CopilotSdkTextCaller(client_factory=lambda _: JudgeFakeClient()) as caller:
        judge = CopilotJudge(spec, caller)
        s1 = await judge.score("render dashboard", "done", images=[img])
        assert s1.hard == 1.0
        assert len(seen_calls) == 1
        assert seen_calls[0]["attachments"][0]["displayName"] == "ui.png"
        assert "Attached visual artifacts for inspection: ui.png" in seen_calls[0]["prompt"]

        # Same content -> cache hit (still 1 call).
        s2 = await judge.score("render dashboard", "done", images=[img])
        assert s2.hard == 1.0 and len(seen_calls) == 1

        # Modified PNG bytes on disk -> cache miss (2 calls).
        _write_png(img, (200, 10, 10))
        s3 = await judge.score("render dashboard", "done", images=[img])
        assert s3.hard == 1.0 and len(seen_calls) == 2

    # eval_runner attaches task.metadata["judge_images"] automatically.
    eval_calls: list[Any] = []

    class EvalAndJudgeClient(FakeClient):
        async def create_session(self, **params: Any) -> Any:
            if not params["tools"]["definitions"]:
                sess = JudgeFakeSession()
                orig = sess.send_and_wait

                async def capture(prompt: str, *, attachments=None, **kw):
                    eval_calls.append(attachments)
                    return await orig(prompt, attachments=attachments, **kw)

                sess.send_and_wait = capture
                return sess
            return await super().create_session(**params)

    task = EvalTask(
        id="ui-1",
        prompt="check ui",
        split="dev",
        metadata={"judge_images": ["ui.png"]},
    )
    report = await run_eval_suite(
        [task],
        judge_spec=spec,
        isolated_workdir=False,
        base_workdir=tmp_path,
        client_factory=lambda _: EvalAndJudgeClient([[{"reply": "rendered ui.png"}]]),
    )
    assert report.passed == 1
    assert eval_calls and eval_calls[0][0]["displayName"] == "ui.png"


def test_max_inline_images_cli_and_env(monkeypatch):
    monkeypatch.setenv("HAMMER_MAX_INLINE_IMAGES", "4")
    assert default_max_inline_images() == 4
    monkeypatch.setenv("HAMMER_MAX_INLINE_IMAGES", "0")
    assert default_max_inline_images() is None

    parser = cli._build_parser()
    assert cli._vision_kwargs(parser.parse_args(["--max-inline-images", "3"])) == {"max_inline_images": 3}
    assert cli._vision_kwargs(
        parser.parse_args(["eval", "--suite", "t.jsonl", "--max-inline-images", "2"])
    ) == {"max_inline_images": 2}
    with pytest.raises(SystemExit):
        parser.parse_args(["--max-inline-images", "0"])
