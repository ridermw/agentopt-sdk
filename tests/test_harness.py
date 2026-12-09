"""Offline tests for AgentOptHarness using a fake CopilotClient and CopilotSession."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from copilot.tools import ToolInvocation

import shellcompat as sh

from agentopt.config import RuntimeConfig
from agentopt.harness import AgentOptHarness
from agentopt.permissions import PermissionPolicy


class FakeHistoryApi:
    def __init__(self, *, fail_import: bool = False) -> None:
        self.imported: list[list[dict[str, Any]]] = []
        self.fail_import = fail_import

    async def import_conversation(self, req: Any) -> None:
        if self.fail_import:
            raise RuntimeError("simulated invalid history")
        data = req.to_dict() if hasattr(req, "to_dict") else req
        self.imported.append(data["events"])


class FakeSession:
    def __init__(
        self,
        session_id: str,
        params: dict[str, Any],
        script: list[dict[str, Any]],
        *,
        fail_import: bool = False,
    ) -> None:
        self.session_id = session_id
        self.params = params
        self._script = script
        self._listeners: list[Any] = []
        self.rpc = SimpleNamespace(history=FakeHistoryApi(fail_import=fail_import))
        self.aborted = False
        self.disconnected = False
        self.prompts_received: list[str] = []

    def on(self, fn: Any) -> Any:
        self._listeners.append(fn)

        def unsub() -> None:
            if fn in self._listeners:
                self._listeners.remove(fn)

        return unsub

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        for fn in list(self._listeners):
            fn({"type": kind, "data": data})

    async def abort(self) -> None:
        self.aborted = True

    async def disconnect(self) -> None:
        self.disconnected = True

    async def send_and_wait(self, prompt: str) -> Any:
        self.prompts_received.append(prompt)
        bash_tool = self.params["tools"]["definitions"][0]

        while self._script and not self.aborted:
            step = self._script.pop(0)
            self._emit("assistant.turn_start", {})
            self._emit(
                "assistant.usage",
                {
                    "inputTokens": step.get("input_tokens", 150),
                    "outputTokens": step.get("output_tokens", 20),
                    "cacheReadTokens": step.get("cache_read_tokens", 0),
                    "maxPromptTokens": 200_000,
                    "responseModel": "gpt-fake",
                },
            )
            if "command" in step:
                call_id = step.get("call_id", "call-1")
                args = {"command": step["command"], "description": step.get("description", "Run command")}
                if "background_after_s" in step:
                    args["background_after_s"] = step["background_after_s"]
                self._emit(
                    "assistant.message",
                    {
                        "content": "",
                        "toolRequests": [{"toolCallId": call_id, "name": "bash", "arguments": args}],
                    },
                )
                self._emit("tool.execution_start", {"toolCallId": call_id, "toolName": "bash"})
                inv = ToolInvocation(session_id=self.session_id, tool_call_id=call_id, tool_name="bash", arguments=args)
                result = await bash_tool.handler(inv)
                self._emit(
                    "tool.execution_complete",
                    {"toolCallId": call_id, "success": result.result_type == "success"},
                )
                # Yield once so any abort scheduled by tool.execution_complete runs before next step.
                import asyncio

                await asyncio.sleep(0)
                if self.aborted:
                    raise RuntimeError("Session aborted before response completed")
            else:
                text = step["reply"]
                self._emit("assistant.message_delta", {"deltaContent": text})
                self._emit("assistant.message", {"content": text, "toolRequests": []})
                self._emit("session.idle", {})
                return SimpleNamespace(data=SimpleNamespace(content=text))

        return SimpleNamespace(data=SimpleNamespace(content=""))


class FakeClient:
    def __init__(self, scripts: list[list[dict[str, Any]]], *, fail_import_on: set[int] | None = None) -> None:
        self._scripts = list(scripts)
        self._fail_import_on = fail_import_on or set()
        self.sessions: list[FakeSession] = []
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def create_session(self, **params: Any) -> FakeSession:
        idx = len(self.sessions)
        script = self._scripts.pop(0) if self._scripts else []
        sess = FakeSession(f"sess-{idx}", params, script, fail_import=(idx in self._fail_import_on))
        self.sessions.append(sess)
        return sess

    async def delete_session(self, session_id: str) -> None:
        pass


async def test_harness_stays_in_one_session_across_normal_turns(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    workdir = tmp_path / "work"
    workdir.mkdir()

    fake = FakeClient(
        scripts=[
            [
                {"command": "echo hello-world", "description": "Echo greeting", "call_id": "c1"},
                {"reply": "hello-world"},
            ]
        ]
    )
    cfg = RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto")

    async with AgentOptHarness(
        cfg,
        session_dir=session_dir,
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
    ) as harness:
        res = await harness.run("Say hello-world using bash.")
        # Second REPL prompt should reuse the same SDK session without re-creating it.
        fake.sessions[0]._script.append({"reply": "second turn ok"})
        res2 = await harness.run("Follow up")

    assert len(fake.sessions) == 1
    assert res.reply == "hello-world"
    assert res.reloads == 0
    assert res.meter["tool_calls"] == 1
    assert res.meter["turns"] == 2
    assert res2.reply == "second turn ok"
    assert fake.sessions[0].params["github"]["fetch_managed_settings"] is True
    assert fake.sessions[0].params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]

    journal = harness.trajectory.read_all()
    kinds = [e["kind"] for e in journal]
    assert "session_start" in kinds
    assert "tool_call" in kinds
    assert "run_complete" in kinds


async def test_harness_reloads_sdk_session_when_model_edits_transcript(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    workdir = tmp_path / "work"
    workdir.mkdir()
    transcript_path = session_dir / "transcript.json"

    edit_cmd = sh.python_cmd(
        "import json\n"
        f"open({json.dumps(str(transcript_path))}, 'w', encoding='utf-8').write("
        "json.dumps({'items': [{'role': 'user', 'content': 'compacted'}]}))\n",
        tmp_path / "scripts",
    )
    fake = FakeClient(
        scripts=[
            [
                {"command": edit_cmd, "description": "Prune transcript", "call_id": "c-edit"},
                {"reply": "should not run on stale session"},
            ],
            [
                {"reply": "continued after edit"},
            ],
        ]
    )
    cfg = RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto")

    async with AgentOptHarness(
        cfg,
        session_dir=session_dir,
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
    ) as harness:
        res = await harness.run("Prune the transcript and continue.")

    assert res.reloads == 1
    assert res.reply == "continued after edit"
    assert res.meter["transcript_edits"] == 1
    assert len(fake.sessions) == 2
    assert fake.sessions[0].aborted is True
    # Second session imported the edited transcript (pruned user item + tail tool result).
    imported_events = fake.sessions[1].rpc.history.imported[0]
    assert imported_events[0]["type"] == "user.message"
    assert imported_events[0]["data"]["content"] == "compacted"


async def test_harness_resumes_existing_transcript_without_duplicating_new_prompt(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.json").write_text(
        json.dumps({"items": [{"role": "user", "content": "old q"}, {"role": "assistant", "content": "old a"}]}),
        encoding="utf-8",
    )

    fake = FakeClient(scripts=[[{"reply": "resumed answer"}]])
    cfg = RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto")

    async with AgentOptHarness(
        cfg,
        session_dir=session_dir,
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: fake,
    ) as harness:
        res = await harness.run("new question")

    assert res.reply == "resumed answer"
    imported = fake.sessions[0].rpc.history.imported[0]
    # Only the prior 2 messages are imported; 'new question' is sent once via send_and_wait.
    assert [e["type"] for e in imported] == ["user.message", "assistant.message"]
    assert fake.sessions[0].prompts_received == ["new question"]


async def test_harness_records_background_handoff_in_trajectory(tmp_path: Path) -> None:
    from agentopt.bash import kill_process_tree

    workdir = tmp_path / "work"
    workdir.mkdir()
    fake = FakeClient(
        scripts=[
            [
                {"command": sh.seq(sh.echo("bg-start"), sh.sleep(30)), "description": "Start slow job",
                 "call_id": "b1", "background_after_s": 3},
                {"reply": "started"},
            ]
        ]
    )
    cfg = RuntimeConfig(model="auto", workdir=workdir, permission_mode="auto")
    pid = None
    try:
        async with AgentOptHarness(
            cfg,
            session_dir=tmp_path / "sess",
            permission_policy=PermissionPolicy(mode="auto"),
            client_factory=lambda _: fake,
        ) as harness:
            res = await harness.run("Start a slow job in the background.")
            assert harness.running_process_count() == 0  # handed off, no longer tracked for cancel
        assert res.reply == "started"
        call = next(e for e in harness.trajectory.read_all() if e["kind"] == "tool_call")
        assert call["backgrounded"] is True
        pid = call["pid"]
        assert isinstance(pid, int) and pid > 0
        assert call["output_file"].endswith("t001_c1.log")
        tool_items = [i for i in harness.transcript.items if i.get("role") == "tool"]
        assert tool_items[-1]["content"].startswith(f"[running in background pid={pid} after 3s; log=")
    finally:
        if pid is not None:
            kill_process_tree(SimpleNamespace(pid=pid, kill=lambda: None))
