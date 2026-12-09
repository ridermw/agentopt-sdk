"""Offline ACP wire tests using the production harness and a scripted SDK client."""

import asyncio
import json
import subprocess
import sys

import pytest

import shellcompat as sh
from agentopt import __version__
from agentopt.acp import AcpServer
from agentopt.cli import _build_parser, _cmd_acp
from test_harness import FakeClient, FakeSession


class Peer:
    def __init__(self, server):
        self.reader = asyncio.StreamReader()
        self.frames = asyncio.Queue()
        self.server = server
        self.task = asyncio.create_task(server.serve(self.reader.readline, self.write))
        self.seq = 0

    async def write(self, line):
        assert line.endswith(b"\n")
        frame = json.loads(line)
        assert frame["jsonrpc"] == "2.0"
        await self.frames.put(frame)

    def send(self, method, notify=False, **params):
        frame = {"jsonrpc": "2.0", "method": method, "params": params}
        self.seq += 1
        if not notify:
            frame["id"] = self.seq
        self.reader.feed_data(json.dumps(frame).encode() + b"\n")
        return self.seq

    async def next(self):
        return await asyncio.wait_for(self.frames.get(), 10)

    async def response(self, request_id):
        frame = await self.next()
        assert frame["id"] == request_id
        return frame

    async def update(self, sid):
        frame = await self.next()
        assert frame["method"] == "session/update"
        assert frame["params"]["sessionId"] == sid
        return frame["params"]["update"]

    async def new(self, cwd, **kw):
        frame = await self.response(self.send("session/new", cwd=str(cwd), **kw))
        return frame["result"]["sessionId"]


@pytest.fixture
async def peer(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "state"))
    clients = []

    def factory(_):
        return clients.pop(0)

    p = Peer(AcpServer(client_factory=factory))
    p.clients = clients
    try:
        yield p
    finally:
        p.reader.feed_eof()
        await asyncio.wait_for(p.task, 10)


def test_stdio_initialize_and_cli_options(tmp_path):
    opts = ["--model", "test-model", "--shell", "auto", "--copilot-home", str(tmp_path)]
    for args in [[*opts, "acp"], ["acp", *opts]]:
        parsed = _build_parser().parse_args(args)
        assert (parsed.model, parsed.shell, parsed.copilot_home) == ("test-model", "auto", tmp_path)
    init = {"jsonrpc": "2.0", "method": "initialize", "id": "init", "params": {"protocolVersion": 2}}
    proc = subprocess.run([sys.executable, "-m", "agentopt.cli", "acp"], input=json.dumps(init) + "\n",
                          capture_output=True, text=True, timeout=15, check=True)
    assert len(proc.stdout.splitlines()) == 1
    assert json.loads(proc.stdout) == {
        "jsonrpc": "2.0", "id": "init", "result": {
            "protocolVersion": 1, "agentInfo": {"name": "agentopt", "version": __version__},
            "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"http": True},
                                  "promptCapabilities": {"embeddedContext": False, "image": False}},
        },
    }


async def test_acp_skill_options_do_not_enable_extra_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "state"))
    skill = tmp_path / "SKILL.md"
    skill.write_text("skill from catalog", encoding="utf-8")
    pinned = tmp_path / "pinned.md"
    pinned.write_text("pinned instructions", encoding="utf-8")
    fake = FakeClient([[{"reply": "ok"}]])

    async def drive(server):
        assert server.config.bash_timeout_s == 5 and server.config.reasoning_effort == "high"
        server.client_factory = lambda _: fake
        peer = Peer(server)
        try:
            sid = await peer.new(tmp_path)
            req = peer.send("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "go"}])
            await peer.update(sid)
            assert (await peer.response(req))["result"] == {"stopReason": "end_turn"}
        finally:
            peer.reader.feed_eof()
            await peer.task

    monkeypatch.setattr("agentopt.acp.serve_stdio", drive)
    args = _build_parser().parse_args(["--view-media", "--mcp-native", "--timeout", "5", "--effort", "high", "acp", "--skills", str(tmp_path),
                                       "--skill-file", str(pinned)])
    assert await _cmd_acp(args) == 0
    params = fake.sessions[0].params
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]
    assert params["skills"] == {"enabled": False}
    assert "skill from catalog" in params["system_message"]["content"]
    assert "pinned instructions" in params["system_message"]["content"]


async def test_bad_frames_do_not_end_connection(peer, tmp_path):
    peer.reader.feed_data(b"{\n")
    assert (await peer.response(None))["error"]["code"] == -32700
    assert (await peer.response(peer.send("no/such/method")))["error"]["code"] == -32601
    sid = await peer.new(tmp_path)
    blob = {"type": "resource", "resource": {"uri": "data:sample", "blob": "AA=="}}
    bad = peer.send("session/prompt", sessionId=sid, prompt=[blob])
    assert (await peer.response(bad))["error"]["code"] == -32602
    for cwd in [".", str(tmp_path / "missing")]:
        assert (await peer.response(peer.send("session/new", cwd=cwd)))["error"]["code"] == -32602
    bad = peer.send("session/new", cwd=str(tmp_path), mcpServers=[{"name": "s", "command": "x", "env": {}}])
    assert (await peer.response(bad))["error"]["code"] == -32602


async def test_stream_mcp_and_load(peer, tmp_path, monkeypatch):
    original = FakeSession.send_and_wait

    async def reasoning_then_script(self, prompt):
        self._emit("assistant.reasoning_delta", {"deltaContent": "thinking"})
        return await original(self, prompt)

    monkeypatch.setattr(FakeSession, "send_and_wait", reasoning_then_script)
    fake = FakeClient([[{"command": sh.echo("ok"), "description": "Echo ok", "call_id": "t1"},
                        {"command": sh.exit_with(1), "call_id": "t2"}, {"reply": "done"}]])
    peer.clients.append(fake)
    servers = [{"name": "local", "command": "example", "args": ["serve"], "env": [{"name": "MODE", "value": "test"}]},
               {"type": "http", "name": "remote", "url": "https://example.org/mcp",
                "headers": [{"name": "Accept", "value": "application/json"}]}]
    sid = await peer.new(tmp_path, mcpServers=servers)
    request = peer.send("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "Question"},
                        {"type": "resource", "resource": {"uri": "text:sample", "text": "café"}},
                        {"type": "resource_link", "uri": "file:///sample.txt", "name": "sample"}])
    thought = await peer.update(sid)
    assert (thought["sessionUpdate"], thought["content"]["text"]) == ("agent_thought_chunk", "thinking")
    for tid, status in [("t1", "completed"), ("t2", "failed")]:
        start = await peer.update(sid)
        assert (start["sessionUpdate"], start["toolCallId"], start["status"]) == ("tool_call", tid, "in_progress")
        assert start["title"] == ("Echo ok" if tid == "t1" else "Run command")
        assert await peer.update(sid) == {"sessionUpdate": "tool_call_update", "toolCallId": tid, "status": status}
    answer = await peer.update(sid)
    assert answer == {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done"}}
    assert (await peer.response(request))["result"] == {"stopReason": "end_turn"}

    h = peer.server.sessions[sid]
    assert h.config.permission_mode == "auto" and h.config.mcp_mode == "cli"
    config = json.loads(h.config.mcp_config_path.read_text())["mcpServers"]
    assert config["local"] == {"command": "example", "args": ["serve"], "env": {"MODE": "test"}}
    assert config["remote"]["headers"] == {"Accept": "application/json"}
    params = fake.sessions[0].params
    assert "mcp" not in params
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]
    assert len(params["tools"]["definitions"]) == 1
    assert "local, remote" in params["system_message"]["content"]
    prompt = "Question\ncafé\nfile:///sample.txt"
    assert fake.sessions[0].prompts_received == [prompt]

    for bad, cwd in [("unknown", tmp_path), (sid[:-1], tmp_path), (str(h.session_dir), tmp_path), (sid, tmp_path.parent)]:
        req = peer.send("session/load", sessionId=bad, cwd=str(cwd))
        assert (await peer.response(req))["error"]["code"] == -32602
    req = peer.send("session/load", sessionId=sid, cwd=str(tmp_path), mcpServers=[servers[1]])
    assert await peer.update(sid) == {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": prompt}}
    for tid, title, status in [("t1", "Echo ok", "completed"), ("t2", "Run command", "failed")]:
        assert await peer.update(sid) == {"sessionUpdate": "tool_call", "toolCallId": tid,
                                          "title": title, "status": "in_progress"}
        done = await peer.update(sid)
        assert (done["sessionUpdate"], done["toolCallId"], done["status"]) == ("tool_call_update", tid, status)
        assert "exit_code=" in done["content"][0]["content"]["text"]
    assert await peer.update(sid) == answer
    assert (await peer.response(req))["result"] == {}
    assert fake.stopped and peer.server.sessions[sid].mcp_servers.keys() == {"remote"}

    resumed = FakeClient([[{"reply": "continued"}]])
    peer.clients.append(resumed)
    req = peer.send("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "continue"}])
    assert (await peer.update(sid))["sessionUpdate"] == "agent_thought_chunk"
    assert (await peer.update(sid))["content"]["text"] == "continued"
    assert (await peer.response(req))["result"] == {"stopReason": "end_turn"}
    sdk = resumed.sessions[0]
    assert sdk.prompts_received == ["continue"]
    assert sdk.rpc.history.imported[0][0]["data"]["content"] == prompt
    peer.reader.feed_eof()
    await peer.task
    assert not h.config.mcp_config_path.exists()


@pytest.mark.parametrize("finish", ["request", "notification", "eof"])
async def test_busy_cancel_and_independent_sessions(peer, tmp_path, finish):
    # The first shell stays live until cancellation, not just until tool_start.
    slow = FakeClient([[{"command": sh.sleep(30)}]])
    fast = FakeClient([[{"reply": "ok"}]])
    peer.clients.extend([slow, fast])
    sid = await peer.new(tmp_path)
    other = await peer.new(tmp_path)
    prompt = [{"type": "text", "text": "test"}]
    pending = peer.send("session/prompt", sessionId=sid, prompt=prompt)
    assert (await peer.update(sid))["sessionUpdate"] == "tool_call"
    h = peer.server.sessions[sid]
    async with asyncio.timeout(5):
        while not h.running_process_count():
            await asyncio.sleep(0.01)
    busy = peer.send("session/prompt", sessionId=sid, prompt=prompt)
    assert (await peer.response(busy))["error"]["code"] == -32602
    ok = peer.send("session/prompt", sessionId=other, prompt=prompt)
    assert (await peer.update(other))["content"]["text"] == "ok"
    assert (await peer.response(ok))["result"] == {"stopReason": "end_turn"}
    if finish == "eof":
        peer.reader.feed_eof()
    else:
        cancel = peer.send("session/cancel", sessionId=sid, notify=finish == "notification")
    assert await peer.update(sid) == {"sessionUpdate": "tool_call_update", "toolCallId": "call-1", "status": "failed"}
    assert (await peer.response(pending))["result"] == {"stopReason": "cancelled"}
    assert slow.sessions[0].aborted
    if finish == "request":
        assert (await peer.response(cancel))["result"] == {}
    async with asyncio.timeout(5):
        while h.running_process_count():
            await asyncio.sleep(0.01)
    peer.reader.feed_eof()
    await peer.task
    assert slow.stopped and fast.stopped and peer.frames.empty()


def test_stdio_output_failure_exits_with_stdin_open():
    with subprocess.Popen([sys.executable, "-m", "agentopt.cli", "acp"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            proc.stdout.close()
            proc.stdin.write(b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}\n')
            proc.stdin.flush()
            # The CLI may handle a broken pipe as a clean client disconnect.
            # It must exit without waiting for us to close stdin.
            proc.wait(timeout=15)
        finally:
            proc.kill()


@pytest.mark.parametrize("edit", ["recoverable", "reload-limit"])
async def test_prompt_transcript_edit_outcome(peer, tmp_path, edit):
    sid = await peer.new(tmp_path)
    h = peer.server.sessions[sid]
    h.config.max_reloads = 0
    prompt = [{"type": "text", "text": "go"}]
    if edit == "recoverable":
        h.transcript.path.write_text("invalid JSON", encoding="utf-8")
        peer.clients.append(FakeClient([[{"reply": "ok"}]]))
        req = peer.send("session/prompt", sessionId=sid, prompt=prompt)
        assert (await peer.update(sid))["content"]["text"] == "ok"
        assert (await peer.response(req))["result"] == {"stopReason": "end_turn"}
    else:
        cmd = sh.python_cmd(f"open({str(h.transcript.path)!r}, 'w').write('[]')", tmp_path / "scripts")
        peer.clients.append(FakeClient([[{"command": cmd}]]))
        req = peer.send("session/prompt", sessionId=sid, prompt=prompt)
        assert (await peer.update(sid))["sessionUpdate"] == "tool_call"
        assert (await peer.update(sid))["status"] == "completed"
        assert (await peer.response(req))["error"]["code"] == -32603


@pytest.mark.parametrize("command", [["acp"], ["eval", "--suite", "s"], ["bench", "--suite", "s", "--models", "m"]])
def test_skills_preserve_command_line_order(command):
    parser = _build_parser()
    args = parser.parse_args(["--skills", "a", "--skills", "b", *command, "--skills", "c", "--skills", "d"])
    assert [str(path) for path in args.skills] == ["a", "b", "c", "d"]
    assert not parser.parse_args(command).skills


async def test_failed_prompt_stops_worker_and_repairs_transcript(peer, tmp_path, monkeypatch):
    sid = await peer.new(tmp_path)
    harness = peer.server.sessions[sid]
    fake = FakeClient([[{"command": sh.sleep(30), "call_id": "slow"}], [{"reply": "continued"}]])
    peer.clients.append(fake)
    original = FakeSession.send_and_wait
    timeout = asyncio.timeout(None)

    async def sdk_timeout(self, prompt):
        async with timeout:
            return await original(self, prompt)

    monkeypatch.setattr(FakeSession, "send_and_wait", sdk_timeout)
    blocks = [{"type": "text", "text": "go"}]
    req = peer.send("session/prompt", sessionId=sid, prompt=blocks)
    assert (await peer.update(sid))["sessionUpdate"] == "tool_call"
    async with asyncio.timeout(5):
        while not harness.running_process_count():
            await asyncio.sleep(0.01)
    timeout.reschedule(asyncio.get_running_loop().time())
    assert await peer.update(sid) == {"sessionUpdate": "tool_call_update", "toolCallId": "slow", "status": "failed"}
    assert (await peer.response(req))["error"]["code"] == -32603
    assert fake.sessions[0].aborted and fake.sessions[0].disconnected
    async with asyncio.timeout(5):
        while harness.running_process_count():
            await asyncio.sleep(0.01)
    items = json.loads(harness.transcript.path.read_text(encoding="utf-8"))["items"]
    assert any(i.get("tool_call_id") == "slow" and i["role"] == "tool" and i["success"] is False for i in items)
    monkeypatch.setattr(FakeSession, "send_and_wait", original)
    req = peer.send("session/prompt", sessionId=sid, prompt=blocks)
    assert (await peer.update(sid))["content"]["text"] == "continued"
    assert (await peer.response(req))["result"] == {"stopReason": "end_turn"}


async def test_slow_cancel_does_not_block_other_sessions(peer, tmp_path, monkeypatch):
    slow = FakeClient([[{"command": sh.sleep(30)}]])
    peer.clients.extend([slow, FakeClient([[{"reply": "ok"}]])])
    sid = await peer.new(tmp_path)
    other = await peer.new(tmp_path)
    blocks = [{"type": "text", "text": "go"}]
    req = peer.send("session/prompt", sessionId=sid, prompt=blocks)
    assert (await peer.update(sid))["sessionUpdate"] == "tool_call"
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_abort():
        entered.set()
        await release.wait()

    monkeypatch.setattr(slow.sessions[0], "abort", slow_abort)
    cancel = peer.send("session/cancel", sessionId=sid)
    try:
        await asyncio.wait_for(entered.wait(), 5)
        peer.send("session/cancel", sessionId=sid, notify=True)
        busy = peer.send("session/prompt", sessionId=sid, prompt=blocks)
        assert (await peer.response(busy))["error"]["code"] == -32602
        ok = peer.send("session/prompt", sessionId=other, prompt=blocks)
        assert (await peer.update(other))["content"]["text"] == "ok"
        assert (await peer.response(ok))["result"]["stopReason"] == "end_turn"
        peer.reader.feed_eof()
    finally:
        release.set()
    assert (await peer.update(sid))["status"] == "failed"
    assert (await peer.response(req))["result"]["stopReason"] == "cancelled"
    assert (await peer.response(cancel))["result"] == {}


@pytest.mark.parametrize(("budget", "reason"), [("max_tokens", "max_tokens"), ("max_turns", "max_turn_requests")])
async def test_budget_stop_reason(peer, tmp_path, budget, reason):
    setattr(peer.server.config, budget, 1)
    peer.clients.append(FakeClient([[{"command": sh.echo("should not run")}]]))
    sid = await peer.new(tmp_path)
    req = peer.send("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "go"}])
    assert (await peer.response(req))["result"] == {"stopReason": reason}
