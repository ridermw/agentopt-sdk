"""Agent Client Protocol v1. Each line is one UTF-8 JSON-RPC message."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from hammer import __version__
from hammer.config import RuntimeConfig, make_session_dir, sessions_root
from hammer.harness import HammerHarness
from hammer.transcript import items_to_sdk_events


class InvalidParams(ValueError):
    """The request is well-formed but its method arguments are not."""


def _invalid_constant(_: str) -> Any:
    raise ValueError("Non-finite numbers are not valid JSON")


def _expect(value: Any, kind: type, label: str) -> Any:
    if not isinstance(value, kind):
        raise InvalidParams(f"Expected {label}")
    return value


def _object(value: Any) -> dict:
    return _expect(value, dict, "an object")


def _list(value: Any) -> list:
    return _expect(value, list, "an array")


def _string(obj: dict, key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str):
        raise InvalidParams(f"Expected a string for {key}")
    return value


def _pairs(value: Any) -> dict[str, str]:
    return {_string(_object(p), "name"): _string(p, "value") for p in _list(value)}


def _servers(value: Any) -> dict:
    servers: dict[str, dict] = {}
    for item in _list(value):
        name = _string(_object(item), "name")
        if not name or name in servers:
            raise InvalidParams("MCP server names must be nonempty and unique")
        transport = item.get("type", "stdio")
        if transport == "stdio":
            args = _list(item.get("args", []))
            if not all(isinstance(arg, str) for arg in args):
                raise InvalidParams("Expected string MCP arguments")
            servers[name] = dict(command=_string(item, "command"), args=args, env=_pairs(item.get("env", [])))
        elif transport == "http":
            servers[name] = dict(type="http", url=_string(item, "url"), headers=_pairs(item.get("headers", [])))
        else:
            raise InvalidParams("Unsupported MCP transport")
    return servers


def _prompt(value: Any) -> str:
    parts = []
    for block in _list(value):
        kind = _string(_object(block), "type")
        if kind == "text":
            parts.append(_string(block, "text"))
        elif kind == "resource":
            parts.append(_string(_object(block.get("resource")), "text"))
        elif kind == "resource_link":
            parts.append(_string(block, "uri"))  # Reference only, never fetch on the client's behalf.
        else:
            raise InvalidParams("Unsupported prompt content type")
    return "\n".join(parts)


def _saved_session(sid: str, cwd: Path) -> Path:
    root = sessions_root().resolve()
    path = root / sid
    if not sid or Path(sid).name != sid or sid == ".." or "\x00" in sid:
        raise InvalidParams("Unknown sessionId")
    try:
        if path.resolve().parent != root or path.is_symlink():
            raise InvalidParams("Unknown sessionId")
        meta = json.loads((path / "session.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise InvalidParams("Unknown sessionId") from None
    if meta.get("id") != sid or Path(meta["cwd"]) != cwd:
        raise InvalidParams("Session ID or cwd mismatch")
    return path


class AcpServer:
    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        active_skill_markdown: str | None = None,
        client_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.active_skill_markdown = active_skill_markdown
        self.client_factory = client_factory
        self.sessions: dict[str, HammerHarness] = {}
        self.turns: dict[str, asyncio.Task] = {}
        self.pending_tools: dict[str, set[str]] = {}
        self.outbox: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._bridge_dir: Path

    def _send(self, **frame: Any) -> None:
        self.outbox.put_nowait((json.dumps({"jsonrpc": "2.0", **frame}) + "\n").encode("ascii"))

    def _update(self, sid: str, kind: str, **fields: Any) -> None:
        self._send(method="session/update", params={"sessionId": sid, "update": {"sessionUpdate": kind, **fields}})

    def _chunk(self, sid: str, kind: str, text: str) -> None:
        self._update(sid, kind, content={"type": "text", "text": text})

    def _observe(self, sid: str, event: str, data: dict) -> None:
        if event == "text_delta":
            self._chunk(sid, "agent_message_chunk", data["delta"])
        elif event == "reasoning_delta":
            self._chunk(sid, "agent_thought_chunk", data["delta"])
        elif event == "tool_start":
            self.pending_tools[sid].add(data["call_id"])
            self._update(sid, "tool_call", toolCallId=data["call_id"], title=data["description"] or data["command"],
                         status="in_progress")
        elif event == "tool_heartbeat":
            title = data.get("description") or data.get("tool") or "tool"
            elapsed = int(round(float(data.get("elapsed_s") or 0)))
            self._update(sid, "tool_call_update", toolCallId=data["call_id"], status="in_progress",
                         title=f"{title} ({elapsed}s)")
        elif event == "tool_done":
            self.pending_tools[sid].discard(data["call_id"])
            failed = data["timed_out"] or bool(data["exit_code"])
            self._update(sid, "tool_call_update", toolCallId=data["call_id"], status="failed" if failed else "completed")

    async def _open(self, params: dict, *, load: bool) -> dict:
        cwd = Path(_string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise InvalidParams("cwd must be an absolute existing directory")
        cwd = cwd.resolve()
        servers = _servers(params.get("mcpServers", []))
        path = _saved_session(_string(params, "sessionId"), cwd) if load else make_session_dir(cwd)
        sid = path.name
        if sid in self.turns:
            raise InvalidParams("Session is busy")
        # Client environment variables and HTTP headers may contain credentials.
        # Keep the shell bridge config private, outside the persistent transcript.
        config_path = self._bridge_dir / f"{sid}.json"
        if servers:
            config_path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
        else:
            config_path.unlink(missing_ok=True)
        cfg = replace(
            self.config, workdir=cwd, permission_mode="auto", mcp_mode="cli", mcp_servers=servers,
            mcp_config_path=config_path if servers else None, enable_view_media=False,
        )
        harness = HammerHarness(
            cfg, session_dir=path, observer=lambda kind, data: self._observe(sid, kind, data),
            active_skill_markdown=self.active_skill_markdown, client_factory=self.client_factory,
        )
        if sid in self.sessions:
            await self.sessions[sid].close()
        self.sessions[sid] = harness
        if not load:
            return {"sessionId": sid}
        for event in items_to_sdk_events(harness.transcript.items):
            kind, data = event["type"], event["data"]
            if kind in ("assistant.message", "user.message") and data["content"]:
                chunk = "agent_message_chunk" if kind == "assistant.message" else "user_message_chunk"
                self._chunk(sid, chunk, data["content"])
            elif kind == "tool.execution_start":
                args = data["arguments"] if isinstance(data["arguments"], dict) else {}
                self._update(sid, "tool_call", toolCallId=data["toolCallId"], status="in_progress",
                             title=args.get("description") or args.get("command") or data["toolName"])
            elif kind == "tool.execution_complete":
                # SDK success describes tool invocation, not the shell exit code.
                output = data["result"]["content"]
                exit_code = re.match(r"^\[exit_code=(-?\d+) elapsed=", output)
                failed = not data["success"] or (exit_code and int(exit_code[1]) != 0)
                self._update(sid, "tool_call_update", toolCallId=data["toolCallId"],
                             status="failed" if failed else "completed",
                             content=[{"type": "content", "content": {"type": "text", "text": output}}])
        return {}

    async def _turn(self, sid: str, text: str, request: dict) -> None:
        harness = self.sessions[sid]
        self.pending_tools[sid] = set()
        try:
            try:
                result = await harness.run(text)
                if result.terminal_error:
                    raise RuntimeError(result.terminal_error)
                reason = "end_turn"
                if result.budget_exceeded:
                    reason = "max_tokens" if result.budget_exceeded.startswith("max_tokens=") else "max_turn_requests"
            except asyncio.CancelledError:
                await harness.cancel(note="[harness] Turn cancelled by client.")
                reason = "cancelled"
            except Exception:
                # A failed SDK await can leave a shell worker and an unanswered
                # tool call behind. Finish cleanup even if EOF/cancel races it.
                cleanup = asyncio.create_task(harness.cancel(note="[harness] Turn failed.", failed=True))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                raise
            finally:
                for call_id in self.pending_tools.pop(sid):
                    self._update(sid, "tool_call_update", toolCallId=call_id, status="failed")
            if "id" in request:
                self._send(id=request["id"], result={"stopReason": reason})
        except Exception as exc:
            self._internal_error(request, exc)
        finally:
            del self.turns[sid]

    def _internal_error(self, request: dict, exc: Exception) -> None:
        print(f"ACP {request['method']}: {exc}", file=sys.stderr)
        if "id" in request:
            self._send(id=request["id"], error={"code": -32603, "message": "Internal error"})

    async def _dispatch(self, line: bytes) -> None:
        try:
            req = json.loads(line.decode("utf-8"), parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            self._send(id=None, error={"code": -32700, "message": "Parse error"})
            return
        if (not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str)
                or type(req.get("id")) not in (str, int, type(None))):
            self._send(id=None, error={"code": -32600, "message": "Invalid Request"})
            return
        method = req["method"]
        try:
            params = _object(req.get("params", {}))
            if method == "initialize":
                version = params.get("protocolVersion")
                if type(version) is not int or version < 1:
                    raise InvalidParams("Expected a positive protocolVersion")
                result = {"protocolVersion": 1, "agentInfo": {"name": "hammer", "version": __version__},
                          "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"http": True},
                                                "promptCapabilities": {"image": False, "embeddedContext": False}}}
            elif method in ("session/new", "session/load"):
                result = await self._open(params, load=method == "session/load")
            elif method in ("session/prompt", "session/cancel"):
                sid = _string(params, "sessionId")
                if sid not in self.sessions:
                    raise InvalidParams("Unknown sessionId")
                task = self.turns.get(sid)
                if method == "session/prompt":
                    if task:
                        raise InvalidParams("Session is busy")
                    text = _prompt(params.get("prompt"))
                    self.turns[sid] = asyncio.create_task(self._turn(sid, text, req))
                    # Enter the cancellation handler before reading another frame (or EOF).
                    await asyncio.sleep(0)
                    return
                if task:
                    if not task.cancelling():
                        task.cancel()
                    # Acknowledge after the turn unwinds, without blocking
                    # input for other sessions on this session's SDK cleanup.
                    if "id" in req:
                        task.add_done_callback(lambda _: self._send(id=req["id"], result={}))
                    return
                result = {}
            else:
                if "id" in req:
                    self._send(id=req["id"], error={"code": -32601, "message": "Method not found"})
                return
        except InvalidParams as exc:
            if "id" in req:
                self._send(id=req["id"], error={"code": -32602, "message": str(exc)})
        except Exception as exc:
            self._internal_error(req, exc)
        else:
            if "id" in req:
                self._send(id=req["id"], result=result)

    async def serve(self, readline: Callable[[], Awaitable[bytes]], write: Callable[[bytes], Awaitable[None]]) -> None:
        """Serialize responses and live notifications on a single writer, independent of input."""
        async def pump() -> None:
            while (frame := await self.outbox.get()) is not None:
                await write(frame)

        with tempfile.TemporaryDirectory(prefix="hammer-acp-") as bridge_dir:
            self._bridge_dir = Path(bridge_dir)
            async with asyncio.TaskGroup() as group:
                group.create_task(pump())
                try:
                    while line := await readline():
                        await self._dispatch(line)
                finally:
                    tasks = list(self.turns.values())
                    for task in tasks:
                        if not task.cancelling():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await asyncio.gather(*(h.close() for h in self.sessions.values()))
                    self.outbox.put_nowait(None)


async def serve_stdio(server: AcpServer) -> None:
    # Keep even native runtime diagnostics off the wire. Blocking pipe I/O in
    # worker threads works on Windows, without Unix-only event loop pipe APIs.
    fd = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(fd), "wb") as wire:
        os.dup2(sys.stderr.fileno(), fd)
        try:
            def write(frame: bytes) -> None:
                wire.write(frame)
                wire.flush()

            # Shell commands also use workers. Reserve I/O capacity so even a
            # full shell pool cannot prevent the client from cancelling a turn.
            loop = asyncio.get_running_loop()
            # A blocking read on an inherited Windows stdin pipe cannot be
            # cancelled by asyncio. Isolate that read in a relay we can stop:
            # terminating it closes the only writer to the input worker's pipe.
            relay = "import sys\nfor line in sys.stdin.buffer: sys.stdout.buffer.write(line)"
            with subprocess.Popen([sys.executable, "-I", "-S", "-u", "-c", relay], stdout=subprocess.PIPE) as reader:
                assert reader.stdout is not None
                with ThreadPoolExecutor(max_workers=2) as io:
                    try:
                        await server.serve(
                            lambda: loop.run_in_executor(io, reader.stdout.readline),
                            lambda frame: loop.run_in_executor(io, write, frame),
                        )
                    finally:
                        if reader.poll() is None:
                            reader.kill()
        finally:
            sys.stdout.flush()
            os.dup2(wire.fileno(), fd)
