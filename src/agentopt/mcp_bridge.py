"""Generic shell-callable MCP client: the ``agentopt mcp`` bridge.

Keeps the Freehand single-tool premise: instead of registering every MCP tool with the
model, the agent calls ``agentopt mcp list | tools <server> | call <server> <tool> <json>``
from its one shell tool and pipes the output wherever it likes.

Transports (selected per server entry of the usual ``mcpServers`` config):

* stdio: ``{"command": ..., "args": [...], "env": {...}, "cwd": ...}``. Messages are written as
  newline-delimited JSON (or ``Content-Length`` framed when ``"framing": "content-length"``);
  both framings are accepted on read and non-JSON diagnostic lines on stdout are ignored.
* http: ``{"url": ..., "headers": {...}}``. Streamable HTTP: JSON-RPC over POST, accepting both
  ``application/json`` and ``text/event-stream`` replies, and echoing ``Mcp-Session-Id``.

Only the Python standard library plus httpx (already installed with the Copilot SDK) is used.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from agentopt import __version__
from agentopt.config import discover_mcp_config_path, load_mcp_servers

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "agentopt-mcp-bridge", "version": __version__}


class McpError(RuntimeError):
    """Raised for transport failures, timeouts, and JSON-RPC error replies."""


def server_transport(cfg: dict[str, Any]) -> str:
    """Return ``"http"`` for URL servers and ``"stdio"`` for command servers."""
    return "http" if cfg.get("url") and not cfg.get("command") else "stdio"


def _check_reply(msg: dict[str, Any], method: str) -> Any:
    if "error" in msg and msg["error"] is not None:
        err = msg["error"]
        if isinstance(err, dict):
            detail = f"{err.get('code', '?')}: {err.get('message', '')}".strip()
            if err.get("data") is not None:
                detail += f" ({json.dumps(err['data'], ensure_ascii=False)[:500]})"
        else:
            detail = str(err)
        raise McpError(f"{method} failed: {detail}")
    return msg.get("result")


class _McpClientBase:
    """Shared MCP session logic on top of a request/notify transport."""

    timeout_s: float

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:  # pragma: no cover
        raise NotImplementedError

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def __enter__(self) -> "_McpClientBase":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def initialize(self) -> dict[str, Any]:
        result = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
        )
        self.server_info = result if isinstance(result, dict) else {}
        self.notify("notifications/initialized")
        return self.server_info

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(1000):
            result = self.request("tools/list", {"cursor": cursor} if cursor else {}) or {}
            tools.extend(t for t in result.get("tools") or [] if isinstance(t, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        return result if isinstance(result, dict) else {"content": [], "structuredContent": result}


# --------------------------------------------------------------------------- #
# stdio transport
# --------------------------------------------------------------------------- #

_EOF = object()


class StdioMcpClient(_McpClientBase):
    """MCP client speaking JSON-RPC 2.0 to a spawned subprocess over stdin/stdout."""

    def __init__(self, cfg: dict[str, Any], *, timeout_s: float = 30.0) -> None:
        self.cfg = cfg
        self.timeout_s = float(timeout_s)
        self._deadline = time.monotonic() + self.timeout_s
        self._next_id = 0
        self._framed = str(cfg.get("framing", "")).lower() in ("content-length", "lsp")
        self._inbox: "queue.Queue[Any]" = queue.Queue()
        self._stderr_tail = b""
        self._write_lock = threading.Lock()
        self.server_info: dict[str, Any] = {}

        command = cfg.get("command")
        if not command:
            raise McpError("stdio MCP server needs a 'command'.")
        args = [str(a) for a in cfg.get("args") or []]
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in (cfg.get("env") or {}).items()})
        cwd = cfg.get("cwd")
        # On Windows, resolve npx -> npx.cmd etc. via PATHEXT; harmless elsewhere.
        resolved = shutil.which(str(command), path=env.get("PATH")) or str(command)
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                [resolved, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=str(Path(cwd).expanduser()) if cwd else None,
                **kwargs,
            )
        except OSError as exc:
            raise McpError(f"could not start MCP server {command!r}: {exc}") from exc
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    # -- reading ---------------------------------------------------------- #
    def _read_stdout(self) -> None:
        stream = self.proc.stdout
        assert stream is not None
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith(b"content-length:"):
                    try:
                        length = int(stripped.split(b":", 1)[1].strip())
                    except ValueError:
                        continue
                    while True:  # skip remaining headers up to the blank separator line
                        header = stream.readline()
                        if not header or not header.strip():
                            break
                    body = stream.read(length)
                    self._framed = True
                    self._deliver(body)
                    continue
                if stripped[:1] in (b"{", b"["):
                    self._deliver(stripped)
                # anything else is a diagnostic line printed by the server; ignore it
        except (OSError, ValueError):
            pass
        finally:
            self._inbox.put(_EOF)

    def _deliver(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8-sig", errors="replace"))
        except ValueError:
            return
        for item in msg if isinstance(msg, list) else [msg]:
            if isinstance(item, dict):
                self._inbox.put(item)

    def _read_stderr(self) -> None:
        stream = self.proc.stderr
        assert stream is not None
        try:
            for chunk in iter(lambda: stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096), b""):
                self._stderr_tail = (self._stderr_tail + chunk)[-4000:]
        except (OSError, ValueError):
            pass

    # -- writing ---------------------------------------------------------- #
    def _send(self, msg: dict[str, Any]) -> None:
        body = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        data = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body if self._framed else body + b"\n"
        stdin = self.proc.stdin
        assert stdin is not None
        try:
            with self._write_lock:
                stdin.write(data)
                stdin.flush()
        except (OSError, ValueError) as exc:
            raise McpError(f"MCP server stdin closed: {exc}{self._stderr_hint()}") from exc

    def _stderr_hint(self) -> str:
        tail = self._stderr_tail.decode("utf-8", errors="replace").strip()
        return f"\nserver stderr:\n{tail[-1500:]}" if tail else ""

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        req_id = self._next_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        while True:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(f"timed out after {self.timeout_s:g}s waiting for {method}{self._stderr_hint()}")
            try:
                item = self._inbox.get(timeout=remaining)
            except queue.Empty:
                continue
            if item is _EOF:
                code = self.proc.poll()
                if code is None:
                    with contextlib.suppress(Exception):
                        code = self.proc.wait(timeout=1)
                raise McpError(f"MCP server exited (code={code}) before answering {method}{self._stderr_hint()}")
            if "method" in item:
                if "id" in item:  # server-to-client request (ping, roots/list, ...)
                    self._answer_server_request(item)
                continue  # notifications (logging, progress) are ignored
            if item.get("id") == req_id:
                return _check_reply(item, method)

    def _answer_server_request(self, item: dict[str, Any]) -> None:
        method = item.get("method")
        if method == "ping":
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": item["id"], "result": {}}
        elif method == "roots/list":
            reply = {"jsonrpc": "2.0", "id": item["id"], "result": {"roots": []}}
        else:
            reply = {"jsonrpc": "2.0", "id": item["id"], "error": {"code": -32601, "message": "Method not found"}}
        with contextlib.suppress(Exception):
            self._send(reply)

    def close(self) -> None:
        proc = self.proc
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                assert proc.stdin is not None
                proc.stdin.close()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=3)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            with contextlib.suppress(Exception):
                if stream is not None:
                    stream.close()


# --------------------------------------------------------------------------- #
# Streamable HTTP transport
# --------------------------------------------------------------------------- #


def iter_sse_messages(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield JSON-RPC objects from the ``data:`` payloads of a text/event-stream."""
    data: list[str] = []

    def flush() -> Iterator[dict[str, Any]]:
        if not data:
            return
        payload = "\n".join(data)
        data.clear()
        try:
            msg = json.loads(payload)
        except ValueError:
            return
        for item in msg if isinstance(msg, list) else [msg]:
            if isinstance(item, dict):
                yield item

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            yield from flush()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    yield from flush()


class HttpMcpClient(_McpClientBase):
    """MCP client for Streamable HTTP (and plain JSON-RPC over HTTP POST) servers."""

    def __init__(self, cfg: dict[str, Any], *, timeout_s: float = 30.0, transport: Any = None) -> None:
        import httpx

        self.cfg = cfg
        self.url = str(cfg.get("url") or "")
        if not self.url:
            raise McpError("http MCP server needs a 'url'.")
        self.timeout_s = float(timeout_s)
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self.server_info: dict[str, Any] = {}
        self._next_id = 0
        self._headers = {str(k): str(v) for k, v in (cfg.get("headers") or {}).items()}
        kwargs: dict[str, Any] = {"timeout": httpx.Timeout(self.timeout_s), "follow_redirects": True}
        if transport is not None:
            kwargs["transport"] = transport
        self._http = httpx.Client(**kwargs)

    def _request_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        headers.update(self._headers)
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _post(self, msg: dict[str, Any], method: str) -> Any:
        import httpx

        req_id = msg.get("id")
        try:
            with self._http.stream("POST", self.url, json=msg, headers=self._request_headers()) as resp:
                sid = resp.headers.get("mcp-session-id")
                if sid:
                    self.session_id = sid
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")[:1500]
                    raise McpError(f"{method} failed: HTTP {resp.status_code} {body}".rstrip())
                if req_id is None:
                    return None
                ctype = resp.headers.get("content-type", "").lower()
                if "text/event-stream" in ctype:
                    for item in iter_sse_messages(resp.iter_lines()):
                        if item.get("id") == req_id and "method" not in item:
                            return _check_reply(item, method)
                    raise McpError(f"{method} failed: event stream ended without a reply")
                raw = resp.read()
        except httpx.TimeoutException as exc:
            raise McpError(f"timed out after {self.timeout_s:g}s waiting for {method}") from exc
        except httpx.HTTPError as exc:
            raise McpError(f"{method} failed: {exc}") from exc
        try:
            payload = json.loads(raw.decode("utf-8-sig"))
        except ValueError as exc:
            raise McpError(f"{method} failed: non-JSON reply {raw[:300]!r}") from exc
        for item in payload if isinstance(payload, list) else [payload]:
            if isinstance(item, dict) and item.get("id") == req_id:
                return _check_reply(item, method)
        raise McpError(f"{method} failed: reply did not contain id {req_id}")

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            msg["params"] = params
        result = self._post(msg, method)
        if method == "initialize" and isinstance(result, dict) and result.get("protocolVersion"):
            self.protocol_version = str(result["protocolVersion"])
        return result

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._post(msg, method)

    def close(self) -> None:
        if self.session_id:
            with contextlib.suppress(Exception):
                self._http.delete(self.url, headers=self._request_headers(), timeout=2)
        self._http.close()


# --------------------------------------------------------------------------- #
# High-level helpers
# --------------------------------------------------------------------------- #


def connect(cfg: dict[str, Any], *, timeout_s: float = 30.0, http_transport: Any = None) -> _McpClientBase:
    """Open and initialize a client for one server config entry."""
    client: _McpClientBase
    if server_transport(cfg) == "http":
        client = HttpMcpClient(cfg, timeout_s=timeout_s, transport=http_transport)
    else:
        client = StdioMcpClient(cfg, timeout_s=timeout_s)
    try:
        client.initialize()
    except BaseException:
        client.close()
        raise
    return client


def _allowed(cfg: dict[str, Any], tool: str) -> bool:
    allow = cfg.get("tools")
    if not isinstance(allow, list) or not allow or "*" in allow:
        return True
    return tool in allow


def list_server_tools(cfg: dict[str, Any], *, timeout_s: float = 30.0, http_transport: Any = None) -> list[dict[str, Any]]:
    with connect(cfg, timeout_s=timeout_s, http_transport=http_transport) as client:
        return [t for t in client.list_tools() if _allowed(cfg, str(t.get("name", "")))]


def call_server_tool(
    cfg: dict[str, Any],
    tool: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout_s: float = 60.0,
    http_transport: Any = None,
) -> dict[str, Any]:
    if not _allowed(cfg, tool):
        raise McpError(f"tool {tool!r} is not in this server's 'tools' allowlist")
    with connect(cfg, timeout_s=timeout_s, http_transport=http_transport) as client:
        return client.call_tool(tool, arguments)


def _schema_type(schema: Any) -> str:
    if not isinstance(schema, dict):
        return "any"
    if "enum" in schema and isinstance(schema["enum"], list):
        return "|".join(json.dumps(v) for v in schema["enum"][:6]) + ("|..." if len(schema["enum"]) > 6 else "")
    typ = schema.get("type")
    if isinstance(typ, list):
        return "|".join(str(t) for t in typ)
    if typ == "array":
        return f"{_schema_type(schema.get('items'))}[]"
    if typ:
        return str(typ)
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            return "|".join(_schema_type(s) for s in schema[key])
    return "any"


def summarize_params(schema: Any) -> str:
    """Compact ``name: type, opt?: type`` summary of a JSON Schema object."""
    if not isinstance(schema, dict):
        return ""
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    parts = []
    for name, sub in props.items():
        mark = "" if name in required else "?"
        parts.append(f"{name}{mark}: {_schema_type(sub)}")
    return ", ".join(parts)


def format_tools(tools: list[dict[str, Any]]) -> str:
    lines = []
    for tool in tools:
        lines.append(f"{tool.get('name')}({summarize_params(tool.get('inputSchema'))})")
        desc = " ".join(str(tool.get("description") or "").split())
        if desc:
            lines.append(f"    {desc[:300]}{'...' if len(desc) > 300 else ''}")
    return "\n".join(lines)


def format_call_result(result: dict[str, Any]) -> str:
    """Render a tools/call result as plain text suitable for piping."""
    chunks: list[str] = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            chunks.append(json.dumps(item, ensure_ascii=False))
            continue
        kind = item.get("type")
        if kind == "text":
            chunks.append(str(item.get("text", "")))
        elif kind in ("image", "audio"):
            size = len(str(item.get("data", ""))) * 3 // 4
            chunks.append(f"[{kind}: {item.get('mimeType', 'unknown')}, ~{size} bytes; use --raw for base64 data]")
        elif kind == "resource":
            res = item.get("resource") or {}
            chunks.append(str(res.get("text")) if "text" in res else f"[resource: {res.get('uri', '')}]")
        elif kind == "resource_link":
            chunks.append(f"[resource_link: {item.get('uri', '')}]")
        else:
            chunks.append(json.dumps(item, ensure_ascii=False))
    if not chunks and result.get("structuredContent") is not None:
        chunks.append(json.dumps(result["structuredContent"], indent=2, ensure_ascii=False))
    return "\n".join(chunks)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def add_mcp_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the list/tools/call subcommands to *parser* (used by ``agentopt mcp``)."""
    sub = parser.add_subparsers(dest="mcp_command", required=True)

    def common(p: argparse.ArgumentParser, timeout: int | None) -> None:
        p.add_argument(
            "--config", dest="mcp_bridge_config", type=Path, default=None,
            help="MCP config JSON (default: $AGENTOPT_MCP_CONFIG or ~/.agentopt/mcp.json).",
        )
        if timeout is not None:
            p.add_argument(
                "--timeout", dest="mcp_timeout", type=float, default=float(timeout),
                help=f"Seconds to wait for the server (default: {timeout}).",
            )

    p_list = sub.add_parser("list", help="List configured MCP servers and their transport.")
    common(p_list, None)
    p_list.add_argument("--json", dest="mcp_json", action="store_true", help="Emit JSON.")

    p_tools = sub.add_parser("tools", help="List a server's tools with compact parameter summaries.")
    p_tools.add_argument("server", help="Server name from the config.")
    common(p_tools, 30)
    p_tools.add_argument("--json", dest="mcp_json", action="store_true", help="Emit full tool JSON schemas.")

    p_call = sub.add_parser("call", help="Call a tool and print its output.")
    p_call.add_argument("server", help="Server name from the config.")
    p_call.add_argument("tool", help="Tool name.")
    p_call.add_argument("args_json", nargs="?", default=None, help="Tool arguments as a JSON object ('-' reads stdin).")
    p_call.add_argument("--args-file", type=Path, help="Read the arguments JSON object from this file.")
    common(p_call, 60)
    p_call.add_argument("--raw", action="store_true", help="Print the full JSON-RPC result instead of text.")


def _load(args: argparse.Namespace) -> tuple[Path | None, dict[str, Any]]:
    explicit = getattr(args, "mcp_bridge_config", None)
    path = discover_mcp_config_path(explicit)
    return path, load_mcp_servers(path) if path is not None else {}


def _server(args: argparse.Namespace) -> dict[str, Any]:
    path, servers = _load(args)
    if not servers:
        where = path or "~/.agentopt/mcp.json"
        raise McpError(f"no MCP servers configured (looked in {where}; set --config or AGENTOPT_MCP_CONFIG)")
    if args.server not in servers:
        raise McpError(f"unknown MCP server {args.server!r}; configured: {', '.join(sorted(servers))}")
    return servers[args.server]


def _parse_call_args(args: argparse.Namespace) -> dict[str, Any]:
    text: str | None = None
    if args.args_file is not None:
        text = Path(args.args_file).expanduser().read_text(encoding="utf-8-sig")
    elif args.args_json == "-":
        text = sys.stdin.read()
    elif args.args_json is not None:
        text = args.args_json
    if text is None or not text.strip():
        return {}
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise McpError(f"tool arguments are not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise McpError("tool arguments must be a JSON object")
    return value


def _write(text: str) -> None:
    out = sys.stdout
    try:
        out.write(text)
    except UnicodeEncodeError:  # e.g. legacy Windows code pages
        out.buffer.write(text.encode("utf-8", errors="replace"))  # type: ignore[attr-defined]
    if not text.endswith("\n"):
        out.write("\n")
    out.flush()


def run_mcp_command(args: argparse.Namespace, *, http_transport: Any = None) -> int:
    """Execute a parsed ``agentopt mcp`` command. Returns the process exit code."""
    cmd = args.mcp_command
    if cmd == "list":
        _, servers = _load(args)
        rows = [{"name": name, "transport": server_transport(cfg)} for name, cfg in sorted(servers.items())]
        if args.mcp_json:
            _write(json.dumps(rows, indent=2))
        elif rows:
            width = max(len(r["name"]) for r in rows)
            _write("\n".join(f"{r['name'].ljust(width)}  {r['transport']}" for r in rows))
        return 0
    if cmd == "tools":
        tools = list_server_tools(_server(args), timeout_s=args.mcp_timeout, http_transport=http_transport)
        _write(json.dumps(tools, indent=2, ensure_ascii=False) if args.mcp_json else format_tools(tools))
        return 0
    if cmd == "call":
        cfg = _server(args)
        result = call_server_tool(
            cfg, args.tool, _parse_call_args(args), timeout_s=args.mcp_timeout, http_transport=http_transport
        )
        _write(json.dumps(result, indent=2, ensure_ascii=False) if args.raw else format_call_result(result))
        return 1 if result.get("isError") else 0
    raise McpError(f"unknown mcp command {cmd!r}")


def main(argv: list[str] | None = None) -> None:
    """Standalone entry point: ``python -m agentopt.mcp_bridge list|tools|call ...``."""
    parser = argparse.ArgumentParser(prog="agentopt mcp", description="Shell bridge to configured MCP servers.")
    add_mcp_arguments(parser)
    args = parser.parse_args(argv)
    try:
        code = run_mcp_command(args)
    except KeyboardInterrupt:
        code = 130
    except (McpError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
