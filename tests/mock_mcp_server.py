"""Tiny stdio MCP server used by tests/test_mcp_bridge.py (stdlib only, cross-platform).

Accepts newline-delimited JSON and Content-Length framed requests, replies in the same
framing (or always framed with --content-length), prints stray diagnostic lines on
stdout, sends a notification and a server-to-client ping, and paginates tools/list.
"""

from __future__ import annotations

import json
import os
import sys

FORCE_FRAMED = "--content-length" in sys.argv
OUT = sys.stdout.buffer
IN = sys.stdin.buffer

TOOLS = [
    {
        "name": "echo",
        "description": "Echo text back.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "upper": {"type": "boolean"}},
            "required": ["text"],
        },
    },
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
    {"name": "env", "description": "Return MOCK_TOKEN and cwd.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "fail", "description": "Always reports a tool error.", "inputSchema": {"type": "object"}},
]


def write_raw(text: str) -> None:
    OUT.write(text.encode("utf-8"))
    OUT.flush()


def send(msg: dict, framed: bool) -> None:
    body = json.dumps(msg).encode("utf-8")
    if framed or FORCE_FRAMED:
        OUT.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    else:
        OUT.write(body + b"\n")
    OUT.flush()


def read_message() -> tuple[dict | None, bool]:
    while True:
        line = IN.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1])
            while IN.readline().strip():
                pass
            return json.loads(IN.read(length)), True
        return json.loads(stripped), False


def handle(msg: dict, framed: bool, state: dict) -> None:
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        write_raw("mock-mcp: initializing (diagnostic, not JSON)\n")
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": msg["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock", "version": "1"},
        }}, framed)
    elif method == "notifications/initialized":
        state["initialized"] = True
    elif mid is None or "method" not in msg:
        return  # other notifications, or replies to our ping
    elif not state.get("initialized"):
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32002, "message": "not initialized"}}, framed)
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": "srv-ping", "method": "ping"}, framed)
        cursor = (msg.get("params") or {}).get("cursor")
        if cursor == "page2":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS[1:]}}, framed)
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS[:1], "nextCursor": "page2"}}, framed)
    elif method == "tools/call":
        params = msg.get("params") or {}
        name, args = params.get("name"), params.get("arguments") or {}
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "working"}}, framed)
        write_raw("[mock] stray log line on stdout\n")
        if name == "echo":
            text = str(args.get("text", ""))
            result = {"content": [{"type": "text", "text": text.upper() if args.get("upper") else text}]}
        elif name == "add":
            total = args["a"] + args["b"]
            result = {"content": [{"type": "text", "text": str(total)}], "structuredContent": {"sum": total}}
        elif name == "env":
            result = {"content": [{"type": "text", "text": json.dumps({"token": os.environ.get("MOCK_TOKEN"), "cwd": os.getcwd()})}]}
        elif name == "fail":
            result = {"content": [{"type": "text", "text": "boom"}], "isError": True}
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}, framed)
            return
        send({"jsonrpc": "2.0", "id": mid, "result": result}, framed)
    else:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "Method not found"}}, framed)


def main() -> None:
    write_raw("mock-mcp server starting\n")
    sys.stderr.write("mock-mcp: stderr diagnostics\n")
    sys.stderr.flush()
    state: dict = {}
    while True:
        msg, framed = read_message()
        if msg is None:
            return
        handle(msg, framed, state)


if __name__ == "__main__":
    main()
