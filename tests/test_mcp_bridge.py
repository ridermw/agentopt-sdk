"""Offline tests for the `agentopt mcp` shell bridge (stdio + Streamable HTTP MCP transports)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest

from test_harness import FakeClient

from agentopt.bash import run_bash_sync
from agentopt.cli import main as cli_main
from agentopt.config import RuntimeConfig, discover_mcp_config_path, load_mcp_servers
from agentopt.harness import AgentOptHarness
from agentopt.mcp_bridge import (
    HttpMcpClient,
    McpError,
    StdioMcpClient,
    call_server_tool,
    format_call_result,
    iter_sse_messages,
    list_server_tools,
    server_transport,
    summarize_params,
)

MOCK = Path(__file__).with_name("mock_mcp_server.py")
REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def stdio_cfg(*extra: str, **kw: Any) -> dict[str, Any]:
    return {"command": sys.executable, "args": ["-u", str(MOCK), *extra], **kw}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTOPT_MCP_CONFIG", raising=False)


# --------------------------------------------------------------------------- #
# Config discovery
# --------------------------------------------------------------------------- #


def test_config_discovery_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert discover_mcp_config_path() is None
    assert load_mcp_servers() == {}

    default = tmp_path / "home" / "mcp.json"
    default.parent.mkdir(parents=True)
    default.write_text(json.dumps({"mcpServers": {"a": {"command": "x"}}}), encoding="utf-8")
    assert discover_mcp_config_path() == default
    assert list(load_mcp_servers()) == ["a"]

    env_cfg = tmp_path / "env.json"
    env_cfg.write_text(json.dumps({"b": {"url": "http://127.0.0.1:1/mcp"}}), encoding="utf-8")
    monkeypatch.setenv("AGENTOPT_MCP_CONFIG", str(env_cfg))
    assert list(load_mcp_servers()) == ["b"]

    explicit = tmp_path / "explicit.json"
    explicit.write_text(json.dumps({"c": {"command": "y"}}), encoding="utf-8")
    assert list(load_mcp_servers(explicit)) == ["c"]
    with pytest.raises(FileNotFoundError):
        load_mcp_servers(tmp_path / "missing.json")
    assert server_transport({"url": "http://x"}) == "http"
    assert server_transport({"command": "x"}) == "stdio"


# --------------------------------------------------------------------------- #
# stdio transport against a real subprocess
# --------------------------------------------------------------------------- #


def test_stdio_handshake_pagination_and_call() -> None:
    tools = list_server_tools(stdio_cfg(), timeout_s=30)
    assert [t["name"] for t in tools] == ["echo", "add", "env", "fail"]  # two pages merged

    res = call_server_tool(stdio_cfg(), "echo", {"text": "hi", "upper": True}, timeout_s=30)
    assert format_call_result(res) == "HI"
    res = call_server_tool(stdio_cfg(), "add", {"a": 2, "b": 3}, timeout_s=30)
    assert res["structuredContent"] == {"sum": 5}


@pytest.mark.parametrize("cfg", [stdio_cfg("--content-length"), stdio_cfg(framing="content-length")])
def test_stdio_content_length_framing(cfg: dict[str, Any]) -> None:
    res = call_server_tool(cfg, "echo", {"text": "framed"}, timeout_s=30)
    assert format_call_result(res) == "framed"
    assert len(list_server_tools(cfg, timeout_s=30)) == 4


def test_stdio_env_cwd_and_allowlist(tmp_path: Path) -> None:
    cfg = stdio_cfg(env={"MOCK_TOKEN": "t0k"}, cwd=str(tmp_path), tools=["env", "echo"])
    out = json.loads(format_call_result(call_server_tool(cfg, "env", timeout_s=30)))
    assert out["token"] == "t0k"
    assert Path(out["cwd"]).resolve() == tmp_path.resolve()
    assert [t["name"] for t in list_server_tools(cfg, timeout_s=30)] == ["echo", "env"]
    with pytest.raises(McpError, match="allowlist"):
        call_server_tool(cfg, "add", {"a": 1, "b": 1}, timeout_s=30)


def test_stdio_errors_and_clean_shutdown() -> None:
    with pytest.raises(McpError, match="Unknown tool"):
        call_server_tool(stdio_cfg(), "nope", timeout_s=30)
    assert call_server_tool(stdio_cfg(), "fail", timeout_s=30)["isError"] is True

    client = StdioMcpClient(stdio_cfg(), timeout_s=30)
    client.initialize()
    client.close()
    assert client.proc.poll() is not None


def test_stdio_timeout_and_early_exit() -> None:
    hang = {"command": sys.executable, "args": ["-c", "import time; time.sleep(30)"]}
    client = StdioMcpClient(hang, timeout_s=1)
    with pytest.raises(McpError, match="timed out"):
        client.initialize()
    client.close()
    assert client.proc.poll() is not None

    dead = {"command": sys.executable, "args": ["-c", "import sys; sys.stderr.write('bad config'); sys.exit(3)"]}
    client = StdioMcpClient(dead, timeout_s=10)
    with pytest.raises(McpError, match="exited"):
        client.initialize()
    client.close()

    with pytest.raises(McpError, match="could not start"):
        StdioMcpClient({"command": "definitely-not-a-real-mcp-binary-xyz"}, timeout_s=5)


# --------------------------------------------------------------------------- #
# Streamable HTTP transport
# --------------------------------------------------------------------------- #


class FakeHttpMcp:
    """Minimal Streamable HTTP MCP server logic shared by MockTransport and the loopback server."""

    TOOLS = [{"name": "search", "description": "Search docs.", "inputSchema": {
        "type": "object", "properties": {"q": {"type": "string"}, "k": {"type": "integer"}}, "required": ["q"]}}]

    def __init__(self, sse: bool) -> None:
        self.sse = sse
        self.seen: list[tuple[str, str | None, dict[str, str]]] = []

    def handle(self, method: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        headers = {k.lower(): v for k, v in headers.items()}
        if method == "DELETE":
            self.seen.append(("DELETE", headers.get("mcp-session-id"), headers))
            return 200, {}, b""
        msg = json.loads(body)
        self.seen.append((msg.get("method", ""), headers.get("mcp-session-id"), headers))
        if "text/event-stream" not in headers.get("accept", ""):
            return 406, {}, b"need event-stream accept"
        if msg.get("method") != "initialize" and headers.get("mcp-session-id") != "sess-123":
            return 400, {}, b"missing session"
        if "id" not in msg:
            return 202, {}, b""
        m = msg["method"]
        if m == "initialize":
            result: Any = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "fake"}}
        elif m == "tools/list":
            result = {"tools": self.TOOLS}
        elif m == "tools/call":
            q = msg["params"]["arguments"].get("q")
            result = {"content": [{"type": "text", "text": f"results for {q}"}]}
        else:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "nope"}}
            return 200, {"content-type": "application/json"}, json.dumps(reply).encode()
        reply = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
        out_headers = {"mcp-session-id": "sess-123"} if m == "initialize" else {}
        if self.sse:
            note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
            body_out = f"event: message\ndata: {json.dumps(note)}\n\nevent: message\ndata: {json.dumps(reply)}\n\n"
            out_headers["content-type"] = "text/event-stream"
            return 200, out_headers, body_out.encode()
        out_headers["content-type"] = "application/json"
        return 200, out_headers, json.dumps(reply).encode()


def mock_transport(fake: FakeHttpMcp) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        status, headers, body = fake.handle(request.method, dict(request.headers), request.content)
        return httpx.Response(status, headers=headers, content=body)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("sse", [False, True])
def test_http_json_and_sse_with_session_id(sse: bool) -> None:
    fake = FakeHttpMcp(sse=sse)
    cfg = {"url": "http://mcp.test/mcp", "headers": {"Authorization": "Bearer abc"}}
    tools = list_server_tools(cfg, timeout_s=10, http_transport=mock_transport(fake))
    assert tools[0]["name"] == "search"
    res = call_server_tool(cfg, "search", {"q": "mcp"}, timeout_s=10, http_transport=mock_transport(fake))
    assert format_call_result(res) == "results for mcp"

    methods = [m for m, _, _ in fake.seen]
    assert methods[:3] == ["initialize", "notifications/initialized", "tools/list"]
    assert all(sid == "sess-123" for m, sid, _ in fake.seen if m != "initialize")
    assert all(h.get("authorization") == "Bearer abc" for _, _, h in fake.seen)
    assert fake.seen[2][2].get("mcp-protocol-version") == "2025-06-18"
    assert "DELETE" in methods  # session terminated on close


def test_http_errors() -> None:
    fake = FakeHttpMcp(sse=False)
    client = HttpMcpClient({"url": "http://mcp.test/mcp"}, timeout_s=5, transport=mock_transport(fake))
    with pytest.raises(McpError, match="HTTP 400"):
        client.request("tools/list")  # no session yet
    client.initialize()
    with pytest.raises(McpError, match="nope"):
        client.request("resources/list")
    client.close()


def test_sse_parser_handles_multiline_and_noise() -> None:
    lines = [": comment", "event: message", 'data: {"jsonrpc":"2.0",', 'data: "id":1,"result":{}}', "", "data: not json", ""]
    assert list(iter_sse_messages(lines)) == [{"jsonrpc": "2.0", "id": 1, "result": {}}]


def test_summaries_and_result_formatting() -> None:
    schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
                       "mode": {"enum": ["a", "b"]}},
        "required": ["q"],
    }
    assert summarize_params(schema) == 'q: string, tags?: string[], mode?: "a"|"b"'
    res = {"content": [{"type": "image", "data": "AAAA", "mimeType": "image/png"},
                       {"type": "resource", "resource": {"uri": "file:///x", "text": "body"}}]}
    out = format_call_result(res)
    assert "[image: image/png" in out and "body" in out
    assert json.loads(format_call_result({"content": [], "structuredContent": {"x": 1}})) == {"x": 1}


# --------------------------------------------------------------------------- #
# CLI end to end
# --------------------------------------------------------------------------- #


@pytest.fixture
def loopback_http() -> Iterator[str]:
    fake = FakeHttpMcp(sse=True)

    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            status, headers, out = fake.handle(self.command, dict(self.headers), body)
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        do_POST = _serve
        do_DELETE = _serve

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def config_file(tmp_path: Path, loopback_http: str) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {"mock": stdio_cfg(), "web": {"url": loopback_http}}}), encoding="utf-8"
    )
    return path


def run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exc:
        cli_main(argv)
    captured = capsys.readouterr()
    return int(exc.value.code or 0), captured.out, captured.err


def test_cli_list(config_file: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    code, out, _ = run_cli(["mcp", "list", "--config", str(config_file)], capsys)
    assert code == 0
    assert out.split() == ["mock", "stdio", "web", "http"]
    monkeypatch.setenv("AGENTOPT_MCP_CONFIG", str(config_file))
    code, out, _ = run_cli(["mcp", "list", "--json"], capsys)
    assert json.loads(out) == [{"name": "mock", "transport": "stdio"}, {"name": "web", "transport": "http"}]


def test_cli_tools(config_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run_cli(["mcp", "tools", "mock", "--config", str(config_file)], capsys)
    assert code == 0
    assert "echo(text: string, upper?: boolean)" in out
    assert "Add two numbers." in out
    code, out, _ = run_cli(["mcp", "tools", "web", "--config", str(config_file), "--json", "--timeout", "10"], capsys)
    assert json.loads(out)[0]["inputSchema"]["required"] == ["q"]


def test_cli_call(config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = ["--config", str(config_file)]
    code, out, _ = run_cli(["mcp", "call", "mock", "echo", '{"text": "hello"}', *cfg], capsys)
    assert (code, out) == (0, "hello\n")

    args_file = tmp_path / "args.json"
    args_file.write_text(json.dumps({"a": 1.5, "b": 2}), encoding="utf-8")
    code, out, _ = run_cli(["mcp", "call", "mock", "add", "--args-file", str(args_file), "--raw", *cfg], capsys)
    assert code == 0 and json.loads(out)["structuredContent"] == {"sum": 3.5}

    code, out, _ = run_cli(["mcp", "call", "web", "search", '{"q": "x"}', *cfg], capsys)
    assert (code, out) == (0, "results for x\n")

    code, out, _ = run_cli(["mcp", "call", "mock", "fail", *cfg], capsys)
    assert (code, out) == (1, "boom\n")

    code, _, err = run_cli(["mcp", "call", "missing", "echo", "{}", *cfg], capsys)
    assert code == 1 and "unknown MCP server" in err
    code, _, err = run_cli(["mcp", "call", "mock", "echo", "[1]", *cfg], capsys)
    assert code == 1 and "JSON object" in err


def test_cli_call_subprocess_with_stdin_args(config_file: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_SRC), env.get("PYTHONPATH", "")])
    env["AGENTOPT_MCP_CONFIG"] = str(config_file)
    proc = subprocess.run(
        [sys.executable, "-m", "agentopt.mcp_bridge", "call", "mock", "echo", "-"],
        input='{"text": "piped", "upper": true}',
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "PIPED"


async def test_harness_shell_reaches_bridge(tmp_path: Path, config_file: Path) -> None:
    """The cli-mode shell env points `agentopt mcp` at the exact config the harness was given."""
    servers = load_mcp_servers(config_file)
    cfg = RuntimeConfig(workdir=tmp_path, permission_mode="auto", mcp_servers=servers, mcp_config_path=config_file)
    async with AgentOptHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: FakeClient([])) as harness:
        env = harness._shell_env
        assert env is not None and env["AGENTOPT_MCP_CONFIG"] == str(config_file.resolve())
        if shutil.which("agentopt", path=env["PATH"]) is None:
            pytest.skip("agentopt console script not installed in this environment")
        res = run_bash_sync("agentopt mcp list", workdir=tmp_path, timeout_s=60, shell=harness.shell_spec, env=env)
        assert res.exit_code == 0, res.raw_output
        assert "mock" in res.raw_output and "web" in res.raw_output
