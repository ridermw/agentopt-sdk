"""Offline tests for MCP server pass-through (Resource2Skill-style tool access)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import shellcompat as sh

from agentopt.cli import _build_parser, _load_mcp_from_args
from agentopt.config import RuntimeConfig, load_mcp_config, normalize_mcp_servers
from agentopt.harness import AgentOptHarness
from agentopt.permissions import PermissionPolicy


class _Session:
    def __init__(self, params: dict[str, Any]) -> None:
        self.session_id = "s-0"
        self.params = params
        self._listeners: list[Any] = []

    def on(self, fn: Any) -> Any:
        self._listeners.append(fn)
        return lambda: None

    async def disconnect(self) -> None:
        pass

    async def send_and_wait(self, prompt: str) -> Any:
        for fn in list(self._listeners):
            fn({"type": "assistant.message", "data": {"content": "ok", "toolRequests": []}})
        return SimpleNamespace(data=SimpleNamespace(content="ok"))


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


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path / "home"))


def test_installed_sdk_create_session_accepts_mcp_servers_option() -> None:
    from copilot import CopilotClient
    from copilot.client import SessionMcpOptions

    params = inspect.signature(CopilotClient.create_session).parameters
    assert "mcp" in params
    assert "servers" in SessionMcpOptions.__annotations__


def test_sdk_tool_filter_accepts_mcp_wildcard() -> None:
    from copilot._mode import _normalize_tool_filter, _validate_tool_filter_list

    tools = _normalize_tool_filter(["custom:bash", "mcp:*"])
    _validate_tool_filter_list("available_tools", tools)


def test_normalize_mcp_servers_accepts_wrapped_and_direct_layouts(tmp_path: Path) -> None:
    wrapped = {"mcpServers": {"docs": {"command": "docs-mcp", "args": ["--stdio"]}}}
    direct = {"web": {"type": "http", "url": "https://example.com/mcp", "tools": ["search"]}}
    assert normalize_mcp_servers(wrapped) == {"docs": {"command": "docs-mcp", "args": ["--stdio"], "tools": ["*"]}}
    assert normalize_mcp_servers(direct)["web"]["tools"] == ["search"]

    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(wrapped), encoding="utf-8")
    assert "docs" in load_mcp_config(path)

    with pytest.raises(ValueError):
        normalize_mcp_servers({"bad": {"args": []}})
    with pytest.raises(ValueError):
        normalize_mcp_servers({"bad": "not-an-object"})


async def test_harness_passes_mcp_servers_and_exposes_mcp_tools(tmp_path: Path) -> None:
    servers = {"docs": {"command": "docs-mcp", "tools": ["*"]}}
    client = _Client()
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto", mcp_servers=servers)
    async with AgentOptHarness(
        cfg,
        session_dir=tmp_path / "sess",
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: client,
    ) as harness:
        await harness.run("hi")
    params = client.sessions[0].params
    assert params["mcp"] == {"servers": servers}
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}", "mcp:*"]
    assert cfg.to_dict()["mcp_servers"] == ["docs"]


async def test_harness_without_mcp_keeps_bash_only(tmp_path: Path) -> None:
    client = _Client()
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto")
    async with AgentOptHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client) as harness:
        await harness.run("hi")
    params = client.sessions[0].params
    assert "mcp" not in params
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]


async def test_harness_kwarg_overrides_config(tmp_path: Path) -> None:
    client = _Client()
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto")
    servers = {"x": {"command": "x", "tools": ["*"]}}
    async with AgentOptHarness(
        cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client, mcp_servers=servers
    ) as harness:
        await harness.run("hi")
    assert client.sessions[0].params["mcp"]["servers"] == servers


def test_cli_mcp_config_flags(tmp_path: Path) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"docs": {"command": "docs-mcp"}}}), encoding="utf-8")
    parser = _build_parser()
    top = parser.parse_args(["--mcp-config", str(path), "-p", "hi"])
    assert _load_mcp_from_args(top) == {"docs": {"command": "docs-mcp", "tools": ["*"]}}
    ev = parser.parse_args(["eval", "--suite", "s.jsonl", "--mcp-config", str(path)])
    assert _load_mcp_from_args(ev) is not None
    # Top-level flag is not clobbered by the subcommand default.
    ev2 = parser.parse_args(["--mcp-config", str(path), "eval", "--suite", "s.jsonl"])
    assert ev2.mcp_config == path
    assert _load_mcp_from_args(parser.parse_args(["eval", "--suite", "s.jsonl"])) is None
