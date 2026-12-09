"""Offline tests for MCP server pass-through (Resource2Skill-style tool access)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import shellcompat as sh

from agentopt.bash import run_bash_sync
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
    monkeypatch.delenv("AGENTOPT_MCP_CONFIG", raising=False)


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


async def test_harness_native_mode_passes_mcp_servers_and_exposes_mcp_tools(tmp_path: Path) -> None:
    servers = {"docs": {"command": "docs-mcp", "tools": ["*"]}}
    client = _Client()
    cfg = RuntimeConfig(
        model="auto", workdir=tmp_path, permission_mode="auto", mcp_servers=servers, mcp_mode="native"
    )
    async with AgentOptHarness(
        cfg,
        session_dir=tmp_path / "sess",
        permission_policy=PermissionPolicy(mode="auto"),
        client_factory=lambda _: client,
    ) as harness:
        await harness.run("hi")
        assert harness._shell_env is None
    params = client.sessions[0].params
    assert params["mcp"] == {"servers": servers}
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}", "mcp:*"]
    assert "agentopt mcp" not in params["system_message"]["content"]
    assert cfg.to_dict()["mcp_servers"] == ["docs"]
    assert cfg.to_dict()["mcp_mode"] == "native"


async def test_harness_cli_mode_is_default_and_keeps_one_tool(tmp_path: Path) -> None:
    servers = {"docs": {"command": "docs-mcp", "tools": ["*"]}, "web": {"url": "https://example.com/mcp"}}
    client = _Client()
    cfg = RuntimeConfig(model="auto", workdir=tmp_path, permission_mode="auto", mcp_servers=servers)
    assert cfg.mcp_mode == "cli"
    async with AgentOptHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client) as harness:
        await harness.run("hi")
        env = harness._shell_env
    params = client.sessions[0].params
    assert "mcp" not in params
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]
    assert len(params["tools"]["definitions"]) == 1
    prompt = params["system_message"]["content"]
    assert "`agentopt mcp`" in prompt and "docs, web." in prompt
    # Programmatic servers are persisted so the shell bridge sees exactly the same set.
    assert env is not None
    written = json.loads(Path(env["AGENTOPT_MCP_CONFIG"]).read_text(encoding="utf-8"))
    assert written == {"mcpServers": servers}


async def test_harness_cli_mode_points_shell_at_explicit_config(tmp_path: Path) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"docs": {"command": "docs-mcp"}}}), encoding="utf-8")
    client = _Client()
    cfg = RuntimeConfig(
        model="auto", workdir=tmp_path, permission_mode="auto",
        mcp_servers=load_mcp_config(path), mcp_config_path=path,
    )
    async with AgentOptHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client) as harness:
        await harness.run("hi")
        env = harness._shell_env
        spec = harness.shell_spec
    assert env is not None and env["AGENTOPT_MCP_CONFIG"] == str(path.resolve())
    assert "mcp" not in client.sessions[0].params
    # A real shell command run with the harness env sees the exact config path.
    cmd = "$env:AGENTOPT_MCP_CONFIG" if sh.IS_PS else 'echo "$AGENTOPT_MCP_CONFIG"'
    res = run_bash_sync(cmd, workdir=tmp_path, shell=spec, env=env)
    assert str(path.resolve()) in res.raw_output


def test_invalid_mcp_mode_rejected(tmp_path: Path) -> None:
    cfg = RuntimeConfig(workdir=tmp_path, mcp_mode="bogus")
    with pytest.raises(ValueError):
        AgentOptHarness(cfg, session_dir=tmp_path / "sess", client_factory=lambda _: _Client())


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
    params = client.sessions[0].params
    assert "mcp" not in params  # default cli mode
    assert params["tools"]["available_tools"] == [f"custom:{sh.TOOL}"]
    assert "x." in params["system_message"]["content"]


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


def test_cli_mcp_native_flag_and_auto_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentopt.cli import _mcp_runtime_kwargs

    parser = _build_parser()
    assert _mcp_runtime_kwargs(parser.parse_args(["-p", "hi"])) == {
        "mcp_servers": None, "mcp_mode": "cli", "mcp_config_path": None,
    }
    default = tmp_path / "home" / "mcp.json"
    default.parent.mkdir(parents=True, exist_ok=True)
    default.write_text(json.dumps({"docs": {"command": "docs-mcp"}}), encoding="utf-8")
    kw = _mcp_runtime_kwargs(parser.parse_args(["-p", "hi"]))
    assert kw["mcp_mode"] == "cli" and list(kw["mcp_servers"]) == ["docs"]
    assert kw["mcp_config_path"] == default.resolve()

    assert _mcp_runtime_kwargs(parser.parse_args(["--mcp-native", "-p", "hi"]))["mcp_mode"] == "native"
    ev = parser.parse_args(["eval", "--suite", "s.jsonl", "--mcp-native"])
    assert _mcp_runtime_kwargs(ev)["mcp_mode"] == "native"
    ev2 = parser.parse_args(["--mcp-native", "eval", "--suite", "s.jsonl"])
    assert _mcp_runtime_kwargs(ev2)["mcp_mode"] == "native"
    assert _mcp_runtime_kwargs(parser.parse_args(["eval", "--suite", "s.jsonl"]))["mcp_mode"] == "cli"
