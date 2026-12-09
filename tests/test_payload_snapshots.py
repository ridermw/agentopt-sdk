"""Inner-ring wire-payload snapshot invariants for AgentOptHarness.create_session().

Guards against accidental prompt bloat, extra tools, ambient discovery, or
auto-compaction creeping into the minimal default harness loop.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentopt.bash import resolve_shell
from agentopt.config import RuntimeConfig
from agentopt.harness import AgentOptHarness
from agentopt.skills import LocalSkillProvider
from test_harness import FakeClient


async def _capture_create_session_params(
    tmp_path: Path,
    *,
    shell: str = "auto",
    mcp_servers: dict | None = None,
    mcp_mode: str = "cli",
    enable_view_media: bool = False,
    skill_provider: LocalSkillProvider | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    client = FakeClient([[{"reply": "ok"}]])
    cfg = RuntimeConfig(
        workdir=tmp_path,
        shell=shell,
        mcp_servers=mcp_servers,
        mcp_mode=mcp_mode,
        enable_view_media=enable_view_media,
        reasoning_effort=reasoning_effort,
    )
    async with AgentOptHarness(
        cfg, session_dir=tmp_path / "sess", client_factory=lambda _: client, skill_provider=skill_provider
    ) as harness:
        res = await harness.run("hi")
        assert res.reply == "ok"
    assert len(client.sessions) == 1
    return client.sessions[0].params


async def test_default_payload_invariants(tmp_path):
    tool_name = resolve_shell("auto").tool_name
    params = await _capture_create_session_params(tmp_path, shell="auto")

    assert params["enable_config_discovery"] is False
    assert params["instructions"] == {"skip_custom_instructions": True}
    assert params["hooks"] == {"enable_repository_hooks": False, "enable_host_hooks": False}
    assert params["state"] == {
        "infinite_sessions": {"enabled": False},
        "memory": {"enabled": False},
        "enable_cross_session_store": False,
        "skip_embedding_retrieval": True,
    }
    assert params["skills"] == {"enabled": False}
    assert params["github"] == {"fetch_managed_settings": True}
    assert params["events"] == {"streaming": True}
    assert "mcp" not in params
    assert "inference" not in params

    # Strict 1-tool inner ring.
    assert params["tools"]["available_tools"] == [f"custom:{tool_name}"]
    assert [d.name for d in params["tools"]["definitions"]] == [tool_name]

    # Minimal replaced system prompt (~200 words, zero provenance bloat on normal turns).
    sys_msg = params["system_message"]
    assert sys_msg["mode"] == "replace"
    words = sys_msg["content"].split()
    assert 100 <= len(words) <= 260, f"unexpected system prompt word count: {len(words)}"
    assert "Native reasoning resets on reload" not in sys_msg["content"]


async def test_default_powershell_payload_invariants(tmp_path):
    if shutil.which("pwsh") is None and shutil.which("powershell") is None:
        pytest.skip("PowerShell not installed")
    params = await _capture_create_session_params(tmp_path, shell="pwsh")
    assert params["tools"]["available_tools"] == ["custom:powershell"]
    assert [d.name for d in params["tools"]["definitions"]] == ["powershell"]
    assert "powershell" in params["system_message"]["content"]
    assert "mcp" not in params


async def test_skills_provider_payload_invariants(tmp_path):
    tool_name = resolve_shell("auto").tool_name
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: demo skill\n---\nUse demo.\n", encoding="utf-8")
    provider = LocalSkillProvider.from_paths([tmp_path / "skills"])

    params = await _capture_create_session_params(tmp_path, shell="auto", skill_provider=provider)
    assert params["tools"]["available_tools"] == [f"custom:{tool_name}", "skill"]
    assert params["skills"]["enabled"] is True
    assert params["skills"]["provider"] is provider
    assert "demo" in params["system_message"]["content"]


async def test_mcp_cli_vs_native_payload_invariants(tmp_path):
    tool_name = resolve_shell("auto").tool_name
    servers = {"demo": {"type": "stdio", "command": "echo", "args": []}}

    cli_params = await _capture_create_session_params(tmp_path, shell="auto", mcp_servers=servers, mcp_mode="cli")
    assert cli_params["tools"]["available_tools"] == [f"custom:{tool_name}"]
    assert "mcp" not in cli_params
    assert "agentopt mcp" in cli_params["system_message"]["content"]

    native_params = await _capture_create_session_params(tmp_path, shell="auto", mcp_servers=servers, mcp_mode="native")
    assert native_params["tools"]["available_tools"] == [f"custom:{tool_name}", "mcp:*"]
    assert native_params["mcp"] == {"servers": servers}


async def test_view_media_and_effort_payload_invariants(tmp_path):
    tool_name = resolve_shell("auto").tool_name
    params = await _capture_create_session_params(
        tmp_path, shell="auto", enable_view_media=True, reasoning_effort="high"
    )
    assert params["tools"]["available_tools"] == [f"custom:{tool_name}", "custom:view_media"]
    assert [d.name for d in params["tools"]["definitions"]] == [tool_name, "view_media"]
    assert params["inference"] == {"reasoning_effort": "high"}
