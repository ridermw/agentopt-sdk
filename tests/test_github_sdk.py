"""Offline tests for native Copilot telemetry and device-code authentication."""

import json
import sys
from io import BytesIO, TextIOWrapper
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest
from copilot.rpc import ServerRpc
from rich.console import Console

from hammer import auth, cli, eval_runner
from hammer.bench import BASELINE, compute_transfer_matrix, render_efficiency_table, write_bench_result
from hammer.eval_runner import TaskRunOutcome
from hammer.evaluators import EvalScore
from hammer.harness import _TurnState
from hammer.meter import Meter
from hammer.tasks import EvalTask
from hammer.trajectory import TrajectoryLogger


def test_usage_cost_and_trajectory(tmp_path):
    meter = Meter()
    journal = TrajectoryLogger(tmp_path)
    turn = _TurnState(SimpleNamespace(meter=meter, trajectory=journal, _emit=Mock()))
    for data in ({}, {"cost": 0.0, "copilotUsage": {"totalNanoAiu": 0}}, {"cost": 0.5, "copilotUsage": {"totalNanoAiu": 7.5}},
                 {"cost": 1.0, "copilotUsage": {"totalNanoAiu": 15}}):
        turn.on_event({"type": "assistant.usage", "data": data})
        if not data.get("cost"):
            assert "cost=" not in meter.format_line()
    assert meter.to_dict()["premium_cost"] == 1.5
    assert meter.to_dict()["total_nano_aiu"] == 22.5
    assert meter.format_line().endswith(" | cost=1.5x")
    assert [e.get("total_nano_aiu", "absent") for e in journal.read_all()] == ["absent", 0, 7.5, 15]
    assert [e.get("cost", "absent") for e in journal.read_all()] == ["absent", 0, 0.5, 1]


async def test_cost_per_task_run(tmp_path, monkeypatch):
    async def rollout(task, **kwargs):
        meter = {"premium_cost": 1.5, "total_nano_aiu": 7.5} if task.id == "paid" else {}
        return TaskRunOutcome(task.id, task.split, "ok", EvalScore(1, 1, "ok"), meter, [], "")

    monkeypatch.setattr(eval_runner, "_run_single_rollout", rollout)
    report = await eval_runner.run_eval_suite([EvalTask("paid", "a"), EvalTask("free", "b")], rollouts_k=2)
    assert report.total_premium_cost == 3.0
    result = compute_transfer_matrix({("model", BASELINE): report}, ["model"], [], include_reports=True)
    path = tmp_path / "bench.json"
    write_bench_result(result, path)
    data = json.loads(path.read_text())
    assert data["reports"]["model::baseline"]["total_premium_cost"] == 3.0
    assert data["reports"]["model::baseline"]["total_nano_aiu"] == 15.0
    assert data["cells"][0]["total_nano_aiu"] == 15.0
    assert data["cells"][0]["avg_cost_per_task"] == 0.75
    console = Console(record=True, width=120)
    console.print(render_efficiency_table(result))
    text = console.export_text()
    assert "Cost/task" in text and "0.75x" in text


@pytest.fixture
def sdk_client(monkeypatch):
    """Use the real SDK serializers with an offline JSON-RPC transport."""
    transport = SimpleNamespace(request=AsyncMock())
    client = MagicMock()
    client.__aenter__.return_value = client
    client.rpc = ServerRpc(transport)
    client._started_client = AsyncMock(return_value=transport)
    client.get_auth_status = AsyncMock(return_value=SimpleNamespace(is_authenticated=True, login="example"))
    factory = Mock(return_value=client)
    monkeypatch.setattr(auth, "make_copilot_client", factory)
    return transport.request, factory


def run_cli(args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 0


def test_quota_cli(sdk_client, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HAMMER_ACCOUNT", raising=False)
    request, factory = sdk_client
    snapshot = {
        "remainingPercentage": 87.5, "usedRequests": 1, "entitlementRequests": 8,
        "isUnlimitedEntitlement": False, "overage": 0.0, "overageAllowedWithExhaustedQuota": False,
        "usageAllowedWithExhaustedQuota": False, "resetDate": "2030-01-01",
    }
    snapshots = {"premium": snapshot, "chat": {**snapshot, "isUnlimitedEntitlement": True, "entitlementRequests": -1}}
    request.return_value = {"quotaSnapshots": snapshots}
    args = ["quota", "--copilot-home", str(tmp_path)]
    run_cli([*args, "--json"])
    assert json.loads(capsys.readouterr().out) == snapshots
    run_cli(args)
    text = capsys.readouterr().out
    for label in ("Quota", "Remaining %", "Used / Entitlement", "Reset Date", "premium", "87.5%", "1 / 8", "2030-01-01", "unlimited"):
        assert label in text
    assert request.await_args_list == [call("account.getQuota", {})] * 2
    assert factory.call_args_list == [call(tmp_path)] * 2


def test_normalize_github_host(monkeypatch):
    monkeypatch.delenv("GH_HOST", raising=False)
    monkeypatch.delenv("HAMMER_GITHUB_HOST", raising=False)
    assert auth.normalize_github_host(None) == "https://github.com"
    monkeypatch.setenv("HAMMER_GITHUB_HOST", "example.ghe.com/")
    assert auth.normalize_github_host(None) == "https://example.ghe.com"
    assert auth.normalize_github_host("https://github.com/") == "https://github.com"
    with pytest.raises(ValueError):
        auth.normalize_github_host("https://example.ghe.com/path")


@pytest.mark.parametrize(("url", "valid"), [
    ("https://example.ghe.com/login/device?flow=1", True),
    ("https://EXAMPLE.ghe.com:443/login/device", True),
    ("https://github.com/login/device", False),
    ("https://example.ghe.com/login/device-other", False),
    ("https://example.ghe.com/login/device/../../logout", False),
    ("http://example.ghe.com/login/device", False),
    ("https://user@example.ghe.com/login/device", False),
    ("https://example.ghe.com:444/login/device", False),
])
def test_login_host_and_verification_uri(url, valid, sdk_client, tmp_path, capsys, monkeypatch):
    request, _ = sdk_client
    host = "https://example.ghe.com"
    has_public_auth = hasattr(ServerRpc(SimpleNamespace()).account, "authenticate")
    if has_public_auth:
        request.side_effect = [
            {"flowId": "flow"},
            {"kind": "device-code", "userCode": "ABCD", "verificationUri": url},
            {"kind": "completed", "account": {"accountId": "id-1", "host": host, "login": "example", "kind": "gitHubEnterpriseCloud", "supportsInference": True}} if valid else None,
        ]
    else:
        request.side_effect = [
            {"flowId": "flow", "step": {"kind": "device-code", "userCode": "ABCD", "verificationUri": url}},
            {"kind": "completed", "result": {"status": "completed"}} if valid else None,
        ]
    browser = Mock()
    monkeypatch.setattr(auth.webbrowser, "open", browser)
    with pytest.raises(SystemExit) as exc:
        cli.main(["login", "--allow-plaintext", "--host", "example.ghe.com/", "--copilot-home", str(tmp_path)])
    if has_public_auth:
        assert request.await_args_list[0] == call(
            "account.authenticate.begin",
            {"kind": "gitHubEnterpriseCloud", "method": "device-code", "host": host},
        )
    else:
        assert request.await_args_list[0] == call("account.deviceCodeLogin.begin", {"host": host})
    output = capsys.readouterr()
    if valid:
        assert exc.value.code == 0 and url in output.out and "ABCD" in output.out
        browser.assert_called_once_with(url)
    else:
        assert exc.value.code == 1 and "Unexpected verification URL" in output.err and not output.out
        expected_cancel = "account.authenticate.cancel" if has_public_auth else "account.deviceCodeLogin.cancel"
        request.assert_awaited_with(expected_cancel, {"flowId": "flow"})
        browser.assert_not_called()


def test_auth_source_priority(monkeypatch, tmp_path):
    names = ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HAMMER_COPILOT_HOME", str(tmp_path))
    assert auth.detect_auth_source() == "none"
    config = tmp_path / "config.json"
    config.touch()
    assert auth.detect_auth_source() == f"copilot-sdk file ({config})"
    for name in reversed(names):
        monkeypatch.setenv(name, "dummy-value")
        assert auth.detect_auth_source(tmp_path) == name
    for name in names:
        monkeypatch.setenv(name, "")
        next_index = names.index(name) + 1
        expected = names[next_index] if next_index < len(names) else f"copilot-sdk file ({config})"
        assert auth.detect_auth_source(tmp_path) == expected


@pytest.mark.parametrize(("encoding", "success_label"), [("utf-8", "\u2713"), ("cp1252", "OK")])
def test_check_displays_auth_source(monkeypatch, tmp_path, encoding, success_label):
    monkeypatch.setenv("COPILOT_GITHUB_TOKEN", "dummy-value")
    monkeypatch.setattr(cli, "get_auth_status", AsyncMock(return_value=auth.AuthStatus(True, "example", "https://github.com", "id-1")))
    monkeypatch.setattr(cli, "list_models", AsyncMock(return_value=[]))
    harness = MagicMock()
    harness.__aenter__.return_value = harness
    harness.shell_spec.tool_name = "shell"
    harness.run = AsyncMock(return_value=SimpleNamespace(
        reply="hammer-check-ok", session_dir=tmp_path, errors=[], meter={"tool_calls": 1, "input_tokens": 1},
    ))
    monkeypatch.setattr(cli, "HammerHarness", Mock(return_value=harness))
    with TextIOWrapper(BytesIO(), encoding=encoding) as stdout:
        monkeypatch.setattr(sys, "stdout", stdout)
        run_cli(["check", "--copilot-home", str(tmp_path)])
        stdout.flush()
        output = stdout.buffer.getvalue().decode(encoding)
    assert "auth: signed in as example (via COPILOT_GITHUB_TOKEN)" in output
    assert f"{success_label} meter:" in output
    assert "host: https://github.com  accountId: id-1" in output.splitlines()
    assert "dummy-value" not in output
