"""Offline tests for native Copilot account inventory and per-session selection."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest
from copilot.rpc import ServerRpc, SessionRpc
from rich.console import Console

from hammer import auth, cli
from hammer.config import RuntimeConfig
from hammer.evaluators import CopilotSdkTextCaller
from hammer.harness import HammerHarness
from test_harness import FakeClient


_SAMPLE_RPC = SessionRpc(SimpleNamespace(), "s")
_HAS_SINGULAR_ACCOUNT = hasattr(_SAMPLE_RPC, "account")
_ACCOUNTS_API = getattr(_SAMPLE_RPC, "account", None) or _SAMPLE_RPC.accounts
_SESSION_PREFIX = "session.account" if _HAS_SINGULAR_ACCOUNT else "session.accounts"
_SESSION_LIST = hasattr(_ACCOUNTS_API, "list")
_SWITCH_METHOD = f"{_SESSION_PREFIX}.setActive" if hasattr(_ACCOUNTS_API, "set_active") else f"{_SESSION_PREFIX}.switchActive"
_LIST_CALLS = ([call(f"{_SESSION_PREFIX}.list", {"sessionId": "s"})] if _SESSION_LIST else
               [call("account.list", {}), call(f"{_SESSION_PREFIX}.getActive", {"sessionId": "s"})])


def targeted_logout_call(account_id):
    if _SESSION_LIST:
        return call(f"{_SESSION_PREFIX}.logout", {"sessionId": "s", "accountId": account_id})
    return call("account.logout", {"accountId": account_id})


ROWS = [
    {"accountId": "id-1", "host": "https://github.com", "login": "example", "active": True,
     "kind": "gitHub", "supportsInference": True},
    {"accountId": "id-2", "host": "https://example.ghe.com", "login": "example", "active": False,
     "kind": "entraEmu", "supportsInference": True, "health": "available", "label": "Example", "switchable": True},
]


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    """Real typed session RPCs over an in-memory transport with opaque account IDs."""
    monkeypatch.delenv("HAMMER_ACCOUNT", raising=False)
    monkeypatch.setenv("HAMMER_HOME", str(tmp_path))
    transport = SimpleNamespace(request=AsyncMock())
    responses = {
        "session.accounts.list": ROWS,
        "session.account.list": ROWS,
        "account.list": [{k: v for k, v in row.items() if k not in {"active", "switchable"}} for row in ROWS],
        "account.logoutCurrent": True,
        "account.logout": {"hasMoreUsers": True},
        "session.accounts.getActive": {"account": ROWS[0]} if _SESSION_LIST else ROWS[0],
        "session.account.getActive": ROWS[0],
        "session.accounts.switchActive": None,
        "session.accounts.setActive": None,
        "session.account.setActive": None,
        "session.accounts.logout": True,
        "session.account.logout": True,
        "session.gitHubAuth.getStatus": {"isAuthenticated": True, "login": "example"},
        "session.model.list": {"list": [{"id": "example-model", "name": "Example Model"}]},
    }
    def respond(method, params):
        if method == _SWITCH_METHOD:
            rows = [dict(row, active=row["accountId"] == params["accountId"]) for row in ROWS]
            active = next(row for row in rows if row["active"])
            responses["session.accounts.list"] = rows
            responses["session.account.list"] = rows
            responses["session.accounts.getActive"] = {"account": active} if _SESSION_LIST else active
            responses["session.account.getActive"] = active
        return responses[method]

    transport.request.side_effect = respond
    session = SimpleNamespace(rpc=SessionRpc(transport, "s"), session_id="s", disconnect=AsyncMock())
    client = MagicMock()
    client.rpc = ServerRpc(transport)
    client.start = client.stop = AsyncMock()
    client.create_session = AsyncMock(return_value=session)
    client.delete_session = AsyncMock()
    client.get_auth_status = AsyncMock(return_value=SimpleNamespace(is_authenticated=True, login="example", host=None))
    client.__aenter__.return_value = client
    factory = Mock(return_value=client)
    monkeypatch.setattr(auth, "make_copilot_client", factory)
    return SimpleNamespace(client=client, session=session, factory=factory, request=transport.request, responses=responses)


def test_resolve_account_id():
    first = auth.AccountSummary("id-1", "https://github.com", "Example", True)
    second = auth.AccountSummary("id-2", "https://example.ghe.com", "example", False)
    assert auth.resolve_account_id("EXAMPLE", [first]) == "id-1"
    assert auth.resolve_account_id("id-2", [first, second]) == "id-2"
    assert auth.resolve_account_id("example.ghe.com:EXAMPLE", [first, second]) == "id-2"
    with pytest.raises(ValueError, match="Ambiguous.*id-1.*id-2"):
        auth.resolve_account_id("example", [first, second])
    with pytest.raises(ValueError, match="Unknown"):
        auth.resolve_account_id("missing", [first, second])


async def test_account_projection_and_cleanup(sdk, tmp_path):
    rows = await auth.list_accounts(tmp_path, client_factory=sdk.factory)
    assert rows[1].to_dict() == {"account_id": "id-2", "host": ROWS[1]["host"], "login": "example",
                                 "active": False, "health": "available", "switchable": True if _SESSION_LIST else None,
                                 "label": "Example", "kind": "entraEmu"}
    assert rows[0].health is rows[0].switchable is None
    sdk.factory.assert_called_once_with(tmp_path)
    assert rows[0].active
    assert sdk.request.await_args_list == _LIST_CALLS
    with pytest.raises(ValueError, match="Ambiguous"):
        await auth.switch_account("example", tmp_path, client_factory=sdk.factory)
    assert sdk.session.disconnect.await_count == sdk.client.delete_session.await_count == 2
    selected = await auth.switch_account("example.ghe.com:Example", tmp_path, client_factory=sdk.factory)
    assert selected.account_id == "id-2" and selected.active
    sdk.request.assert_awaited_with(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-2"})


async def test_logout_current_clears_saved_identity_without_a_session(sdk):
    sdk.client.get_auth_status.return_value = SimpleNamespace(is_authenticated=False, login=None)
    status = await auth.logout_copilot(client_factory=sdk.factory)
    assert status == auth.AuthStatus(False, "")
    sdk.request.assert_awaited_once_with("account.logoutCurrent", {})
    sdk.client.create_session.assert_not_awaited()
    sdk.client.get_auth_status.assert_awaited_once_with()


async def test_targeted_logout(sdk):
    await auth.logout_copilot(account="github.com:example", client_factory=sdk.factory)
    assert sdk.request.await_args_list == _LIST_CALLS + [
        targeted_logout_call("id-1"), call("session.gitHubAuth.getStatus", {"sessionId": "s"}),
    ]


def test_environment_and_flags(monkeypatch):
    monkeypatch.delenv("HAMMER_GITHUB_HOST", raising=False)
    monkeypatch.setenv("GH_HOST", "example.ghe.com")
    assert auth.normalize_github_host(None) == "https://example.ghe.com"
    monkeypatch.setenv("HAMMER_GITHUB_HOST", "github.com")
    assert auth.normalize_github_host(None) == "https://github.com"
    assert auth.normalize_github_host("example.org") == "https://example.org"
    monkeypatch.setenv("HAMMER_ACCOUNT", "id-1")
    assert RuntimeConfig().account == "id-1"
    parser = cli._build_parser()
    for args in ([], ["check"], ["quota"], ["models"], ["eval", "--suite", "suite.json"], ["logout"]):
        assert parser.parse_args(args).account == "id-1"
        assert parser.parse_args([*args, "--account", "id-2"]).account == "id-2"
        assert parser.parse_args(["--account", "id-2", *args]).account == "id-2"


def run_cli(*args):
    with pytest.raises(SystemExit) as exc:
        cli.main(list(args))
    assert exc.value.code == 0


def test_accounts_cli(sdk, tmp_path, capsys):
    run_cli("accounts", "--copilot-home", str(tmp_path))
    sdk.factory.assert_called_once_with(tmp_path)
    output = capsys.readouterr().out
    assert all(word in output for word in ("accountId", "id-1", "id-2", "host", "login", "health", "*"))
    run_cli("accounts", "list", "--json")
    assert [row["account_id"] for row in json.loads(capsys.readouterr().out)] == ["id-1", "id-2"]
    run_cli("accounts", "use", "example.ghe.com:Example", "--json")
    assert json.loads(capsys.readouterr().out)["active"]
    sdk.request.assert_awaited_with(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-2"})
    run_cli("logout", "--account", "id-2")
    assert targeted_logout_call("id-2") in sdk.request.await_args_list


async def test_diagnostics_use_selected_session(sdk):
    status = await auth.get_auth_status()
    assert status == auth.AuthStatus(True, "example", ROWS[0]["host"], "id-1")
    status = await auth.get_auth_status(account="id-2")
    assert status == auth.AuthStatus(True, "example", ROWS[1]["host"], "id-2")
    models = await auth.list_models(account="id-2")
    assert models == [auth.ModelEntry("example-model", "Example Model")]
    sdk.session.rpc.quota.refresh = AsyncMock(return_value=SimpleNamespace(snapshots={}))
    assert await auth.get_quota(account="id-2") == {}
    sdk.session.rpc.quota.refresh.assert_awaited_once()
    assert sdk.request.await_args_list.count(call(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-2"})) == 3


def test_distill_forwards_explicit_account(sdk, monkeypatch, tmp_path):
    monkeypatch.setenv("HAMMER_ACCOUNT", "id-1")
    caller = Mock(return_value=MagicMock())
    monkeypatch.setattr(cli, "CopilotSdkTextCaller", caller)
    monkeypatch.setattr(cli, "distill_skill", AsyncMock(return_value=SimpleNamespace(
        sources=[], total_chars=0, name="skill", description="test", skipped=[], out_path=tmp_path,
    )))
    run_cli("--account", "id-2", "distill", "--from", str(tmp_path), "--name", "skill", "--out", str(tmp_path))
    assert caller.call_args.kwargs["account"] == "id-2"


async def test_inventory_before_first_turn_uses_selected_account(sdk, tmp_path):
    config = RuntimeConfig(workdir=tmp_path, account="example.ghe.com:example")
    async with HammerHarness(config, client_factory=sdk.factory) as harness:
        rows = await harness.list_accounts()
        assert [row.account_id for row in rows if row.active] == ["id-2"]
        sdk.client.delete_session.assert_awaited_once_with("s")


async def test_repl_picker_switches_and_reimports(sdk, tmp_path, capsys):
    class AccountClient(FakeClient):
        async def create_session(self, **params):
            session = await super().create_session(**params)
            acc_api = getattr(sdk.session.rpc, "account", None) or sdk.session.rpc.accounts
            session.rpc.account = acc_api
            session.rpc.accounts = acc_api
            return session

    client = AccountClient([[{"reply": "first"}], [{"reply": "second"}]])
    client.rpc = sdk.client.rpc
    config = RuntimeConfig(workdir=tmp_path, account="github.com:example")
    async with HammerHarness(config, client_factory=lambda _: client) as harness:
        await harness.run("hello")
        sdk.request.assert_awaited_with(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-1"})
        path = harness.transcript.path
        transcript = path.read_bytes()
        prompt = SimpleNamespace(prompt=lambda _: "2")
        await cli.handle_repl_command(harness, "account", "", out=Console(), prompt_session=prompt)
        assert "2. id-2" in capsys.readouterr().out
        assert config.account == "id-2" and client.sessions[0].disconnected
        assert path.read_bytes() == transcript
        await harness.run("continue")
        assert client.sessions[1].rpc.history.imported
        sdk.request.assert_awaited_with(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-2"})
        await cli.handle_repl_command(harness, "account", "github.com:example", out=Console())
        assert config.account == "id-1" and client.sessions[1].disconnected


async def test_text_caller_switches_before_sending(sdk, monkeypatch):
    monkeypatch.setenv("HAMMER_ACCOUNT", "example.ghe.com:example")

    async def send(prompt, **kwargs):
        sdk.request.assert_awaited_with(_SWITCH_METHOD, {"sessionId": "s", "accountId": "id-2"})
        return SimpleNamespace(data=SimpleNamespace(content="ok"))

    sdk.session.send_and_wait = send
    async with CopilotSdkTextCaller(client_factory=sdk.factory) as caller:
        assert await caller.complete("instructions", "task") == "ok"


async def test_acp_forwards_explicit_account_override(monkeypatch):
    from hammer import acp as acp_mod

    monkeypatch.setenv("HAMMER_ACCOUNT", "id-1")
    captured = []

    async def fake_serve(server):
        captured.append(server.config.account)

    monkeypatch.setattr(acp_mod, "serve_stdio", fake_serve)
    parser = cli._build_parser()
    for argv in (["--account", "id-2", "acp"], ["acp", "--account", "id-2"]):
        assert await cli._cmd_acp(parser.parse_args(argv)) == 0
    assert captured == ["id-2", "id-2"]
