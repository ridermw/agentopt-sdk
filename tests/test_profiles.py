"""Cross-platform offline tests for multi-account profiles and GHE/EMU login."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from copilot.rpc import PermissionDecisionReject, ServerRpc

from agentopt import auth, cli, config, profiles
from agentopt.auth import (
    AccountChoice,
    AuthStatus,
    ModelEntry,
    is_valid_verification_uri,
    login_copilot,
    normalize_github_host,
    resolve_github_host,
)
from agentopt.config import RuntimeConfig, copilot_state_dir
from agentopt.evaluators import CopilotSdkTextCaller
from agentopt.harness import AgentOptHarness, RunResult
from agentopt.profiles import (
    ProfileNotFoundError,
    get_active_profile,
    get_profile,
    list_profiles,
    profile_dir,
    profile_state_dir,
    remove_profile,
    save_profile,
    use_profile,
    validate_profile_name,
)


def _run_cli(argv: list[str]) -> int:
    try:
        cli.main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _step(kind: str, *, uri: str = "", code: str = "", status: str | None = None, **result_extra: object) -> Mock:
    payload: dict[str, object] = {"kind": kind}
    if uri:
        payload["verificationUri"] = uri
    if code:
        payload["userCode"] = code
    if status is not None:
        payload["result"] = {"status": status, **result_extra}
    return Mock(to_dict=Mock(return_value=payload))


def _mock_copilot_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    login: str = "octocat",
    host: str | None = None,
    authenticated: bool = True,
) -> tuple[MagicMock, SimpleNamespace, list[Path]]:
    seen_dirs: list[Path] = []
    api = SimpleNamespace(_begin=AsyncMock(), _advance=AsyncMock(), _cancel=AsyncMock())
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    session = SimpleNamespace(rpc=SimpleNamespace(accounts=SimpleNamespace(switch_active=AsyncMock())),
                              disconnect=AsyncMock(), session_id="login-test")
    client.create_session = AsyncMock(return_value=session)
    client.delete_session = AsyncMock()
    client._started_client = AsyncMock(return_value="conn")
    client.get_auth_status = AsyncMock(
        return_value=SimpleNamespace(is_authenticated=authenticated, login=login, host=host)
    )
    client.rpc = MagicMock(spec=ServerRpc)
    client.rpc.account = SimpleNamespace(logout_current=AsyncMock(), get_quota=AsyncMock())

    def fake_make_client(state_dir: Path) -> MagicMock:
        seen_dirs.append(state_dir)
        return client

    monkeypatch.setattr(auth, "_make_client", fake_make_client)
    monkeypatch.setattr(
        "copilot._generated.rpc._InternalServerRpc",
        lambda conn: SimpleNamespace(account=SimpleNamespace(device_code_login=api)),
    )
    return client, api, seen_dirs


@pytest.mark.parametrize(
    "valid_name",
    [
        "work",
        "personal_1",
        "emu-prod",
        "A" * 64,
        "0",
    ],
)
def test_validate_profile_name_accepts_safe_names(valid_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    assert validate_profile_name(valid_name) == valid_name.lower()
    pdir = profile_dir(valid_name)
    assert pdir == tmp_path / "profiles" / valid_name.lower()


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        ".",
        "..",
        "../escape",
        "..\\escape",
        "nested/profile",
        "nested\\profile",
        "has space",
        "user@corp",
        "a.b",
        "x" * 65,
    ],
)
def test_validate_profile_name_rejects_traversal_and_unsafe_chars(
    bad_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    with pytest.raises(ValueError):
        validate_profile_name(bad_name)
    with pytest.raises(ValueError):
        profile_dir(bad_name)


def test_profile_crud_use_remove_purge_and_permissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    assert list_profiles() == []
    assert get_active_profile() is None

    # First saved profile becomes active automatically when set_active is None
    p1 = save_profile("personal", host="github.com", login="alice")
    assert p1.active is True
    assert p1.host == "https://github.com"
    assert p1.login == "alice"
    assert p1.state_dir == tmp_path / "profiles" / "personal" / "copilot-sdk"
    assert p1.state_dir.is_dir()
    if os.name != "nt":
        assert (p1.state_dir.stat().st_mode & 0o777) == 0o700

    # Second saved profile preserves active='personal' unless set_active=True
    p2 = save_profile("emu", host="https://example.ghe.com/", login="alice_corp")
    assert p2.active is False
    assert p2.host == "https://example.ghe.com"
    assert get_active_profile() is not None
    assert get_active_profile().name == "personal"

    # Switch active profile with use_profile
    switched = use_profile("emu")
    assert switched.active is True
    assert get_active_profile().name == "emu"
    names_and_active = [(e.name, e.active) for e in list_profiles()]
    assert names_and_active == [("personal", False), ("emu", True)]

    # Seed marker files inside both profile state dirs
    (p1.state_dir / "config.json").write_text("{}", encoding="utf-8")
    (p2.state_dir / "config.json").write_text("{}", encoding="utf-8")

    # Remove without purge keeps isolated state dir on disk and clears active marker
    removed = remove_profile("emu", purge=False)
    assert removed.name == "emu"
    assert get_profile("emu") is None
    assert get_active_profile() is None
    assert (p2.state_dir / "config.json").is_file()

    # Remove with purge deletes the isolated profile directory
    remove_profile("personal", purge=True)
    assert get_profile("personal") is None
    assert not (tmp_path / "profiles" / "personal").exists()

    with pytest.raises(ProfileNotFoundError):
        use_profile("missing")
    with pytest.raises(ProfileNotFoundError):
        remove_profile("missing")


def test_copilot_state_dir_precedence_and_backwards_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)

    # 6) Default ~/.agentopt/copilot-sdk when no profiles exist
    assert copilot_state_dir() == tmp_path / "copilot-sdk"

    # 5) Active profile from profiles.json
    save_profile("active-prof", host="https://github.com", login="u1", set_active=True)
    save_profile("env-prof", host="https://example.ghe.com", login="u2", set_active=False)
    save_profile("cli-prof", host="https://github.corp.example", login="u3", set_active=False)
    assert copilot_state_dir() == profile_state_dir("active-prof")

    # 4) AGENTOPT_PROFILE beats active profile
    monkeypatch.setenv("AGENTOPT_PROFILE", "env-prof")
    assert copilot_state_dir() == profile_state_dir("env-prof")

    # 3) AGENTOPT_COPILOT_HOME beats AGENTOPT_PROFILE and active profile
    env_home = tmp_path / "custom-env-home"
    monkeypatch.setenv("AGENTOPT_COPILOT_HOME", str(env_home))
    assert copilot_state_dir() == env_home

    # 2) Explicit profile (--profile) beats AGENTOPT_COPILOT_HOME
    assert copilot_state_dir(profile="cli-prof") == profile_state_dir("cli-prof")

    # 1) Explicit override (--copilot-home) beats explicit profile and everything else
    explicit_home = tmp_path / "explicit-home"
    assert copilot_state_dir(explicit_home, profile="cli-prof") == explicit_home


@pytest.mark.parametrize(
    ("raw_host", "expected"),
    [
        ("github.com", "https://github.com"),
        ("https://github.com/", "https://github.com"),
        ("example.ghe.com", "https://example.ghe.com"),
        ("https://EXAMPLE.GHE.COM/", "https://example.ghe.com"),
        ("github.corp.example:8443", "https://github.corp.example:8443"),
        ("https://github.corp.example:443", "https://github.corp.example"),
    ],
)
def test_normalize_github_host_ghe_and_emu(raw_host: str, expected: str) -> None:
    assert normalize_github_host(raw_host) == expected


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "http://example.ghe.com",
        "https://user:token@example.ghe.com",
        "https://example.ghe.com/api/v3",
        "https://example.ghe.com?foo=1",
        "https://example.ghe.com#frag",
        "https://example.ghe.com\\bad",
    ],
)
def test_normalize_github_host_rejects_invalid_origins(bad_host: str) -> None:
    with pytest.raises(ValueError):
        normalize_github_host(bad_host)


def test_github_host_precedence_with_gh_host_and_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_GITHUB_HOST", raising=False)
    monkeypatch.delenv("GH_HOST", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)

    # Fallback to https://github.com
    assert resolve_github_host() == "https://github.com"

    # GH_HOST fallback
    monkeypatch.setenv("GH_HOST", "gh-env.ghe.com")
    assert resolve_github_host() == "https://gh-env.ghe.com"
    assert normalize_github_host(None) == "https://gh-env.ghe.com"

    # Saved profile.host beats GH_HOST
    save_profile("corp", host="profile.ghe.com", login="corp_user", set_active=True)
    assert resolve_github_host() == "https://profile.ghe.com"
    assert resolve_github_host(profile="corp") == "https://profile.ghe.com"

    # AGENTOPT_GITHUB_HOST beats profile.host and GH_HOST
    monkeypatch.setenv("AGENTOPT_GITHUB_HOST", "agentopt-env.ghe.com")
    assert resolve_github_host(profile="corp") == "https://agentopt-env.ghe.com"

    # Explicit --host beats AGENTOPT_GITHUB_HOST
    assert resolve_github_host("flag.ghe.com", profile="corp") == "https://flag.ghe.com"


@pytest.mark.parametrize(
    ("uri", "host", "ok"),
    [
        ("https://github.com/login/device", "https://github.com", True),
        ("https://github.com/login/device/", "https://github.com", True),
        ("https://github.com/login/device?user_code=ABCD-1234", "https://github.com", True),
        ("https://example.ghe.com/login/device?client_id=iv1.abc&skip_account_picker=true", "example.ghe.com", True),
        ("https://github.corp.example:8443/login/device?foo=bar", "github.corp.example:8443", True),
        ("https://evil.ghe.com/login/device", "example.ghe.com", False),
        ("http://example.ghe.com/login/device", "example.ghe.com", False),
        ("https://example.ghe.com/login/oauth/authorize", "example.ghe.com", False),
        ("https://user@example.ghe.com/login/device", "example.ghe.com", False),
        ("https://example.ghe.com/login/device#frag", "example.ghe.com", False),
    ],
)
def test_verification_uri_validation_for_ghe_and_emu(uri: str, host: str, ok: bool) -> None:
    assert is_valid_verification_uri(uri, host) is ok


async def test_login_copilot_ghe_query_uri_and_needs_account_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)
    monkeypatch.delenv("AGENTOPT_GITHUB_HOST", raising=False)
    monkeypatch.delenv("GH_HOST", raising=False)

    client, api, seen_dirs = _mock_copilot_client(monkeypatch, login="user_emu")
    api._begin.return_value = SimpleNamespace(
        flow_id="flow-emu-1",
        step=_step(
            "device-code",
            uri="https://example.ghe.com/login/device?user_code=EFGH-5678",
            code="EFGH-5678",
        ),
    )
    accounts_payload = [
        {"accountId": "acc-1", "login": "user_personal", "host": "https://github.com", "kind": "gitHub"},
        {"accountId": "acc-2", "login": "user_emu", "host": "https://example.ghe.com", "kind": "gitHub"},
    ]
    api._advance.side_effect = [
        _step("completed", status="needs-plaintext-consent"),
        _step("completed", status="needs-account-selection", accounts=accounts_payload),
    ]

    shown: list[tuple[str, str]] = []
    picked_inputs: list[list[AccountChoice]] = []

    def picker(choices: list[AccountChoice]) -> AccountChoice:
        picked_inputs.append(choices)
        return choices[1]

    status = await login_copilot(
        profile="emu",
        host="example.ghe.com",
        allow_plaintext=True,
        open_browser=False,
        set_default=True,
        on_device_code=lambda u, c: shown.append((u, c)),
        on_select_account=picker,
    )

    assert status.authenticated is True
    assert status.login == "user_emu"
    assert status.host == "https://example.ghe.com"
    assert shown == [("https://example.ghe.com/login/device?user_code=EFGH-5678", "EFGH-5678")]
    assert len(picked_inputs) == 1
    assert [a.login for a in picked_inputs[0]] == ["user_personal", "user_emu"]
    assert seen_dirs == [profile_state_dir("emu")]
    api._cancel.assert_not_awaited()

    options = client.create_session.await_args.kwargs
    assert set(options) == {"permissions"}
    assert isinstance(options["permissions"]["on_request"](None, None), PermissionDecisionReject)
    switch = client.create_session.return_value.rpc.accounts.switch_active
    assert switch.await_args.args[0].account_id == "acc-2"
    client.delete_session.assert_awaited_once_with("login-test")
    saved = get_profile("emu")
    assert saved is not None
    assert saved.active is True
    assert saved.login == "user_emu"
    assert saved.host == "https://example.ghe.com"


async def test_login_copilot_needs_account_selection_without_callback_errors_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    _, api, _ = _mock_copilot_client(monkeypatch)
    api._begin.return_value = SimpleNamespace(
        flow_id="flow-2",
        step=_step("device-code", uri="https://github.com/login/device", code="1111-2222"),
    )
    api._advance.return_value = _step(
        "completed",
        status="needs-account-selection",
        accounts=[
            {"accountId": "a1", "login": "acct_one", "host": "https://github.com", "kind": "gitHub"},
            {"accountId": "a2", "login": "acct_two", "host": "https://example.ghe.com", "kind": "gitHub"},
        ],
    )

    with pytest.raises(RuntimeError, match="Multiple Copilot accounts matched"):
        await login_copilot(state_dir=tmp_path / "s", open_browser=False)


async def test_login_non_default_host_saves_default_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)

    _, api, seen_dirs = _mock_copilot_client(monkeypatch, login="ghe_dev", host="https://github.corp.example")
    api._begin.return_value = SimpleNamespace(
        flow_id="flow-ghe",
        step=_step("device-code", uri="https://github.corp.example/login/device", code="9999-0000"),
    )
    api._advance.return_value = _step(
        "completed",
        status="completed",
        login="ghe_dev",
        host="https://github.corp.example",
    )

    status = await login_copilot(host="github.corp.example", allow_plaintext=True, open_browser=False)
    assert status.login == "ghe_dev"
    assert status.host == "https://github.corp.example"
    assert seen_dirs == [profile_state_dir("default")]
    default_prof = get_profile("default")
    assert default_prof is not None
    assert default_prof.active is True
    assert default_prof.host == "https://github.corp.example"


def test_cli_accounts_list_use_remove_and_login_logout_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)
    monkeypatch.delenv("AGENTOPT_GITHUB_HOST", raising=False)
    monkeypatch.delenv("GH_HOST", raising=False)
    for tok_var in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(tok_var, raising=False)

    # Empty accounts list
    assert _run_cli(["accounts"]) == 0
    assert "No saved Copilot profiles" in capsys.readouterr().out

    # CLI login with --profile emu --host example.ghe.com --default --allow-plaintext --no-browser
    _, api, _ = _mock_copilot_client(monkeypatch, login="emu_user", host="https://example.ghe.com")
    api._begin.return_value = SimpleNamespace(
        flow_id="flow-cli-emu",
        step=_step("device-code", uri="https://example.ghe.com/login/device?foo=1", code="CODE-4242"),
    )
    api._advance.return_value = _step(
        "completed",
        status="needs-account-selection",
        accounts=[
            {"accountId": "id-pub", "login": "pub_user", "host": "https://github.com", "kind": "gitHub"},
            {"accountId": "id-emu", "login": "emu_user", "host": "https://example.ghe.com", "kind": "gitHub"},
        ],
    )
    answers = iter(["2"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    rc = _run_cli(
        ["login", "--profile", "emu", "--host", "example.ghe.com", "--default", "--allow-plaintext", "--no-browser"]
    )
    assert rc == 0
    login_out = capsys.readouterr().out
    assert "CODE-4242" in login_out
    assert "emu_user" in login_out
    assert "profile: emu" in login_out
    assert "https://example.ghe.com" in login_out

    # Add a second profile and inspect `agentopt accounts list` + `--json`
    save_profile("personal", host="https://github.com", login="pub_user", set_active=False)
    assert _run_cli(["accounts", "list"]) == 0
    list_out = capsys.readouterr().out
    assert "* emu" in list_out
    assert "https://example.ghe.com" in list_out
    assert "personal" in list_out

    assert _run_cli(["accounts", "list", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["active"] == "emu"
    assert [p["name"] for p in parsed["profiles"]] == ["emu", "personal"]

    # Switch active profile via `agentopt accounts use personal`
    assert _run_cli(["accounts", "use", "personal"]) == 0
    use_out = capsys.readouterr().out
    assert "Active Copilot profile set to personal" in use_out
    assert get_active_profile().name == "personal"

    # Logout only `emu` without disturbing `personal`
    logout_dirs: list[Path] = []

    async def fake_logout(state_dir: Path | None = None, *, profile: str | None = None) -> AuthStatus:
        logout_dirs.append(copilot_state_dir(state_dir, profile=profile))
        return AuthStatus(authenticated=False, login="")

    monkeypatch.setattr(cli, "logout_copilot", fake_logout)
    assert _run_cli(["logout", "--profile", "emu"]) == 0
    logout_out = capsys.readouterr().out
    assert "profile: emu" in logout_out
    assert logout_dirs == [profile_state_dir("emu")]
    assert get_active_profile().name == "personal"

    # Verify `agentopt check --profile emu` displays profile name and GitHub host
    class FakeCheckHarness:
        def __init__(self, config: RuntimeConfig, *, observer: object = None) -> None:
            self.config = config
            self.shell_spec = SimpleNamespace(tool_name="bash")

        async def __aenter__(self) -> "FakeCheckHarness":
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def run(self, prompt: str) -> RunResult:
            return RunResult(
                session_dir=tmp_path / "check-session",
                reply="agentopt-check-ok",
                meter={"tool_calls": 1, "input_tokens": 50, "output_tokens": 10, "turns": 1, "last_model": "gpt-5"},
                reloads=0,
            )

    monkeypatch.setattr(
        cli,
        "get_auth_status",
        AsyncMock(return_value=AuthStatus(authenticated=True, login="emu_user", host="https://example.ghe.com")),
    )
    monkeypatch.setattr(cli, "list_models", AsyncMock(return_value=[ModelEntry(id="gpt-5", name="GPT-5")]))
    monkeypatch.setattr(cli, "AgentOptHarness", FakeCheckHarness)

    assert _run_cli(["check", "--profile", "emu"]) == 0
    check_out = capsys.readouterr().out
    assert "profile: emu" in check_out
    assert "https://example.ghe.com" in check_out
    assert "emu_user" in check_out

    # Verify `agentopt quota --profile emu` displays profile name and GitHub host
    monkeypatch.setattr(
        cli,
        "get_quota",
        AsyncMock(
            return_value={
                "chat": {
                    "isUnlimitedEntitlement": False,
                    "entitlementRequests": 300,
                    "usedRequests": 12,
                    "remainingPercentage": 96.0,
                    "resetDate": "2027-01-01",
                }
            }
        ),
    )
    assert _run_cli(["quota", "--profile", "emu"]) == 0
    quota_out = capsys.readouterr().out
    assert "profile: emu" in quota_out
    assert "https://example.ghe.com" in quota_out
    assert "emu_user" in quota_out

    # Remove `emu` with `--purge`
    (profile_state_dir("emu") / "config.json").write_text("{}", encoding="utf-8")
    assert _run_cli(["accounts", "remove", "emu", "--purge"]) == 0
    rm_out = capsys.readouterr().out
    assert "purged" in rm_out
    assert not profile_dir("emu").exists()


async def test_harness_and_text_caller_respect_profile_and_zero_prompt_bloat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_COPILOT_HOME", raising=False)
    monkeypatch.delenv("AGENTOPT_PROFILE", raising=False)
    save_profile("work", host="https://example.ghe.com", login="dev_work", set_active=False)

    harness_dirs: list[Path] = []

    class DummyClient:
        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    cfg = RuntimeConfig(workdir=tmp_path, profile="work", permission_mode="auto")
    assert cfg.to_dict()["profile"] == "work"

    session_dir = config.make_session_dir(tmp_path, session_id="prof-test")
    harness = AgentOptHarness(
        cfg,
        session_dir=session_dir,
        client_factory=lambda sdir: (harness_dirs.append(sdir), DummyClient())[1],
    )
    await harness.start()
    await harness.close()
    assert harness_dirs == [profile_state_dir("work")]

    # Prompt has zero profile/GHE bloat
    assert "profiles.json" not in harness.prompt
    assert "AGENTOPT_PROFILE" not in harness.prompt

    caller_dirs: list[Path] = []
    caller = CopilotSdkTextCaller(
        profile="work",
        client_factory=lambda sdir: (caller_dirs.append(sdir), DummyClient())[1],
    )
    await caller.start()
    await caller.close()
    assert caller_dirs == [profile_state_dir("work")]


@pytest.mark.parametrize(
    "argv",
    [
        ["--profile", "work", "-p", "hi"],
        ["login", "--profile", "work", "--host", "example.ghe.com", "--default"],
        ["logout", "--profile", "work"],
        ["models", "--profile", "work"],
        ["check", "--profile", "work"],
        ["quota", "--profile", "work"],
        ["eval", "--suite", "s.jsonl", "--profile", "work"],
        ["evalopt", "--seed", "s.json", "--pairs", "p.jsonl", "--out", "o", "--profile", "work"],
        ["optimize", "--suite", "s.jsonl", "--skill", "SKILL.md", "--out", "o", "--profile", "work"],
        ["sleep", "--skill", "SKILL.md", "--profile", "work"],
        ["distill", "--from", "README.md", "--name", "x", "--out", "o", "--profile", "work"],
        ["envgen", "--from-report", "r.json", "--out", "t.jsonl", "--profile", "work"],
        ["bench", "--suite", "s.jsonl", "--models", "auto", "--profile", "work"],
    ],
)
def test_cli_parser_accepts_profile_on_all_copilot_commands(argv: list[str]) -> None:
    parser = cli._build_parser()
    ns = parser.parse_args(argv)
    assert ns.profile == "work"
    if "--skill" in argv:
        assert ns.skill == Path("SKILL.md")


@pytest.mark.parametrize("failure", ["session", "switch", "unauthenticated", "wrong-login", "wrong-host"])
async def test_account_activation_failure_does_not_register_profile(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    client, api, _ = _mock_copilot_client(
        monkeypatch, authenticated=failure != "unauthenticated",
        login="other" if failure == "wrong-login" else "octocat",
        host="other.example" if failure == "wrong-host" else "github.com",
    )
    if failure == "session":
        client.create_session.side_effect = RuntimeError("session failed")
    elif failure == "switch":
        client.create_session.return_value.rpc.accounts.switch_active.side_effect = RuntimeError("switch failed")
    api._begin.return_value = SimpleNamespace(step=_step(
        "completed", status="needs-account-selection",
        accounts=[{"accountId": "a", "login": "octocat", "host": "github.com"}],
    ))
    with pytest.raises(RuntimeError, match="failed|not the authenticated account"):
        await login_copilot(profile="work", open_browser=False)
    assert get_profile("work") is None


async def test_explicit_login_home_leaves_profile_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    monkeypatch.delenv("AGENTOPT_GITHUB_HOST", raising=False)
    monkeypatch.delenv("GH_HOST", raising=False)
    old = save_profile("work", host="work.example", login="original")
    _, api, dirs = _mock_copilot_client(monkeypatch)
    api._begin.return_value = SimpleNamespace(step=_step("completed", status="completed"))
    await login_copilot(state_dir=tmp_path / "explicit", profile="work", set_default=True)
    assert dirs == [tmp_path / "explicit"]
    assert api._begin.await_args.args[0].host == "https://github.com"
    assert get_profile("work") == old


def test_case_variants_share_one_registry_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    original = save_profile("WORK")
    assert save_profile("Work").state_dir == original.state_dir
    assert [p.name for p in list_profiles()] == ["work"]
    assert use_profile("wOrK").active
    remove_profile("WORK", purge=True)
    assert list_profiles() == [] and not original.state_dir.exists()


def test_concurrent_writers_preserve_each_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTOPT_HOME", str(tmp_path))
    load = profiles.load_profiles_store

    def slow_load():
        snapshot = load()
        time.sleep(0.03)  # Widen the read-modify-write window for competing writers.
        return snapshot

    monkeypatch.setattr(profiles, "load_profiles_store", slow_load)
    start = threading.Barrier(4)

    def writer(i):
        start.wait(timeout=5)
        save_profile(f"p{i}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(writer, range(4)))
    assert sorted(p.name for p in list_profiles()) == ["p0", "p1", "p2", "p3"]
