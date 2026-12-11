"""GitHub Copilot SDK authentication and model discovery helpers."""

from __future__ import annotations

import contextlib
import os
import webbrowser
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit

from hammer.config import copilot_state_dir


@dataclass
class AuthStatus:
    authenticated: bool
    login: str
    host: str | None = None
    account_id: str | None = None


@dataclass
class AccountSummary:
    account_id: str
    host: str
    login: str
    active: bool
    health: str | None = None
    switchable: bool | None = None
    label: str | None = None
    kind: str | None = None

    @classmethod
    def from_sdk(cls, account: Any, *, active: bool) -> AccountSummary:
        return cls(
            account_id=account.account_id, host=account.host, login=account.login, active=active,
            health=getattr(account.health, "value", account.health), switchable=getattr(account, "switchable", None),
            label=account.label, kind=getattr(account.kind, "value", account.kind),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_account_id(selector: str, accounts: list[AccountSummary]) -> str:
    if any(a.account_id == selector for a in accounts):
        return selector
    host, sep, login = selector.rpartition(":")

    def host_key(value: str) -> str:
        return value.casefold().removeprefix("https://").rstrip("/")

    matches = [a.account_id for a in accounts if a.login.casefold() == login.casefold()
               and (not sep or host_key(host) == host_key(a.host))]
    if not matches:
        raise ValueError(f"Unknown account {selector!r}.")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous account {selector!r}: {', '.join(matches)}")
    return matches[0]


@dataclass
class ModelEntry:
    id: str
    name: str
    supports_reasoning_effort: bool = False


def normalize_github_host(host: str | None) -> str:
    if host is None:
        host = os.environ.get("HAMMER_GITHUB_HOST") or os.environ.get("GH_HOST") or "https://github.com"
    origin = host.strip().rstrip("/")
    if "://" not in origin:
        origin = "https://" + origin
    parsed = urlsplit(origin)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.path or parsed.query or parsed.fragment or "\\" in origin
            or any(c.isspace() for c in origin)):
        raise ValueError("GitHub host must be an HTTPS origin without credentials or a path.")
    return origin


def _is_verification_url(url: str, host: str) -> bool:
    if "\\" in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return False
    try:
        target = urlsplit(url)
        origin = urlsplit(host)
        return (
            target.scheme == origin.scheme == "https"
            and target.username is None
            and target.hostname == origin.hostname
            and (443 if target.port is None else target.port) == (443 if origin.port is None else origin.port)
            and target.path == "/login/device"
            and not target.fragment
        )
    except ValueError:
        return False


def detect_auth_source(state_dir: Path | None = None) -> str:
    for name in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(name):
            return name
    config = copilot_state_dir(state_dir) / "config.json"
    return f"copilot-sdk file ({config})" if config.is_file() else "none"


def make_copilot_client(state_dir: Path) -> Any:
    """Construct an isolated in-process CopilotClient bound to *state_dir*."""
    from copilot import CopilotClient, RuntimeConnection

    state_dir.mkdir(parents=True, exist_ok=True)
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_inprocess(base_directory=str(state_dir)),
    )


ClientFactory = Callable[[Path], Any]


@contextlib.asynccontextmanager
async def temporary_session(client: Any) -> AsyncIterator[Any]:
    session = await client.create_session(tools={"available_tools": []}, enable_config_discovery=False)
    try:
        yield session
    finally:
        try:
            await session.disconnect()
        finally:
            await client.delete_session(session.session_id)


def _session_account_api(session: Any) -> Any:
    """Return the session-scoped account RPC group across SDK 2.0.6 (.accounts) and 2.0.12+ (.account)."""
    api = getattr(session.rpc, "account", None)
    return api if api is not None else session.rpc.accounts


async def _active_account(session: Any) -> Any:
    result = await _session_account_api(session).get_active()
    # Older SDKs wrap the account in AccountsGetActiveResult.
    return getattr(result, "account", result)


async def session_accounts(client: Any, session: Any) -> list[AccountSummary]:
    accounts = _session_account_api(session)
    if hasattr(accounts, "list"):
        return [AccountSummary.from_sdk(row, active=row.active) for row in await accounts.list()]
    # Newer SDKs list shared identities on the client, without session state.
    rows = await client.rpc.account.list()
    active = await _active_account(session)
    return [AccountSummary.from_sdk(row, active=active is not None and row.account_id == active.account_id)
            for row in rows]


async def switch_session_account(client: Any, session: Any, selector: str) -> AccountSummary:
    import copilot.rpc as sdk_rpc

    rows = await session_accounts(client, session)
    account_id = resolve_account_id(selector, rows)
    accounts_api = _session_account_api(session)
    if hasattr(accounts_api, "set_active"):
        req_cls = getattr(sdk_rpc, "AccountSetActiveRequest", None) or getattr(sdk_rpc, "AccountsSetActiveRequest", None)
        req = req_cls(account_id=account_id) if req_cls is not None else {"accountId": account_id}
        await accounts_api.set_active(req)
    else:
        req_cls = getattr(sdk_rpc, "AccountsSwitchActiveRequest")
        await accounts_api.switch_active(req_cls(account_id=account_id))
    return replace(next(row for row in rows if row.account_id == account_id), active=True)


async def configure_session_account(client: Any, session: Any, selector: str | None) -> None:
    if selector:
        await switch_session_account(client, session, selector)


@contextlib.asynccontextmanager
async def _account_session(state_dir: Path | None, factory: ClientFactory | None = None) -> AsyncIterator[tuple[Any, Any]]:
    async with (factory or make_copilot_client)(copilot_state_dir(state_dir)) as client, temporary_session(client) as session:
        yield client, session


async def list_accounts(
    state_dir: Path | None = None, *, client_factory: ClientFactory | None = None,
) -> list[AccountSummary]:
    async with _account_session(state_dir, client_factory) as (client, session):
        return await session_accounts(client, session)


async def switch_account(
    selector: str, state_dir: Path | None = None, *, client_factory: ClientFactory | None = None,
) -> AccountSummary:
    async with _account_session(state_dir, client_factory) as (client, session):
        return await switch_session_account(client, session, selector)


async def get_auth_status(state_dir: Path | None = None, *, account: str | None = None) -> AuthStatus:
    async with make_copilot_client(copilot_state_dir(state_dir)) as client:
        if not account:
            info = await client.get_auth_status()
            status = AuthStatus(bool(info.is_authenticated), info.login or "", getattr(info, "host", None))
            if status.authenticated:
                # Account metadata is supplemental to the client-level status.
                with contextlib.suppress(Exception):
                    async with temporary_session(client) as session:
                        active = await _active_account(session)
                        if active:
                            status.host, status.account_id = active.host, active.account_id
            return status
        async with temporary_session(client) as session:
            selected = await switch_session_account(client, session, account)
            info = await session.rpc.git_hub_auth.get_status()
            return AuthStatus(info.is_authenticated, info.login or "", selected.host, selected.account_id)


async def get_quota(state_dir: Path | None = None, *, account: str | None = None) -> dict[str, dict[str, Any]]:
    from copilot.rpc import AccountGetQuotaRequest

    async with make_copilot_client(copilot_state_dir(state_dir)) as client:
        if account:
            async with temporary_session(client) as session:
                await switch_session_account(client, session, account)
                snapshots = (await session.rpc.quota.refresh()).snapshots
        else:
            snapshots = (await client.rpc.account.get_quota(AccountGetQuotaRequest())).quota_snapshots
        return {name: snapshot.to_dict() for name, snapshot in snapshots.items()}


async def list_models(state_dir: Path | None = None, *, account: str | None = None) -> list[ModelEntry]:
    async with make_copilot_client(copilot_state_dir(state_dir)) as client:
        if account:
            async with temporary_session(client) as session:
                await switch_session_account(client, session, account)
                return to_model_entries((await session.rpc.model.list()).list)
        info = await client.get_auth_status()
        if not info.is_authenticated:
            raise RuntimeError("Not signed in with GitHub Copilot. Run `hammer login` first.")
        return to_model_entries(await client.list_models())


def to_model_entries(models: Any) -> list[ModelEntry]:
    """Convert SDK model info objects into ModelEntry records."""
    result: list[ModelEntry] = []
    for m in models or []:
        if isinstance(m, ModelEntry):
            result.append(m)
            continue
        if isinstance(m, dict):
            supports = (m.get("capabilities") or {}).get("supports") or {}
            result.append(ModelEntry(m["id"], m.get("name") or m["id"], bool(supports.get("reasoningEffort"))))
            continue
        supports = getattr(getattr(m, "capabilities", None), "supports", None)
        reasoning = bool(getattr(supports, "reasoning_effort", False)) if supports is not None else False
        result.append(ModelEntry(id=str(m.id), name=str(getattr(m, "name", m.id)), supports_reasoning_effort=reasoning))
    return result


async def logout_copilot(
    state_dir: Path | None = None, *, account: str | None = None, client_factory: ClientFactory | None = None,
) -> AuthStatus:
    import copilot.rpc as sdk_rpc

    async with (client_factory or make_copilot_client)(copilot_state_dir(state_dir)) as client:
        if account is None:
            # A session-only logout would leave the saved identity available to the next invocation.
            await client.rpc.account.logout_current()
            info = await client.get_auth_status()
        else:
            async with temporary_session(client) as session:
                account_id = resolve_account_id(account, await session_accounts(client, session))
                if hasattr(sdk_rpc, "AccountsLogoutRequest"):
                    await _session_account_api(session).logout(sdk_rpc.AccountsLogoutRequest(account_id=account_id))
                else:
                    await client.rpc.account.logout(sdk_rpc.AccountLogoutRequest(account_id=account_id))
                info = await session.rpc.git_hub_auth.get_status()
        return AuthStatus(authenticated=info.is_authenticated, login=info.login or "", host=getattr(info, "host", None))


async def login_copilot(
    *,
    state_dir: Path | None = None,
    host: str | None = None,
    allow_plaintext: bool = False,
    open_browser: bool = True,
    on_device_code: Callable[[str, str], None] | None = None,
) -> AuthStatus:
    """Run device-code OAuth through the official Copilot SDK runtime."""
    import copilot.rpc as sdk
    from copilot._generated.rpc import _InternalServerRpc

    normalized_host = normalize_github_host(host)

    base = state_dir or copilot_state_dir()
    client = make_copilot_client(base)
    async with client:
        public_auth = getattr(getattr(client, "rpc", None), "account", None)
        auth_api = getattr(public_auth, "authenticate", None)
        flow = None
        answered = False
        if auth_api is not None:
            try:
                is_default = normalized_host == "https://github.com"
                req_kind = (
                    sdk.AccountAuthenticateBeginRequestKind.GIT_HUB
                    if is_default
                    else sdk.AccountAuthenticateBeginRequestKind.GIT_HUB_ENTERPRISE_CLOUD
                )
                flow = await auth_api.begin(
                    sdk.AccountAuthenticateBeginRequest(
                        kind=req_kind,
                        method=sdk.AuthenticateMethod.DEVICE_CODE,
                        host=None if is_default else normalized_host,
                    )
                )
                step = await auth_api.advance(sdk.AccountAuthenticateAdvanceRequest(flow_id=flow.flow_id))
                while True:
                    data = step.to_dict()
                    kind = data.get("kind")
                    if kind == "completed":
                        flow = None
                        acct = data.get("account") or {}
                        login = str(acct.get("login") or "")
                        if not login:
                            info = await client.get_auth_status()
                            return AuthStatus(authenticated=bool(info.is_authenticated), login=str(info.login or ""))
                        return AuthStatus(
                            authenticated=True,
                            login=login,
                            host=acct.get("host") or normalized_host,
                            account_id=acct.get("accountId"),
                        )

                    decision = None
                    if kind == "plaintext-consent-required":
                        if not allow_plaintext or answered:
                            raise RuntimeError(
                                f"GitHub authorized the sign-in, but it was not saved under {base}. "
                                "Re-run `hammer login` and agree to keep the sign-in in that file."
                            )
                        decision = answered = True
                    elif kind == "device-code":
                        url = str(data.get("verificationUri") or "")
                        code = str(data.get("userCode") or "")
                        if not _is_verification_url(url, normalized_host):
                            raise RuntimeError("Unexpected verification URL from Copilot runtime.")
                        if on_device_code is not None:
                            on_device_code(url, code)
                        if open_browser:
                            with contextlib.suppress(Exception):
                                webbrowser.open(url)
                    elif kind == "failed":
                        reason = data.get("reason")
                        if reason == "storage-declined":
                            raise RuntimeError("GitHub sign-in was declined; nothing was saved.")
                        msg = data.get("message") or reason or "unknown"
                        raise RuntimeError(f"Copilot sign-in failed ({msg}).")
                    else:
                        raise RuntimeError(f"Copilot sign-in stopped unexpectedly (kind={kind}).")

                    try:
                        step = await auth_api.advance(
                            sdk.AccountAuthenticateAdvanceRequest(
                                flow_id=flow.flow_id,
                                allow_plaintext=decision,
                            )
                        )
                    except Exception as exc:
                        if decision is None and "expired" in str(exc).lower():
                            raise RuntimeError("The GitHub device code expired before it was authorized.") from None
                        raise
            finally:
                if flow is not None:
                    with contextlib.suppress(Exception):
                        await auth_api.cancel(sdk.AccountAuthenticateFlow(flow_id=flow.flow_id))

        api = _InternalServerRpc(await client._started_client()).account.device_code_login
        try:
            flow = await api._begin(sdk.AccountDeviceCodeLoginBeginRequest(host=normalized_host))
            step = flow.step
            while True:
                data = step.to_dict()
                kind = data.get("kind")
                outcome = (data.get("result") or {}).get("status")
                if kind == "completed" and outcome == "completed":
                    flow = None
                    info = await client.get_auth_status()
                    return AuthStatus(authenticated=bool(info.is_authenticated), login=str(info.login or ""))

                decision = None
                if outcome == "needs-plaintext-consent":
                    if not allow_plaintext or answered:
                        raise RuntimeError(
                            f"GitHub authorized the sign-in, but it was not saved under {base}. "
                            "Re-run `hammer login` and agree to keep the sign-in in that file."
                        )
                    decision = answered = True
                elif kind == "device-code":
                    url = str(data.get("verificationUri") or "")
                    code = str(data.get("userCode") or "")
                    if not _is_verification_url(url, normalized_host):
                        raise RuntimeError("Unexpected verification URL from Copilot runtime.")
                    if on_device_code is not None:
                        on_device_code(url, code)
                    if open_browser:
                        with contextlib.suppress(Exception):
                            webbrowser.open(url)
                elif kind != "awaiting":
                    if outcome == "declined":
                        raise RuntimeError("GitHub sign-in was declined; nothing was saved.")
                    raise RuntimeError(f"Copilot sign-in stopped unexpectedly (kind={kind}, outcome={outcome}).")

                try:
                    step = await api._advance(
                        sdk.AccountDeviceCodeLoginAdvanceRequest(
                            flow_id=flow.flow_id,
                            allow_plaintext=decision,
                        )
                    )
                except Exception as exc:
                    if decision is None and "expired" in str(exc).lower():
                        raise RuntimeError("The GitHub device code expired before it was authorized.") from None
                    raise
        finally:
            if flow is not None:
                with contextlib.suppress(Exception):
                    await api._cancel(sdk.AccountDeviceCodeLoginRequest(flow_id=flow.flow_id))
