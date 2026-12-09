"""GitHub Copilot SDK authentication and model discovery helpers."""

from __future__ import annotations

import contextlib
import inspect
import os
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from agentopt.config import copilot_state_dir
from agentopt.profiles import (
    DEFAULT_GITHUB_HOST,
    PROFILE_ENV,
    ensure_secure_dir,
    get_active_profile,
    get_profile,
    profile_state_dir,
    save_profile,
    validate_profile_name,
)


@dataclass
class AuthStatus:
    authenticated: bool
    login: str
    host: str | None = None


@dataclass
class AccountChoice:
    """One selectable Copilot account returned during multi-account or EMU login."""

    account_id: str
    login: str
    host: str
    kind: str = "gitHub"

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "AccountChoice":
        raw_host = str(data.get("host") or DEFAULT_GITHUB_HOST)
        try:
            host = normalize_github_host(raw_host)
        except ValueError:
            host = raw_host
        return AccountChoice(
            account_id=str(data.get("accountId") or data.get("selectionId") or data.get("account_id") or ""),
            login=str(data.get("login") or ""),
            host=host,
            kind=str(data.get("kind") or "gitHub"),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "accountId": self.account_id,
            "login": self.login,
            "host": self.host,
            "kind": self.kind,
        }

    def __getitem__(self, key: str) -> str:
        mapping = self.to_dict()
        mapping["account_id"] = self.account_id
        return mapping[key]


@dataclass
class ModelEntry:
    id: str
    name: str
    supports_reasoning_effort: bool = False


def normalize_github_host(host: str | None) -> str:
    """Normalize a GitHub / GHE / EMU host into a canonical https:// origin."""
    if host is None:
        host = os.environ.get("AGENTOPT_GITHUB_HOST") or os.environ.get("GH_HOST") or DEFAULT_GITHUB_HOST
    origin = host.strip().rstrip("/")
    if not origin:
        raise ValueError("GitHub host must be an HTTPS origin without credentials or a path.")
    if "://" not in origin:
        origin = "https://" + origin
    parsed = urlsplit(origin)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or "\\" in origin
        or any(c.isspace() for c in origin)
    ):
        raise ValueError("GitHub host must be an HTTPS origin without credentials or a path.")
    netloc = parsed.hostname.lower()
    if ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("GitHub host has an invalid port.") from exc
    if port is not None and port != 443:
        netloc = f"{netloc}:{port}"
    return f"https://{netloc}"


def resolve_github_host(
    host: str | None = None,
    *,
    profile: str | None = None,
    allow_active_profile: bool = True,
) -> str:
    """Resolve the effective GitHub host.

    Precedence: --host > AGENTOPT_GITHUB_HOST > profile.host > GH_HOST > https://github.com.
    """
    if host is not None:
        return normalize_github_host(host)
    env_host = os.environ.get("AGENTOPT_GITHUB_HOST")
    if env_host:
        return normalize_github_host(env_host)
    if profile:
        saved = get_profile(profile)
        if saved is not None and saved.host:
            return normalize_github_host(saved.host)
    elif allow_active_profile and not os.environ.get("AGENTOPT_COPILOT_HOME"):
        env_profile = os.environ.get(PROFILE_ENV)
        if env_profile:
            saved = get_profile(env_profile)
            if saved is not None and saved.host:
                return normalize_github_host(saved.host)
        else:
            active = get_active_profile()
            if active is not None and active.host:
                return normalize_github_host(active.host)
    gh_host = os.environ.get("GH_HOST")
    if gh_host:
        return normalize_github_host(gh_host)
    return DEFAULT_GITHUB_HOST


def is_valid_verification_uri(url: str, expected_host: str) -> bool:
    """Return True iff *url* targets <expected_host>/login/device (with optional query params)."""
    if not url or "\\" in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return False
    expected = urlsplit(normalize_github_host(expected_host))
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        return False
    try:
        actual_port = 443 if parsed.port is None else parsed.port
    except ValueError:
        return False
    expected_port = 443 if expected.port is None else expected.port
    if parsed.hostname.lower() != (expected.hostname or "").lower() or actual_port != expected_port:
        return False
    return parsed.path.rstrip("/") == "/login/device"


def resolve_login_target(
    *,
    state_dir: Path | None = None,
    profile: str | None = None,
    host: str | None = None,
    set_default: bool = False,
) -> tuple[Path, str | None, str]:
    """Determine (state_dir, target_profile_name, normalized_host) for a login flow."""
    has_home_override = state_dir is not None or bool(os.environ.get("AGENTOPT_COPILOT_HOME"))
    target_profile: str | None = None
    if profile:
        target_profile = validate_profile_name(profile)
    elif not has_home_override:
        env_profile = os.environ.get(PROFILE_ENV)
        if env_profile:
            target_profile = validate_profile_name(env_profile)
        else:
            active = get_active_profile()
            if active is not None:
                target_profile = active.name

    normalized_host = resolve_github_host(
        host,
        profile=target_profile,
        allow_active_profile=not has_home_override,
    )

    if target_profile is None and not has_home_override:
        if set_default or normalized_host != DEFAULT_GITHUB_HOST:
            target_profile = "default"

    if state_dir is not None:
        base = Path(state_dir).expanduser()
    elif target_profile is not None:
        base = profile_state_dir(target_profile, create=False)
    else:
        base = copilot_state_dir()

    return base, target_profile, normalized_host


def resolve_account_selection(choice: Any, accounts: list[AccountChoice]) -> AccountChoice:
    """Resolve a callback return value (AccountChoice, dict, index, account_id, or login) to an AccountChoice."""
    if choice is None:
        raise RuntimeError("Account selection cancelled.")
    if isinstance(choice, AccountChoice):
        return choice
    if isinstance(choice, dict):
        cid = str(choice.get("accountId") or choice.get("account_id") or "")
        for acc in accounts:
            if cid and acc.account_id == cid:
                return acc
        clogin = str(choice.get("login") or "")
        for acc in accounts:
            if clogin and acc.login == clogin:
                return acc
    if isinstance(choice, int) and not isinstance(choice, bool):
        if 0 <= choice < len(accounts):
            return accounts[choice]
        raise ValueError(f"Account index {choice} out of range (0..{len(accounts) - 1}).")
    if isinstance(choice, str):
        val = choice.strip()
        if not val:
            raise RuntimeError("Account selection cancelled.")
        for acc in accounts:
            if acc.account_id == val:
                return acc
        for acc in accounts:
            if acc.login == val:
                return acc
        for acc in accounts:
            if acc.login.lower() == val.lower():
                return acc
        raise ValueError(f"Unknown account selection {choice!r}.")
    raise ValueError(f"Unsupported account selection {choice!r}.")


def detect_auth_source(state_dir: Path | None = None, *, profile: str | None = None) -> str:
    for name in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(name):
            return name
    config = copilot_state_dir(state_dir, profile=profile) / "config.json"
    return f"copilot-sdk file ({config})" if config.is_file() else "none"


def _make_client(state_dir: Path) -> Any:
    from copilot import CopilotClient, RuntimeConnection

    ensure_secure_dir(state_dir)
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_inprocess(base_directory=str(state_dir)),
    )


async def get_auth_status(state_dir: Path | None = None, *, profile: str | None = None) -> AuthStatus:
    base = copilot_state_dir(state_dir, profile=profile)
    client = _make_client(base)
    async with client:
        info = await client.get_auth_status()
        raw_host = getattr(info, "host", None)
        host: str | None = None
        if raw_host:
            try:
                host = normalize_github_host(str(raw_host))
            except ValueError:
                host = str(raw_host)
        return AuthStatus(
            authenticated=bool(info.is_authenticated),
            login=str(info.login or ""),
            host=host,
        )


async def get_quota(state_dir: Path | None = None, *, profile: str | None = None) -> dict[str, dict[str, Any]]:
    from copilot.rpc import AccountGetQuotaRequest

    async with _make_client(copilot_state_dir(state_dir, profile=profile)) as client:
        result = await client.rpc.account.get_quota(AccountGetQuotaRequest())
        return {name: snapshot.to_dict() for name, snapshot in result.quota_snapshots.items()}


async def list_models(state_dir: Path | None = None, *, profile: str | None = None) -> list[ModelEntry]:
    base = copilot_state_dir(state_dir, profile=profile)
    client = _make_client(base)
    async with client:
        info = await client.get_auth_status()
        if not info.is_authenticated:
            raise RuntimeError("Not signed in with GitHub Copilot. Run `agentopt login` first.")
        return to_model_entries(await client.list_models())


def to_model_entries(models: Any) -> list[ModelEntry]:
    """Convert SDK model info objects into ModelEntry records."""
    result: list[ModelEntry] = []
    for m in models or []:
        if isinstance(m, ModelEntry):
            result.append(m)
            continue
        supports = getattr(getattr(m, "capabilities", None), "supports", None)
        reasoning = bool(getattr(supports, "reasoning_effort", False)) if supports is not None else False
        result.append(ModelEntry(id=str(m.id), name=str(getattr(m, "name", m.id)), supports_reasoning_effort=reasoning))
    return result


async def logout_copilot(state_dir: Path | None = None, *, profile: str | None = None) -> AuthStatus:
    base = copilot_state_dir(state_dir, profile=profile)
    client = _make_client(base)
    async with client:
        await client.rpc.account.logout_current()
        info = await client.get_auth_status()
        return AuthStatus(authenticated=bool(info.is_authenticated), login=str(info.login or ""))


async def _try_switch_active_account(client: Any, account_id: str) -> None:
    """Best-effort switch of the active account in a live CopilotClient runtime."""
    if not account_id or not type(client).__module__.startswith("copilot"):
        return
    create_session = getattr(client, "create_session", None)
    if not inspect.iscoroutinefunction(create_session):
        return
    import copilot.rpc as sdk
    from copilot.types import PermissionRequestResult

    session = None
    try:
        session = await create_session(
            on_permission_request=lambda *_: PermissionRequestResult(kind="denied-by-rules"),
        )
        await session.rpc.accounts.switch_active(sdk.AccountsSwitchActiveRequest(account_id=account_id))
    except Exception:
        pass
    finally:
        if session is not None:
            with contextlib.suppress(Exception):
                await session.disconnect()
            with contextlib.suppress(Exception):
                await client.delete_session(session.session_id)


async def login_copilot(
    *,
    state_dir: Path | None = None,
    profile: str | None = None,
    host: str | None = None,
    allow_plaintext: bool = False,
    open_browser: bool = True,
    set_default: bool = False,
    on_device_code: Callable[[str, str], None] | None = None,
    on_select_account: Callable[[list[AccountChoice]], Any] | None = None,
) -> AuthStatus:
    """Run device-code OAuth through the official Copilot SDK runtime."""
    import copilot.rpc as sdk
    from copilot._generated.rpc import _InternalServerRpc

    base, target_profile, normalized_host = resolve_login_target(
        state_dir=state_dir,
        profile=profile,
        host=host,
        set_default=set_default,
    )
    if target_profile is not None and state_dir is None:
        base = profile_state_dir(target_profile, create=True)

    client = _make_client(base)
    async with client:
        api = _InternalServerRpc(await client._started_client()).account.device_code_login
        flow = None
        answered = False
        try:
            flow = await api._begin(sdk.AccountDeviceCodeLoginBeginRequest(host=normalized_host))
            step = flow.step
            while True:
                data = step.to_dict()
                kind = data.get("kind")
                res_data = data.get("result") or {}
                outcome = res_data.get("status")

                if kind == "completed" and outcome == "completed":
                    flow = None
                    info = await client.get_auth_status()
                    login = str(getattr(info, "login", "") or res_data.get("login") or "")
                    raw_host = str(res_data.get("host") or getattr(info, "host", "") or normalized_host)
                    try:
                        resolved_host = normalize_github_host(raw_host)
                    except ValueError:
                        resolved_host = normalized_host
                    if target_profile is not None:
                        save_profile(
                            target_profile,
                            host=resolved_host,
                            login=login,
                            set_active=True if set_default else None,
                        )
                    return AuthStatus(
                        authenticated=bool(getattr(info, "is_authenticated", False)) or bool(login),
                        login=login,
                        host=resolved_host,
                    )

                if outcome == "needs-account-selection":
                    flow = None
                    accounts = [
                        AccountChoice.from_dict(item)
                        for item in (res_data.get("accounts") or [])
                        if isinstance(item, dict)
                    ]
                    if not accounts:
                        raise RuntimeError(
                            "Copilot sign-in requires account selection, but no accounts were returned."
                        )
                    if on_select_account is not None:
                        raw_choice = on_select_account(accounts)
                        if inspect.isawaitable(raw_choice):
                            raw_choice = await raw_choice
                        chosen = resolve_account_selection(raw_choice, accounts)
                    elif len(accounts) == 1:
                        chosen = accounts[0]
                    else:
                        summary = ", ".join(f"{a.login} ({a.host})" for a in accounts)
                        raise RuntimeError(
                            f"Multiple Copilot accounts matched ({summary}); run interactively or pass on_select_account."
                        )
                    await _try_switch_active_account(client, chosen.account_id)
                    info = await client.get_auth_status()
                    login = chosen.login or str(getattr(info, "login", "") or "")
                    resolved_host = chosen.host or normalized_host
                    try:
                        resolved_host = normalize_github_host(resolved_host)
                    except ValueError:
                        resolved_host = normalized_host
                    if target_profile is not None:
                        save_profile(
                            target_profile,
                            host=resolved_host,
                            login=login,
                            set_active=True if set_default else None,
                        )
                    return AuthStatus(
                        authenticated=True,
                        login=login,
                        host=resolved_host,
                    )

                decision = None
                if outcome == "needs-plaintext-consent":
                    if not allow_plaintext or answered:
                        raise RuntimeError(
                            f"GitHub authorized the sign-in, but it was not saved under {base}. "
                            "Re-run `agentopt login` and agree to keep the sign-in in that file."
                        )
                    decision = answered = True
                elif kind == "device-code":
                    url = str(data.get("verificationUri") or "")
                    code = str(data.get("userCode") or "")
                    if not is_valid_verification_uri(url, normalized_host):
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
