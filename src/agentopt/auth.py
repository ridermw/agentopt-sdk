"""GitHub Copilot SDK authentication and model discovery helpers."""

from __future__ import annotations

import contextlib
import os
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from agentopt.config import copilot_state_dir


@dataclass
class AuthStatus:
    authenticated: bool
    login: str


@dataclass
class ModelEntry:
    id: str
    name: str
    supports_reasoning_effort: bool = False


def normalize_github_host(host: str | None) -> str:
    if host is None:
        host = os.environ.get("AGENTOPT_GITHUB_HOST") or "https://github.com"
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


def _make_client(state_dir: Path) -> Any:
    from copilot import CopilotClient, RuntimeConnection

    state_dir.mkdir(parents=True, exist_ok=True)
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_inprocess(base_directory=str(state_dir)),
    )


async def get_auth_status(state_dir: Path | None = None) -> AuthStatus:
    base = state_dir or copilot_state_dir()
    client = _make_client(base)
    async with client:
        info = await client.get_auth_status()
        return AuthStatus(authenticated=bool(info.is_authenticated), login=str(info.login or ""))


async def get_quota(state_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    from copilot.rpc import AccountGetQuotaRequest

    async with _make_client(copilot_state_dir(state_dir)) as client:
        result = await client.rpc.account.get_quota(AccountGetQuotaRequest())
        return {name: snapshot.to_dict() for name, snapshot in result.quota_snapshots.items()}


async def list_models(state_dir: Path | None = None) -> list[ModelEntry]:
    base = state_dir or copilot_state_dir()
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


async def logout_copilot(state_dir: Path | None = None) -> AuthStatus:
    base = state_dir or copilot_state_dir()
    client = _make_client(base)
    async with client:
        await client.rpc.account.logout_current()
        info = await client.get_auth_status()
        return AuthStatus(authenticated=bool(info.is_authenticated), login=str(info.login or ""))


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
                            "Re-run `agentopt login` and agree to keep the sign-in in that file."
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
