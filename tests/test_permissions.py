"""Tests for policy-compliant Copilot SDK permission handling."""

from __future__ import annotations

from types import SimpleNamespace

from copilot.rpc import PermissionDecisionApproveOnce, PermissionDecisionReject
from copilot.session import PermissionNoResult

from agentopt.permissions import PermissionPolicy


def test_auto_mode_approves_unmanaged_and_fails_closed_on_managed_approval_required() -> None:
    policy = PermissionPolicy(mode="auto")

    normal_req = SimpleNamespace(kind="custom-tool", tool_name="bash", managed_approval_required=False)
    assert isinstance(policy(normal_req, {"managed_settings_enabled": True}), PermissionDecisionApproveOnce)

    managed_req = SimpleNamespace(kind="custom-tool", tool_name="bash", managed_approval_required=True)
    assert isinstance(policy(managed_req, {"managed_settings_enabled": True}), PermissionNoResult)


def test_deny_mode_always_rejects() -> None:
    policy = PermissionPolicy(mode="deny")
    req = SimpleNamespace(kind="custom-tool", tool_name="bash", managed_approval_required=False)
    res = policy(req, {"managed_settings_enabled": True})
    assert isinstance(res, PermissionDecisionReject)


def test_interactive_mode_session_approval_respects_managed_override() -> None:
    answers = iter(["s", "n"])
    policy = PermissionPolicy(mode="interactive", input_fn=lambda _: next(answers), output_fn=lambda _: None)

    req = SimpleNamespace(kind="custom-tool", tool_name="bash", managed_approval_required=False)
    # First call prompts and receives 's' (session).
    assert isinstance(policy(req, {"managed_settings_enabled": True}), PermissionDecisionApproveOnce)
    # Second unmanaged call reuses session approval without prompting.
    assert isinstance(policy(req, {"managed_settings_enabled": True}), PermissionDecisionApproveOnce)

    # A request flagged managed_approval_required MUST still prompt and honor 'n'.
    managed_req = SimpleNamespace(kind="custom-tool", tool_name="bash", managed_approval_required=True)
    assert isinstance(policy(managed_req, {"managed_settings_enabled": True}), PermissionDecisionReject)
