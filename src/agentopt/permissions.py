"""Policy-compliant permission handlers for Copilot SDK sessions."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Callable

from agentopt.terminal import sanitize_terminal_text


def _prompt_stderr(prompt: str) -> str:
    print(prompt, file=sys.stderr, end="", flush=True)
    return input()


@dataclass
class PermissionPolicy:
    """Evaluates Copilot SDK permission requests while respecting managed policies.

    Never uses PermissionHandler.approve_all, which the SDK blocks when managed
    settings are enabled. If the runtime flags a request with
    ``managed_approval_required=True``, non-interactive modes always fail closed.
    """

    mode: str = "interactive"  # "interactive" | "auto" | "deny"
    input_fn: Callable[[str], str] = _prompt_stderr
    output_fn: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True)
    session_approved_tools: set[str] = field(default_factory=set)

    def __call__(self, request: Any, invocation: dict[str, Any]) -> Any:
        from copilot.rpc import PermissionDecisionApproveOnce, PermissionDecisionReject
        from copilot.session import PermissionNoResult

        managed_required = getattr(request, "managed_approval_required", False) is True
        tool_name = str(getattr(request, "tool_name", None) or getattr(request, "kind", "tool"))
        summary = _describe_request(request)

        if self.mode == "deny":
            return PermissionDecisionReject(feedback="Tool execution denied by permission policy.")

        if self.mode == "auto":
            if managed_required:
                return PermissionNoResult()
            return PermissionDecisionApproveOnce()

        # Interactive mode: reuse session approval unless managed policy requires explicit prompt.
        if not managed_required and tool_name in self.session_approved_tools:
            return PermissionDecisionApproveOnce()

        if not _is_interactive_stdin(self.input_fn):
            if managed_required:
                return PermissionNoResult()
            return PermissionDecisionReject(feedback="Non-interactive session cannot prompt for approval.")

        self.output_fn(f"\n[permission] {sanitize_terminal_text(summary)}")
        prompt = "Approve? [y]es once / [s]ession / [n]o: " if not managed_required else "Approve? [y]es once / [n]o: "
        try:
            answer = self.input_fn(prompt).strip().lower()
        except EOFError:
            return PermissionDecisionReject(feedback="User cancelled permission prompt.")

        if answer in ("y", "yes"):
            return PermissionDecisionApproveOnce()
        if not managed_required and answer in ("s", "session"):
            self.session_approved_tools.add(tool_name)
            return PermissionDecisionApproveOnce()
        return PermissionDecisionReject(feedback="User denied tool execution.")


def _is_interactive_stdin(input_fn: Callable[[str], str]) -> bool:
    if input_fn is not _prompt_stderr and input_fn is not input:
        return True
    try:
        return sys.stdin.isatty()
    except Exception:
        return False


def _describe_request(request: Any) -> str:
    kind = getattr(request, "kind", type(request).__name__)
    tool_name = getattr(request, "tool_name", None)
    tool_args = getattr(request, "tool_args", None) or getattr(request, "arguments", None)
    if isinstance(tool_args, dict) and "command" in tool_args:
        desc = tool_args.get("description") or ""
        cmd = str(tool_args["command"])
        if len(cmd) > 160:
            cmd = cmd[:160] + "..."
        return f"{tool_name or kind}: {desc} -> `{cmd}`" if desc else f"{tool_name or kind}: `{cmd}`"
    if tool_name:
        return f"{tool_name} ({kind})"
    return str(kind)
