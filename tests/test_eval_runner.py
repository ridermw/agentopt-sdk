"""Tests for end-to-end suite evaluation with SkillProvider and deterministic verifiers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import shellcompat as sh

from agentopt.eval_runner import run_eval_suite, write_suite_report
from agentopt.skills import LocalSkillProvider, SkillEntry
from agentopt.tasks import EvalTask, load_task_suite


class _SuiteFakeSession:
    def __init__(self, session_id: str, params: dict[str, Any], reply: str, skill_to_read: str | None = None) -> None:
        self.session_id = session_id
        self.params = params
        self._reply = reply
        self._skill_to_read = skill_to_read
        self._listeners: list[Any] = []

    def on(self, fn: Any) -> Any:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    async def disconnect(self) -> None:
        pass

    async def send_and_wait(self, prompt: str) -> Any:
        provider = (self.params.get("skills") or {}).get("provider")
        if provider is not None and self._skill_to_read:
            provider.read_skill(self._skill_to_read)
        for fn in list(self._listeners):
            fn({"type": "assistant.usage", "data": {"inputTokens": 120, "outputTokens": 15, "responseModel": "gpt-fake"}})
            fn({"type": "assistant.message", "data": {"content": self._reply, "toolRequests": []}})
            fn({"type": "session.idle", "data": {}})
        return SimpleNamespace(data=SimpleNamespace(content=self._reply))


class _SuiteFakeClient:
    def __init__(self, replies: list[tuple[str, str | None]]) -> None:
        self._replies = list(replies)
        self.sessions: list[_SuiteFakeSession] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def create_session(self, **params: Any) -> _SuiteFakeSession:
        reply, skill = self._replies.pop(0)
        sess = _SuiteFakeSession(f"s-{len(self.sessions)}", params, reply, skill)
        self.sessions.append(sess)
        return sess

    async def delete_session(self, session_id: str) -> None:
        pass


async def test_run_eval_suite_with_skills_and_report(tmp_path: Path) -> None:
    suite_path = tmp_path / "tasks.jsonl"
    suite_path.write_text(
        '{"id": "t1", "split": "dev", "prompt": "Return 42", "reference": "42"}\n'
        '{"id": "t2", "split": "dev", "prompt": "Use skill", "verifier": {"type": "skill_used", "skills": ["fmt"]}}\n'
        '{"id": "t3", "split": "test", "prompt": "Skipped by split", "reference": "x"}\n',
        encoding="utf-8",
    )
    tasks = load_task_suite(suite_path, split="dev")
    assert [t.id for t in tasks] == ["t1", "t2"]

    provider = LocalSkillProvider.from_entries([SkillEntry(name="fmt", description="Format", markdown="Format rules")])
    fake = _SuiteFakeClient([("The answer is 42.", None), ("Formatted output", "fmt")])

    report = await run_eval_suite(
        tasks,
        model="auto",
        skill_provider=provider,
        client_factory=lambda _: fake,
    )
    assert report.total == 2
    assert report.passed == 2
    assert report.mean_hard == 1.0
    assert report.total_input_tokens == 240
    assert report.outcomes[1].skills_read == ["fmt"]
    # Verify harness enabled the SDK skill tool alongside the single shell tool when skill_provider is set.
    assert fake.sessions[0].params["tools"]["available_tools"] == [f"custom:{sh.TOOL}", "skill"]
    assert fake.sessions[0].params["skills"]["enabled"] is True

    out_path = tmp_path / "report.json"
    write_suite_report(report, out_path)
    assert out_path.exists()
