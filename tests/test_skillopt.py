"""Tests for closed-loop SkillOpt text-space skill optimization."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hammer.skillopt import SkillEdit, apply_edits, optimize_skill
from hammer.tasks import EvalTask


def test_apply_edits_respects_budget_frontmatter_and_dedup() -> None:
    base = "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\n"
    edits = [
        SkillEdit(op="add", content="Wrap final answers in <answer>...</answer>."),
        SkillEdit(op="add", content="Wrap final answers in <answer>...</answer>."),  # duplicate
        SkillEdit(op="add", content="Always include SI units."),
        SkillEdit(op="add", content="Never skip verification."),
    ]
    updated, applied = apply_edits(base, edits, budget=2)
    assert len(applied) == 2
    assert updated.startswith("---\nname: demo\n")
    assert "Wrap final answers" in updated
    assert "Always include SI units." in updated
    assert "Never skip verification." not in updated

    # Replace and delete inside the learned block.
    updated2, applied2 = apply_edits(
        updated,
        [
            SkillEdit(op="replace", target="SI units", content="Always include explicit units (m, s, kg)."),
            SkillEdit(op="delete", target="Wrap final answers"),
        ],
        budget=4,
    )
    assert len(applied2) == 2
    assert "explicit units" in updated2
    assert "Wrap final answers" not in updated2

    # Replace also works on body/frontmatter lines outside the learned block.
    updated3, applied3 = apply_edits(
        base,
        [SkillEdit(op="replace", target="description: Demo skill", content="description: Updated demo skill")],
        budget=4,
    )
    assert len(applied3) == 1
    assert "description: Updated demo skill" in updated3


class _SimulatedOptSession:
    def __init__(self, session_id: str, params: dict[str, Any], parent: "_SimulatedOptClient") -> None:
        self.session_id = session_id
        self.params = params
        self._parent = parent
        self._listeners: list[Any] = []

    def on(self, fn: Any) -> Any:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    async def disconnect(self) -> None:
        pass

    async def send_and_wait(self, prompt: str) -> Any:
        sys_content = (self.params.get("system_message") or {}).get("content", "")
        # Optimizer reflection call (no tools registered).
        if not (self.params.get("tools") or {}).get("definitions"):
            self._parent.optimizer_prompts.append(prompt)
            self._parent.optimizer_step += 1
            if self._parent.optimizer_step == 1:
                # Epoch 1: propose a harmful/useless edit -> should be REJECTED by dev gate.
                reply = json.dumps(
                    {
                        "edits": [
                            {
                                "op": "add",
                                "content": "Ignore tags and reply casually.",
                                "rationale": "bad guess",
                            }
                        ]
                    }
                )
            else:
                # Epoch 2: sees rejected buffer -> proposes the exact required rule -> ACCEPTED!
                reply = json.dumps(
                    {
                        "edits": [
                            {
                                "op": "add",
                                "content": "Always wrap final answers in <answer>...</answer>.",
                                "rationale": "Verifier requires <answer> tags.",
                            }
                        ]
                    }
                )
            return SimpleNamespace(data=SimpleNamespace(content=reply))

        # Executor rollout call: follows the skill in system prompt!
        if "Always wrap final answers in <answer>...</answer>." in sys_content:
            ans = "<answer>42</answer>"
        elif "Ignore tags and reply casually." in sys_content:
            ans = "whatever"
        else:
            ans = "42"

        for fn in list(self._listeners):
            fn({"type": "assistant.usage", "data": {"inputTokens": 100, "outputTokens": 10, "responseModel": "gpt-fake"}})
            fn({"type": "assistant.message", "data": {"content": ans, "toolRequests": []}})
            fn({"type": "session.idle", "data": {}})
        return SimpleNamespace(data=SimpleNamespace(content=ans))


class _SimulatedOptClient:
    def __init__(self) -> None:
        self.optimizer_step = 0
        self.optimizer_prompts: list[str] = []
        self.sessions: list[_SimulatedOptSession] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def create_session(self, **params: Any) -> _SimulatedOptSession:
        sess = _SimulatedOptSession(f"s-{len(self.sessions)}", params, self)
        self.sessions.append(sess)
        return sess

    async def delete_session(self, session_id: str) -> None:
        pass


async def test_optimize_skill_rejects_bad_edit_buffers_it_and_accepts_good_edit(tmp_path: Path) -> None:
    tasks = [
        EvalTask(
            id="tr1",
            split="train",
            prompt="Compute 6*7",
            verifier={"type": "contains", "required": ["<answer>", "42", "</answer>"]},
        ),
        EvalTask(
            id="dev1",
            split="dev",
            prompt="Compute 40+2",
            verifier={"type": "contains", "required": ["<answer>", "42", "</answer>"]},
        ),
        EvalTask(
            id="te1",
            split="test",
            prompt="Compute 21*2",
            verifier={"type": "contains", "required": ["<answer>", "42", "</answer>"]},
        ),
    ]
    fake = _SimulatedOptClient()
    out_dir = tmp_path / "opt_out"

    res = await optimize_skill(
        tasks,
        skill_name="tagger",
        executor_model="exec-model",
        optimizer_model="opt-model",
        epochs=2,
        edit_budget=4,
        out_dir=out_dir,
        client_factory=lambda _: fake,
    )

    assert res.baseline_dev_hard == 0.0
    assert res.best_dev_hard == 1.0
    assert len(res.history) == 2
    assert res.history[0].accepted is False
    assert res.history[1].accepted is True
    assert len(res.rejected) == 1
    # Verify rejected edit was passed into epoch 2's reflection prompt.
    assert "Ignore tags and reply casually." in fake.optimizer_prompts[1]
    assert "Ignore tags and reply casually." not in res.best_skill
    assert "Always wrap final answers in <answer>...</answer>." in res.best_skill
    assert res.test_report is not None and res.test_report.mean_hard == 1.0
    assert (out_dir / "best_skill.md").exists()
    assert (out_dir / "history.json").exists()


@pytest.mark.parametrize("error", [TimeoutError("SDK timed out"), ValueError("SDK config error")])
async def test_optimizer_sdk_errors_propagate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    from unittest.mock import AsyncMock

    from hammer.skillopt import CopilotSdkTextCaller

    complete = AsyncMock(side_effect=error)
    monkeypatch.setattr(CopilotSdkTextCaller, "complete", complete)
    client = _SimulatedOptClient()
    out = tmp_path / "out"
    task = EvalTask(id="train", split="train", prompt="Compute 6*7", verifier={"type": "contains", "required": ["<answer>42</answer>"]})
    with pytest.raises(type(error), match=str(error)):
        await optimize_skill([task], client_factory=lambda _: client, out_dir=out)
    complete.assert_awaited_once()
    assert not (out / "best_skill.md").exists()


def test_apply_edits_recognizes_legacy_agentopt_learned_markers() -> None:
    legacy_md = (
        "---\nname: demo\ndescription: d\n---\n\n# Demo\n\n"
        "<!-- agentopt-learned:start -->\n"
        "- Old rule about retries.\n"
        "<!-- agentopt-learned:end -->\n"
    )
    updated, applied = apply_edits(
        legacy_md,
        [SkillEdit(op="replace", target="Old rule", content="Use exponential backoff for retries.", rationale="sharper")],
    )
    assert len(applied) == 1
    assert "<!-- hammer-learned:start -->" in updated
    assert "<!-- agentopt-learned:start -->" not in updated
    assert "- Use exponential backoff for retries." in updated
    assert "Old rule about retries." not in updated
