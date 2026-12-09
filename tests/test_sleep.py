"""Tests for local session harvesting, secret redaction, staging, and adoption."""

from __future__ import annotations

import json
from pathlib import Path

from agentopt.sleep import (
    adopt_staged_proposal,
    digests_to_tasks,
    find_latest_staged_proposal,
    harvest_sessions,
    redact_secrets,
    stage_skill_proposal,
)


def test_redact_secrets_scrubs_tokens() -> None:
    text = (
        "token=gho_1234567890abcdefghij1234567890 "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload "
        "key=sk-1234567890abcdefghijklmnop"
    )
    redacted = redact_secrets(text)
    assert "gho_" not in redacted
    assert "eyJhbGci" not in redacted
    assert "sk-12345" not in redacted
    assert "[REDACTED]" in redacted


def test_harvest_sessions_filters_project_and_extracts_feedback(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    proj_a = tmp_path / "proj-a"
    proj_b = tmp_path / "proj-b"
    proj_a.mkdir()
    proj_b.mkdir()

    # Session in proj_a with user correction + tool call + secret token.
    sa = sessions_dir / "20261209-010000-aaaa"
    (sa / "log").mkdir(parents=True)
    (sa / "session.json").write_text(json.dumps({"id": "aaaa", "cwd": str(proj_a.resolve()), "created_at": 100.0}))
    (sa / "transcript.json").write_text(
        json.dumps(
            {
                "items": [
                    {"role": "user", "content": "Run tests using gho_1234567890abcdefghij1234567890"},
                    {"role": "assistant", "content": "Ran pytest."},
                    {"role": "user", "content": "That was wrong, use pytest -q instead."},
                    {"role": "assistant", "content": "Fixed."},
                ]
            }
        )
    )
    (sa / "log" / "journal.jsonl").write_text(
        json.dumps({"kind": "tool_call", "tool": "bash"}) + "\n"
        + json.dumps({"kind": "run_complete", "skills_read": ["pytest-skill"]}) + "\n"
    )

    # Session in proj_b (should be excluded when filtering to proj_a).
    sb = sessions_dir / "20261209-020000-bbbb"
    (sb / "log").mkdir(parents=True)
    (sb / "session.json").write_text(json.dumps({"id": "bbbb", "cwd": str(proj_b.resolve()), "created_at": 200.0}))
    (sb / "transcript.json").write_text(json.dumps({"items": [{"role": "user", "content": "Other project"}]}))

    digests = harvest_sessions(sessions_dir=sessions_dir, project=proj_a)
    assert len(digests) == 1
    d = digests[0]
    assert d.session_id == "aaaa"
    assert "gho_" not in d.intent
    assert "[REDACTED]" in d.intent
    assert len(d.feedback_signals) == 1
    assert d.tools_used == ["bash"]
    assert d.skills_used == ["pytest-skill"]

    tasks = digests_to_tasks(digests)
    assert len(tasks) == 1
    assert "Additional user constraints" in tasks[0].prompt


def test_stage_and_adopt_creates_backup_and_updates_target(tmp_path: Path) -> None:
    target = tmp_path / "skills" / "my-skill" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text("# Old skill\n", encoding="utf-8")

    staged = stage_skill_proposal(
        target,
        "# Improved skill\n- Use pytest -q\n",
        metadata={"baseline_dev_hard": 0.5, "best_dev_hard": 1.0},
        base_dir=tmp_path / "staged",
    )
    assert target.read_text(encoding="utf-8") == "# Old skill\n"
    assert find_latest_staged_proposal(tmp_path / "staged") == staged.proposal_dir

    updated_path, backup_path = adopt_staged_proposal(staged.proposal_dir)
    assert updated_path == target.resolve()
    assert backup_path is not None and backup_path.exists()
    assert backup_path.read_text(encoding="utf-8") == "# Old skill\n"
    assert "Use pytest -q" in target.read_text(encoding="utf-8")
