"""Offline tests for the Resource2Skill-style distiller (no live Copilot calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentopt.cli import _build_parser
from agentopt.distill import (
    DISTILL_SYSTEM_PROMPT,
    build_distill_prompt,
    collect_resources,
    distill_skill,
    finalize_skill_markdown,
    normalize_skill_name,
    resolve_out_path,
    strip_code_fence,
    validate_skill_markdown,
)
from agentopt.skills import load_skill_file, parse_frontmatter


class FakeCaller:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def complete(self, system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        self.calls.append({"system": system_prompt, "user": user_prompt, "model": model})
        return self.reply


GOOD_REPLY = """```markdown
---
name: release-runbook
description: Cut and verify a release of the demo service.
---
# Release runbook

## When to use
When asked to ship a new version.

## Procedure
1. Run `make test` and require exit code 0.

## Failure modes
- Tag pushed before tests pass -> broken release -> always run tests first.

## Do not
- Do not run `git push --force` on main.

## Verify
- `git tag --list` shows the new tag.
```"""


def _make_tree(root: Path) -> None:
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "release.md").write_text("# Release\nRun make test before tagging.\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    for skip in (".git", ".venv", "__pycache__", "node_modules"):
        (root / skip).mkdir()
        (root / skip / "junk.md").write_text("SHOULD NOT APPEAR\n", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG\x00\x00binary")
    (root / "blob.txt").write_bytes(b"abc\x00def")
    (root / "empty.md").write_text("   \n", encoding="utf-8")


def test_collect_resources_skips_vcs_venv_cache_and_binaries(tmp_path: Path) -> None:
    _make_tree(tmp_path)
    docs, skipped = collect_resources([tmp_path])
    names = sorted(d.path.relative_to(tmp_path).as_posix() for d in docs)
    assert names == ["docs/release.md", "src/app.py"]
    assert all("SHOULD NOT APPEAR" not in d.text for d in docs)
    assert any("blob.txt" in s and "binary" in s for s in skipped)
    assert any("empty.md" in s for s in skipped)


def test_collect_resources_respects_char_budgets(tmp_path: Path) -> None:
    for i in range(5):
        (tmp_path / f"f{i}.md").write_text("x" * 1000, encoding="utf-8")
    docs, skipped = collect_resources([tmp_path], max_total_chars=2500, max_file_chars=800)
    assert sum(len(d.text) for d in docs) <= 2500
    assert all(len(d.text) <= 800 for d in docs)
    assert all(d.truncated for d in docs)
    assert any("budget exhausted" in s for s in skipped)


def test_collect_resources_dedupes_and_accepts_files(tmp_path: Path) -> None:
    f = tmp_path / "notes.txt"
    f.write_text("hello", encoding="utf-8")
    docs, _ = collect_resources([f, tmp_path, f])
    assert len(docs) == 1


def test_collect_resources_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        collect_resources([tmp_path / "nope"])


def test_normalize_skill_name() -> None:
    assert normalize_skill_name("My Cool_Skill!!") == "my-cool-skill"
    assert normalize_skill_name("  release--runbook ") == "release-runbook"
    with pytest.raises(ValueError):
        normalize_skill_name("!!!")


def test_build_distill_prompt_includes_rubric_and_files(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha content", encoding="utf-8")
    docs, _ = collect_resources([tmp_path])
    system, user = build_distill_prompt("demo-skill", docs, goal="ship releases")
    assert "Failure-mechanism encoding" in system
    assert "Actionable specificity" in system
    assert "High-risk action blacklist" in system
    assert system == DISTILL_SYSTEM_PROMPT
    assert "alpha content" in user and "a.md" in user
    assert "name: demo-skill" in user and "ship releases" in user


def test_strip_code_fence() -> None:
    assert strip_code_fence("```md\n---\nname: x\n---\nbody\n```") == "---\nname: x\n---\nbody"
    assert strip_code_fence("plain") == "plain"


def test_finalize_forces_name_and_quotes_description() -> None:
    raw = "Sure! Here it is:\n---\nname: wrong-name\ndescription: Use when: deploying\nversion: 1\n---\n# Title\nBody text\n"
    md, desc = finalize_skill_markdown(raw, "right-name")
    meta, body = parse_frontmatter(md)
    assert meta["name"] == "right-name"
    assert meta["description"] == "Use when: deploying"
    assert meta["version"] == "1"
    assert desc == "Use when: deploying"
    assert body.lstrip().startswith("# Title")
    assert validate_skill_markdown(md) == []


def test_finalize_adds_frontmatter_when_missing() -> None:
    md, desc = finalize_skill_markdown("# Deploy guide\n\n- step one\n", "deploy-guide")
    assert md.startswith("---\nname: deploy-guide\n")
    assert desc == "Deploy guide"
    assert validate_skill_markdown(md) == []


def test_finalize_uses_fallback_description() -> None:
    _, desc = finalize_skill_markdown("- only bullets\n", "x", fallback_description="Help with X")
    assert desc == "Help with X"


def test_finalize_rejects_empty_body() -> None:
    with pytest.raises(ValueError):
        finalize_skill_markdown("---\nname: a\ndescription: b\n---\n\n", "a")


def test_validate_skill_markdown_reports_problems() -> None:
    assert "missing YAML frontmatter" in validate_skill_markdown("# no frontmatter")
    problems = validate_skill_markdown("---\nname: Bad Name\n---\nbody\n")
    assert any("kebab-case" in p for p in problems)
    assert any("description" in p for p in problems)


def test_resolve_out_path(tmp_path: Path) -> None:
    assert resolve_out_path(tmp_path / "skill.md") == tmp_path / "skill.md"
    assert resolve_out_path(tmp_path / "skills" / "demo") == tmp_path / "skills" / "demo" / "SKILL.md"


async def test_distill_skill_with_fake_caller_writes_loadable_skill(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    _make_tree(src)
    caller = FakeCaller(GOOD_REPLY)
    out_dir = tmp_path / "skills" / "release-runbook"
    res = await distill_skill([src], "Release Runbook", caller, goal="ship releases", out=out_dir, model="gpt-x")

    assert len(caller.calls) == 1
    call = caller.calls[0]
    assert call["model"] == "gpt-x"
    assert "Run make test before tagging." in call["user"]
    assert "SHOULD NOT APPEAR" not in call["user"]

    assert res.name == "release-runbook"
    assert res.description == "Cut and verify a release of the demo service."
    assert res.out_path == out_dir / "SKILL.md"
    assert res.out_path.read_text(encoding="utf-8") == res.markdown
    assert not res.markdown.startswith("```")
    entry = load_skill_file(res.out_path)
    assert entry.name == "release-runbook"
    assert "git push --force" in entry.markdown
    assert res.to_dict()["sources"]


async def test_distill_skill_errors_on_empty_reply_and_no_resources(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("content", encoding="utf-8")
    with pytest.raises(RuntimeError):
        await distill_skill([tmp_path], "x", FakeCaller("   "))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        await distill_skill([empty], "x", FakeCaller(GOOD_REPLY))


def test_cli_parser_accepts_distill_args(tmp_path: Path) -> None:
    args = _build_parser().parse_args(
        ["distill", "--from", "docs", "--from", "src", "--name", "demo", "--out", str(tmp_path / "SKILL.md")]
    )
    assert args.subcommand == "distill"
    assert [p.as_posix() for p in args.sources] == ["docs", "src"]
    assert args.name == "demo" and args.model == "auto"


def test_cli_distill_refuses_to_overwrite_without_force(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agentopt.cli import main

    out = tmp_path / "SKILL.md"
    out.write_text("existing", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["distill", "--from", str(tmp_path), "--name", "demo", "--out", str(out)])
    assert exc.value.code == 1
    assert "--force" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "existing"
