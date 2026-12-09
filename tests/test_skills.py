"""Tests for SkillCatalog, LocalSkillProvider, and Copilot SDK SkillProvider integration."""

from __future__ import annotations

from pathlib import Path

from copilot.session import SkillProvider

from agentopt.skills import LocalSkillProvider, SkillEntry, discover_skills, parse_frontmatter


def test_parse_frontmatter_and_directory_discovery(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "commit-style"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: commit-style\ndescription: Imperative git commits\nversion: 1.2\n---\nUse imperative mood.\n",
        encoding="utf-8",
    )
    hidden_dir = tmp_path / "skills" / "internal-only"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "SKILL.md").write_text(
        "---\nname: internal-only\ndescription: Manual only\ndisable-model-invocation: true\n---\nManual.\n",
        encoding="utf-8",
    )

    meta, body = parse_frontmatter("---\nname: demo\ndescription: 'Quoted desc'\n---\nBody text")
    assert meta == {"name": "demo", "description": "Quoted desc"}
    assert body == "Body text"

    entries = discover_skills([tmp_path / "skills"])
    assert {e.name for e in entries} == {"commit-style", "internal-only"}

    provider = LocalSkillProvider.from_paths([tmp_path / "skills"])
    assert isinstance(provider, SkillProvider)

    descriptors = provider.list_skills()
    assert len(descriptors) == 2
    by_name = {d.name: d for d in descriptors}
    assert by_name["commit-style"].directory == str(skill_dir.resolve())
    assert by_name["internal-only"].disable_model_invocation is True

    # Catalog prompt hides disable_model_invocation skills.
    catalog = provider.format_catalog_prompt()
    assert "commit-style: Imperative git commits" in catalog
    assert "internal-only" not in catalog

    # Read tracking records activated skills without duplicates.
    assert "imperative mood" in (provider.read_skill("commit-style") or "").lower()
    assert provider.read_skill("commit-style") is not None
    assert provider.read_skill("missing") is None
    assert provider.skills_read() == ["commit-style"]

    provider.reset_read_log()
    assert provider.skills_read() == []


def test_in_memory_skill_swap_for_optimization() -> None:
    provider = LocalSkillProvider.from_entries(
        [SkillEntry(name="opt", description="v1", markdown="v1 body")]
    )
    assert provider.read_skill("opt") == "v1 body"
    provider.put(SkillEntry(name="opt", description="v2", markdown="v2 body"))
    assert provider.read_skill("opt") == "v2 body"
