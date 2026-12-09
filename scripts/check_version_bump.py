"""Verify that a pull request strictly increases hammer.__version__ over its base ref."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

VERSION_FILE = "src/hammer/__init__.py"
LEGACY_VERSION_FILES = ("src/agentopt/__init__.py",)
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def parse_semver(raw: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(raw.strip())
    if not match:
        raise ValueError(f"Version {raw!r} must follow MAJOR.MINOR.PATCH (e.g. 0.2.1)")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def extract_version(source: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise ValueError(f"Could not find string __version__ assignment in {VERSION_FILE}")


def check_bump(base_version: str, head_version: str) -> tuple[bool, str]:
    base_tuple = parse_semver(base_version)
    head_tuple = parse_semver(head_version)
    if head_tuple <= base_tuple:
        return (
            False,
            f"PR must bump {VERSION_FILE} __version__ above base {base_version!r} (got {head_version!r}).",
        )
    return True, f"Version bump verified: {base_version} -> {head_version}"


def _read_git_file(ref: str, relpath: str, *, repo: Path) -> str:
    proc = subprocess.run(
        ["git", "show", f"{ref}:{relpath}"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git show {ref}:{relpath} failed: {proc.stderr.strip()}")
    return proc.stdout


def _read_base_version_file(ref: str, *, repo: Path) -> str:
    last_err: Exception | None = None
    for relpath in (VERSION_FILE, *LEGACY_VERSION_FILES):
        try:
            return _read_git_file(ref, relpath, repo=repo)
        except RuntimeError as exc:
            last_err = exc
    raise RuntimeError(f"Could not read version file on {ref}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Base git ref to compare against (e.g. origin/main).")
    parser.add_argument("--head", default=None, help="Optional head git ref (default: working tree file).")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root (default: .).")
    args = parser.parse_args(argv)

    base_src = _read_base_version_file(args.base, repo=args.repo)
    head_src = (
        _read_git_file(args.head, VERSION_FILE, repo=args.repo)
        if args.head
        else (args.repo / VERSION_FILE).read_text(encoding="utf-8")
    )
    ok, message = check_bump(extract_version(base_src), extract_version(head_src))
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
