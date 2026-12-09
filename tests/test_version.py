"""Tests for single-source-of-truth package versioning and the PR version-bump gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from agentopt import __version__
from agentopt.mcp_bridge import CLIENT_INFO

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_version_bump.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_version_bump", _SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_version_is_valid_semver_and_shared_by_mcp_bridge():
    checker = _load_checker()
    major, minor, patch = checker.parse_semver(__version__)
    assert (major, minor, patch) >= (0, 2, 0)
    assert CLIENT_INFO["version"] == __version__


def test_extract_version_and_check_bump():
    checker = _load_checker()
    assert checker.extract_version('__version__ = "1.2.3"\n') == "1.2.3"
    with pytest.raises(ValueError):
        checker.extract_version("VERSION = '1.2.3'\n")
    with pytest.raises(ValueError):
        checker.parse_semver("1.2")
    with pytest.raises(ValueError):
        checker.parse_semver("0.02.1")
    with pytest.raises(ValueError):
        checker.parse_semver("0.2.\u0661")

    assert checker.check_bump("0.1.0", "0.1.1")[0] is True
    assert checker.check_bump("0.1.9", "0.2.0")[0] is True
    assert checker.check_bump("0.9.9", "1.0.0")[0] is True
    assert checker.check_bump("0.2.0", "0.2.0")[0] is False
    assert checker.check_bump("0.2.1", "0.2.0")[0] is False
