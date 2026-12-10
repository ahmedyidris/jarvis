"""Ensure pyproject.toml, package __version__, and CLI version stay in sync."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import jarvis


def test_package_and_pyproject_version_match() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, flags=re.MULTILINE)
    assert match is not None, "version not found in pyproject.toml"
    assert jarvis.__version__ == match.group(1) == "1.2.0"


def test_cli_version_matches_package() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "jarvis.cli", "version"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"jarvis {jarvis.__version__}" in proc.stdout.strip()
