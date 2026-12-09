# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/branch_files.py, which keeps the push lint to a branch's own files.

After a branch merges main, pre-commit hands the push hooks every file the
merge brought in. Each test builds a small repository whose main moved on
after the branch forked, merges it into the branch, and checks that only the
branch's own changes reach the command.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "branch_files.py"
sys.path.insert(0, str(REPO / "tools"))

import branch_files  # noqa: E402

# Writes its arguments to args.txt and exits 3, so a test sees what it got.
RECORD = "import sys; open('args.txt', 'w').write(repr(sys.argv[1:])); sys.exit(3)"


def git(root: Path, *args: str) -> None:
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args]
    subprocess.run(command, cwd=root, check=True, capture_output=True)


def commit(root: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        (root / name).write_text(text)
    git(root, "add", *files)
    git(root, "commit", "-q", "-m", message)


@pytest.fixture
def merged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Keep the developer's git configuration, such as commit signing, out.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, {"own.cpp": "int a;\n", "landed.cpp": "int b;\n"}, "base")
    git(tmp_path, "switch", "-q", "-c", "topic")
    commit(tmp_path, {"own.cpp": "int a = 1;\n", "added.cpp": "int c;\n"}, "topic")
    git(tmp_path, "switch", "-q", "main")
    commit(tmp_path, {"landed.cpp": "int b = 2;\n", "brought.cpp": "int d;\n"}, "main")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "main")
    git(tmp_path, "switch", "-q", "topic")
    git(tmp_path, "merge", "-q", "--no-edit", "main")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_keeps_only_the_files_that_differ_from_main(merged: Path) -> None:
    files = ["added.cpp", "brought.cpp", "landed.cpp", "own.cpp"]
    assert branch_files.differing(files) == ["added.cpp", "own.cpp"]


def test_runs_the_command_on_the_kept_files_after_the_last_separator(merged: Path) -> None:
    command = [sys.executable, "-c", RECORD, "-p", "--", "x"]
    status = branch_files.main([*command, "--", "landed.cpp", "own.cpp", "brought.cpp"])
    assert status == 3
    assert (merged / "args.txt").read_text() == repr(["-p", "--", "x", "own.cpp"])


def test_skips_the_command_when_every_file_matches_main(merged: Path) -> None:
    command = [sys.executable, str(TOOL), sys.executable, "-c", RECORD, "--"]
    result = subprocess.run([*command, "landed.cpp", "brought.cpp"], cwd=merged)
    assert result.returncode == 0
    assert not (merged / "args.txt").exists()
