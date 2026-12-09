# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/pre_push.py, which runs the push checks over every ref of a push.

Each test pushes from a clone to a bare repository through a pre-push hook that
runs tools/pre_push.py. In place of pre-commit's checks, the hook's command
records the files it gets and what tracked.txt holds while it runs.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "pre_push.py"
sys.path.insert(0, str(REPO / "tools"))

import pre_push  # noqa: E402

# Appends what it gets to the file that CALLS names, and exits with STATUS.
RECORD = """\
import json, os, sys
seen = {"files": sorted(sys.argv[1:]), "tracked": open("tracked.txt").read()}
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps(seen) + "\\n")
sys.exit(int(os.environ["STATUS"]))
"""


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args]
    return subprocess.run(command, cwd=root, check=check, capture_output=True, text=True)


def commit(root: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        (root / name).write_text(text)
    git(root, "add", *files)
    git(root, "commit", "-q", "-m", message)


def calls() -> list[dict[str, object]]:
    """The commands that the hook ran since the last call of this."""
    path = Path(os.environ["CALLS"])
    lines = path.read_text().splitlines() if path.exists() else []
    path.unlink(missing_ok=True)
    return [json.loads(line) for line in lines]


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clone whose main is on its remote, origin, with the hook installed."""
    # Keep the developer's git configuration, such as commit signing, out.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("PRE_COMMIT_HOME", str(tmp_path / "pre-commit"))
    monkeypatch.setenv("CALLS", str(tmp_path / "calls.jsonl"))
    monkeypatch.setenv("STATUS", "0")
    root = tmp_path / "clone"
    root.mkdir()
    git(tmp_path, "init", "-q", "--bare", "-b", "main", "remote.git")
    git(root, "init", "-q", "-b", "main")
    git(root, "remote", "add", "origin", str(tmp_path / "remote.git"))
    commit(root, {"tracked.txt": "base\n", "other.txt": "base\n"}, "base")
    git(root, "push", "-q", "origin", "main")
    record = tmp_path / "record.py"
    record.write_text(RECORD)
    hook = tmp_path / "hooks" / "pre-push"
    hook.parent.mkdir()
    hook.write_text(
        "#!/bin/sh\n"
        f'exec {shlex.join([sys.executable, str(TOOL)])} "$@" -- '
        f"{shlex.join([sys.executable, str(record)])}\n"
    )
    hook.chmod(0o755)
    git(root, "config", "core.hooksPath", str(hook.parent))
    monkeypatch.chdir(root)
    return root


def test_checks_every_branch_of_a_push_at_once(clone: Path) -> None:
    git(clone, "switch", "-q", "-c", "updated")
    commit(clone, {"updated.txt": "1\n"}, "updated")
    git(clone, "push", "-q", "origin", "updated")
    calls()
    # A branch that the push forces over its old commit, and a new one.
    (clone / "updated.txt").write_text("2\n")
    git(clone, "commit", "-q", "-a", "--amend", "-m", "updated again")
    git(clone, "switch", "-q", "-c", "new", "main")
    commit(clone, {"new.txt": "1\n"}, "new")
    git(clone, "push", "-q", "--force", "origin", "updated", "new")
    assert calls() == [{"files": ["new.txt", "updated.txt"], "tracked": "base\n"}]


def test_runs_nothing_for_a_push_with_nothing_to_check(clone: Path) -> None:
    # A new branch at a commit that the remote has, then its deletion.
    git(clone, "push", "-q", "origin", "main:refs/heads/copy")
    git(clone, "push", "-q", "origin", ":refs/heads/copy")
    assert calls() == []


def test_stops_the_push_when_the_checks_fail(clone: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git(clone, "switch", "-q", "-c", "topic")
    commit(clone, {"topic.txt": "1\n"}, "topic")
    monkeypatch.setenv("STATUS", "3")
    assert git(clone, "push", "-q", "origin", "topic", check=False).returncode != 0
    assert calls() == [{"files": ["topic.txt"], "tracked": "base\n"}]
    assert git(clone, "ls-remote", "origin", "refs/heads/topic").stdout == ""


def test_sets_unstaged_changes_aside_while_the_checks_run(clone: Path) -> None:
    git(clone, "switch", "-q", "-c", "topic")
    commit(clone, {"tracked.txt": "committed\n"}, "topic")
    (clone / "tracked.txt").write_text("unstaged\n")
    git(clone, "push", "-q", "origin", "topic")
    assert calls() == [{"files": ["tracked.txt"], "tracked": "committed\n"}]
    assert (clone / "tracked.txt").read_text() == "unstaged\n"


def test_checks_every_file_of_a_history_that_the_remote_lacks(clone: Path, tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "--bare", "-b", "main", "empty.git")
    git(clone, "remote", "add", "empty", str(tmp_path / "empty.git"))
    git(clone, "push", "-q", "empty", "main")
    assert calls() == [{"files": ["other.txt", "tracked.txt"], "tracked": "base\n"}]


def test_checks_every_file_when_replacing_an_unrelated_history(clone: Path) -> None:
    git(clone, "switch", "-q", "--orphan", "replacement")
    commit(clone, {"tracked.txt": "replacement\n", "new.txt": "1\n"}, "replacement")
    git(clone, "push", "-q", "--force", "origin", "HEAD:main")
    assert calls() == [{"files": ["new.txt", "tracked.txt"], "tracked": "replacement\n"}]


def test_takes_the_commits_that_the_remote_lacks_when_its_old_commit_is_unknown(
    clone: Path,
) -> None:
    git(clone, "switch", "-q", "-c", "topic")
    commit(clone, {"topic.txt": "1\n"}, "topic")
    local = git(clone, "rev-parse", "HEAD").stdout.strip()
    line = f"refs/heads/topic {local} refs/heads/topic {'f' * 40}"
    assert pre_push.pushed("origin", [line]) == ["topic.txt"]
