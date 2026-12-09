# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the push checks once over the changes of every ref that a push updates.

Git runs the pre-push hook once for each push. It passes the remote's name and
URL as arguments, and on standard input a line for each ref the push updates:

    <local ref> <local object> <remote ref> <remote object>

pre-commit's own pre-push hook (`pre-commit hook-impl --hook-type=pre-push`)
takes the files that the first ref with commits to push changes, and stops
there, so a push of a stack of branches checked only one of them. This finds
the files that each ref changes, as pre-commit finds them for that one ref,
and runs the checks once over all of them:

    python3 tools/pre_push.py REMOTE URL -- COMMAND...

The command gets the files as its last arguments. It runs with the work tree's
unstaged changes set aside, as pre-commit runs its push checks.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Iterable

from pre_commit.staged_files_only import staged_files_only  # type: ignore[import-untyped]
from pre_commit.store import Store  # type: ignore[import-untyped]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def names(listing: str) -> list[str]:
    """The paths in a listing that git separated with NULs."""
    return [name for name in listing.split("\0") if name]


def changed(remote: str, local: str, old: str) -> list[str]:
    """The files that the push of commit local changes, over old on the remote.

    From old if this repository has it and the histories share a merge base;
    every file for an unrelated replacement. Otherwise from the parent of
    the oldest commit that no ref of the remote holds, or every file if that
    commit starts the history.
    """
    known = bool(old.strip("0")) and (
        subprocess.run(["git", "rev-list", "--quiet", old], capture_output=True).returncode == 0
    )
    if known:
        shared = subprocess.run(["git", "merge-base", old, local], capture_output=True)
        if shared.returncode == 1:
            return names(git("ls-tree", "-r", "-z", "--name-only", local))
        shared.check_returncode()
        base = old
    else:
        new = git("rev-list", local, "--topo-order", "--reverse", "--not", f"--remotes={remote}")
        if not new:
            return []
        oldest = new.split()[0]
        if len(git("rev-list", "--parents", "-n", "1", oldest).split()) == 1:
            return names(git("ls-tree", "-r", "-z", "--name-only", local))
        base = f"{oldest}^"
    return names(git("diff", "--name-only", "--no-ext-diff", "-z", f"{base}...{local}"))


def pushed(remote: str, lines: Iterable[str]) -> list[str]:
    """The files that any ref of the push changes, once each, from git's lines."""
    files: dict[str, None] = {}
    for line in lines:
        _, local, _, old = line.rsplit(maxsplit=3)
        # A ref that the push deletes has no local object.
        if local.strip("0"):
            files.update(dict.fromkeys(changed(remote, local, old)))
    return list(files)


def main(argv: list[str]) -> int:
    remote, command = argv[0], argv[argv.index("--") + 1 :]
    files = pushed(remote, sys.stdin.read().splitlines())
    if not files:
        return 0
    # pre-commit's own messages about the changes it sets aside.
    logging.basicConfig(format="[%(levelname)s] %(message)s", level=logging.INFO)
    with staged_files_only(Store().directory):
        return subprocess.run([*command, *files]).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
