# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run a command on the given files that differ from origin/main.

pre-commit hands each pre-push hook every file in the pushed range. After a
branch merges main, that range holds every file the merge brought in, though
each was checked when its own branch was pushed, and clang-tidy takes hours
over them on a small host. This keeps the files whose committed content
differs from origin/main's, so a push checks only the branch's own changes:

    python3 tools/branch_files.py COMMAND... -- FILE...

pre-commit appends the files to the hook's entry, which ends with `--`. The
command can hold `--` of its own, so the files follow the last one.
"""

from __future__ import annotations

import subprocess
import sys

BASE = "origin/main"


def differing(files: list[str]) -> list[str]:
    listed = subprocess.run(
        ["git", "diff", "--name-only", "-z", BASE, "HEAD", "--", *files],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    changed = set(listed.split("\0"))
    return [name for name in files if name in changed]


def main(argv: list[str]) -> int:
    separator = len(argv) - 1 - argv[::-1].index("--")
    command, files = argv[:separator], argv[separator + 1 :]
    kept = differing(files)
    if not kept:
        return 0
    return subprocess.run([*command, *kept]).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
