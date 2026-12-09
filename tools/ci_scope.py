# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Select the CI jobs that a pull request needs, from the paths it changes.

    git diff --name-only BASE HEAD | python3 tools/ci_scope.py >> "$GITHUB_OUTPUT"

prints `cpp=true` or `cpp=false`, for the jobs that build and test the C++:
they run unless every changed path is documentation (Markdown, or anything
under docs/) or a tool under tools/ that no C++ job runs. The tools tests run
on every change regardless. An empty list selects every job.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable

# The tools that the C++ jobs run, the modules they import, and this one,
# which decides whether those jobs run.
CPP_TOOLS = frozenset(
    {
        "tools/bootstrap.py",
        "tools/ci_scope.py",
        "tools/coverage_gate.py",
        "tools/toolchains.py",
    }
)


def needs_cpp(path: str) -> bool:
    """Whether a change to path needs the C++ jobs."""
    if path.endswith(".md") or path.startswith("docs/"):
        return False
    if path.startswith("tools/"):
        return path in CPP_TOOLS
    return True


def scope(lines: Iterable[str]) -> dict[str, bool]:
    """The jobs, each with whether the changed paths, one per line, need it."""
    paths = [line.strip() for line in lines if line.strip()]
    return {"cpp": not paths or any(needs_cpp(path) for path in paths)}


def main() -> int:
    for job, needed in scope(sys.stdin).items():
        print(f"{job}={'true' if needed else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
