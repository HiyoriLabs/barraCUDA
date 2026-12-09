# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fixtures shared by the tools tests."""

from __future__ import annotations

import subprocess

import pytest

# The variables git clears when it moves into another repository. From a
# linked worktree, git exports GIT_DIR and GIT_INDEX_FILE to its hooks, and
# the commit hook runs these tests: inherited, they would point each test's
# git commands at the repository being committed to.
REPOSITORY_VARIABLES = subprocess.run(
    ["git", "rev-parse", "--local-env-vars"], check=True, capture_output=True, text=True
).stdout.split()


@pytest.fixture(autouse=True)
def own_repositories(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in REPOSITORY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
