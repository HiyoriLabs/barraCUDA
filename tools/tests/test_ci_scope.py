# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/ci_scope.py, which decides whether a change runs the C++ jobs.

A change that skipped the C++ jobs wrongly would merge untested code, so any
path the rules do not know runs them, and every tool that a job runs, or that
such a tool imports, counts as code.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "ci_scope.py"
sys.path.insert(0, str(REPO / "tools"))

import ci_scope  # noqa: E402


def test_documentation_and_other_tools_need_no_cpp_job() -> None:
    paths = [
        "README.md",
        "docs/DEVELOPING.md",
        "docs/brand/make_logo.py",
        "third_party/core-math/README.md",
        "tools/minmax_audit.py",
        "tools/hooks/pre-push",
        "tools/tests/test_minmax_audit.py",
    ]
    assert ci_scope.scope(paths) == {"cpp": False}


@pytest.mark.parametrize(
    "path",
    [
        "src/fortran/io.cpp",
        "tests/differential/support/sides.hpp",
        "CMakePresets.json",
        "cmake/SwanReference.cmake",
        ".github/workflows/ci.yml",
        "requirements/cpu.txt",
        ".gcc-version",
        "coverage-baseline.json",
        "tools/bootstrap.py",
        "tools/toolchains.py",
        "tools/coverage_gate.py",
        "tools/ci_scope.py",
    ],
)
def test_anything_else_needs_the_cpp_jobs(path: str) -> None:
    assert ci_scope.scope(["docs/DEVELOPING.md", path]) == {"cpp": True}


def test_no_paths_select_every_job() -> None:
    assert ci_scope.scope([]) == {"cpp": True}
    assert ci_scope.scope(["", "  \n"]) == {"cpp": True}


def test_prints_each_job_for_github_output() -> None:
    result = subprocess.run(
        [sys.executable, str(TOOL)],
        input="docs/DEVELOPING.md\nREADME.md\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "cpp=false\n"


def tools_used_by(path: Path) -> set[str]:
    """The tools that path imports, directly or through another tool."""
    found: set[str] = set()
    pending = [path]
    while pending:
        tree = ast.parse(pending.pop().read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                module = REPO / "tools" / f"{name}.py"
                if module.is_file() and f"tools/{module.name}" not in found:
                    found.add(f"tools/{module.name}")
                    pending.append(module)
    return found


def test_lists_every_tool_that_ci_runs() -> None:
    workflows = [REPO / ".github" / "workflows" / "ci.yml"]
    workflows += sorted((REPO / ".github" / "actions").glob("*/action.yml"))
    run: set[str] = set()
    for workflow in workflows:
        run.update(re.findall(r"tools/\w+\.py", workflow.read_text()))
    assert "tools/bootstrap.py" in run
    used = set(run)
    for tool in run:
        used |= tools_used_by(REPO / tool)
    assert used <= ci_scope.CPP_TOOLS
