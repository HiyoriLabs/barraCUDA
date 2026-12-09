# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/toolchains.py, which checks Python and GCC against the pins.

Parity needs the reference SWAN build and the port compiled by the same GCC,
and the tooling run by the same Python, so a mismatch must stop CI. On a
developer's machine the same mismatch is only a warning, so other hosts can
still build. The stand-in compilers print the banners that Ubuntu's GCC,
upstream GCC and Apple's clang print.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import toolchains  # noqa: E402

UBUNTU_GCC = "gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
UBUNTU_GFORTRAN = "GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
UPSTREAM_GCC_14 = "g++ (GCC) 14.2.0"
APPLE_CLANG = "Apple clang version 15.0.0 (clang-1500.3.9.4)"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / ".python-version").write_text("3.12.3\n")
    (tmp_path / ".gcc-version").write_text("13\n")
    (tmp_path / "bin").mkdir()
    return tmp_path


def compiler(root: Path, name: str, banner: str) -> None:
    path = root / "bin" / name
    path.write_text(f"#!/bin/sh\necho '{banner}'\necho 'Copyright (C) Free Software Foundation'\n")
    path.chmod(0o755)


def test_a_matching_toolchain_passes_silently(root: Path, capsys: pytest.CaptureFixture) -> None:
    compiler(root, "gcc", UBUNTU_GCC)
    compiler(root, "gfortran", UBUNTU_GFORTRAN)

    toolchains.validate(root, {"PATH": str(root / "bin")}, "3.12.3", ("gcc", "gfortran"))

    assert capsys.readouterr().err == ""


def test_a_mismatch_only_warns_during_development(
    root: Path, capsys: pytest.CaptureFixture
) -> None:
    compiler(root, "gcc", UBUNTU_GCC)
    compiler(root, "g++", UPSTREAM_GCC_14)

    toolchains.validate(root, {"PATH": str(root / "bin")}, "3.12.8", ("gcc", "g++"))

    assert capsys.readouterr().err.splitlines() == [
        "WARNING: non-parity development: Python parity requires 3.12.3; found 3.12.8. "
        'See "Toolchains" in docs/DEVELOPING.md.',
        "WARNING: non-parity development: g++ parity requires 13; found 14. "
        'See "Toolchains" in docs/DEVELOPING.md.',
    ]


@pytest.mark.parametrize("variable", [("CI", "true"), ("BARRACUDA_REQUIRE_PARITY", "1")])
def test_a_mismatch_fails_in_ci_and_parity_runs(root: Path, variable: tuple[str, str]) -> None:
    compiler(root, "gfortran", UBUNTU_GFORTRAN.replace("13.3.0", "12.4.0"))
    env = {"PATH": str(root / "bin"), variable[0]: variable[1]}

    with pytest.raises(ValueError, match="^gfortran parity requires 13; found 12"):
        toolchains.validate(root, env, "3.12.3", ("gfortran",))
    with pytest.raises(ValueError, match="^Python parity requires 3.12.3; found 3.11.9"):
        toolchains.validate(root, env, "3.11.9", ())


@pytest.mark.parametrize("banner", [APPLE_CLANG, "gcc: unknown version"])
def test_only_gnu_compilers_count(root: Path, banner: str) -> None:
    compiler(root, "gcc", banner)

    with pytest.raises(ValueError, match=f"^Expected GNU gcc; found {re.escape(banner)}$"):
        toolchains.validate(root, {"PATH": str(root / "bin")}, "3.12.3", ("gcc",))
