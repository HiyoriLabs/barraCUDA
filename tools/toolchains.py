# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the interpreter and GNU compilers against the pinned version files.

`.python-version` pins the Python release and `.gcc-version` the GCC major
version. Parity depends on both: the reference SWAN build and the port must
use the same compiler and the same math runtime. In CI, or with
BARRACUDA_REQUIRE_PARITY=1, a mismatch is an error; elsewhere it is a warning,
so development on other hosts still works.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path


def pinned(root: Path, tool: str) -> str:
    return (root / f".{tool}-version").read_text().strip()


def strict(env: Mapping[str, str]) -> bool:
    return env.get("CI") == "true" or env.get("BARRACUDA_REQUIRE_PARITY") == "1"


def check(env: Mapping[str, str], tool: str, expected: str, actual: str) -> None:
    if actual == expected:
        return
    message = (
        f"{tool} parity requires {expected}; found {actual}. "
        'See "Toolchains" in docs/DEVELOPING.md.'
    )
    if strict(env):
        raise ValueError(message)
    print(f"WARNING: non-parity development: {message}", file=sys.stderr)


def gnu_major(env: Mapping[str, str], tool: str) -> str:
    banner = subprocess.check_output([tool, "--version"], env=env, text=True).splitlines()[0]
    match = re.search(r"\b(\d+)\.\d+(?:\.\d+)?\b", banner)
    # Clang answers to `gcc` on some hosts; it is not a parity compiler.
    if match is None or "clang" in banner.lower():
        raise ValueError(f"Expected GNU {tool}; found {banner}")
    return match[1]


def validate(
    root: Path, env: Mapping[str, str], python_version: str, compilers: Iterable[str]
) -> None:
    check(env, "Python", pinned(root, "python"), python_version)
    gcc = pinned(root, "gcc")
    for tool in compilers:
        check(env, tool, gcc, gnu_major(env, tool))
