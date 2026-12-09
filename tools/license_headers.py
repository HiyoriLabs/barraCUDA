# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Apply the source classifications in tools/license_headers.json.

Run from the checkout with: python3 tools/license_headers.py
Ambiguous and excluded files remain unchanged for provenance review.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = """BarraCUDA
Copyright (C) 2026 Chris Guagliano (Hiyori Labs)

SPDX-License-Identifier: GPL-3.0-or-later
"""
PORTED = """BarraCUDA: CUDA port of SWAN 41.51
Copyright (C) 2026 Chris Guagliano (Hiyori Labs)

Ported from SWAN 41.51, Copyright (C) 1993-2024
Delft University of Technology. Modified 2026.

SPDX-License-Identifier: GPL-3.0-or-later
"""


def header(category: str, marker: str) -> str:
    text = PORTED if category == "ported" else ORIGINAL
    return "".join(f"{marker}{' ' + line if line else ''}\n" for line in text.splitlines())


def with_header(text: str, category: str, marker: str) -> str:
    lines = text.splitlines(keepends=True)
    start = int(bool(lines and lines[0].startswith("#!")))
    for index, line in enumerate(lines[:2]):
        if re.match(r"#.*coding[:=]\s*[-\w.]+", line):
            start = index + 1
    while start < len(lines) and lines[start].startswith(
        ("#pragma once", "# syntax=", "# escape=", "#Requires ")
    ):
        start += 1
    prefix, body = "".join(lines[:start]), "".join(lines[start:])
    for old_category in ("ported", "original"):
        body = body.removeprefix(header(old_category, marker)).lstrip("\n")
    body = body.removeprefix(f"{marker} SPDX-License-Identifier: GPL-3.0-or-later\n")
    return prefix + header(category, marker) + "\n" + body.lstrip("\n")


def apply_headers(root: Path) -> int:
    classifications = json.loads((root / "tools/license_headers.json").read_text())
    changed = 0
    for category in ("ported", "original"):
        for name in classifications[category]:
            path = root / name
            marker = (
                "!"
                if path.name.endswith((".f90", ".f90.in"))
                else "//"
                if path.suffix in {".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc"}
                or path.name.endswith(".S.in")
                else "#"
            )
            text = path.read_text()
            updated = with_header(text, category, marker)
            if updated != text:
                path.write_text(updated)
                changed += 1
    return changed


if __name__ == "__main__":
    print(f"Updated {apply_headers(ROOT)} source files.")
