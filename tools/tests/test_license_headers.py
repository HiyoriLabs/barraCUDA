# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Header application preserves directives and provenance and is idempotent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import license_headers  # noqa: E402


def test_applies_classified_headers_without_changing_code_or_existing_notices(
    tmp_path: Path,
) -> None:
    files = {
        "script.py": (
            "original",
            "#",
            "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n",
            "# SPDX-License-Identifier: GPL-3.0-or-later\n",
            'print("hello")\n',
        ),
        "ported.hpp": (
            "ported",
            "//",
            "#pragma once\n",
            license_headers.header("original", "//") + "\n",
            "// Copyright (C) 1993-2024 Delft University of Technology\nint wave;\n",
        ),
        "oracle.f90": ("original", "!", "", "", "program oracle\nend program\n"),
    }
    (tmp_path / "tools").mkdir()
    classifications: dict[str, list[str]] = {
        "ported": [],
        "original": [],
        "excluded": ["vendor.c"],
    }
    (tmp_path / "vendor.c").write_text("/* Upstream notice. */\nint vendor;\n")
    for name, (category, _, prefix, old_header, body) in files.items():
        (tmp_path / name).write_text(prefix + old_header + body)
        classifications[category].append(name)
    (tmp_path / "tools/license_headers.json").write_text(json.dumps(classifications))

    assert license_headers.apply_headers(tmp_path) == len(files)
    for name, (category, marker, prefix, _, body) in files.items():
        text = (tmp_path / name).read_text()
        assert text == prefix + license_headers.header(category, marker) + "\n" + body
        assert text.count("SPDX-License-Identifier:") == 1
    assert license_headers.apply_headers(tmp_path) == 0
    assert (tmp_path / "vendor.c").read_text() == "/* Upstream notice. */\nint vendor;\n"
