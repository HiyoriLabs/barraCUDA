# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/analytical.py, which compares runs of SWAN's test cases with
the analytical solutions they ship.

The comparison is a report, but one that interpolated the solution wrongly,
read the wrong column of a table, or counted dry points would misstate how far
the physics departs from the solution. The tests use small stand-ins for the
archives and the runs' tables, so they need neither SWAN nor its test cases.
"""

from __future__ import annotations

import hashlib
import io
import math
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "analytical.py"
sys.path.insert(0, str(REPO / "tools"))

import analytical  # noqa: E402
import swan_variant  # noqa: E402
from swan_variant import Failure  # noqa: E402

A33CURS = analytical.CASES["a33curs"]

# YP, Hs and Dir, under the heading the archives' solutions have.
SOLUTION = """\
This file contains the analytical results for the slanting current test.

   YP        Hs         Dir

   0.0    1.000000  120.000000
 100.0    2.000000  110.000000
 200.0    2.000000  100.000000
"""


def row(dist: float, hs: float, direction: float, dep: float = 10.0) -> str:
    """A row of a33curs's table: DIST HS TM01 DIR DEP RTP."""
    return f" {dist:.4E}   {hs:.4E}   0.1000E+02   {direction:.4E}   {dep:.4E}   0.1009E+02\n"


def test_compares_the_table_with_the_solution_interpolated_along_the_curve() -> None:
    table = row(50.0, 1.6, 115.0) + row(150.0, 2.0, 104.0) + row(200.0, 2.0, 100.0)
    result = analytical.agreement(A33CURS, table, analytical.numbers(SOLUTION))

    assert result.points == 3
    assert result.hs.largest == pytest.approx(0.1)
    assert result.hs.at == 50.0
    assert result.hs.expected == pytest.approx(1.5)
    assert result.hs.rms == pytest.approx(math.sqrt(0.1**2 / 3))
    assert result.direction.largest == pytest.approx(1.0)
    assert result.direction.at == 150.0
    assert result.direction.expected == pytest.approx(105.0)
    assert result.direction.rms == pytest.approx(math.sqrt(1.0 / 3))


def test_leaves_out_dry_points_and_points_beyond_the_solution() -> None:
    table = row(0.0, 1.0, 120.0) + row(250.0, 2.0, 100.0) + row(100.0, -9.0, -999.0, dep=-99.0)
    exact = analytical.numbers(SOLUTION)[1:]
    with pytest.raises(Failure, match="no wet point of a33cur01.tab lies within a33curs.ana"):
        analytical.agreement(A33CURS, table, exact)

    result = analytical.agreement(A33CURS, table + row(100.0, 2.5, 110.0), exact)
    assert result.points == 1
    assert result.hs.largest == pytest.approx(0.5)


def test_reads_a_table_with_a_heading_and_a_vector_quantity() -> None:
    table = """\
%
% Run:A21   Table:LINE1             SWAN version:41.51AB
%       Dist          Depth         Hsig          RTpeak        Tm01          Tm02    \
      Dspr          Dir         X-Transp      Y-Transp
%       [m]           [m]           [m]           [sec]         [sec]         [sec]   \
      [degr]        [degr]        [m3/s]        [m3/s]
%
          100.       10.0000       2.25000       10.0918       10.0000        9.9504  \
      2.5577        90.000       0.00000       0.57897
"""
    result = analytical.agreement(analytical.CASES["a21sho01"], table, analytical.numbers(SOLUTION))

    assert result.points == 1
    assert result.hs.largest == pytest.approx(0.25)
    assert result.direction.largest == pytest.approx(20.0)


def test_rejects_a_table_with_other_columns() -> None:
    with pytest.raises(Failure, match="a33cur01.tab has 3 columns, not 6"):
        analytical.agreement(A33CURS, "1. 2. 3.\n", analytical.numbers(SOLUTION))


def archive(testcases: Path, name: str, files: dict[str, bytes]) -> str:
    testcases.mkdir(exist_ok=True)
    path = testcases / f"{name}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for member, data in files.items():
            info = tarfile.TarInfo(f"{name}/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def slancur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    testcases = tmp_path / "testcases"
    digest = archive(testcases, "slancur", {"a33curs.ana": SOLUTION.encode()})
    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "slancur", digest)
    return testcases


def test_reads_the_solution_from_the_pinned_archive(
    slancur: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert analytical.solution(A33CURS, slancur) == analytical.numbers(SOLUTION)

    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "slancur", "0" * 64)
    with pytest.raises(Failure, match="does not match its recorded SHA-256"):
        analytical.solution(A33CURS, slancur)


def test_main_reports_each_run(
    tmp_path: Path, slancur: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "runs" / "a33curs"
    run.mkdir(parents=True)
    (run / "a33cur01.tab").write_text(row(50.0, 1.6, 115.0) + row(150.0, 2.0, 104.0))

    assert analytical.main(["--testcases", str(slancur), str(run)]) == 0
    assert capsys.readouterr().out == (
        "a33curs: 2 wet points of a33cur01.tab against a33curs.ana\n"
        "    Hs:  RMS error 0.0707 m; largest 0.1000 m at 50 m, where the solution is 1.5000 m\n"
        "    Dir: RMS error 0.707 deg; largest 1.000 deg at 150 m, "
        "where the solution is 105.000 deg\n"
    )


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("a21sho03", "no case 'a21sho03'; cases: a11refr, a21sho01, a33curs"),
        ("a33curs", "a33cur01.tab"),
    ],
)
def test_main_reports_a_run_it_cannot_compare(
    tmp_path: Path, slancur: Path, capsys: pytest.CaptureFixture[str], name: str, message: str
) -> None:
    run = tmp_path / name
    run.mkdir()

    assert analytical.main(["--testcases", str(slancur), str(run)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("analytical: ") and message in error


def test_the_script_runs_from_any_directory(tmp_path: Path) -> None:
    usage = subprocess.run(
        [sys.executable, str(TOOL), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert usage.returncode == 0, usage.stderr
    assert "--testcases" in usage.stdout
