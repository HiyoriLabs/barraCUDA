#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare runs of SWAN's test cases with the analytical solutions they ship.

SWAN's refraction, shoaling and slanting-current cases come with an analytical
solution (.ana) along the curve whose table they write. This reports how far a
run's significant wave height and mean direction depart from it. It checks the
physics, not parity: it is a report, not a test, and since the port matches
the reference byte for byte on these cases, it says the same of both.

    python3 tools/analytical.py --testcases DIR RUN...

Each RUN is the directory of a run of a case, named after the case, such as
build/feasibility/runs/reference/a11refr from `tools/swan_variant.py run`. The
solutions come from SWAN's test-case archives in DIR, checked against the
SHA-256s that third_party/sources.json pins. Points of the table that are dry,
or outside the solution's range, are left out; the rest are compared with the
solution interpolated linearly to their distance along the curve.
"""

from __future__ import annotations

import argparse
import bisect
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from swan_variant import Failure, archive_files


@dataclass(frozen=True)
class Case:
    # SWAN's test-case archive, without .tar.gz.
    archive: str
    # The analytical solution in the archive. Its first columns are the
    # distance along the curve, the significant wave height and the direction.
    solution: str
    # The run's table along that curve, and its columns, as the case's TABLE
    # command lists them: TRANSP is a vector, so it takes two.
    table: str
    columns: tuple[str, ...]


CASES = {
    "a11refr": Case(
        "refrac", "a11refr.ana", "a11ref01.tab", ("DIST", "HS", "TM01", "DIR", "DEP", "RTP")
    ),
    "a21sho01": Case(
        "shoal",
        "a21shoa.ana",
        "a21sho01.tab",
        ("DIST", "DEP", "HS", "RTP", "TM01", "TM02", "DSPR", "DIR", "XTRANSP", "YTRANSP"),
    ),
    "a33curs": Case(
        "slancur", "a33curs.ana", "a33cur01.tab", ("DIST", "HS", "TM01", "DIR", "DEP", "RTP")
    ),
}


@dataclass(frozen=True)
class Error:
    rms: float
    largest: float
    # Where the largest error is, and the solution there.
    at: float
    expected: float


@dataclass(frozen=True)
class Agreement:
    points: int
    hs: Error
    direction: Error


def numbers(text: str) -> list[list[float]]:
    """The rows of text that hold only numbers. Headings, including the
    lines of a table's heading, which start with %, hold words."""
    rows = []
    for line in text.splitlines():
        try:
            row = [float(word) for word in line.split()]
        except ValueError:
            continue
        if row:
            rows.append(row)
    return rows


def solution(case: Case, testcases: Path) -> list[list[float]]:
    files = archive_files(testcases, case.archive, [case.solution])
    return numbers(files[case.solution].decode())


def measure(differences: Sequence[tuple[float, float, float]]) -> Error:
    """From (distance, solution, difference) at each point."""
    at, expected, largest = max(differences, key=lambda point: abs(point[2]))
    rms = math.sqrt(sum(point[2] ** 2 for point in differences) / len(differences))
    return Error(rms, abs(largest), at, expected)


def agreement(case: Case, table: str, exact: list[list[float]]) -> Agreement:
    """How the rows of the run's table agree with the solution's rows."""
    distances = [row[0] for row in exact]
    hs: list[tuple[float, float, float]] = []
    direction: list[tuple[float, float, float]] = []
    for row in numbers(table):
        if len(row) != len(case.columns):
            raise Failure(f"{case.table} has {len(row)} columns, not {len(case.columns)}")
        point = dict(zip(case.columns, row, strict=True))
        distance = point["DIST"]
        if point["DEP"] <= 0 or not distances[0] <= distance <= distances[-1]:
            continue
        upper = max(bisect.bisect_left(distances, distance), 1)
        below, above = exact[upper - 1], exact[upper]
        weight = (distance - below[0]) / (above[0] - below[0])
        for column, name, values in ((1, "HS", hs), (2, "DIR", direction)):
            expected = below[column] + weight * (above[column] - below[column])
            values.append((distance, expected, point[name] - expected))
    if not hs:
        raise Failure(f"no wet point of {case.table} lies within {case.solution}")
    return Agreement(len(hs), measure(hs), measure(direction))


def report(name: str, case: Case, result: Agreement) -> str:
    hs, direction = result.hs, result.direction
    return (
        f"{name}: {result.points} wet points of {case.table} against {case.solution}\n"
        f"    Hs:  RMS error {hs.rms:.4f} m; largest {hs.largest:.4f} m at {hs.at:g} m, "
        f"where the solution is {hs.expected:.4f} m\n"
        f"    Dir: RMS error {direction.rms:.3f} deg; largest {direction.largest:.3f} deg "
        f"at {direction.at:g} m, where the solution is {direction.expected:.3f} deg"
    )


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--testcases", type=Path, required=True, help="SWAN's test-case archives")
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, named after cases")
    args = parser.parse_args(argv)
    try:
        for run in args.runs:
            case = CASES.get(run.name)
            if case is None:
                raise Failure(f"{run}: no case {run.name!r}; cases: {', '.join(CASES)}")
            table = (run / case.table).read_text()
            print(report(run.name, case, agreement(case, table, solution(case, args.testcases))))
    except (Failure, OSError) as failure:
        print(f"analytical: {failure}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
