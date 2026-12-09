# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the per-option decks in tests/corpus/options/.

Each deck is a synthetic case from generate.py with a command, an option or
an input that no other corpus case runs, for the rows of
tests/corpus/features.toml, and the lines of the reference, that the slices
working now don't cover. A deck that the CUDA backend refuses holds
cuda-refuses, with the reason the backend gives.

Run from the repository root:

    python3 tests/corpus/options.py
"""

from __future__ import annotations

import math
import random
import shutil
import struct
from collections.abc import Callable, Sequence
from pathlib import Path

import generate
import unstructured

ROOT = Path(__file__).resolve().parent / "options"

MX, MY, DX = generate.OUTER_MX, generate.OUTER_MY, generate.OUTER_DX
# A breakwater across the outer grid, about 8 m deep, in its coordinates.
BREAKWATER = (generate.to_world(1500.0, 1000.0), generate.to_world(3500.0, 1000.0))
TRANSECT_FIELD = "REGULAR 0.00 0.00 0.0000 80 0 10.0 0.0"
OUTER_BOUNDARY = f"CONSTANT PAR 1.4 9.0 {generate.SEAWARD_FROM} 10.0"
OUTER_FIELD = (
    f"REGULAR {generate.OUTER_X0:.2f} {generate.OUTER_Y0:.2f} {generate.ANGLE:.4f} "
    f"{MX} {MY} {DX:.1f} {DX:.1f}"
)


def refused(case: Path, reason: str) -> Path:
    (case / "cuda-refuses").write_text(f"{reason}\n", encoding="ascii")
    return case


def edit(case: Path, *edits: tuple[str, str]) -> Path:
    """Replaces the first text of each edit in the case's INPUT by the second."""
    path = case / "INPUT"
    text = path.read_text(encoding="ascii")
    for old, new in edits:
        if old not in text:
            raise ValueError(f"{case.name}: no {old!r} in its INPUT")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="ascii")
    return case


def transect(name: str, *extra: str) -> Path:
    """The transect with the commands extra, its boundary a parametric
    spectrum rather than a file, to keep the deck small."""
    case = generate.transect(name, "BREAKING", root=ROOT, extra=list(extra))
    (case / "bnd.sp2").unlink()
    return edit(case, ("CONSTANT FILE 'bnd.sp2' 1", "CONSTANT PAR 1.1 10.0 270.0 12.0"))


def outer(name: str, wind: tuple[float, float] | None = None, current: bool = False) -> Path:
    """The outer grid, its boundaries parametric spectra."""
    case = generate.outer(name, wind, "FRICTION JONSWAP", root=ROOT, current=current)
    for k in range(3):
        (case / f"bnd-{k}.sp2").unlink()
        edit(case, (f"CONSTANT FILE 'bnd-{k}.sp2' 1", OUTER_BOUNDARY))
    return case


def write_spectrum_1d(
    path: Path,
    spectrum: list[tuple[float, float, float]],
    quantity: tuple[str, str, str],
    direction: tuple[str, str],
    spreading: tuple[str, str, str],
) -> None:
    """A spectral file as SWAN's SPEC1D writes it: for each frequency, a
    density, a mean direction and a directional spreading."""
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data produced by BarraCUDA synthetic corpus",
        "LOCATIONS                               locations in x-y-space",
        "     1                                  number of locations",
        f"{0.0:15.3f} {0.0:15.3f}",
        "AFREQ                                   absolute frequencies in Hz",
        f"{len(generate.FREQS):6d}                                  number of frequencies",
        *(f"{value:10.4f}" for value in generate.FREQS),
        "QUANT",
        "     3                                  number of quantities in table",
        f"{quantity[0]:<40}{quantity[1]}",
        f"{quantity[2]:<40}unit",
        "   -0.9900E+02                          exception value",
        f"{direction[0]:<40}{direction[1]}",
        "degr                                    unit",
        "   -0.9990E+03                          exception value",
        f"{spreading[0]:<40}{spreading[1]}",
        f"{spreading[2]:<40}unit",
        "   -0.9000E+01                          exception value",
        "LOCATION     1",
        *(f"{e:12.4E} {d:6.1f} {s:6.1f}" for e, d, s in spectrum),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def before_compute(case: Path, *commands: str) -> Path:
    return edit(case, ("\nCOMPUTE\n", "\n" + "\n".join(commands) + "\nCOMPUTE\n"))


def field(case: Path, name: str, rows: list[list[float]]) -> None:
    generate.write_bottom(case / name, rows)


def transect_field(case: Path, name: str, value: Callable[[float], float]) -> None:
    """A field on the transect's 81 points, as value gives it at each distance."""
    field(case, name, [[value(10.0 * i) for i in range(81)]])


def outer_values(value: Callable[[int, int], float]) -> list[list[float]]:
    """A field's values at the outer grid's points, a row for each j from 0."""
    return [[value(i, j) for i in range(MX + 1)] for j in range(MY + 1)]


def environment() -> None:
    """Slice C's options, which no slice is writing cases for yet."""
    before_compute(outer("diffraction"), "DIFFRACTION 1 0.2 5 1")
    transect("vegetation", "VEGETATION 1 0.5 0.01 400 1.0")
    transect("mud", "MUD 0.5 1300. 0.0076")
    transect("turbulence", "TURBULENCE 0.01")
    for formulation in ("R19", "D15", "M18", "R21B"):
        transect(f"sice-{formulation.lower()}", "ICE 0.5 0.1", f"SICE {formulation}")
    (x1, y1), (x2, y2) = BREAKWATER
    line = f"LINE {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}"
    for name, obstacle in (
        ("obstacle-transm", f"OBSTACLE TRANSM 0.5 {line}"),
        ("obstacle-dam", f"OBSTACLE DAM 1.0 {line}"),
        ("obstacle-dangremond", f"OBSTACLE DAM DANGREMOND 0.5 0.25 4.0 {line}"),
        ("obstacle-refl", f"OBSTACLE TRANSM 0.3 REFL 0.5 {line}"),
        ("obstacle-rdiff", f"OBSTACLE TRANSM 0.3 REFL 0.5 RDIFF 1 {line}"),
    ):
        before_compute(outer(name), obstacle)
    case = transect("wlevel")
    before_compute(
        case, f"INPGRID WLEVEL {TRANSECT_FIELD}", "READINP WLEVEL 1.0 'wlevel.dat' 3 0 FREE"
    )
    transect_field(case, "wlevel.dat", lambda x: 0.2 + 0.3 * x / 800.0)
    # A wind that turns through every direction across the grid, so that at
    # some point it lies within a direction of 90 degrees from the first
    # spectral direction, where WINDP1 takes the first direction as the
    # lowest it blows into; none over a block of points; and WIND without values
    # after the field, which leaves it as read.
    case = outer("wind-field")
    edit(case, ("GEN3 WESTH\nOFF QUAD", "GEN3 WESTH"))
    before_compute(
        case, f"INPGRID WIND {OUTER_FIELD}", "READINP WIND 1.0 'wind.dat' 3 0 FREE", "WIND"
    )
    points = (MX + 1) * (MY + 1)

    def wind(i: int, j: int, component: int) -> float:
        if 9 <= i <= 11 and 5 <= j <= 7:
            return 0.0
        angle = 2.0 * math.pi * (j * (MX + 1) + i) / points
        return 9.0 * (math.cos(angle), math.sin(angle))[component]

    field(
        case,
        "wind.dat",
        [*outer_values(lambda i, j: wind(i, j, 0)), *outer_values(lambda i, j: wind(i, j, 1))],
    )
    # The components of a current on grids of their own, which READINP
    # CURRENT reads one after the other.
    case = outer("current-components")
    before_compute(
        case,
        f"INPGRID VX {OUTER_FIELD}",
        f"INPGRID VY {OUTER_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
    )
    field(
        case,
        "current.dat",
        [[0.3 * math.sin(math.pi * i / MX) for i in range(MX + 1)] for _ in range(MY + 1)]
        + [[-0.1 for _ in range(MX + 1)] for _ in range(MY + 1)],
    )
    case = transect("vegetation-density", "VEGETATION 1 0.5 0.01 400 1.0")
    before_compute(
        case, f"INPGRID NPLANTS {TRANSECT_FIELD}", "READINP NPLANTS 1.0 'nplants.dat' 3 0 FREE"
    )
    transect_field(case, "nplants.dat", lambda x: 400.0 if x > 500.0 else 0.0)
    case = transect("mud-layer", "MUD 0.5 1300. 0.0076")
    before_compute(
        case, f"INPGRID MUDLAYER {TRANSECT_FIELD}", "READINP MUDLAYER 1.0 'mud.dat' 3 0 FREE"
    )
    transect_field(case, "mud.dat", lambda x: 0.2 + 0.5 * x / 800.0)
    case = transect("turbulence-field", "TURBULENCE 0.01")
    before_compute(
        case, f"INPGRID TURBVISC {TRANSECT_FIELD}", "READINP TURBVISC 1.0 'turb.dat' 3 0 FREE"
    )
    transect_field(case, "turb.dat", lambda x: 1.0e-3 * (1.0 + x / 800.0))
    case = transect("ice-fields", "SICE R19")
    before_compute(
        case,
        f"INPGRID AICE {TRANSECT_FIELD}",
        "READINP AICE 1.0 'aice.dat' 3 0 FREE",
        f"INPGRID HICE {TRANSECT_FIELD}",
        "READINP HICE 1.0 'hice.dat' 3 0 FREE",
    )
    transect_field(case, "aice.dat", lambda x: 0.8 * x / 800.0)
    transect_field(case, "hice.dat", lambda x: 0.05 + 0.1 * x / 800.0)


def spherical(name: str, coordinates: str) -> Path:
    """A regular grid in longitude and latitude, deepening westward."""
    mx, my = 20, 12
    lon, lat, dlon, dlat = 4.0, 52.0, 0.01, 0.01
    case = generate.write_case(
        name,
        [
            "PROJECT 'BCU' 'SPHR'",
            "SET LEVEL 0.000 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            f"COORDINATES {coordinates}",
            f"CGRID REGULAR {lon:.2f} {lat:.2f} 0.0 {dlon * mx:.2f} {dlat * my:.2f} {mx} {my} "
            f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH} {generate.MSC}",
            f"INPGRID BOTTOM REGULAR {lon:.2f} {lat:.2f} 0.0 {mx} {my} {dlon} {dlat} "
            f"EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'sphere.bot' 3 0 FREE",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 9.0 270.0 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            f"POINTS 'SP' {lon + 0.10:.2f} {lat + 0.06:.2f} {lon + 0.15:.2f} {lat + 0.06:.2f}",
            "TABLE 'SP' NOHEAD 'SP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    generate.write_bottom(
        case / "sphere.bot", [[20.0 - 17.0 * i / mx for i in range(mx + 1)] for _ in range(my + 1)]
    )
    return case


def curvilinear(name: str, holes: Sequence[tuple[int, int]] = (), mirrored: bool = False) -> Path:
    """The outer grid's area on a bent curvilinear grid, but for the points
    (i, j) in holes, which have the grid's exception value as coordinates;
    mirrored, its rows in the other order, which turns its meshes the other
    way round."""
    mx, my = MX, MY

    def point(i: int, j: int) -> tuple[float, float]:
        xg = DX * i + 60.0 * math.sin(math.pi * j / my)
        yg = DX * j + 40.0 * math.sin(math.pi * i / mx)
        return generate.to_world(xg, yg)

    rows = range(my, -1, -1) if mirrored else range(my + 1)
    points = [[point(i, j) for i in range(mx + 1)] for j in rows]
    for i, j in holes:
        points[j][i] = (generate.EXCEPTION, generate.EXCEPTION)
    exception = f" EXCEPTION {generate.EXCEPTION:.1f} {generate.EXCEPTION:.1f}" if holes else ""
    case = generate.write_case(
        name,
        [
            "PROJECT 'BCU' 'CURV'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {mx} {my}{exception} CIRCLE {generate.NDIR} {generate.FLOW} "
            f"{generate.FHIGH} {generate.MSC}",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my} EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'curv.bot' 3 0 FREE",
            f"BOUNDSPEC SEGMENT IJ 0 {0 if mirrored else my} {mx} {0 if mirrored else my} "
            "CONSTANT PAR 1.4 9.0 "
            f"{generate.SEAWARD_FROM} 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            *generate.table_and_spec("CP"),
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    generate.write_bottom(
        case / "grid.crd",
        [[x for x, _ in row] for row in points] + [[y for _, y in row] for row in points],
    )
    generate.write_bottom(
        case / "curv.bot",
        [[generate.outer_depth(DX * i, DX * j) for i in range(mx + 1)] for j in rows],
    )
    return case


def boundaries() -> None:
    """Slice A's boundary options that no case runs."""
    shapes = {
        "shape-pm": "BOUND SHAPE PM PEAK DSPR DEGREES",
        "shape-jonswap-mean": "BOUND SHAPE JONSWAP 3.3 MEAN DSPR POWER",
        "shape-tma": "BOUND SHAPE TMA 3.3 15.0 PEAK DSPR DEGREES",
        "shape-bin": "BOUND SHAPE BIN PEAK DSPR DEGREES",
    }
    for name, shape in shapes.items():
        edit(transect(name), ("BOUNDSPEC SEGMENT", f"{shape}\nBOUNDSPEC SEGMENT"))
    seaward = f"BOUNDSPEC SEGMENT IJ 0 12 20 12 {OUTER_BOUNDARY}"
    edit(
        outer("boundspec-side"),
        (
            seaward,
            "BOUND SHAPE JONSWAP 3.3 PEAK DSPR DEGREES\n"
            f"BOUNDSPEC SIDE N CLOCKWISE CONSTANT PAR 1.4 9.0 {generate.SEAWARD_FROM} 20.0",
        ),
    )
    edit(
        outer("boundspec-variable"),
        (
            seaward,
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 VARIABLE PAR "
            f"0.0 1.2 8.0 {generate.SEAWARD_FROM} 15.0 "
            f"5000.0 1.5 10.0 {generate.SEAWARD_FROM - 10.0:.1f} 25.0",
        ),
    )
    (x1, y1), (x2, y2) = generate.to_world(0.0, DX * MY), generate.to_world(DX * MX, DX * MY)
    edit(
        outer("boundspec-segment-xy"),
        (seaward, f"BOUNDSPEC SEGMENT XY {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {OUTER_BOUNDARY}"),
    )
    # SIDE takes the side whose outward normal is nearest the direction it
    # names. On the outer grid, rotated by ANGLE, SE is the seaward side, NE
    # and SW the lateral ones, NW the landward one, and E the seaward again.
    edit(
        outer("boundspec-side-corners"),
        ("SEGMENT IJ 0 12 20 12", "SIDE SE"),
        ("SEGMENT IJ 0 0 0 12", "SIDE NE"),
        (
            f"SEGMENT IJ 20 4 20 12 {OUTER_BOUNDARY}",
            f"SIDE SW {OUTER_BOUNDARY}\nBOUNDSPEC SIDE NW {OUTER_BOUNDARY}",
        ),
    )
    edit(outer("boundspec-side-e"), ("SEGMENT IJ 0 12 20 12", "SIDE E"))
    edit(transect("boundspec-stationary"), ("BOUNDSPEC SEGMENT", "BOUNDSPEC STATIONARY SEGMENT"))


def numerics() -> None:
    transect("stopc", "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 20")
    # ITERMX, which SWAN replaced by STATIONARY and NONSTATIONARY.
    transect("stopc-itermx", "NUMERIC STOPC 0.005 0.01 0.005 99.5 ITERMX 15")
    transect("accur-itermx", "NUMERIC ACCUR 0.02 0.02 0.02 98.0 ITERMX 15")


def commands() -> None:
    """Slice A's commands that no case runs: INCLUDE, and POOL and BOTTOM,
    which SWAN no longer takes, warning of POOL and reporting an error for
    BOTTOM that MAXERR 2 lets the run go on after."""
    table = "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH"
    case = edit(transect("include"), (table, "INCLUDE 'table.inc'"))
    (case / "table.inc").write_text(f"{table}\n", encoding="ascii")
    transect("pool", "POOL")
    edit(
        transect("bottom", "BOTTOM"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
    )


# Point quantities that SWOEXA computes and no other case asks for.
POINT_QUANTITIES = (
    "HSWELL PDIR TDIR RTM01 TPS PER RPER TMM10 RTMM10 TM02 FSPR QP LWAVP",
    "BFI WLEN STEEPNESS TRANSP URMS UBOT TMBOT WATLEV BOTLEV VEL WIND DHSIGN DRTM01",
)
# The quantities whose frequency range QUANTITY can limit.
BANDED = (
    "HSIGN TM01 DIR TDIR DSPR WLEN STEEPNESS TRANSP".split(),
    "RTM01 TM02 FSPR PER RPER TMM10 RTMM10".split(),
)


def outputs() -> None:
    """Point output that no case asks for: SWOEXA's quantities, with a
    current and without, over every frequency and over a range of them."""
    for current in (False, True):
        suffix = "-current" if current else ""
        before_compute(
            outer(f"output-quantities{suffix}", current=current),
            *(f"TABLE 'OP' HEAD 'OQ{k}.tbl' {q}" for k, q in enumerate(POINT_QUANTITIES)),
        )
        # Each range ends below the highest frequency, 1 Hz, in one of the
        # decks and above it, taking the spectrum's tail, in the other; one
        # ends above 100 rad/s, which leaves the tail out.
        top = "TDIR" if current else "TM02"
        names = [q for group in BANDED for q in group]
        fmax = [20.0 if q == top else (0.4, 2.0)[(k + current) % 2] for k, q in enumerate(names)]
        before_compute(
            outer(f"output-frequency-range{suffix}", current=current),
            *(f"QUANTITY {q} FMIN=0.08 FMAX={f}" for q, f in zip(names, fmax, strict=True)),
            *(f"TABLE 'OP' HEAD 'OB{k}.tbl' {' '.join(group)}" for k, group in enumerate(BANDED)),
        )


def readinp_formats() -> None:
    """Fields that READINP reads in each layout but IDLA 3, with a FORMAT
    string, each FORMAT number, header lines, and header lines before each
    component of a vector."""
    case = outer("readinp-formats")
    edit(
        case,
        (
            "READINP BOTTOM 1.0 'outer.bot' 3 0 FREE",
            "READINP BOTTOM 1.0 'outer.bot' 1 2 FORMAT '(21F9.3)'",
        ),
        ("GEN3 WESTH\nOFF QUAD", "GEN3 WESTH"),
    )
    before_compute(
        case,
        f"INPGRID WLEVEL {OUTER_FIELD}",
        "READINP WLEVEL 1.0 'wlevel.dat' 2 0 FORMAT 8",
        f"INPGRID WIND {OUTER_FIELD}",
        "READINP WIND 1.0 'wind.dat' 5 0 0 FORMAT 6",
        f"INPGRID CURRENT {OUTER_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 6 1 1 FORMAT 5",
        f"INPGRID FRIC {OUTER_FIELD}",
        "READINP FRIC 1.0 'fric.dat' 4 0 FORMAT 1",
    )

    def lines(values: list[float], per_line: int, form: str, margin: str = "") -> list[str]:
        return [
            margin + "".join(format(v, form) for v in values[k : k + per_line])
            for k in range(0, len(values), per_line)
        ]

    # IDLA 1: a row on each line, from the top.
    bottom = outer_values(lambda i, j: generate.outer_depth(DX * i, DX * j))
    rows = ["header line 1", "header line 2"]
    rows += ["".join(f"{v:9.3f}" for v in row) for row in reversed(bottom)]
    (case / "outer.bot").write_text("\n".join(rows) + "\n", encoding="ascii")
    # IDLA 2: rows from the top, one after the other; FORMAT 8 is (10F8.0).
    level = outer_values(lambda i, j: 0.2 + 0.3 * i / MX)
    flat = [v for row in reversed(level) for v in row]
    (case / "wlevel.dat").write_text("\n".join(lines(flat, 10, "8.3f")) + "\n", encoding="ascii")
    # IDLA 5: a column on each line, from the bottom; FORMAT 6 is (12F6.0).
    text: list[str] = []
    for component in (
        outer_values(lambda i, j: 8.0 + 2.0 * i / MX),
        outer_values(lambda i, j: 4.0 * j / MY),
    ):
        for i in range(MX + 1):
            text += lines([component[j][i] for j in range(MY + 1)], 12, "6.2f")
    (case / "wind.dat").write_text("\n".join(text) + "\n", encoding="ascii")
    # IDLA 6: columns one after the other; FORMAT 5 is (16F5.0).
    current = outer_values(lambda i, j: generate.outer_current(DX * i, DX * j)[0])
    text = ["header of the file"]
    for name, component in (("x", current), ("y", outer_values(lambda i, j: 0.1 * j / MY))):
        text.append(f"header of the {name} component")
        flat = [component[j][i] for i in range(MX + 1) for j in range(MY + 1)]
        text += lines(flat, 16, "5.2f")
    (case / "current.dat").write_text("\n".join(text) + "\n", encoding="ascii")
    # IDLA 4: rows from the bottom, one after the other; FORMAT 1 is
    # (10X,12F5.0).
    fric = outer_values(lambda i, j: 0.030 + 0.02 * j / MY)
    flat = [v for row in fric for v in row]
    text = lines(flat, 12, "5.3f", margin=" " * 10)
    (case / "fric.dat").write_text("\n".join(text) + "\n", encoding="ascii")


def boundary_files() -> None:
    """The outer grid's boundaries from spectral files of the kinds no case
    reads: one-dimensional ones, of variance density with nautical
    directions and spreading in degrees, and of energy density with
    Cartesian directions and the spreading's power; and a two-dimensional
    one of energy density, on Cartesian directions and relative frequencies."""
    case = generate.outer("boundary-files", None, "FRICTION JONSWAP", root=ROOT)
    rho_g = 1025.0 * 9.81
    cartesian = 270.0 - generate.SEAWARD_FROM
    energy = [sum(row) * 5.0 for row in generate.jonswap(1.4, 9.0, generate.SEAWARD_FROM, 10.0)]
    write_spectrum_1d(
        case / "bnd-0.sp1",
        [(e, generate.SEAWARD_FROM, 25.0) for e in energy],
        ("VaDens", "variance densities in m2/Hz", "m2/Hz"),
        ("NDIR", "average nautical direction in degr"),
        ("DSPRDEGR", "directional spreading", "degr"),
    )
    write_spectrum_1d(
        case / "bnd-1.sp1",
        [(e * rho_g, cartesian, 10.0) for e in energy],
        ("EnDens", "energy densities in J/m2/Hz", "J/m2/Hz"),
        ("CDIR", "average Cartesian direction in degr"),
        ("DSPRPOWER", "directional spreading", "-"),
    )
    generate.write_spectrum(
        case / "bnd-2.sp2",
        [[v * rho_g for v in row] for row in generate.jonswap(1.4, 9.0, cartesian, 6.0)],
        quantity=("EnDens", "energy densities in J/m2/Hz/degr"),
        unit="J/m2/Hz/degr",
        directions=("CDIR", "spectral Cartesian directions in degr"),
        frequencies=("RFREQ", "relative frequencies in Hz"),
    )
    for k in range(2):
        (case / f"bnd-{k}.sp2").unlink()
        edit(case, (f"'bnd-{k}.sp2'", f"'bnd-{k}.sp1'"))


def inputs() -> None:
    """Input that no case gives: fields in other layouts and formats, a
    current on a curvilinear grid staggered from the computational one,
    boundary spectra from other files and along a segment, and the
    transect's side."""
    readinp_formats()
    # A current at the centres of the curvilinear grid's meshes, which SVALQI
    # interpolates to its points. SVALQI takes the mesh after a point's,
    # where the one before would be expected, and so reads beyond a field of
    # mxc by myc centres at the points next to the far edges; a field two
    # meshes larger each way keeps its reads inside it.
    case = before_compute(
        curvilinear("curvilinear-staggered"),
        f"INPGRID CURRENT CURVILINEAR 0.5 0.5 {MX + 2} {MY + 2}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
    )
    centres = [
        [generate.outer_current(DX * (i + 0.5), DX * (j + 0.5)) for i in range(MX + 3)]
        for j in range(MY + 3)
    ]
    field(
        case,
        "current.dat",
        [[u for u, _ in row] for row in centres] + [[v for _, v in row] for row in centres],
    )
    boundary_files()
    # SWAN opens a file once, so the other segments take parametric spectra.
    edit(
        generate.outer("boundspec-variable-file", None, "FRICTION JONSWAP", root=ROOT),
        ("CONSTANT FILE 'bnd-1.sp2' 1", OUTER_BOUNDARY),
        ("CONSTANT FILE 'bnd-2.sp2' 1", OUTER_BOUNDARY),
        (
            "CONSTANT FILE 'bnd-0.sp2' 1",
            "VARIABLE FILE 0.0 'bnd-0.sp2' 1 &\n2500.0 'bnd-1.sp2' 1 &\n5000.0 'bnd-2.sp2' 1",
        ),
    )
    edit(transect("boundspec-side-transect"), ("BOUNDSPEC SEGMENT IJ 0 0 0 0", "BOUNDSPEC SIDE W"))


def swaninit(
    option: int,
    version: int = 4,
    *,
    command: str = "INPUT",
    output: str = "PRINT",
    test: tuple[int, str] = (4, ""),
    screen: int = 6,
) -> str:
    """swaninit as SWAN writes it, but for the name of the institute, the
    time coding option and the files and units given; a version before 3
    also has the plot options that SWAN no longer uses, and version 1 no
    directory separators."""
    plot = [
        "X11                                     plot option",
        "    2                                   number of plot parameters",
        "1.0 0.5                                 plot parameters",
        "    0                                   plot file option",
    ]
    separators = [
        "\\                                       dir sep char in input file",
        "/                                       dir sep char replacing previous one",
    ]
    lines = [
        f"{version:5d}                                   version of initialisation file",
        "BarraCUDA synthetic corpus              name of institute",
        "    3                                   command file ref. number",
        f"{command:<40}command file name",
        "    4                                   print file ref. number",
        f"{output:<40}print file name",
        f"{test[0]:5d}                                   test file ref. number",
        f"{test[1]:<40}test file name",
        f"{screen:5d}                                   screen ref. number",
        "99999                                   highest file ref. number",
        "$                                       comment identifier",
        "\t                                       TAB character",
        *(separators if version >= 2 else []),
        *(plot if version < 3 else []),
        f"{option:5d}                                   default time coding option",
    ]
    return "\n".join(lines) + "\n"


def settings() -> None:
    """Settings that no case makes: a swaninit with another time coding
    option, the swell-dependent wind drag, and a GROUP on a regular grid."""
    case = edit(
        transect("time-format"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
        ("MODE STATIONARY", "MODE NONSTATIONARY"),
        ("TRIAD", "TRIAD\nPROP BSBT"),
        (
            "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "TABLE 'TP' HEAD 'TP.tbl' TIME HSIGN RTP TM01 DIR DSPR DEPTH "
            "OUTPUT 12-JAN-26.00:30:00 30 MIN",
        ),
        (
            "\nCOMPUTE\n",
            "\nCOMPUTE STATIONARY 12-JAN-95.00:00:00"
            "\nCOMPUTE NONSTAT 12-JAN-26.00:00:00 10 MIN 12-JAN-26.01:00:00\n",
        ),
    )
    edit(
        case,
        (
            "\nCOMPUTE STATIONARY",
            "\nPOINTS 'P2' 0.00 0.00"
            "\nTABLE 'P2' NOHEAD 'P2.tbl' TIME HSIGN OUTPUT 12-XXX-26.00:30:00 30 MIN"
            "\nCOMPUTE STATIONARY",
        ),
    )
    # Times read as 12-JAN-26.00:00:00, and one in 1995 first.
    (case / "swaninit").write_text(swaninit(2), encoding="ascii")
    # The swell-dependent drag blends Wu's with the swell's for a
    # directional spreading between 30 and 80 degrees, but 50: segments at
    # 60, 70 and 78 degrees, and a second computation in first
    # generation, which keeps the drag that GEN3 set.
    case = edit(outer("wind-drag-swell", wind=(8.0, 6.0)), ("GEN3 WESTH", "GEN3 WESTH DRAG SWELL"))
    for segment, spread in (("0 12 20 12", 60.0), ("0 0 0 12", 70.0), ("20 4 20 12", 78.0)):
        edit(
            case,
            (
                f"BOUNDSPEC SEGMENT IJ {segment} {OUTER_BOUNDARY}",
                f"BOUNDSPEC SEGMENT IJ {segment} CONSTANT PAR 1.4 9.0 "
                f"{generate.SEAWARD_FROM} {spread}",
            ),
        )
    edit(
        case,
        (
            "BOUNDSPEC SEGMENT IJ 0 12",
            "BOUND SHAPE JONSWAP 3.3 PEAK DSPR DEGREES\nBOUNDSPEC SEGMENT IJ 0 12",
        ),
        ("\nCOMPUTE\n", "\nCOMPUTE\nGEN1\nCOMPUTE\n"),
    )
    before_compute(
        outer("group-subgrid"),
        "GROUP 'G' SUBGRID 2 18 3 10",
        "BLOCK 'G' NOHEAD 'G.dat' LAY 3 HSIGN TM01 DIR",
    )


def reader_errors() -> None:
    """The transect read through errors the command reader reports: data
    where a command, a keyword or another type is expected, missing values,
    bad NAME=value items, a string too long, a time it can't read, a
    repetition factor, which leaves the next item read as used, time output
    in a stationary run, commands out of order or not allowed in 1-D, and
    no STOP, which ends the run after its computation. Each command that
    stops at an error stands alone on its line, as the reader takes what
    follows as a new command."""
    exception = "INPGRID FRIC REGULAR 0.00 0.00 0.0000 80 0 10.0 0.0 EXCEPTION"
    case = edit(
        transect("reader-errors"),
        ("PROJECT 'BCU' 'XSHR'", "PROJECT 'BCU' 'XSHRLONG'"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 3 NAUTICAL"),
        ("COORDINATES CARTESIAN\n", "COORDINATES CARTESIAN\nBOUNDSPEC\nBOUNDNEST1 NEST\n"),
        (
            "READINP BOTTOM 1.0 'transect.bot' 3 0 FREE",
            f"READINP BOTTOM 1.0 'transect.bot' 3 0 BOGUS\n{exception}\n{exception} EXCVAL=NONE",
        ),
        ("GEN3 WESTH\nOFF QUAD", "GEN3 KOMEN\nOFF QUAD\nOFF BOGUS"),
        ("TRIAD\n", "TRIAD ;\n"),
        ("POINTS 'TP' 0.00 0.00 &", "POINTS 'TP', 0.00 0.00 &"),
        ("\nSTOP\n", "\n"),
    )
    before_compute(
        case,
        "CURVE 'C' 2*0. 0 100.",
        "QUANTITY TSEC REF=2024x101.000000",
        "OUTPUT OPTIONS 5",
        "OUTPUT OPTIONS COMMENT=5",
        "BLOCK",
        "NESTOUT",
        "ISOLINE",
        "NGRID",
        "BOGUS",
        "5",
        "2.5",
        "'text'",
        "#x",
        ",",
        "1.5*2",
    )


def output_errors() -> None:
    """Output requests on the outer grid that SWAN reports errors in:
    quantities a table or block can't hold, points from a file it can't
    read, sets that are unknown, of the wrong kind or outside the grid,
    integers missing or of the wrong type, and a moment too high for the
    spectral tail of the mean wavelength; and wind without quadruplets."""
    quantities = "HSIGN EEEE PT02HSIGN PT02RTP PT02WLEN PT02DIR PT02DSPR PT02WFRAC PT02STEEPNESS"
    case = before_compute(
        edit(
            outer("output-errors", wind=(8.0, 6.0)),
            ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 3 NAUTICAL"),
            ("GEN3 WESTH", "GEN3 KOMEN\nOFF QUAD"),
        ),
        "GROUP 'G1' SUBGRID 0 4 0",
        "GROUP 'G2' SUBGRID 0 4 0 'x'",
        "GROUP 'G3' SUBGRID 0 4 0 IY2=x",
        "GROUP 'G4' SUBGRID 0 30 0 5",
        "POINTS 'PF' FILE 'points.dat'",
        "TABLE 'PF'",
        "ISOLINE 'IL'",
        "BLOCK 'OP'",
        "NESTOUT 'OP'",
        f"BLOCK 'COMPGRID' NOHEAD 'errors.dat' {quantities}",
        f"TABLE 'OP' NOHEAD 'errors.tbl' {quantities}",
        "QUANTITY WLEN POWER=2",
        "TABLE 'OP' NOHEAD 'wlen.tbl' WLEN STEEPNESS",
    )
    (x, y), _ = BREAKWATER
    (case / "points.dat").write_text(f"{x:.2f} {y:.2f}\nnot a point\n", encoding="ascii")


def boundary_errors() -> None:
    """Boundary conditions on the outer grid that SWAN reports errors in,
    which stop it before computing: a corner outside the grid, keywords it
    doesn't know, and spreadings it can't represent."""
    seaward = f"BOUNDSPEC SEGMENT IJ 0 12 20 12 {OUTER_BOUNDARY}"
    edit(
        outer("boundary-errors"),
        (
            seaward,
            f"{seaward}\n"
            f"BOUNDSPEC SEGMENT IJ 20 4 20 30 {OUTER_BOUNDARY}\n"
            f"BOUNDSPEC SEGMENT BOGUS 0 12 20 12 {OUTER_BOUNDARY}\n"
            f"BOUNDSPEC SIDE BOGUS {OUTER_BOUNDARY}\n"
            "BOUND SHAPE JONSWAP 3.3 PEAK DSPR POWER\n"
            f"BOUNDSPEC SEGMENT IJ 0 0 0 12 CONSTANT PAR 1.4 9.0 {generate.SEAWARD_FROM} 0.0\n"
            f"BOUNDSPEC SEGMENT IJ 0 0 0 12 CONSTANT PAR 1.4 9.0 {generate.SEAWARD_FROM} 1000.0\n"
            "BOUNDSPEC SEGMENT IJ 20 4 20 12 VARIABLE PAR "
            f"0.0 1.4 9.0 {generate.SEAWARD_FROM} 0.0\n"
            "BOUND SHAPE JONSWAP 3.3 PEAK DSPR DEGREES\n"
            "BOUNDSPEC SEGMENT IJ 20 4 20 12 VARIABLE PAR "
            f"0.0 1.4 9.0 {generate.SEAWARD_FROM} 400.0",
        ),
    )


def curvilinear_checks() -> None:
    """A small curvilinear grid with the faults SWAN reports before
    computing: a point with only one coordinate an exception value, three
    corners of a mesh on one line, a corner beyond 180 degrees, and a side
    named on a curvilinear grid. Whole metres keep the tests exact."""
    mx, my = 4, 3
    points = {
        (i, j): (1000.0 + 100.0 * i, 2000.0 + 100.0 * j)
        for i in range(mx + 1)
        for j in range(my + 1)
    }
    points[(3, 1)] = (1250.0, 2050.0)
    points[(1, 2)] = (1170.0, 2130.0)
    points[(4, 3)] = (generate.EXCEPTION, 2300.0)
    points[(0, 3)] = (1000.0, generate.EXCEPTION)
    case = generate.write_case(
        "curvilinear-checks",
        [
            "PROJECT 'BCU' 'CURV'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {mx} {my} EXCEPTION {generate.EXCEPTION:.1f} "
            f"{generate.EXCEPTION:.1f} CIRCLE {generate.NDIR} {generate.FLOW} "
            f"{generate.FHIGH} {generate.MSC}",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my} EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'curv.bot' 3 0 FREE",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 8.0 270.0 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    generate.write_bottom(
        case / "grid.crd",
        [[points[(i, j)][0] for i in range(mx + 1)] for j in range(my + 1)]
        + [[points[(i, j)][1] for i in range(mx + 1)] for j in range(my + 1)],
    )
    generate.write_bottom(case / "curv.bot", [[10.0] * (mx + 1) for _ in range(my + 1)])


def errors() -> None:
    """Input that SWAN reports errors in, from the command reader to the
    checks before a computation: decks that go on to compute under a higher
    MAXERR, decks that SWAN stops before computing, and two runs that a
    terminating error ends."""
    reader_errors()
    output_errors()
    boundary_errors()
    curvilinear_checks()
    # Quadruplets without wind, an error, on a sector of 90 degrees, which
    # SWAN warns of, and on one narrower than 15 degrees, another error.
    edit(
        transect("quadruplets-sector"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
        ("CIRCLE 36", "SECTOR 225.0 315.0 9"),
        ("\nOFF QUAD", ""),
    )
    edit(
        transect("quadruplets-narrow-sector"),
        ("CIRCLE 36", "SECTOR 265.0 275.0 2"),
        ("\nOFF QUAD", ""),
    )
    case = edit(transect("missing-file"), ("'transect.bot'", "'missing.bot'"))
    (case / "transect.bot").unlink()


def time_options() -> None:
    """The transect computed in nonstationary mode at times in each time
    coding option that no other case reads, 3 to 6, where two-digit years
    from 30 on are in the 1900s. Option 3's deck has a swaninit of version
    2, and a second computation at a time before the first's, an error."""
    times = {
        3: ["01/15/95.06:30:00", "01/15/26.06:30:00", "01/15/95.06:30:00"],
        4: ["06:30:00"],
        5: ["95/01/15.06:30:00"],
        6: ["9501150630"],
    }
    for option, at in times.items():
        case = edit(
            transect(f"time-option-{option}"),
            ("MODE STATIONARY", "MODE NONSTATIONARY"),
            ("TABLE 'TP' NOHEAD 'TP.tbl' HSIGN", "TABLE 'TP' NOHEAD 'TP.tbl' TIME HSIGN"),
            ("\nCOMPUTE\n", "".join(f"\nCOMPUTE STATIONARY {t}" for t in at) + "\n"),
        )
        if option == 5:
            # A time in the 2000s, read for output that never comes.
            edit(
                case,
                (
                    "\nCOMPUTE STATIONARY",
                    "\nPOINTS 'P5' 0.00 0.00"
                    "\nTABLE 'P5' NOHEAD 'P5.tbl' TIME HSIGN OUTPUT 26/01/15.06:30:00 1 HR"
                    "\nCOMPUTE STATIONARY",
                ),
            )
        version = 4
        if len(at) > 1:
            version = 2
            edit(case, ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"))
        (case / "swaninit").write_text(swaninit(option, version), encoding="ascii")


def dia_sectors() -> None:
    """Quadruplets on sectors of fewer directions than each DIA reaches
    below them, so that SWAN reads the spectrum below the first direction:
    7 directions of 10 degrees for QUADRUPL 1 and 2, which reach twice as
    far below the sweep as the others, and 3 for QUADRUPL 3, 4 (MDIA) and
    8. Without wind, quadruplets are an error, which MAXERR 2 lets the run
    go on after. The CUDA backend refuses MDIA whose interactions reach
    more than MDC directions away."""
    seven, three = "240.0 300.0 6", "260.0 280.0 2"
    for iquad, sector in ((1, seven), (2, seven), (3, three), (4, three), (8, three)):
        case = edit(
            transect(f"dia-sector-{iquad}"),
            ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
            ("CIRCLE 36", f"SECTOR {sector}"),
            ("OFF QUAD", f"QUADRUPL {iquad}"),
        )
        if iquad == 4:
            refused(
                case,
                "multiple DIA (QUAD 4) with a lambda whose interactions reach more than MDC "
                "directions away, where SWSNL4 reads outside AC2",
            )


# Every quantity that ADDDIS computes, and ZLEN and TMBOT. SWAN matches an
# output keyword against its quantities from the last back, so the QC
# model's scattering is REDC: REDQCM would read as REDQUAD.
ENERGY_QUANTITIES = (
    "DISSIP LEAK DISBOT DISSURF DISWCAP DISVEG DISTURB DISMUD DISICE DISSWELL",
    "GENWIND GENERAT REDQUAD REDTRIAD REDBRAG REDC REDIST PROPXY PROPTHETA",
    "PROPSIGMA PROPAGAT RADSTR ZLEN TMBOT",
)


def energy_outputs() -> None:
    """A BLOCK that is the first request of ADDDIS's quantities, ZLEN and
    TMBOT, so that SWAN gives them their place in the computed quantities
    there, under wind, in units of energy (INRHOG 1), and with the power
    of the spectral tail set."""
    case = edit(
        outer("energy-outputs", wind=(10.0, 75.0)),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 INRHOG 1 NAUTICAL PWTAIL 5"),
    )
    before_compute(
        case,
        "BLOCK 'COMPGRID' NOHEAD 'energy.dat' LAY 3 &\n" + " &\n".join(ENERGY_QUANTITIES),
        "TABLE 'OP' HEAD 'energy.tbl' HSIGN TRANSP DISSIP DISBOT",
    )


def field_outputs() -> None:
    """Input fields that a BLOCK writes out, read FREE in the layouts that
    no case reads so, IDLA 2, 4 and 5, and with a FORMAT string in IDLA 3;
    a BLOCK to the PRINT file, which an empty name gives; and a second
    TABLE to the first's file, which SWAN finds open and writes to too."""
    case = edit(outer("field-outputs"), ("GEN3 WESTH\nOFF QUAD", "GEN3 WESTH"))
    before_compute(
        case,
        f"INPGRID FRIC {OUTER_FIELD}",
        "READINP FRIC 1.0 'fric.dat' 4 0 FREE",
        f"INPGRID WLEVEL {OUTER_FIELD}",
        "READINP WLEVEL 1.0 'wlevel.dat' 2 0 FREE",
        f"INPGRID WIND {OUTER_FIELD}",
        "READINP WIND 1.0 'wind.dat' 5 0 0 FREE",
        f"INPGRID AICE {OUTER_FIELD}",
        f"READINP AICE 1.0 'aice.dat' 3 0 FORMAT '({MX + 1}F6.2)'",
        f"INPGRID HICE {OUTER_FIELD}",
        "READINP HICE 1.0 'hice.dat' 1 0 FREE",
        "SICE R19",
        "BLOCK 'COMPGRID' NOHEAD 'fields.dat' LAY 3 FRCOEF WATLEV WIND AICE HICE",
        "BLOCK 'COMPGRID' NOHEAD '' LAY 3 HSIGN",
        "TABLE 'OP' HEAD 'OP.tbl' DEPTH WATLEV",
    )

    def write(name: str, lines: list[str]) -> None:
        (case / name).write_text("\n".join(lines) + "\n", encoding="ascii")

    def free(values: list[float]) -> str:
        return " ".join(f"{v:.3f}" for v in values)

    # IDLA 4: rows from the bottom, read at once.
    write("fric.dat", [free(row) for row in outer_values(lambda i, j: 0.03 + 0.04 * i / MX)])
    # IDLA 2: rows from the top, read at once.
    level = outer_values(lambda i, j: 0.1 + 0.4 * j / MY)
    write("wlevel.dat", [free(row) for row in reversed(level)])
    # IDLA 5: a column from the bottom on each line, each component's in turn.
    wind = (
        outer_values(lambda i, j: 6.0 + 4.0 * i / MX),
        outer_values(lambda i, j: -2.0 + 4.0 * j / MY),
    )
    write("wind.dat", [free([row[i] for row in c]) for c in wind for i in range(MX + 1)])
    # IDLA 3: a row on each line, from the bottom.
    aice = outer_values(lambda i, j: 0.6 * (MY - j) / MY)
    write("aice.dat", ["".join(f"{v:6.2f}" for v in row) for row in aice])
    # IDLA 1: a row on each line, from the top.
    hice = outer_values(lambda i, j: 0.05 + 0.1 * (MY - j) / MY)
    write("hice.dat", [free(row) for row in reversed(hice)])


def write_unformatted(path: Path, records: Sequence[bytes | Sequence[float]]) -> None:
    """Records as gfortran writes them UNFORMATTED: each one's length in bytes
    before and after it, reals in single precision, both little-endian."""
    data = bytearray()
    for record in records:
        payload = record if isinstance(record, bytes) else struct.pack(f"<{len(record)}f", *record)
        length = struct.pack("<i", len(payload))
        data += length + payload + length
    path.write_bytes(bytes(data))


def readinp_unformatted() -> None:
    """Fields that READINP reads UNFORMATTED in each layout, IDLA 1 to 6,
    with a heading record at the start of a file and before each component
    of a vector."""
    case = edit(
        outer("readinp-unformatted"),
        (
            "READINP BOTTOM 1.0 'outer.bot' 3 0 FREE",
            "READINP BOTTOM 1.0 'outer.bin' 1 1 UNFORMATTED",
        ),
        ("GEN3 WESTH\nOFF QUAD", "GEN3 WESTH"),
    )
    (case / "outer.bot").unlink()
    before_compute(
        case,
        f"INPGRID WLEVEL {OUTER_FIELD}",
        "READINP WLEVEL 1.0 'wlevel.bin' 2 0 UNFORMATTED",
        f"INPGRID FRIC {OUTER_FIELD}",
        "READINP FRIC 1.0 'fric.bin' 3 0 UNFORMATTED",
        f"INPGRID WIND {OUTER_FIELD}",
        "READINP WIND 1.0 'wind.bin' 4 0 1 UNFORMATTED",
        f"INPGRID CURRENT {OUTER_FIELD}",
        "READINP CURRENT 1.0 'current.bin' 5 0 0 UNFORMATTED",
        f"INPGRID AICE {OUTER_FIELD}",
        "READINP AICE 1.0 'aice.bin' 6 0 UNFORMATTED",
        "SICE R19",
    )

    def layout(values: list[list[float]], idla: int) -> list[list[float]]:
        """The records READINP reads a field from in layout idla: rows from
        the top (1 and 2) or the bottom (3 and 4), or columns (5 and 6),
        each a record or all one."""
        rows = values[::-1] if idla in (1, 2) else values
        if idla in (5, 6):
            rows = [[row[i] for row in values] for i in range(MX + 1)]
        return rows if idla % 2 else [[v for row in rows for v in row]]

    heading = b"BarraCUDA synthetic corpus"
    bottom = outer_values(lambda i, j: generate.outer_depth(DX * i, DX * j))
    write_unformatted(case / "outer.bin", [heading, *layout(bottom, 1)])
    level = outer_values(lambda i, j: 0.2 + 0.3 * i / MX)
    write_unformatted(case / "wlevel.bin", layout(level, 2))
    fric = outer_values(lambda i, j: 0.03 + 0.02 * j / MY)
    write_unformatted(case / "fric.bin", layout(fric, 3))
    wind = (
        outer_values(lambda i, j: 8.0 + 2.0 * i / MX),
        outer_values(lambda i, j: 4.0 * j / MY),
    )
    write_unformatted(case / "wind.bin", [r for c in wind for r in [heading, *layout(c, 4)]])
    u = outer_values(lambda i, j: generate.outer_current(DX * i, DX * j)[0])
    v = outer_values(lambda i, j: generate.outer_current(DX * i, DX * j)[1])
    write_unformatted(case / "current.bin", [*layout(u, 5), *layout(v, 5)])
    aice = outer_values(lambda i, j: 0.6 * (MY - j) / MY)
    write_unformatted(case / "aice.bin", layout(aice, 6))


def isolated_points() -> None:
    """The outer grid with exception values for the bottom around a wet
    point, which SWAN takes out of the grid as isolated, and on both sides
    of a strip of wet points one mesh wide, which it takes out as a 1-D
    connection, numbering the grid's points again."""
    case = outer("isolated-points")
    bottom = outer_values(lambda i, j: generate.outer_depth(DX * i, DX * j))
    for j in range(6, 11):
        for i in range(14, 19):
            if (i, j) != (16, 8):
                bottom[j][i] = generate.EXCEPTION
        bottom[j][1] = bottom[j][3] = generate.EXCEPTION
    field(case, "outer.bot", bottom)


def zero_energy() -> None:
    """The outer grid with no waves at its boundaries and no wind, so that
    every spectrum is zero: the point quantities that SWAN gives exception
    values there, and UBOT without friction, which it warns of."""
    edges = [(0, MY, MX, MY), (0, 0, 0, MY), (MX, 4, MX, MY)]
    case = edit(
        outer("zero-energy"),
        *(
            (f"BOUNDSPEC SEGMENT IJ {i1} {j1} {i2} {j2} {OUTER_BOUNDARY}\n", "")
            for i1, j1, i2, j2 in edges
        ),
        ("FRICTION JONSWAP\n", ""),
    )
    before_compute(
        case,
        *(f"TABLE 'OP' HEAD 'zero-{k}.tbl' {q}" for k, q in enumerate(POINT_QUANTITIES)),
        "BLOCK 'COMPGRID' NOHEAD 'ubot.dat' LAY 3 UBOT HSIGN",
    )


def sector_boundaries() -> None:
    """The outer grid on a sector of directions, with boundary conditions
    SWAN warns of: on the seaward side, spectra of two directions that it
    interpolates on the sector, and a third past the side's end; on the
    lateral sides, a zero wave height, and a direction outside the sector."""
    edit(
        outer("sector-boundaries"),
        (f"CIRCLE {generate.NDIR}", "SECTOR 40.0 160.0 24"),
        (
            f"SEGMENT IJ 0 {MY} {MX} {MY} {OUTER_BOUNDARY}",
            f"SEGMENT IJ 0 {MY} {MX} {MY} VARIABLE PAR &\n0.0 1.4 9.0 80.0 10.0 &\n"
            f"{DX * MX + 1000.0:.1f} 1.2 8.0 130.0 10.0 &\n"
            f"{DX * MX + 2000.0:.1f} 1.0 8.0 100.0 10.0",
        ),
        (
            f"SEGMENT IJ 0 0 0 {MY} {OUTER_BOUNDARY}",
            f"SEGMENT IJ 0 0 0 {MY} CONSTANT PAR 0.0 9.0 100.5 10.0",
        ),
        (
            f"SEGMENT IJ {MX} 4 {MX} {MY} {OUTER_BOUNDARY}",
            f"SEGMENT IJ {MX} 4 {MX} {MY} CONSTANT PAR 1.0 9.0 250.0 10.0",
        ),
    )


def frequency_defaults() -> None:
    """The transect's frequencies with each of FLOW, FHIGH and MSC left for
    SWAN to choose. In 1-D, a width and a number of meshes across for the
    computational grid and the bottom's, which SWAN warns of and sets to
    zero; an input grid that names no quantity, which SWAN takes for the
    bottom's; and a deck without output requests, which it warns of."""
    circle = f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH} {generate.MSC}"
    edit(
        transect("frequencies-msc"),
        (circle, f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH}"),
        ("800.0 0.0 80 0", "800.0 100.0 80 5"),
        ("80 0 10.0 0.0 EXCEPTION", "80 2 10.0 10.0 EXCEPTION"),
    )
    edit(
        transect("frequencies-flow"),
        (circle, f"CIRCLE {generate.NDIR} FHIGH={generate.FHIGH} MSC={generate.MSC}"),
        ("INPGRID BOTTOM REGULAR", "INPGRID REGULAR"),
    )
    edit(
        transect("frequencies-fhigh"),
        (circle, f"CIRCLE {generate.NDIR} {generate.FLOW} MSC={generate.MSC}"),
        ("TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH\n", ""),
    )


def wind_checks() -> None:
    """Wind physics on the transect that SWAN warns of: Janssen's input with
    Komen's whitecapping, under a current with central schemes in theta and
    sigma, and with NEGATINP above 1 for Zieger's swell dissipation, an
    error that MAXERR 2 lets the run go on after; ST6's input with Komen's
    whitecapping, after a GEN3 that ST6 makes SWAN suggest BABANIN for,
    with NEGATINP for Rogers' swell dissipation; and ST6's whitecapping
    with Yan's input, and NEGATINP for Ardhuin's."""
    wind = "WIND 10.00 270.00"
    case = edit(
        transect("janssen-komen-current"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
        (
            "GEN3 WESTH\nOFF QUAD",
            f"{wind}\nGEN3 JANSSEN\nWCAPPING KOMEN\nSSWELL ZIEGER\nNEGATINP 1.5",
        ),
    )
    before_compute(
        case,
        f"INPGRID CURRENT {TRANSECT_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        "NUMERIC DIRIMPL 0. SIGIMPL 0.",
    )
    field(case, "current.dat", [[-0.2 * i / 80.0 for i in range(81)], [0.05] * 81])
    edit(
        transect("st6-komen"),
        (
            "GEN3 WESTH\nOFF QUAD",
            f"{wind}\nGEN3 ST6\nGEN3 AGROW\nWCAPPING KOMEN\nSSWELL ROGERS 1.2 0.007\nNEGATINP 0.04",
        ),
    )
    edit(
        transect("st6-yan"),
        ("GEN3 WESTH\nOFF QUAD", f"{wind}\nGEN3 ST6\nGEN3 YAN\nSSWELL ARDHUIN\nNEGATINP 0.04"),
    )


def transect_checks() -> None:
    """The transect without COMPUTE, which SWAN reads on after STOP to the
    end of its input, a terminating error; and with no bottom but
    exception values, which leaves no grid to compute on, and no point for
    the boundary, an error that leaves the rest of its line to be read as
    commands."""
    edit(transect("no-compute"), ("\nCOMPUTE\n", "\n"))
    transect_field(transect("all-exception"), "transect.bot", lambda x: generate.EXCEPTION)


def unrun_paths() -> None:
    """Paths of slice A's reference that no other case runs: outputs, input
    in other forms, grids, boundaries and settings that SWAN checks."""
    energy_outputs()
    field_outputs()
    readinp_unformatted()
    isolated_points()
    zero_energy()
    sector_boundaries()
    frequency_defaults()
    wind_checks()
    transect_checks()


# --- compute-core: what no other case runs of SWAN's computation -------------
#
# Decks for the lines of tests/corpus/features.toml's compute-core row that
# no other case runs: input fields in time on a grid, options that only print
# their settings or check others, checks that stop a computation, and SWAN's
# test output. They run on a tiny grid, 6 x 4 meshes of 500 m with 11
# frequencies and 12 directions, small enough for high TEST levels.

CORE_GRID = "REGULAR 0.00 0.00 0.0000 3000.0 2000.0 6 4"
CORE_INPUT = "REGULAR 0.00 0.00 0.0000 6 4 500.0 500.0"
CORE_SPECTRAL = "CIRCLE 12 0.05 0.5 10"
# An input grid of 3 x 3 points over the tiny grid.
CORE_FIELD = "REGULAR 0.00 0.00 0.0000 2 2 1500.0 1000.0"
CORE_BOUNDARY = "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.00 7.0 270.0 2.0"
CORE_START, CORE_END = "20240101.000000", "20240101.003000"


def core(
    name: str,
    *commands: str,
    mode: str = "STATIONARY",
    spectral: str = CORE_SPECTRAL,
    settings: str = "",
) -> Path:
    """The tiny grid, 16 m deep in the west and 4 m in the east, with waves
    and a wind from the west, and the commands before COMPUTE: in
    nonstationary mode three steps of 10 minutes."""
    nonstationary = mode == "NONSTATIONARY"
    case = generate.write_case(
        name,
        [
            "PROJECT 'BCU' 'CORE'",
            f"SET LEVEL 0.500 {settings}NAUTICAL",
            f"MODE {mode} TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID {CORE_GRID} {spectral}",
            f"INPGRID BOTTOM {CORE_INPUT} EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'core.bot' 3 0 FREE",
            "WIND 10.00 270.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            CORE_BOUNDARY,
            "POINTS 'CP' 1250.00 1000.00 &\n2250.00 1000.00",
            "TABLE 'CP' HEADER 'CP.tbl' "
            + (
                f"TIME HSIGN RTP TM01 DIR OUTPUT {CORE_START} 10 MIN"
                if nonstationary
                else "HSIGN RTP TM01 DIR"
            ),
            *commands,
            f"COMPUTE NONSTATIONARY {CORE_START} 10 MIN {CORE_END}" if nonstationary else "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    field(case, "core.bot", [[16.0 - 2.0 * i + 0.5 * j for i in range(7)] for j in range(5)])
    return case


def core_series(case: Path, name: str, *components: Callable[[int, int, int], float]) -> None:
    """A field on CORE_FIELD at three times, each after a heading line, its
    components one after the other."""
    lines = []
    for t in range(3):
        lines.append(f"time level {t + 1}")
        for value in components:
            lines += [" ".join(f"{value(t, i, j):.4f}" for i in range(3)) for j in range(3)]
    (case / name).write_text("\n".join(lines) + "\n", encoding="ascii")


CORE_FREQS = [0.05 * 10.0 ** (k / 10) for k in range(11)]
CORE_DIRS = [15.0 + 30.0 * k for k in range(12)]


def spectrum_1d(path: Path, rows: list[str], times: Sequence[str] = ()) -> None:
    """A 1-D spectral file of one location on the tiny grid's frequencies:
    its rows of density, Cartesian direction and spreading in degrees; in
    time, after each of times, rows scaled by its place among them."""
    header = ["SWAN   1", *(["TIME", "     1"] if times else []), "LOCATIONS", "     1"]
    header += ["0.0 0.0", "AFREQ", "    11", *(f"{f:10.4f}" for f in CORE_FREQS)]
    header += ["QUANT", "     3", "VaDens", "m2/Hz", "   -0.9900E+02", "CDIR", "degr"]
    header += ["   -0.9990E+03", "DSPRDEGR", "degr", "   -0.9000E+01"]
    body = [] if times else ["LOCATION     1", *rows]
    for k, time in enumerate(times):
        scaled = [
            f"{(1.0 + 0.5 * k) * float(row.split()[0]):12.4E} {row.split(None, 1)[1]}"
            for row in rows
        ]
        body += [time, "LOCATION     1", *scaled]
    path.write_text("\n".join([*header, *body]) + "\n", encoding="ascii")


def spectrum_2d(
    path: Path,
    first: str,
    toward: float,
    dirs: Sequence[float] = tuple(CORE_DIRS),
    freqs: Sequence[float] = tuple(CORE_FREQS),
    times: Sequence[str] = (),
) -> None:
    """A 2-D spectral file of one location on the frequencies freqs and the
    Cartesian directions dirs: after the line first, a density in every
    frequency, higher in the directions within 30 degrees of toward; in
    time, the same after each of times. (CHGBAS skips a direction of zero
    density.)"""
    lines = ["SWAN   1", *(["TIME", "     1"] if times else []), "LOCATIONS", "     1"]
    lines += ["0.0 0.0", "AFREQ", f"{len(freqs):6d}", *(f"{f:10.4f}" for f in freqs)]
    lines += ["CDIR", f"{len(dirs):6d}", *(f"{d:10.4f}" for d in dirs)]
    lines += ["QUANT", "     1", "VaDens", "m2/Hz/degr", "   -0.9900E+02"]
    row = " ".join("1.0E-4" if abs(d - toward) < 30.0 else "1.0E-6" for d in dirs)
    for time in times or [""]:
        lines += [*([time] if time else []), first, *[row] * len(freqs)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def degrees_1d(path: Path, toward: float, times: Sequence[str] = ()) -> None:
    """Spreadings in degrees of 0, from 17 to 23 and below 17 among others."""
    spreads = [0.0, 20.0, 10.0, 20.0, 30.0, 10.0, 0.0, 20.0, 10.0, 25.0, 15.0]
    spectrum_1d(
        path,
        [
            f"{0.02 * math.exp(-(((f - 0.14) / 0.05) ** 2)):12.4E} {toward:5.1f} {s:6.1f}"
            for f, s in zip(CORE_FREQS, spreads, strict=True)
        ],
        times,
    )


def core_fields() -> None:
    """The tiny grid in time, at test points, with every input field that
    SNEXTI reads in time and no other case does: the density of plants,
    turbulent viscosity, mud, ice and the sea-swell parameters, and a current
    that FROUDMAX caps; and boundaries from spectral files: 1-D spectra with
    spreadings in degrees, of 0, from 17 to 23, and below 17, a 2-D spectrum
    after an unknown keyword, in directions that decrease from far beyond
    the circle to far below it, and files in time whose second level has a
    read error, too few lines or none, errors that MAXERR 3 lets the run go
    on after; with refraction's CFL limiter on the turning rate; and test
    points on the boundary, one where the spectrum is zero."""
    fields = {
        "NPLANTS": lambda t, i, j: 300.0 + 50.0 * t + 20.0 * i,
        "TURBVISC": lambda t, i, j: 1.0e-3 * (1.0 + 0.5 * t + 0.2 * j),
        "MUDLAYER": lambda t, i, j: 0.2 + 0.1 * t + 0.05 * i,
        "AICE": lambda t, i, j: 0.2 + 0.1 * t + 0.1 * i,
        "HICE": lambda t, i, j: 0.05 + 0.02 * t + 0.01 * j,
        "HSS": lambda t, i, j: 1.0 + 0.1 * t,
        "TSS": lambda t, i, j: 8.0 + 0.5 * t,
        "DSS": lambda t, i, j: 270.0 - 5.0 * t,
    }
    when = f"NONSTATIONARY {CORE_START} 10 MIN 20240101.002000"
    commands = ["SET FROUDMAX 0.02", "VEGETATION 1 0.5 0.01 400 1.0", "TURBULENCE 0.01"]
    commands += ["MUD 0.5 1300. 0.0076", "SICE R19", "NUMERIC CTHETA 0.01"]
    for quantity in fields:
        name = quantity.lower()
        commands += [
            f"INPGRID {quantity} {CORE_FIELD} {when}",
            f"READINP {quantity} 1.0 '{name}.dat' 3 0 1 FREE",
        ]
    commands += [
        f"INPGRID CURRENT {CORE_FIELD} {when}",
        "READINP CURRENT 1.0 'current.dat' 3 0 1 0 FREE",
        "BOUNDSPEC SIDE N CCW CONSTANT FILE 'degrees.sp1' 1",
        "BOUNDSPEC SIDE S CCW CONSTANT FILE 'keyword.sp2' 1",
        "BOUNDSPEC SEGMENT IJ 6 0 6 0 CONSTANT FILE 'empty.sp1' 1",
        "BOUNDSPEC SEGMENT IJ 6 1 6 2 CONSTANT FILE 'unreadable.sp1' 1",
        "BOUNDSPEC SEGMENT IJ 6 3 6 4 CONSTANT FILE 'short.sp1' 1",
        "TEST 1,0 POINTS IJ 2 2 4 2 0 2 6 0",
    ]
    case = core("core-fields", *commands, mode="NONSTATIONARY", settings="MAXERR 3 ")
    for quantity, value in fields.items():
        core_series(case, f"{quantity.lower()}.dat", value)
    core_series(case, "current.dat", lambda t, i, j: 0.3 + 0.2 * t, lambda t, i, j: 0.1 * j - 0.1)
    degrees_1d(case / "degrees.sp1", 270.0)
    # Directions in decreasing order but for 45 degrees, after 75 and
    # before 105, an error that MAXERR 3 lets the run go on after, so that
    # CHGBAS swaps the ends of its bin; the first and last so far out of the
    # circle that CHGBAS turns them back more than 99 times.
    dirs = [30000.0, *CORE_DIRS[-2:3:-1], 75.0, 45.0, 105.0, -30000.0]
    spectrum_2d(case / "keyword.sp2", "BOGUS", 90.0, dirs)
    # The level at 00:30, which SWAN reads at the first step: an item that
    # isn't a number, too few lines, or none. RESPEC returns before it
    # writes the spectrum, which keeps the level at the start. (An error at
    # the first level would leave the spectrum as ALLOCATE left it.)
    # empty.sp1's first level is zero, at the test point in the corner.
    good = [f"{0.01:12.4E} 180.0 20.0" for _ in CORE_FREQS]
    zero = [f"{0.0:12.4E} 180.0 20.0" for _ in CORE_FREQS]
    for name, first, rest in (
        ("unreadable.sp1", good, [*good[:4], *["x 180.0 20.0"] * 7]),
        ("short.sp1", good, good[:4]),
        ("empty.sp1", zero, []),
    ):
        spectrum_1d(case / name, first, [CORE_START])
        with (case / name).open("a", encoding="ascii") as file:
            file.write("\n".join(["20240101.003000", "LOCATION     1", *rest]) + "\n")


def core_options() -> None:
    """The tiny grid on a sector of 90 degrees, computed three times with
    settings that SWAN prints or derives when it computes: the under-
    relaxation ALFA of a stationary run; set-up whose solver doesn't
    converge in its one iteration; triads FTIM with De Wit's biphase first,
    as ERRCHK sets the stopping criterion's default accuracy for the first
    computation's triads, and SWPREP sizes the triads' arrays for them too
    (LTA's are too small for FTIM); then LTA with De Wit's biphase; then
    SPB, with the sea ice of CICE, which a keyword other than ADCICE after
    it leaves at 1, an error that MAXERR 2 lets the run go on after."""
    case = core(
        "core-options",
        "NUMERIC STOPC STATIONARY 2 0.01",
        "SETUP",
        "NUMERIC SETUP 1.E-20 0 1",
        "TRIAD FTIM BIPHASE DEWIT",
        spectral="SECTOR 225.0 315.0 9 0.05 0.5 10",
        settings="MAXERR 2 ",
    )
    edit(
        case,
        (
            "\nCOMPUTE\n",
            "\nCOMPUTE\nTRIAD LTA BIPHASE DEWIT\nCOMPUTE\nTRIAD SPB\nCICE BOGUS\nCOMPUTE\n",
        ),
    )


def compute_core() -> None:
    """compute-core's paths that decks the CUDA backend runs reach."""
    core_fields()
    core_options()
    # Surf beat on frequencies of uniform width, whose second computation,
    # of the bound infragravity waves, takes that width as its bins' and as
    # the limiter's measure of the shift in frequency.
    edit(
        core("core-surfbeat-uniform", "SURFBEAT 0.01 50000 0.05 UNIFORM", "NUMERIC CSIGMA 0.5"),
        ("\nCOMPUTE\n", "\nCOMPUTE\nCOMPUTE\n"),
    )
    # A grid with no wet point, so that CGINIT finds no boundary.
    case = core("core-all-exception")
    field(case, "core.bot", [[generate.EXCEPTION] * 7 for _ in range(5)])
    # A grid of 12 x 10 meshes with holes at random, whose boundaries SWAN
    # traces through the turns that SEPARAREA chooses at diagonal gaps; on a
    # circle of 4 directions under a current, so that each sweep holds one
    # direction, which SWPSEL widens to three, with waves whose spreading 4
    # directions represent.
    rng = random.Random(25)
    case = edit(
        core(
            "core-holes",
            f"INPGRID CURRENT {CORE_FIELD}",
            "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
            spectral="CIRCLE 4 0.05 0.5 10",
        ),
        (CORE_GRID, "REGULAR 0.00 0.00 0.0000 3000.0 2500.0 12 10"),
        (CORE_INPUT, "REGULAR 0.00 0.00 0.0000 12 10 250.0 250.0"),
        (CORE_BOUNDARY, CORE_BOUNDARY.replace("270.0 2.0", "270.0 0.5")),
    )
    field(case, "current.dat", [[0.3] * 3 for _ in range(3)] + [[0.1] * 3 for _ in range(3)])
    depths = [[16.0 - i for i in range(13)] for _ in range(11)]
    for j in range(11):
        for i in range(1, 13):
            if rng.random() < 0.3:
                depths[j][i] = generate.EXCEPTION
    field(case, "core.bot", depths)
    # A 1-D grid that repeats in x, under a wind and without boundaries:
    # SWGEOM adds a virtual point across the grid in each sweep. At TEST
    # level 40, at which SWAN names the computation's type.
    case = generate.write_case(
        "core-oned-repeating",
        [
            "PROJECT 'BCU' 'CR01'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN REPEATING",
            f"CGRID REGULAR 0.00 0.00 0.0000 3000.0 0.0 6 0 {CORE_SPECTRAL}",
            "INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 6 0 500.0 0.0",
            "READINP BOTTOM 1.0 'cr.bot' 3 0 FREE",
            "WIND 10.00 270.00",
            "GEN3 WESTH",
            "POINTS 'CR' 1250.00 0.00",
            "TABLE 'CR' HEADER 'CR.tbl' HSIGN RTP TM01 DIR",
            "TEST 40",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    refused(case, "TEST level 40 (the GPU runs levels below 10)")
    field(case, "cr.bot", [[12.0 - 0.5 * i for i in range(7)]])


def core_curvilinear_grid(case: Path, mx: int, my: int) -> None:
    xs = [[500.0 * i for i in range(mx + 1)] for _ in range(my + 1)]
    ys = [[500.0 * j + 40.0 * i for i in range(mx + 1)] for j in range(my + 1)]
    field(case, "grid.crd", xs + ys)


def compute_core_errors() -> None:
    """compute-core's checks before a computation, which these decks fail
    so that SWAN doesn't compute, and those that end a run."""
    # The quasi-coherent model's checks, in spherical coordinates, which
    # it doesn't support, with SPRCON's of a bottom grid smaller than the
    # computational grid and the Bragg region's size: first scattering by
    # a current of none, with diffraction and a scheme in frequency space,
    # then GEN4 with what it resets given again after it: the deep-water
    # physics, the tail's power and spherical coordinates; and set-up,
    # diffraction, refraction's limiter and NUM ACCUR.
    case = generate.write_case(
        "core-qc-checks",
        [
            "PROJECT 'BCU' 'CQ01'",
            "SET LEVEL 0.500 NAUTICAL PWTAIL 4",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL CCM",
            f"CGRID REGULAR 3.60 51.95 0.0 0.06 0.04 6 4 {CORE_SPECTRAL}",
            "INPGRID BOTTOM REGULAR 3.60 51.95 0.0 2 2 0.01 0.01",
            "READINP BOTTOM 1.0 'qc.bot' 3 0 FREE",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.00 7.0 270.0 2.0",
            "SCAT 2",
            "DIFFRACTION",
            "NUMERIC SIGIMPL",
            "BRAGG 1 10",
            "COMPUTE",
            "GEN4",
            "QUADRUPL 2",
            "SET PWTAIL 4",
            "COORDINATES SPHERICAL CCM",
            "SETUP",
            "DIFFRACTION",
            "NUMERIC DIRIMPL",
            "NUMERIC ACCUR",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    field(case, "qc.bot", [[12.0 - i + 0.5 * j for i in range(3)] for j in range(3)])
    # Surf beat, given before the commands it can't be computed with: on a
    # 1-D grid turned 10 degrees from its bottom grid, which ends half way,
    # nonstationary, with waves only at the east end.
    case = generate.write_case(
        "core-surfbeat-1d",
        [
            "PROJECT 'BCU' 'CS01'",
            "SURFBEAT",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE NONSTATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.00 0.00 10.0000 800.0 0.0 80 0 {CORE_SPECTRAL}",
            "INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 40 0 10.0 0.0",
            "READINP BOTTOM 1.0 'cs.bot' 3 0 FREE",
            "BOUNDSPEC SEGMENT IJ 80 0 80 0 CONSTANT PAR 1.00 7.0 90.0 2.0",
            f"COMPUTE NONSTATIONARY {CORE_START} 10 MIN {CORE_END}",
            "STOP",
        ],
        root=ROOT,
    )
    field(case, "cs.bot", [[12.0 - 0.2 * i for i in range(41)]])
    # The same, stationary, on a curvilinear grid that also repeats, three
    # times, with waves at the south side and a dam of radiated FIG energy
    # with transmission and freeboard, and checks of vegetation's Jacobsen
    # approach under a current and of Bragg scattering on a curvilinear
    # bottom.
    mx, my = 6, 4
    case = generate.write_case(
        "core-surfbeat-curvilinear",
        [
            "PROJECT 'BCU' 'CS02'",
            "SURFBEAT",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN REPEATING",
            f"CGRID CURVILINEAR {mx} {my} {CORE_SPECTRAL}",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my}",
            "READINP BOTTOM 1.0 'cs.bot' 3 0 FREE",
            f"INPGRID CURRENT CURVILINEAR 0 0 {mx} {my}",
            "READINP CURRENT 1.0 'cs.cur' 3 0 FREE",
            "VEGETATION 2 0.5 0.01 400 1.0",
            "BRAGG",
            f"BOUNDSPEC SEGMENT IJ 0 0 {mx - 1} 0 CONSTANT PAR 1.00 7.0 180.0 2.0",
            "OBSTACLE TRANSM 0.5 FIG 0.5 FREEBOARD 1.0 LINE 1250.0 -100.0 1250.0 2300.0",
            "COMPUTE",
            "COMPUTE",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    core_curvilinear_grid(case, mx, my)
    field(case, "cs.bot", [[16.0 - 2.0 * i for i in range(mx + 1)] for _ in range(my + 1)])
    field(case, "cs.cur", [[0.2] * (mx + 1) for _ in range(2 * (my + 1))])
    # A repeating grid without CGRID, which SWAN reports at each COMPUTE,
    # with each scheme's check of the number of meshes: SORDUP's, S&L's and
    # BSBT's.
    generate.write_case(
        "core-no-grid",
        [
            "PROJECT 'BCU' 'CN01'",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN REPEATING",
            f"COMPUTE STATIONARY {CORE_START}",
            f"COMPUTE NONSTATIONARY {CORE_START} 10 MIN {CORE_END}",
            "PROP BSBT",
            f"COMPUTE STATIONARY {CORE_END}",
            "STOP",
        ],
        root=ROOT,
    )
    # A mesh of two triangles in coordinates that repeat in x, an error,
    # with turbulence from a current, which SWRBC works out before SWAN
    # finds the error. In this set, as the conformance test wants the
    # device to run an unstructured case's sweeps.
    case = generate.write_case(
        "core-mesh-repeating",
        [
            "PROJECT 'BCU' 'CM01'",
            "COORDINATES CARTESIAN REPEATING",
            f"CGRID UNSTRUCTURED {CORE_SPECTRAL}",
            "READGRID UNSTRUCTURED TRIANGLE 'mesh'",
            "INPGRID BOTTOM UNSTRUCTURED",
            "READINP BOTTOM 1. 'mesh.bot' 1 0 FREE",
            "INPGRID CURRENT UNSTRUCTURED",
            "READINP CURRENT 1. 'mesh.cur' 1 0 FREE",
            "TURBULENCE 0.01 CURRENT 0.5",
            "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.0 6. 0. 2.",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    (case / "mesh.node").write_text(
        "4 2 0 1\n1 0.00 0.00 1\n2 500.00 0.00 2\n3 500.00 500.00 2\n4 0.00 500.00 1\n",
        encoding="ascii",
    )
    (case / "mesh.ele").write_text("2 3 0\n1 1 2 3\n2 1 3 4\n", encoding="ascii")
    (case / "mesh.bot").write_text("10.0\n8.0\n8.0\n10.0\n", encoding="ascii")
    (case / "mesh.cur").write_text("0.3\n0.2\n0.2\n0.3\n0.0\n0.1\n0.1\n0.0\n", encoding="ascii")
    # A friction field read on a mesh before READGRID gives it vertices, of
    # which SWAN copies none, an error; then an unstructured grid in 1-D, an
    # error that ends the run. (SWAN would read the empty field when it
    # prepares a computation, even the one at the end of the input.)
    case = generate.write_case(
        "core-mesh-early",
        [
            "PROJECT 'BCU' 'CM02'",
            f"CGRID UNSTRUCTURED {CORE_SPECTRAL}",
            "INPGRID FRICTION UNSTRUCTURED",
            "READINP FRICTION 1. 'mesh.fric' 1 0 FREE",
            "MODE STATIONARY ONEDIMENSIONAL",
            "INPGRID BOTTOM UNSTRUCTURED",
            "STOP",
        ],
        root=ROOT,
    )
    (case / "mesh.fric").write_text("0.05\n", encoding="ascii")
    # Quadruplets on two frequency meshes, which ends the run.
    core("core-quad-msc3", spectral="CIRCLE 12 0.05 0.5 2")

    # SWPREP's checks of what was read: a current and a wind whose second
    # components INPGRID VY and WY define again after READINP read them;
    # a friction field, which the ripples model ignores; and a freeboard on
    # a dam, whose transmission depends on the waves; with ERRCHK's of
    # Van der Westhuysen's whitecapping and the exact quadruplets, and of
    # SPB's default IC, which ERRCHK sets only at a deck's first computation.
    case = core(
        "core-prep-checks",
        f"INPGRID CURRENT {CORE_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        f"INPGRID VY {CORE_FIELD}",
        f"INPGRID WIND {CORE_FIELD}",
        "READINP WIND 1.0 'wind.dat' 3 0 FREE",
        f"INPGRID WY {CORE_FIELD}",
        "FRICTION RIPPLES",
        f"INPGRID FRICTION {CORE_FIELD}",
        "READINP FRICTION 1.0 'friction.dat' 3 0 FREE",
        "QUADRUPL 51",
        "TRIAD SPB",
        "OBSTACLE DAM 0.5 FREEBOARD 1.0 LINE 1250.00 -100.00 1250.00 2100.00",
    )
    field(case, "current.dat", [[0.2] * 3 for _ in range(6)])
    field(case, "wind.dat", [[5.0] * 3 for _ in range(6)])
    field(case, "friction.dat", [[0.05] * 3 for _ in range(3)])


def compute_core_tests() -> None:
    """compute-core's test output, at TEST levels the CUDA backend leaves
    to the serial mode."""
    # SORDUP at TEST level 280 at test points next to an obstacle that
    # transmits and reflects, in shallow water where waves break, and at the
    # shore, where SINTGRL cuts the energy to the depth's limit; under a
    # current that FROUDMAX caps, with SIGIMPL's solver at output level 2, one
    # iteration and an accuracy below its floor, so that it doesn't converge;
    # a water level read unformatted after a heading record; on a circle of 18
    # directions. (A TEST without points before one with points makes SWAN
    # copy them past the end of the array that the first allocated.)
    case = core(
        "core-test-sordup",
        "TEST 280,0 POINTS IJ 2 2 5 2 6 2",
        "SET FROUDMAX 0.02",
        f"INPGRID CURRENT {CORE_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        f"INPGRID WLEVEL {CORE_FIELD}",
        "READINP WLEVEL 1.0 'wlevel.bin' 3 1 UNFORMATTED",
        "NUMERIC SIGIMPL 0.5 1.E-20 1.E-20 2 1",
        "NUMERIC STOPC STATIONARY 2",
        "OBSTACLE TRANSM 0.5 REFL 0.3 LINE 1250.00 -100.00 1250.00 2100.00",
        spectral="CIRCLE 18 0.05 0.5 10",
    )
    edit(case, (CORE_BOUNDARY, CORE_BOUNDARY.replace("PAR 1.00", "PAR 2.00")))
    refused(case, "TEST level 280 (the GPU runs levels below 10)")
    field(case, "core.bot", [[8.0 - 1.5 * i + 0.2 * j for i in range(7)] for j in range(5)])
    field(case, "current.dat", [[0.4 + 0.1 * i for i in range(3)] for _ in range(3)] * 2)
    write_unformatted(
        case / "wlevel.bin",
        [b"water level", *([0.1 + 0.05 * i for i in range(3)] for _ in range(3))],
    )
    # BSBT at a test point at TEST level 280, stationary and then in time,
    # without a current, so that SOLMAT solves in directions; next to an
    # obstacle; with boundaries from files in time, every 20 minutes from 23:50,
    # which SWAN interpolates between: wave parameters, 1-D spectra of
    # spreadings in degrees, and 2-D spectra up to a frequency below the grid's
    # highest, above which RESPEC adds the spectrum's tail; and a water level
    # read for the stationary computation, which closes its file, and then
    # defined in time, which SWAN can't read then; and a friction field in time
    # from a series of two unformatted files, each a heading record and then one
    # before each time, which INAR2D reports from TEST level 30. (From TEST
    # level 80, SINTRP prints the maximum of the earlier level's spectrum, which
    # until RBFILE has read two levels of a file holds what ALLOCATE left: the
    # files start before the computations, so that RBFILE reads two levels at
    # once.)
    case = core(
        "core-test-bsbt",
        "PROP BSBT",
        f"INPGRID WLEVEL {CORE_FIELD}",
        "READINP WLEVEL 1.0 'wlevel.dat' 3 0 FREE",
        "OBSTACLE TRANSM 0.5 LINE 1250.00 -100.00 1250.00 2100.00",
        "BOUNDSPEC SIDE N CCW CONSTANT FILE 'tpar.bnd'",
        "BOUNDSPEC SIDE S CCW CONSTANT FILE 'timed.sp1' 1",
        "BOUNDSPEC SIDE E CCW CONSTANT FILE 'timed.sp2' 1",
        "TEST 280,0 POINTS IJ 2 2",
        f"INPGRID FRICTION {CORE_FIELD} NONSTATIONARY {CORE_START} 10 MIN {CORE_END}",
        "READINP FRICTION 1.0 SERIES 'friction.lst' 3 1 1 UNFORMATTED",
        mode="NONSTATIONARY",
    )
    again = f"INPGRID WLEVEL {CORE_FIELD} NONSTATIONARY {CORE_START} 10 MIN {CORE_END}"
    edit(
        case,
        (
            "\nCOMPUTE NONSTATIONARY",
            f"\nCOMPUTE STATIONARY {CORE_START}\n{again}\nCOMPUTE NONSTATIONARY",
        ),
        (f"10 MIN {CORE_END}\nSTOP", "10 MIN 20240101.002000\nSTOP"),
    )
    refused(case, "TEST level 280 (the GPU runs levels below 10)")
    field(case, "wlevel.dat", [[0.1 + 0.05 * i for i in range(3)] for _ in range(3)])
    for f in range(2):
        write_unformatted(
            case / f"friction-{f + 1}.bin",
            [
                f"friction file {f + 1}".encode("ascii"),
                *(
                    record
                    for t in (2 * f, 2 * f + 1)
                    for record in [
                        f"friction {t + 1}".encode("ascii"),
                        *([0.03 + 0.005 * t + 0.01 * i for i in range(3)] for _ in range(3)),
                    ]
                ),
            ],
        )
    (case / "friction.lst").write_text("friction-1.bin\nfriction-2.bin\n", encoding="ascii")
    times = ["20231231.235000", "20240101.001000", "20240101.003000"]
    tpar = [f"{t} {1.0 + 0.1 * k:.2f} {7.0 + 0.5 * k:.1f} 270.0 2.0" for k, t in enumerate(times)]
    (case / "tpar.bnd").write_text("\n".join(["TPAR", *tpar]) + "\n", encoding="ascii")
    degrees_1d(case / "timed.sp1", 90.0, times)
    spectrum_2d(case / "timed.sp2", "FACTOR\n1.0", 180.0, freqs=CORE_FREQS[:9], times=times)
    # The quasi-coherent model at TEST level 30, at which SWCOMP counts the
    # points of negative variance, which high waves over a bottom of strong
    # ripples give; at a test point, where the sector leaves two sweeps
    # without bins.
    case = generate.write_case(
        "core-test-qc",
        [
            "PROJECT 'BCU' 'CTQC'",
            "SET LEVEL 0.0",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            "CGRID REGULAR 0. 0. 0. 400.0 300.0 8 6 SECTOR -45. 45. 9 0.06 0.25 8",
            "INPGRID BOTTOM REGULAR 0. 0. 0. 8 6 50.0 50.0",
            "READINP BOTTOM 1.0 'qc.bot' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE WEST CONSTANT PAR 2.0 10.0 0.0 10.0",
            "OFF QUAD",
            "OFF WCAP",
            "OFF BREAK",
            "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 16 16 TRUNC 3.",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 2",
            "TEST 30,0 POINTS IJ 4 3",
            "POINTS 'P' 200.00 150.00",
            "TABLE 'P' HEAD 'P.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "COMPUTE",
            "STOP",
        ],
        root=ROOT,
    )
    refused(case, "TEST level 30 (the GPU runs levels below 10)")
    field(
        case,
        "qc.bot",
        [[5.5 + 5.0 * math.sin(0.9 * i) * math.cos(1.3 * j) for i in range(9)] for j in range(7)],
    )
    # An opposing current on a sector of 90 degrees at TEST level 50, which
    # turns the slowest waves back, so that the first frequency of the
    # sweeps that it turns them into isn't the lowest; from before CGRID at
    # TEST level 100, at which SSFILL moves the sector's direction that lies
    # on the grid's axis, and SWDIM writes the grid's extent.
    case = core(
        "core-test-blocking",
        "TEST 50",
        f"INPGRID CURRENT {CORE_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        "NUMERIC STOPC STATIONARY 3",
        spectral="SECTOR 225.0 315.0 10 0.05 0.5 10",
    )
    edit(case, ("COORDINATES CARTESIAN\n", "COORDINATES CARTESIAN\nTEST 100\n"))
    refused(case, "TEST level 50 (the GPU runs levels below 10)")
    field(case, "current.dat", [[-2.5] * 3 for _ in range(3)] + [[0.0] * 3 for _ in range(3)])


def wind_sources() -> None:
    """Wind input that no other case computes: Komen's with the drag fit at a
    wind above 50.7 m/s, linear growth, sea ice and frequencies above 1 Hz,
    then Janssen's at a wind between two spectral directions, starting from
    that computation; and the bottom's input grid given before the
    computational grid."""
    circle = f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH} {generate.MSC}"
    bottom = "INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 80 0 10.0 0.0 EXCEPTION -999.0\n"
    edit(
        transect("wind-ice"),
        (bottom, ""),
        ("CGRID REGULAR", f"{bottom}CGRID REGULAR"),
        (circle, f"CIRCLE {generate.NDIR} {generate.FLOW} 1.5 {generate.MSC}"),
        (
            "GEN3 WESTH\nOFF QUAD",
            "WIND 55.00 270.00\nGEN3 KOMEN DRAG FIT AGROW\nICE 0.5 0.3\nSICE",
        ),
        ("\nCOMPUTE\n", "\nCOMPUTE\nWIND 10.00 269.00\nGEN3 JANSSEN\nCOMPUTE\n"),
    )


def bottom_and_whitecapping() -> None:
    """Collins' friction from a field, under a current, with whitecapping
    that the current enhances, breaking of BKD without a positive breaker
    index, and triads in each of SWAN's older numbered forms; then Madsen's
    friction from the field, and the whitecapping of Battjes and Janssen."""
    case = edit(
        transect("friction-whitecapping"),
        ("GEN3 WESTH\nOFF QUAD", "GEN3 WESTH\nOFF QUAD\nWCAPPING AB 5.0E-5 1.75E-3 CURRENT 0.8"),
        ("BREAKING\n", "BREAKING BKD 1.0 -0.1 0.0\n"),
        ("FRICTION JONSWAP", "FRICTION COLLINS 0.015 0.01"),
        ("TRIAD\n", "TRIAD ITRIAD=1\nTRIAD ITRIAD=2\nTRIAD ITRIAD=3\n"),
    )
    before_compute(
        case,
        f"INPGRID CURRENT {TRANSECT_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        f"INPGRID FRIC {TRANSECT_FIELD}",
        "READINP FRIC 1.0 'fric.dat' 3 0 FREE",
    )
    edit(
        case,
        (
            "\nCOMPUTE\n",
            "\nCOMPUTE\nFRICTION MADSEN 0.05\nWCAPPING BJ 0.05 1.0\nBREAKING CONSTANT\nCOMPUTE\n",
        ),
    )
    field(case, "current.dat", [[-0.2 * i / 80.0 for i in range(81)], [0.05] * 81])
    transect_field(case, "fric.dat", lambda x: 0.01 + 0.09 * x / 800.0)


def nonstationary_checks() -> None:
    """The transect in nonstationary mode from a TPAR file whose line quotes an
    item, over a rippled bottom; a second computation that starts before the
    first ended, an error that MAXERR 2 lets it go on after, and a third that
    ends when it starts, a severe error that stops the run."""
    case = edit(
        transect("nonstationary-checks"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
        ("MODE STATIONARY", "MODE NONSTATIONARY"),
        ("CONSTANT PAR 1.1 10.0 270.0 12.0", "CONSTANT FILE 'bnd.tpar'"),
        ("FRICTION JONSWAP", "FRICTION RIPPLES 2.65 0.0002"),
        (
            "\nCOMPUTE\n",
            "\nCOMPUTE NONSTAT 20260112.000000 10 MIN 20260112.003000"
            "\nCOMPUTE NONSTAT 20260112.001000 10 MIN 20260112.010000"
            "\nCOMPUTE NONSTAT 20260112.010000 10 MIN 20260112.010000\n",
        ),
    )
    (case / "bnd.tpar").write_text(
        "TPAR\n"
        "20260112.000000 1.1 10.0 270.0 12.0\n"
        "20260112.003000 '1.1' 10.0 270.0 12.0\n"
        "20260112.010000 1.2 10.0 270.0 12.0\n",
        encoding="ascii",
    )


def block_options() -> None:
    """BLOCK output to the PRINT file, which takes a table header, without
    quantities, and of every partition's parameters."""
    before_compute(
        outer("block-options"),
        "BLOCK 'COMPGRID' HEADER '' HSIGN DEPTH",
        "BLOCK 'COMPGRID' NOHEAD 'empty.dat'",
        "BLOCK 'COMPGRID' NOHEAD 'partit.dat' PARTIT",
    )


def input_checks() -> None:
    """Input that SWAN reports errors in and stops before computing: the
    transect with run numbers of the wrong type or none, test point files
    that reuse a unit, friction it doesn't know, a field without its input
    grid, a nonstationary field read in stationary mode, a boundary of a
    kind it doesn't know, and INCLUDE files nested more than ten deep; the
    outer grid with BLOCK output at times in stationary mode, and with a
    header in a Matlab file."""
    case = edit(
        transect("input-checks"),
        ("PROJECT 'BCU' 'XSHR'", "PROJECT 'BCU' 1.5\nPROJECT 'BCU' -x\nPROJECT 'BCU',,'XSHR'"),
        ("FRICTION JONSWAP", "FRICTION BOGUS"),
    )
    before_compute(
        case,
        "TEST 1,0 POINTS IJ 40 0 PAR 'tst.par'",
        "TEST 1,0 POINTS IJ 40 0 PAR 'tst2.par'",
        "TEST 1,0 POINTS IJ 40 0 PAR 'tst2.par'",
        "READINP WLEVEL 1.0 'wlevel.dat' 3 0 FREE",
        "MODE NONSTATIONARY ONEDIMENSIONAL",
        f"INPGRID WLEVEL {TRANSECT_FIELD} NONSTAT 20260112.000000 1 HR 20260112.010000",
        "MODE STATIONARY ONEDIMENSIONAL",
        "READINP WLEVEL 1.0 'wlevel.dat' 3 0 FREE",
        "BOUNDSPEC SEGMENT IJ 0 0 0 0 BOGUS",
        "INCLUDE 'level1.inc'",
    )
    transect_field(case, "wlevel.dat", lambda x: 0.2)
    for level in range(1, 10):
        (case / f"level{level}.inc").write_text(
            f"INCLUDE 'level{level + 1}.inc'\n", encoding="ascii"
        )
    before_compute(
        outer("block-checks"),
        "BLOCK 'COMPGRID' NOHEAD 'time.dat' HSIGN OUTPUT 20260112.000000 1 HR",
        "BLOCK 'COMPGRID' HEADER 'block.mat' HSIGN",
    )


def initialisation_checks() -> None:
    """The initialisation file's options that no case takes: version 1,
    without directory separators, a time coding option SWAN doesn't know,
    which its reading and writing of times report, a test file of its own
    and the screen's output to a file; and a command, PRINT or test file
    it can't open."""
    case = edit(
        transect("swaninit-checks"),
        ("MODE STATIONARY", "MODE NONSTATIONARY"),
        (
            "\nCOMPUTE\n",
            "\nCOMPUTE NONSTAT 20260112.000000 'x' MIN 20260112.003000"
            "\nCOMPUTE NONSTAT 20260112.003000,,MIN,20260112.010000\n",
        ),
    )
    (case / "swaninit").write_text(swaninit(7, 1, test=(7, "TESTFILE"), screen=8), encoding="ascii")
    faults = {
        "missing-input": swaninit(1, command="MISSING"),
        "print-unopened": swaninit(1, output="nodir/PRINT"),
        "test-unopened": swaninit(1, test=(7, "nodir/TEST")),
    }
    for name, text in faults.items():
        (transect(f"swaninit-{name}") / "swaninit").write_text(text, encoding="ascii")


def test_output() -> None:
    """TEST output at a point of the transect, which the GPU writes in its
    serial mode only: of each wind input, of breaking and friction, at the
    levels each writes at, two iterations a computation, without quadruplets,
    an error with wind in third generation that MAXERR 2 lets the run go on
    after; of the current's solvers in frequency space, implicit then explicit,
    with the accuracy criterion; and of the command reader, up to its highest
    level, with a TEST below 10 to compute and no STOP."""
    case = edit(
        transect("test-sources"),
        ("SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"),
        ("GEN3 WESTH\nOFF QUAD", "WIND 10.00 269.00\nGEN2"),
        (
            "\nCOMPUTE\n",
            "\nNUMERIC STOPC STAT 2\nTEST 110,0 POINTS IJ 40 0\nCOMPUTE"
            "\nGEN3 KOMEN AGROW\nOFF QUAD\nTEST 80,0\nCOMPUTE"
            "\nGEN3 JANSSEN\nOFF QUAD\nTEST 50,0\nCOMPUTE"
            "\nGEN3 YAN\nOFF QUAD\nTEST 60,0\nCOMPUTE\n",
        ),
    )
    refused(case, "TEST level 110 (the GPU runs levels below 10)")
    case = before_compute(
        transect("test-currents"),
        f"INPGRID CURRENT {TRANSECT_FIELD}",
        "READINP CURRENT 1.0 'current.dat' 3 0 FREE",
        "NUMERIC ACCUR STAT 3",
        "TEST 50,0 POINTS IJ 40 0",
    )
    edit(case, ("\nCOMPUTE\n", "\nCOMPUTE\nNUMERIC SIGEXPL\nCOMPUTE\n"))
    field(case, "current.dat", [[-0.2 * i / 80.0 for i in range(81)], [0.05] * 81])
    refused(case, "TEST level 50 (the GPU runs levels below 10)")
    case = edit(
        generate.transect("test-reader", "BREAKING", root=ROOT),
        ("PROJECT 'BCU' 'XSHR'", "TEST 330,0\nPROJECT 'BCU' 'XSHR'"),
        ("BOUNDSPEC SEGMENT IJ 0 0 0 0", "BOUNDSPEC SIDE W CCW"),
        ("\nCOMPUTE\nSTOP\n", "\nTEST 0,0\nCOMPUTE\nTEST 10,0\n"),
    )
    refused(case, "the ERRPTS file of TEST")


def curvilinear_side() -> None:
    """The curvilinear grid mirrored, whose meshes turn the other way, and
    its seaward side named, an error on a curvilinear grid, after which
    SWAN takes the side's normals the other way round, and stops."""
    case = curvilinear("curvilinear-mirrored", mirrored=True)
    edit(case, (f"BOUNDSPEC SEGMENT IJ 0 0 {MX} 0", "BOUNDSPEC SIDE SE CCW"))


def mesh_checks() -> None:
    """The mesh of the unstructured corpus's ADCIRC case, read at TEST level
    50, at which SWAN lists the boundary vertices of the side BOUNDSPEC
    names, with a bottom to read, which SWAN takes from fort.14 instead; no
    COMPUTE."""
    case = generate.write_case(
        "adcirc-checks",
        [
            "TEST 50,0",
            "PROJ 'adcirc-checks' 'A'",
            "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24",
            "READGRID UNSTRUCTURED ADCIRC",
            f"INPGRID BOTTOM REGULAR 0. 0. 0. {unstructured.NX} {unstructured.NY} "
            f"{unstructured.SPACING} {unstructured.SPACING}",
            "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE",
            *unstructured.WAVES.splitlines(),
            "STOP",
        ],
        root=ROOT,
    )
    (case / "fort.14").write_text(
        unstructured.adcirc_text(unstructured.plain(22), unstructured.sloping), encoding="ascii"
    )
    # READINP opens its file before it finds that fort.14 holds the depths.
    field(case, "mesh.bot", [[10.0] * (unstructured.NX + 1)] * (unstructured.NY + 1))


def nan_sources() -> None:
    """Madsen's friction at a roughness so small that SWAN's ratio of the
    orbital excursion to it overflows, so that its iteration for the
    friction factor never converges and the spectra become NaN, with the
    whitecapping of Battjes and Janssen, which then finds no coefficient
    and reports itself inactive; at TEST level 10, which the GPU runs in its
    serial mode only."""
    case = edit(
        transect("nan-sources"),
        ("FRICTION JONSWAP", "FRICTION MADSEN 1.0E-40\nWCAPPING KBJ"),
        ("\nCOMPUTE\n", "\nNUMERIC STOPC STAT 2\nTEST 10,0\nCOMPUTE\n"),
    )
    refused(case, "TEST level 10 (the GPU runs levels below 10)")


def slice_a_closure() -> None:
    """Slice A's paths that no other case runs, for its closure: wind input,
    friction, whitecapping, breaking and triads, nonstationary input,
    output, the checks of input and initialisation, and TEST output."""
    wind_sources()
    bottom_and_whitecapping()
    nonstationary_checks()
    block_options()
    curvilinear_side()
    mesh_checks()
    nan_sources()
    input_checks()
    initialisation_checks()
    test_output()


# A small square grid for the grid and boundary rows' decks: 8 by 6 meshes of
# 250 m, 10 m deep, deepening seaward to the west.
SQUARE = "REGULAR 0.00 0.00 0.0000 2000.0 1500.0 8 6"
SQUARE_FIELD = "REGULAR 0.00 0.00 0.0000 8 6 250.0 250.0"
SQUARE_SPECTRAL = f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH} {generate.MSC}"


def square_depth(i: int, j: int) -> float:
    return 12.0 - 0.25 * i


def square(
    name: str, run: str, maxerr: int, commands: Sequence[str], holes: Sequence[tuple[int, int]] = ()
) -> Path:
    """The square grid with commands after its bottom, but for the points
    (i, j) in holes, dry with the bottom's exception value."""
    case = generate.write_case(
        name,
        [
            f"PROJECT 'BCU' '{run}'",
            f"SET LEVEL 0.500 MAXERR {maxerr} NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID {SQUARE} {SQUARE_SPECTRAL}",
            f"INPGRID BOTTOM {SQUARE_FIELD} EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'square.bot' 3 0 FREE",
            *commands,
        ],
        root=ROOT,
    )
    rows = [
        [generate.EXCEPTION if (i, j) in holes else square_depth(i, j) for i in range(9)]
        for j in range(7)
    ]
    generate.write_bottom(case / "square.bot", rows)
    return case


SQUARE_RUN = [
    "GEN3 WESTH",
    "OFF QUAD",
    "BREAKING",
    "FRICTION JONSWAP",
    "POINTS 'SP' 250.00 750.00 &\n1750.00 750.00 &\n1000.00 1250.00",
    "TABLE 'SP' NOHEAD 'SP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
    "COMPUTE",
    "STOP",
]


def write_node(path: Path, vertices: Sequence[tuple[float, float, int]]) -> None:
    """A Triangle .node file of the vertices (x, y, boundary marker)."""
    lines = [f"{len(vertices)} 2 0 1"]
    lines += [f"{k} {x:.2f} {y:.2f} {mark}" for k, (x, y, mark) in enumerate(vertices, start=1)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_nest(path: Path, locations: Sequence[tuple[float, float]]) -> None:
    """A stationary nest file of variance densities on generate's spectral
    grid: the same swell from the west at each location."""
    energy = generate.jonswap(1.0, 8.0, 270.0, 20.0)
    factor = max(max(row) for row in energy) / 99999.0
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data produced by BarraCUDA options corpus",
        "LOCATIONS                               locations in x-y-space",
        f"{len(locations):6d}                                  number of locations",
        *(f"{x:15.3f} {y:15.3f}" for x, y in locations),
        "AFREQ                                   absolute frequencies in Hz",
        f"{len(generate.FREQS):6d}                                  number of frequencies",
        *(f"{value:12.6f}" for value in generate.FREQS),
        "NDIR                                    spectral nautical directions in degr",
        f"{len(generate.INPUT_DIRS):6d}                                  number of directions",
        *(f"{value:12.4f}" for value in generate.INPUT_DIRS),
        "QUANT",
        "     1                                  number of quantities in table",
        "VaDens                                  variance densities in m2/Hz/degr",
        "m2/Hz/degr                              unit",
        "   -0.9900E+02                          exception value",
    ]
    for _ in locations:
        lines.extend(["FACTOR", f"{factor:16.8E}"])
        lines.extend(" ".join(f"{round(value / factor):6d}" for value in row) for row in energy)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


# A 3 by 3 nest mesh inside the square, all but its centre on its boundary.
NEST_VERTICES = [
    (500.0 + 500.0 * i, 400.0 + 350.0 * j, 0 if (i, j) == (1, 1) else 1)
    for j in range(3)
    for i in range(3)
]


def grid_and_boundary_closure() -> None:
    """Slice A's grid and boundary rows' lines that no other case runs."""
    # BOUNPT's neighbours: one-point segments in coordinates at the north
    # side, beside a dry island on each of its sides, and at a point with no
    # dry neighbour, an error; and the first spreading too narrow for the
    # directions, in a VARIABLE segment. A segment on the island alone, which
    # finds no boundary points, is left out: SWBOUN then deallocates a pointer
    # it last set in an earlier command.
    island = [(4, 2), (5, 2), (4, 3), (5, 3)]
    points = [(2, 6), (6, 2), (3, 3), (4, 1), (5, 4), (2, 2)]
    square(
        "boundary-points",
        "BPNT",
        2,
        [
            "BOUND SHAPE JONSWAP 3.3 PEAK DSPR POWER",
            "BOUNDSPEC SEGMENT IJ 0 0 0 6 VARIABLE PAR 0.0 1.0 8.0 270.0 100.0 "
            "1500.0 1.0 8.0 270.0 100.0",
            *(
                f"BOUNDSPEC SEGMENT XY {250.0 * i:.2f} {250.0 * j:.2f} CONSTANT PAR 1.0 8.0 270.0 20.0"
                for i, j in points
            ),
            *SQUARE_RUN,
        ],
        holes=island,
    )
    # Commands out of order, with SET MAXERR 3: COORDINATES with an unknown
    # keyword, a nest grid that is the first set of output points (before any
    # input grid, which is one too), a field read before CGRID, and two nest
    # boundaries, the second with an unknown keyword.
    case = generate.write_case(
        "reader-order",
        [
            "PROJECT 'BCU' 'ORDR'",
            "SET LEVEL 0.500 MAXERR 3 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES BOGUS",
            "NGRID 'NEST' UNSTRUCTURED TRIANGLE 'nest'",
            "INPGRID WIND REGULAR 0.00 0.00 0.0000 1 1 2000.0 1500.0",
            "READINP WIND 1.0 'wind.dat' 3 0 FREE",
            f"CGRID {SQUARE} {SQUARE_SPECTRAL}",
            f"INPGRID BOTTOM {SQUARE_FIELD} EXCEPTION {generate.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'square.bot' 3 0 FREE",
            "BOUNDNEST1 NEST 'west.nst' OPEN",
            "BOUNDNEST1 NEST 'west2.nst' BOGUS",
            "NESTOUT 'NEST' 'NEST.nst'",
            *SQUARE_RUN,
        ],
        root=ROOT,
    )
    generate.write_bottom(
        case / "square.bot", [[square_depth(i, j) for i in range(9)] for j in range(7)]
    )
    generate.write_bottom(case / "wind.dat", [[8.0, 8.5], [8.0, 8.5], [2.0, 2.0], [2.5, 2.5]])
    write_node(case / "nest.node", NEST_VERTICES)
    # The west side's boundary, from two nest files of its points: SWAN
    # keeps each open, so they can't be one.
    for name in ("west.nst", "west2.nst"):
        write_nest(case / name, [(0.0, 250.0 * j) for j in range(7)])
    # READGRID COORDINATES on an unstructured grid, before its mesh: an error
    # that names the coordinates too. The mesh never comes, as SWAN then
    # skips setting it up. The deck has no STOP: without a COMPUTE before it,
    # SWAN would go on to SwanVertlist, which writes out of bounds without a
    # mesh. The end of the input stops the run first.
    case = generate.write_case(
        "readgrid-coordinates-mesh",
        [
            "PROJECT 'BCU' 'RCUN'",
            "SET LEVEL 0.500 MAXERR 3 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID UNSTRUCTURED {SQUARE_SPECTRAL}",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
        ],
        root=ROOT,
    )
    generate.write_bottom(case / "grid.crd", [[0.0, 250.0], [0.0, 250.0]])


def main() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    transect("setup", "SETUP")
    environment()
    spherical("spherical", "SPHERICAL CCM")
    spherical("spherical-qc", "SPHERICAL QC")
    curvilinear("curvilinear")
    # Two dry points at the landward corner.
    curvilinear("curvilinear-exception", holes=[(0, 0), (1, 0)])
    boundaries()
    numerics()
    commands()
    outputs()
    inputs()
    settings()
    errors()
    time_options()
    dia_sectors()
    unrun_paths()
    compute_core()
    compute_core_errors()
    compute_core_tests()
    slice_a_closure()
    grid_and_boundary_closure()


if __name__ == "__main__":
    main()
