# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate slice G's corpus in tests/corpus/outputs/: the outputs and nesting.

Each case is a 2-D basin of 15 by 10 cells of 200 m, with a JONSWAP sea
entering from the west boundary, a uniform wind and a beach in the east, so
that the wind sea and the swell part at the shallow points. Between them the
cases turn on every output request, quantity option and output format of
SWAN 41.51 that no other corpus case runs: the output options, QUANTITY's
settings and aliases, FRAME, CURVE, RAY and ISOLINE, BLOCK to VTK and raw
files, TABLE's and SPECOUT's forms, the partitions, the test points and test
levels, the outputs of ADDDIS, the commands SWAN no longer maintains, and
nesting in WAM and WAVEWATCH III output. The nesting cases run nonstationary
from a stationary start, and read files written here with a spectrum on the
basin's outline. The outputs of ADDDIS also come with the physics corpus's
sources, on spherical coordinates, and with the environment corpus's options,
in copies of its cases (environment.py writes those first). The rest reach
the output and nesting code that the others leave: input errors, which stop
SWAN before or during its computation, values that take its rarer branches,
and the test levels at which it writes its steps, on small grids.

A case the CUDA backend refuses holds `cuda-refuses`, with the reason
backend::cuda::unsupported() or sweep_output() gives.

Run from the repository root:

    python3 tests/corpus/outputs.py
"""

from __future__ import annotations

import math
import re
import shutil
import struct
from collections.abc import Callable, Sequence
from pathlib import Path

import curvilinear
import generate
import unstructured as meshes

ROOT = Path(__file__).resolve().parent / "outputs"

MX, MY, DX = 15, 10, 200.0
POINTS = [(600.0, 1000.0), (1600.0, 1000.0), (2400.0, 800.0), (2800.0, 1200.0)]
BASIN = f"REGULAR 0. 0. 0. {MX} {MY} {DX:.1f} {DX:.1f}"

# The reason backend::cuda::sweep_output() gives for a TEST level from 10.
TEST_LEVEL = "TEST level {} (the GPU runs levels below 10)"
# TEST from level 30 opens ERRPTS, which a later TEST 1 leaves open.
ERRPTS = "the ERRPTS file of TEST"

# A stationary start, then an hour of S&L, whose 30-minute steps take the
# Courant number over 10.
SL_COMPUTE = (
    "COMPUTE STATIONARY 20240101.000000",
    "COMPUTE NONSTATIONARY 20240101.000000 30 MIN 20240101.010000",
)

# The basin's physics, unless a case gives its own.
PHYSICS = ("GEN3 WESTH", "BREAKING", "FRICTION JONSWAP", "TRIAD")

# Every output that ADDDIS makes.
ADDDIS_OUTPUT = [
    "DISSIP",
    "LEAK",
    "DISBOT",
    "DISSURF",
    "DISWCAP",
    "DISVEG",
    "DISTURB",
    "DISMUD",
    "DISICE",
    "DISSWELL",
    "GENWIND",
    "GENERAT",
    "REDQUAD",
    "REDTRIAD",
    "REDBRAG",
    "REDC",
    "REDIST",
    "PROPXY",
    "PROPTHETA",
    "PROPSIGMA",
    "PROPAGAT",
    "RADSTR",
]
PARTITIONS = "PTHSIGN PTRTP PTWLEN PTDIR PTDSPR PTWFRAC PTSTEEPNESS NPART"
# What SRAWPT reads of a raw BLOCK's quantities, which must all be requested:
# SWAN computes only those, and SRAWPT reads the others' columns anyway.
# PARTITION requests the number of partitions with every partition's
# quantities: a BLOCK drops NPART on its own (SWREOQ).
RAW = "XP YP DEPTH VEL HSIGN RTP DIR DSPR WLEN WIND PARTITION"

# The lengths of a degree of SWAN's sphere, and the basin's place on it for
# the nesting files in Cartesian coordinates.
LENDEG = 2.0e7 / 180.0
LON0, LAT0 = 3.0, 50.0
MESH_DEGREES = 0.01


def depth(x: float, y: float) -> float:
    """Depth in metres: a beach from 18 m at the west boundary to 0.6 m in the east, with a bar."""
    across = x / (MX * DX)
    along = y / (MY * DX)
    bar = 1.2 * math.exp(-(((across - 0.7) / 0.08) ** 2))
    return 18.0 - 17.0 * across**0.8 - bar + 0.8 * math.sin(math.pi * along)


def write_case(name: str, commands: list[str]) -> Path:
    case = ROOT / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "INPUT").write_text("\n".join([*commands, ""]), encoding="ascii")
    return case


def basin(
    name: str,
    requests: Sequence[str],
    *,
    head: Sequence[str] = (),
    boundary: Sequence[str] = ("BOUNDSPEC SIDE WEST CONSTANT PAR 1.2 7.0 10.0 25.0",),
    compute: Sequence[str] = ("COMPUTE",),
    spherical: bool = False,
    refuses: str = "",
    physics: Sequence[str] | None = None,
    level: float = 0.0,
    repeating: bool = False,
    grid: Sequence[str] = (),
    spectrum: str = "CIRCLE 24 0.05 1.0 23",
    bottom: Callable[[float, float], float] = depth,
    exception: str = "",
    wind: Sequence[str] = ("WIND 14.0 25.0",),
    numeric: str = "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
) -> Path:
    """The basin with the output requests and commands requests, the commands
    head after SET and grid after CGRID, and boundary, compute, spherical
    coordinates, physics and water level as given, repeating in x if
    repeating. The basin's own physics turn refraction off on spherical
    coordinates. bottom gives the depth at (x, y) in metres, and exception
    the bottom's exception value."""
    origin = f"{LON0} {LAT0}" if spherical else "0. 0."
    # In degrees, the meshes are a hundredth of a degree, the precision of a
    # formatted WAVEWATCH III file's locations.
    mesh = MESH_DEGREES if spherical else DX
    cgrid = f"REGULAR {origin} 0. {MX * mesh:.2f} {MY * mesh:.2f} {MX} {MY}"
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{name[:4].upper()}'",
            f"SET LEVEL {level}",
            *head,
            f"MODE {'NONSTATIONARY' if len(compute) > 1 else 'STATIONARY'} TWODIMENSIONAL",
            f"COORDINATES {'SPHERICAL' if spherical else 'CARTESIAN'}"
            + (" REPEATING" if repeating else ""),
            f"CGRID {cgrid} {spectrum}",
            *grid,
            f"INPGRID BOTTOM REGULAR {origin} 0. {MX} {MY} {mesh} {mesh}"
            + (f" EXCEPTION {exception}" if exception else ""),
            "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
            *wind,
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            *boundary,
            *(
                physics
                if physics is not None
                else [*PHYSICS, *(["OFF REFRAC"] if spherical else [])]
            ),
            numeric,
            *requests,
            *compute,
            "STOP",
        ],
    )
    generate.write_bottom(
        case / "basin.bot",
        [[bottom(DX * i, DX * j) for i in range(MX + 1)] for j in range(MY + 1)],
    )
    refusal = case / "cuda-refuses"
    if refuses:
        refusal.write_text(f"{refuses}\n", encoding="ascii")
    return case


def listed(words: Sequence[str]) -> str:
    """Words on lines of up to six, continued, as SWAN reads only so much of
    one line."""
    return " &\n".join(" ".join(words[i : i + 6]) for i in range(0, len(words), 6))


def points(spherical: bool = False) -> str:
    """The output points P, at the same grid points in degrees if spherical."""
    if spherical:
        return "POINTS 'P' " + generate.coordinates(
            [(LON0 + x / DX * MESH_DEGREES, LAT0 + y / DX * MESH_DEGREES) for x, y in POINTS]
        )
    return f"POINTS 'P' {generate.coordinates(POINTS)}"


def requests() -> None:
    """The output requests and their options, in one stationary run."""
    basin(
        "requests",
        [
            "OUTPUT OPTIONS '%' TABLE 12 BLOCK 6 40 SPEC 6 40",
            "QUANTITY HSIGN 'Hsig' 'Significant wave height' 0. 50. -9.",
            "QUANTITY TM01 FMIN=0.08 FMAX=0.4",
            "QUANTITY PER POWER=2.",
            "QUANTITY WLEN POWER=0.5",
            "QUANTITY HSWELL FSWELL=0.12",
            "QUANTITY TRANSP PROBLEMCOORD",
            "QUANTITY FORCE FRAME",
            # All ten partitions, which a raw BLOCK reads.
            "QUANTITY PTHSIGN PTRTP NOSWLL=9",
            points(),
            "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 PER WLEN HSWELL TRANSP",
            "TABLE 'P' INDEXED 'P.tbi' HSIGN DIR",
            "TABLE 'P' SWAN 'P.tbs' HSIGN TM01 DIR",
            "TABLE 'P' STAB 'P.tbt' HSIGN RTP",
            "TABLE 'P' HEAD 'P-part.tbl' PTHSIGN UNIT PTRTP PTDIR HSIGN UNIT",
            "SPEC 'P' SPEC1D REL 'P-rel.sp1'",
            "SPEC 'P' SPEC2D ABS L 'P-abs.sp2'",
            "SPEC 'P' SPEC1D REL L 'P-rel-l.sp1'",
            "FRAME 'F' 200. 200. 0. 2600. 1600. 26 16",
            "BLOCK 'F' NOHEAD 'F.dat' LAY 3 HSIGN PPER RPER DTM FWID",
            "BLOCK 'F' NOHEAD 'F.vtk' HSIGN DIR TRANSP",
            "BLOCK 'COMPGRID' NOHEAD 'grid.vtk' HSIGN TM01 DEPTH FORCE",
            f"BLOCK 'COMPGRID' NOHEAD 'partitions.dat' {listed(PARTITIONS.split())}",
            f"BLOCK 'COMPGRID' NOHEAD 'partitions.raw' {listed(RAW.split())}",
            "CURVE 'C' 100. 1100. 14 2900. 1100.",
            "TABLE 'C' HEAD 'C.tbl' HSIGN TM01 DIR FORCE",
            "RAY 'R' 2900. 100. 100. 100. 9 2900. 1900. 100. 1900.",
            "ISOLINE 'I' 'R' BOTTOM 4.",
            "TABLE 'I' HEAD 'I.tbl' HSIGN DEPTH",
        ],
    )


def obsolete() -> None:
    """The commands and options SWAN no longer maintains, which it reports
    and then ignores, so the run goes on with MAXERR 3."""
    basin(
        "obsolete",
        [
            "SITES",
            "LINE",
            "PLOT",
            "OUTPUT OPTIONS '!' QUANTITY",
            points(),
            "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR",
            "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LONG HSIGN",
        ],
        head=["SET MAXERR 3"],
    )


def test_output() -> None:
    """The test points, located in coordinates and in grid indices, with
    their source terms written to each file, the test levels of the input,
    computation and output, TEST's level 30 with its ERRPTS file and its
    trace, SIGIMPL's solver output, and S&L's warning of a Courant number
    over 10 among a test point's writes."""
    files = "PAR 'tst.par' S1D 'tst.s1d' S2D 'tst.s2d'"
    basin(
        "test-points-xy",
        [f"TEST 1,0 POINTS XY {generate.coordinates(POINTS[1:])} {files}", points()]
        + ["TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
    )
    basin(
        "test-points-ij",
        [f"TEST 1,0 POINTS IJ 3 5 12 8 14 2 {files}", points()]
        + ["TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
    )
    basin(
        "test-levels",
        ["INTES 30", "OUTES 30", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
    )
    basin(
        "cote",
        ["COTE 10", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
        refuses=TEST_LEVEL.format(10),
    )
    basin(
        "test-errpts",
        ["TEST 30,0", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
        refuses=TEST_LEVEL.format(30),
    )
    basin(
        "trace",
        ["TEST 1,10", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
        refuses="TRACE",
    )
    # TRACE with obstacles that reflect and pass infragravity waves (FIG), on
    # which the sweep calls TCROSS, DEGCNV and GAMMAF, as host code does too:
    # their traces stop once the counts of all their calls reach TRACE's.
    basin(
        "trace-obstacles",
        [
            "OBSTACLE TRANSM 0.3 REFL 0.5 LINE 1500.0 300.0 1500.0 1700.0",
            "OBSTACLE FIG 0.01 1.5 8.0 270.0 2.0 0.015 1.5 LINE 2300.0 300.0 2300.0 1700.0",
            "TEST 1,10",
            points(),
            "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR",
        ],
        refuses="TRACE",
    )
    # S&L warns at the first point of the first nonstationary sweep, ahead of
    # the writes at the test point that the sweep reaches last.
    basin(
        "sl-courant-test",
        ["TEST 30,0 POINTS IJ 1 1 13 8", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"],
        compute=SL_COMPUTE,
        refuses=TEST_LEVEL.format(30),
    )
    # SIGIMPL's solver writes at its output level OUTP, where it solves for
    # the frequency shift of a current.
    case = basin(
        "sigimpl-output",
        [
            f"INPGRID CURRENT {BASIN}",
            "READINP CURRENT 1.0 'basin.cur' 3 0 FREE",
            "NUMERIC SIGIMPL OUTP=3",
            points(),
            "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR",
        ],
        refuses="the output of SIGIMPL's solver (OUTP above 0)",
    )
    # READINP reads every x component, then every y component.
    along = [[0.4 + 0.2 * math.sin(math.pi * i / MX) for i in range(MX + 1)] for _ in range(MY + 1)]
    across = [[0.1] * (MX + 1) for _ in range(MY + 1)]
    generate.write_bottom(case / "basin.cur", along + across)


def split_sweep() -> None:
    """Test points below TEST level 10, and dams of d'Angremond and Van der
    Meer, which the CUDA backend runs in its split sweep: the points that
    write during the sweep, test points from level 5 or beside an obstacle
    and every point beside such a dam, after the rest of their diagonal, one
    at a time, with the host putting their writes back in SWAN's order. The
    serial mode runs these cases too (tests/gpu/conformance_test.cpp). The
    test points write their source terms to every file, and the stationary
    runs start with SWCOMP's GEN2 first guess."""
    files = "PAR 'tst.par' S1D 'tst.s1d' S2D 'tst.s2d'"
    table = [points(), "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR"]
    # In the first sweep, the device runs test point 1 2 on the diagonal
    # before that of 3 1 and 2 2, although SWAN reaches 3 1 first.
    basin("split-order", [f"TEST 5,0 POINTS IJ 3 1 2 2 1 2 {files}", *table])
    # The water level dries the beach's last column, which SWAN reaches
    # just before test point 14 5 in the sweeps to the west. LTA's triads
    # write too.
    basin(
        "split-dry",
        [f"TEST 5,0 POINTS IJ 14 5 6 5 {files}", *table],
        physics=("GEN3 WESTH", "BREAKING", "FRICTION JONSWAP", "TRIAD LTA"),
        level=-2.0,
    )
    # RETSTP keeps a test point given twice, and SWOMPU fills the planes of
    # the second.
    basin("split-duplicates", [f"TEST 5,0 POINTS IJ 5 5 5 5 9 3 {files}", *table])
    # Beside a freeboard and a dam, SWTRCF writes at test points at any level.
    basin(
        "split-obstacles",
        [
            "OBSTACLE TRANSM 0.5 FREEBOARD 0.3 1.2 0.9 LINE 1500.0 300.0 1500.0 1700.0",
            "OBSTACLE DAM 0.5 LINE 2300.0 300.0 2300.0 1700.0",
            f"TEST 1,0 POINTS IJ 8 5 7 3 12 6 11 4 {files}",
            *table,
        ],
    )
    # S&L warns at the first point of the first nonstationary sweep, which
    # writes nothing, ahead of the test points' writes.
    basin(
        "split-sl-courant",
        [f"TEST 5,0 POINTS IJ 4 3 13 8 {files}", *table],
        compute=SL_COMPUTE,
    )
    # Beside a dam of d'Angremond and Van der Meer, SWTRCF writes the
    # transmission at every point, at any level, twice in the GEN2 first
    # guess. The first dam lies across the diagonals of the sweeps to
    # positive x and y, the second across the others', so that some
    # diagonals hold several such points. Their crests, one submerged and
    # one not, and their widths take d'Angremond's formulae in turn.
    dams = (
        "OBSTACLE DAM DANGREMOND -0.5 30.0 3.0 LINE 510.0 290.0 1310.0 1090.0",
        "OBSTACLE DAM DANGREMOND 0.2 25.0 10.0 LINE 1690.0 1730.0 2490.0 930.0",
    )
    basin("split-dangremond", [*dams, *table])
    # A dam beside test points at TEST 5, with a breakwater whose points
    # write nothing.
    basin(
        "split-dangremond-test",
        [
            "OBSTACLE DAM DANGREMOND -0.4 30.0 2.0 LINE 1500.0 500.0 1500.0 1500.0",
            "OBSTACLE TRANSM 0.3 REFL 0.4 LINE 2300.0 300.0 2300.0 900.0",
            f"TEST 5,0 POINTS IJ 8 5 3 8 {files}",
            *table,
        ],
    )
    # S&L warns at a point that writes nothing, ahead of the dam's writes.
    basin("split-dangremond-sl", [dams[0], *table], compute=SL_COMPUTE)
    # On a grid that repeats in x, a dam across every column: at either end
    # of the grid, a point's upwind neighbour in x lies across the seam.
    basin(
        "split-dangremond-repeating",
        ["OBSTACLE DAM DANGREMOND -0.5 30.0 3.0 LINE -10.0 1110.0 3010.0 1110.0", *table],
        boundary=("BOUNDSPEC SIDE SOUTH CONSTANT PAR 1.2 7.0 80.0 25.0",),
        repeating=True,
    )
    # A dam that reflects too, so much that transmission and reflection
    # together exceed one: SWTRCF's severe error and its line to PRTEST come
    # from the dam's points, among their transmission lines.
    basin(
        "split-dangremond-reflect",
        [
            "OBSTACLE DAM DANGREMOND -0.5 30.0 3.0 REFL 0.9 LINE 510.0 290.0 1310.0 1090.0",
            *table,
        ],
    )
    # Diffraction, set-up and De Wit's biphase, whose steps between the
    # sweeps, DIFPAR, SETUPP and SWBIPM, the CUDA backend runs on the arrays
    # that the split sweep and the serial mode keep on the host between the
    # sweeps.
    basin(
        "split-host-steps",
        [f"TEST 5,0 POINTS IJ 8 5 3 8 {files}", *table],
        physics=(
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD DCTA BIPHASE DEWIT 2.0",
            "DIFFRACTION 1 0.2 5 1",
            "SETUP",
        ),
    )
    # The multiple DIA, after whose sweeps the CUDA backend gives the host the
    # state that its loop over the lambdas leaves, however it runs them, and
    # the next sweeps start from it.
    basin(
        "split-mdia",
        [f"TEST 5,0 POINTS IJ 8 5 3 8 {files}", *table],
        physics=(
            "GEN3 WESTH",
            "QUADRUPL 4",
            "MDIA LAMBDA 0.22 0.32 CNL4 3.0E7 2.0E7",
            "BREAKING",
            "FRICTION",
        ),
    )


# The physics corpus's options with the outputs of ADDDIS, which the CUDA
# backend runs in its diagnostic image: the wind input, whitecapping, swell
# dissipation and drag of every third-generation model, the triads and the
# quadruplets, frequency-dependent breaking, and the biphases of Saprykina,
# which BREAKING ASYM without triads and TRIAD FTIM BIPHASE SAPRYKINA choose,
# and De Wit. Fan's drag and BREAKING ASYM come without the flux limiter,
# which the diagnostic image refuses in the physics corpus's case of them.
ADDDIS_PHYSICS = {
    "adddis-st6-ecmwf-rogers": (
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 UP ECMWF VECTAU TRUE10",
        "SSWELL ROGERS 1.2 0.007",
        "BREAKING",
        "FRICTION JONSWAP",
    ),
    "adddis-st6-fan-zieger": (
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 DOWN FAN SCATAU TRUE10",
        "SSWELL ZIEGER",
        "NEGATINP 0.4",
        "BREAKING",
        "FRICTION JONSWAP",
    ),
    "adddis-st6-hwang-ardhuin": (
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 UP HWANG VECTAU U10P 32.0 DEBIAS 1.1",
        "SSWELL ARDHUIN",
        "BREAKING VARIABLE",
        "FRICTION JONSWAP VARIABLE",
        "TRIAD DCTA BIPHASE ELDEBERKY",
        "LIMITER 10.0 1.0",
    ),
    "adddis-babanin": (
        "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 DOWN VECTAU TRUE10",
        "BREAKING",
        "FRICTION",
    ),
    "adddis-komen-lta": (
        "GEN3 KOMEN DRAG WU",
        "QUADRUPL 1",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION COLLINS 0.015",
        "TRIAD LTA 1.0 -1. 60. TRANSFER FG",
    ),
    "adddis-janssen-spb": (
        "GEN3 JANSSEN DRAG FIT",
        "QUADRUPL 3",
        "BREAKING RUESSINK",
        "FRICTION MADSEN 0.05",
        "TRIAD SPB TRANSFER MS",
    ),
    "adddis-yan-agrow": (
        "GROWTH G3 YAN AGROW 0.0015",
        "WCAPPING AB 5.0E-5 1.75E-3 CURRENT 0.8",
        "BREAKING",
        "FRICTION JONSWAP",
    ),
    "adddis-yan-ftim": (
        "GEN3 YAN DRAG SWELL",
        "WCAPPING LHIG",
        "QUADRUPL 8",
        "BREAKING TG",
        "FRICTION RIPPLES",
        "TRIAD FTIM TRANSFER BR",
    ),
    "adddis-dcta-noncollinear": ("GEN3 WESTH", "BREAKING", "FRICTION", "TRIAD DCTA NONCOLLINEAR"),
    "adddis-lta-eldeberky": (
        "GEN3 WESTH",
        "BREAKING",
        "FRICTION",
        "TRIAD ITRIAD=11 TRANSFER QUADRATIC",
    ),
    "adddis-freqdep": (
        "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW",
        "BREAKING CONSTANT 1.0 0.73 FREQDEP 2.0",
        "FRICTION JONSWAP",
    ),
    "adddis-breaking-asym": (
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 DOWN FAN SCATAU TRUE10",
        "SSWELL ZIEGER",
        "BREAKING ASYM",
        "FRICTION JONSWAP",
    ),
    "adddis-ftim-saprykina": (
        "GEN3 YAN DRAG SWELL",
        "WCAPPING LHIG",
        "QUADRUPL 8",
        "BREAKING TG",
        "FRICTION RIPPLES",
        "TRIAD FTIM BIPHASE SAPRYKINA TRANSFER BR",
    ),
    "adddis-dcta-dewit": ("GEN3 KOMEN", "BREAKING", "FRICTION", "TRIAD DCTA BIPHASE DEWIT 2.0"),
    "adddis-mdia": (
        "GEN3 WESTH",
        "QUADRUPL 4",
        "MDIA LAMBDA 0.22 0.32 CNL4 3.0E7 2.0E7",
        "BREAKING",
        "FRICTION",
    ),
}


def adddis() -> None:
    """The outputs of ADDDIS, every one, and one alone, whose budget the
    others' share when they are not requested; and with the physics
    corpus's options and with refraction on spherical coordinates."""
    basin(
        "adddis",
        [points(), f"TABLE 'P' HEAD 'P.tbl' {listed(ADDDIS_OUTPUT)}"]
        + [f"BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 {listed(ADDDIS_OUTPUT[:11])}"],
    )
    basin(
        "adddis-dissip",
        [points(), "TABLE 'P' HEAD 'P.tbl' HSIGN DISSIP"],
    )
    for name, physics in ADDDIS_PHYSICS.items():
        basin(name, [points(), f"TABLE 'P' HEAD 'P.tbl' {listed(ADDDIS_OUTPUT)}"], physics=physics)
    # Refraction on spherical coordinates (DSPHER), which the basin's own
    # physics turn off there.
    basin(
        "adddis-spherical",
        [points(spherical=True), f"TABLE 'P' HEAD 'P.tbl' {listed(ADDDIS_OUTPUT)}"],
        spherical=True,
        physics=PHYSICS,
    )


# The environment corpus's cases that run its options with the outputs of
# ADDDIS: Bragg scattering of each kind, obstacles that reflect, transmit by
# frequency and direction, and pass infragravity waves (FIG), vegetation in
# layers, mud with sea ice and turbulence, SIGEXPL, diffraction with a
# current, and set-up that wets and dries.
ENVIRONMENT = [
    "bragg-computed",
    "bragg-file",
    "bragg-full-circle",
    "current-sigexpl",
    "diffraction-current",
    "mud-ice-turbulence",
    "obstacle-fig",
    "obstacle-rfd",
    "obstacle-trans2d",
    "setup-wetdry",
    "vegetation-layers",
]


def adddis_environment() -> None:
    """Each of those cases as the environment corpus has it, with a table of
    every output of ADDDIS at its output points. Run environment.py first."""
    for name in ENVIRONMENT:
        case = ROOT / f"adddis-{name}"
        shutil.rmtree(case, ignore_errors=True)
        shutil.copytree(ROOT.parent / "environment" / name, case)
        lines = (case / "INPUT").read_text(encoding="ascii").splitlines()
        found = (re.match(r"POINTS '([^']*)'", line) for line in lines)
        points = next(match.group(1) for match in found if match)
        at = next(i for i, line in enumerate(lines) if line.startswith("COMPUTE"))
        lines.insert(at, f"TABLE '{points}' NOHEAD 'adddis.tbl' {listed(ADDDIS_OUTPUT)}")
        (case / "INPUT").write_text("\n".join([*lines, ""]), encoding="ascii")


# The nesting runs: a stationary start, then three steps, nested in a file
# with a spectrum at each of eight locations on the basin's outline.
OUTLINE = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def outline_xy() -> list[tuple[float, float]]:
    return [(i * MX * DX / 2.0, j * MY * DX / 2.0) for i, j in OUTLINE]


def to_lonlat(x: float, y: float) -> tuple[float, float]:
    return LON0 + x / (LENDEG * math.cos(math.radians(LAT0))), LAT0 + y / LENDEG


def nonstationary(start: str, step: str, end: str) -> list[str]:
    return [
        "PROP BSBT",
        f"COMPUTE STATIONARY {start}",
        f"COMPUTE NONSTATIONARY {start} {step} {end}",
    ]


def nest_requests(start: str, spherical: bool = False) -> list[str]:
    return [
        points(spherical),
        "TABLE 'P' HEAD 'P.tbl' TIME HSIGN TPS DIR DSPR",
        f"SPEC 'P' SPEC1D 'P.sp1' OUTPUT {start} 10 MIN",
    ]


def spectrum(freqs: Sequence[float], dirs: Sequence[float], hs: float, k: int) -> list[float]:
    """A swell from the west-south-west, energy at (frequency, direction)
    pairs, frequency first, a little higher at each location k."""
    values = []
    for f in freqs:
        for th in dirs:
            spread = max(math.cos(th - math.radians(255.0)), 0.0) ** 4
            values.append(hs * (1.0 + 0.05 * k) * math.exp(-(((f - 0.1) / 0.02) ** 2)) * spread)
    return values


def record(data: bytes) -> bytes:
    """An unformatted sequential record as gfortran writes it."""
    marker = struct.pack("<i", len(data))
    return marker + data + marker


def reals(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def wam(name: str, form: str, dates: Sequence[str], times: tuple[str, str, str]) -> None:
    """A run nested in WAM output: a list file naming one data file, free or
    unformatted (CRAY or WK), whose levels have the dates given."""
    command = {"FREE": "FREE", "CRAY": "UNFORMATTED CRAY", "WK": "UNFORMATTED WK"}[form]
    case = basin(
        name,
        nest_requests(times[0]),
        boundary=[f"BOUNDNEST2 WAMNEST 'wam.lst' {command} {LON0} {LAT0}"],
        compute=nonstationary(*times),
    )
    write_wam(case, form, dates)


def write_wam(
    case: Path,
    form: str,
    dates: Sequence[str],
    stem: str = "wam",
    locations: Sequence[tuple[float, float]] | None = None,
    files: Sequence[int] = (),
) -> None:
    """The list file stem.lst naming the data file stem.dat, free or
    unformatted (CRAY or WK), with a spectrum at each location (the basin's
    outline unless given) at each date; or, if files gives how many levels
    each holds, data files stem-1.dat, stem-2.dat and so on."""
    if files:
        names = [f"{stem}-{n}" for n in range(1, len(files) + 1)]
        first = 0
        for name, count in zip(names, files, strict=True):
            write_wam(case, form, dates[first : first + count], name, locations)
            (case / f"{name}.lst").unlink()
            first += count
        (case / f"{stem}.lst").write_text("".join(f"{n}.dat\n" for n in names), encoding="ascii")
        return
    nang, nfre, fr1, co = 12, 20, 0.0418, 1.1
    freqs = [fr1 * co**i for i in range(nfre)]
    dirs = [2.0 * math.pi * i / nang for i in range(nang)]
    if locations is None:
        locations = [to_lonlat(x, y) for x, y in outline_xy()]
    heading = [float(nang), float(nfre), 0.0, fr1, co, float(len(locations)), 0.0]
    (case / f"{stem}.lst").write_text(f"{stem}.dat\n", encoding="ascii")
    if form == "FREE":
        lines = [" ".join(f"{v:.9g}" for v in heading)]
        for level, date in enumerate(dates):
            for k, (lon, lat) in enumerate(locations):
                lines.append(f"{lon:.9g} {lat:.9g} {date}. 0.5 1.25 0.08")
                values = spectrum(freqs, dirs, 1.0 + 0.2 * level, k)
                lines.extend(
                    " ".join(f"{v:.6g}" for v in values[i * nang : (i + 1) * nang])
                    for i in range(nfre)
                )
        (case / f"{stem}.dat").write_text("\n".join(lines) + "\n", encoding="ascii")
        return
    data = record(reals(heading))
    for level, date in enumerate(dates):
        for k, (lon, lat) in enumerate(locations):
            if form == "CRAY":
                data += record(reals([lon, lat, float(date), 0.5, 1.25, 0.08]))
            else:
                data += record(reals([lon, lat]) + date.encode("ascii") + reals([0.5, 1.25, 0.08]))
            data += record(reals(spectrum(freqs, dirs, 1.0 + 0.2 * level, k)))
    (case / f"{stem}.dat").write_bytes(data)


def ww3(
    name: str, formatted: bool, closure: str, spherical: bool, requests: Sequence[str] = ()
) -> None:
    """A run nested in a WAVEWATCH III spectral file, formatted (in degrees,
    to its hundredths) or not, with levels at 00:00, 00:20 and 00:40."""
    case = basin(
        name,
        [*nest_requests("20240101.000000", spherical), *requests],
        boundary=[
            f"BOUNDNEST3 WW3 'ww3.spc' {'FREE' if formatted else 'UNFORMATTED'} {closure}"
            + ("" if spherical else f" {LON0} {LAT0}")
        ],
        compute=nonstationary("20240101.000000", "10 MIN", "20240101.003000"),
        spherical=spherical,
    )
    if spherical:
        locations = [(LON0 + 0.075 * i - 0.005 * (i == 1), LAT0 + 0.05 * j) for i, j in OUTLINE]
    else:
        locations = [to_lonlat(x, y) for x, y in outline_xy()]
    write_ww3(case / "ww3.spc", formatted, locations)


def write_ww3(
    path: Path,
    formatted: bool,
    locations: Sequence[tuple[float, float]],
    title: str = "WAVEWATCH III SPECTRA",
) -> None:
    """A WAVEWATCH III spectral file, formatted or not, with a spectrum at
    each (longitude, latitude) at 00:00, 00:20 and 00:40."""
    nfre, nang = 25, 24
    freqs = [0.04 * 1.1**i for i in range(nfre)]
    # Nautical directions in radians, in WAVEWATCH III's order.
    dirs = [math.fmod(2.5 * math.pi - 2.0 * math.pi * i / nang, 2.0 * math.pi) for i in range(nang)]
    # Spectral densities in m2/Hz/rad, the swell coming from the
    # west-south-west, as WAVEWATCH III gives them in nautical directions.
    nautical = [math.radians(90.0) - d for d in dirs]
    levels = [
        (f"{h:02d}{m:02d}00", 1.0 + 0.2 * n) for n, (h, m) in enumerate([(0, 0), (0, 20), (0, 40)])
    ]
    gname = "spectral resolution for points"
    if formatted:
        lines = [f"'{title}' {nfre:6d}{nang:6d}{len(locations):6d} '{gname:<30}'"]

        def rows(values: Sequence[float], width: int, per: int) -> None:
            for i in range(0, len(values), per):
                lines.append("".join(f"{v:{width}.3E}" for v in values[i : i + per]))

        rows(freqs, 10, 8)
        rows(dirs, 11, 7)
        for hhmmss, hs in levels:
            lines.append(f"20240101 {hhmmss}")
            for k, (lon, lat) in enumerate(locations):
                lines.append(
                    f"'P{k:<9}'{lat:7.2f}{lon:7.2f}{25.0:10.1f}{14.0:7.2f}{25.0:6.1f}{0.0:7.2f}{0.0:6.1f}"
                )
                rows(spectrum(freqs, nautical, hs, k), 11, 7)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return
    data = record(
        title.encode("ascii")
        + struct.pack("<3i", nfre, nang, len(locations))
        + f"{gname:<30}".encode("ascii")
    )
    data += record(reals(freqs)) + record(reals(dirs))
    for hhmmss, hs in levels:
        data += record(struct.pack("<2i", 20240101, int(hhmmss)))
        for k, (lon, lat) in enumerate(locations):
            data += record(
                f"P{k:<9}".encode("ascii") + reals([lat, lon, 25.0, 14.0, 25.0, 0.0, 0.0])
            )
            data += record(reals(spectrum(freqs, nautical, hs, k)))
    path.write_bytes(data)


def nesting() -> None:
    """Nesting in WAM output, free and unformatted (CRAY and WK), and in
    WAVEWATCH III output, formatted and closed and unformatted and open; with
    NESTOUT's output times, and VTK output at each step, which goes to a
    directory of its own."""
    wam(
        "wamnest-free",
        "FREE",
        ["2401010000", "2401010020", "2401010040"],
        ("20240101.000000", "10 MIN", "20240101.003000"),
    )
    # CRAY's dates are REAL: 2010 dates that a REAL holds exactly.
    wam(
        "wamnest-cray",
        "CRAY",
        ["1001010048", "1001010112"],
        ("20100101.004800", "8 MIN", "20100101.011200"),
    )
    # WK's 12 characters are SWAN's ten of WAM's and the seconds.
    wam(
        "wamnest-wk",
        "WK",
        ["240101000000", "240101002000", "240101004000"],
        ("20240101.000000", "10 MIN", "20240101.003000"),
    )
    ww3(
        "ww3nest-free-closed",
        True,
        "CLOSED",
        True,
        [
            "NGRID 'sub' 3.05 50.03 0. 0.05 0.04 5 4",
            "NESTOUT 'sub' 'sub.nst' OUTPUT 20240101.000000 10 MIN",
        ],
    )
    ww3(
        "ww3nest-unformatted-open",
        False,
        "OPEN",
        False,
        ["BLOCK 'COMPGRID' NOHEAD 'grid.vtk' HSIGN DIR OUTPUT 20240101.000000 10 MIN"],
    )


def labelled(name: str, comment: str) -> str:
    """A heading line of a SWAN spectral file: a keyword, then its comment."""
    return f"{name:<40}{comment}"


def swan_file(
    path: Path,
    *,
    head: Sequence[str] = ("SWAN   1",),
    locations: tuple[str, Sequence[tuple[float, float]]] | None = ("LOCATIONS", [(0.0, 0.0)]),
    freqs: tuple[str, Sequence[float]] | None = ("AFREQ", [0.08, 0.1, 0.12]),
    dirs: tuple[str, Sequence[float]] | None = ("NDIR", [240.0, 255.0, 270.0]),
    quantities: Sequence[tuple[str, str]] = (("VaDens", "m2/Hz/degr"),),
) -> None:
    """A small SWAN spectral file, whose headings each argument gives or
    leaves out, with one spectrum at each location."""
    lines = [head[0], "$   Data produced by BarraCUDA outputs corpus", *head[1:]]
    count = 1
    if locations is not None:
        kind, places = locations
        lines += [
            labelled(kind, "locations"),
            labelled(f"{len(places):6d}", "number of locations"),
            *(f"{x:15.6f} {y:15.6f}" for x, y in places),
        ]
        count = len(places)
    for heading in (freqs, dirs):
        if heading is not None:
            kind, values = heading
            lines += [
                labelled(kind, "spectral grid"),
                labelled(f"{len(values):6d}", "number"),
                *(f"{v:12.4f}" for v in values),
            ]
    lines += ["QUANT", labelled(f"{len(quantities):6d}", "number of quantities in table")]
    for name, unit in quantities:
        lines += [labelled(name, "quantity"), labelled(unit, "unit"), "   -0.9900E+02"]
    rows = len(freqs[1]) if freqs else 1
    columns = len(dirs[1]) if dirs else len(quantities)
    for _ in range(count):
        lines += ["FACTOR", "  0.10000000E-03"]
        lines += [" ".join(f"{100 * (i + j + 1):6d}" for j in range(columns)) for i in range(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def mesh_files(case: Path, spherical: bool = False) -> None:
    """The basin as a Triangle mesh of 15 by 10 squares, open on every side
    (marker 1), in metres or in degrees about the spherical basin's origin."""
    m = meshes.mesh(MX, MY, DX, 21, lambda i, j: 1)
    if spherical:
        lines = [f"{len(m.nodes)} 2 0 1"]
        lines += [
            f"{n} {LON0 + x / DX * MESH_DEGREES:.6f} {LAT0 + y / DX * MESH_DEGREES:.6f} {mark}"
            for n, (x, y, mark) in enumerate(m.nodes, start=1)
        ]
        (case / "mesh.node").write_text("\n".join(lines) + "\n", encoding="ascii")
    else:
        (case / "mesh.node").write_text(meshes.node_text(m), encoding="ascii")
    (case / "mesh.ele").write_text(meshes.ele_text(m), encoding="ascii")


def mesh_case(
    name: str,
    commands: Sequence[str],
    *,
    head: Sequence[str] = (),
    spherical: bool = False,
    refuses: str = "",
) -> Path:
    """The basin on a mesh: its bottom on the regular input grid, a sea from
    the west boundary, the commands, and one stationary computation."""
    origin = f"{LON0} {LAT0}" if spherical else "0. 0."
    mesh = MESH_DEGREES if spherical else DX
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{name[:4].upper()}'",
            "SET LEVEL 0.0",
            *head,
            "MODE STATIONARY TWODIMENSIONAL",
            f"COORDINATES {'SPHERICAL' if spherical else 'CARTESIAN'}",
            "CGRID UNSTRUCTURED CIRCLE 24 0.05 1.0 23",
            "READGRID UNSTRUCTURED TRIANGLE 'mesh'",
            f"INPGRID BOTTOM REGULAR {origin} 0. {MX} {MY} {mesh} {mesh}",
            "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
            *commands,
            "COMPUTE",
            "STOP",
        ],
    )
    mesh_files(case, spherical)
    generate.write_bottom(
        case / "basin.bot",
        [[depth(DX * i, DX * j) for i in range(MX + 1)] for j in range(MY + 1)],
    )
    if refuses:
        (case / "cuda-refuses").write_text(f"{refuses}\n", encoding="ascii")
    return case


def errors() -> None:
    """Input that SWAN reports errors in, which stop it before computing, as
    errors over MAXERR do: point sets and output requests that a grid's kind
    or a stationary run doesn't allow, quantities, rays and isolines it
    can't make, nesting commands before the grid or its bottom, and nesting
    files it can't read; and a WAVEWATCH III nest without its format, which
    ends the run. Each error that leaves the rest of its line unread stands
    alone on it, as the reader takes what follows as a new command."""
    # Nesting before the grid and before its bottom, test points given in
    # an unknown way and outside the grid; a ray of zero intervals,
    # isolines on a set that holds no rays and at a depth that some rays
    # don't reach; a layout, and time output in a stationary run. An
    # isoline that no ray reaches would free a pointer twice in SWAN
    # (swanpre2.ftn:769).
    basin(
        "errors-requests",
        [
            "TEST 1,0 POINTS XX 3 5",
            "TEST 1,0 POINTS XY 1000. 2500.",
            "QUANTITY BOGUS",
            "QUANTITY HSIGN FMIN=0.4 FMAX=0.1",
            "QUANTITY DEPTH FMIN=0.1",
            "QUANTITY DIR PROBLEM",
            points(),
            "RAY 'R' 2900. 100. 100. 100. 0 2900. 1900. 100. 1900.",
            "RAY 'R9' 2900. 100. 100. 100. 9 2900. 1900. 100. 1900.",
            "ISOLINE 'I1' 'P' BOTTOM 4.",
            "ISOLINE 'I2' 'R9' BOTTOM 2.",
            "BLOCK 'COMPGRID' NOHEAD 'lay.dat' LAY 7 HSIGN",
            "TABLE 'P' HEAD 'P.tbl' HSIGN OUTPUT 20240101.000000 10 MIN",
        ],
        head=["SET NAUTICAL", "BOUNDNEST2 WAMNEST", "BOUNDNEST3 WW3"],
        grid=["BOUNDNEST2 WAMNEST", "BOUNDNEST3 WW3"],
        # A sea of no height with a mean period, whose first moment SSHAPE
        # can't divide by, before the computation SWAN doesn't start.
        boundary=(
            "BOUNDSPEC SIDE WEST CONSTANT PAR 1.2 7.0 10.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 MEAN DSPR DEGREES",
            "BOUNDSPEC SIDE NORTH CONSTANT PAR 0.0 8.0 270.0 20.0",
        ),
    )
    # Boundary files that SWAN can't read as they are: a TPAR file in a
    # stationary run, locations in degrees or none, no frequencies,
    # directions out of order, quantities it doesn't know or that don't fit,
    # and no heading it knows; nests that no grid point lies on, in SWAN's
    # and WAM's files, and a nest of one spectrum; a WAVEWATCH III file of
    # one location, and one whose heading isn't WAVEWATCH III's. A WAM file
    # of one location would hang SWAN, whose search for neighbours then
    # starts over for good (swanpre2.ftn:4892).
    case = basin(
        "errors-nesting",
        [points(), "BOUNDNEST3 WW3 'one.spc' BOGUS"],
        boundary=[
            "BOUNDSPEC SIDE WEST CONSTANT FILE 'tpar.bnd'",
            "BOUNDNEST1 NEST 'lonlat.nst'",
            "BOUNDNEST1 NEST 'noloc.nst'",
            "BOUNDNEST1 NEST 'nofreq.nst'",
            "BOUNDNEST1 NEST 'far.nst'",
            "BOUNDNEST1 NEST 'single.nst'",
            "BOUNDSPEC SIDE NORTH CONSTANT FILE 'down-up.sp2'",
            "BOUNDSPEC SIDE SOUTH CONSTANT FILE 'up-down.sp2'",
            "BOUNDSPEC SIDE EAST CONSTANT FILE 'nquant.sp2'",
            "BOUNDSPEC SEGMENT IJ 0 0 0 5 CONSTANT FILE 'names.sp1'",
            "BOUNDSPEC SEGMENT IJ 0 5 0 10 CONSTANT FILE 'degr.sp1'",
            "BOUNDSPEC SEGMENT IJ 15 0 15 5 CONSTANT FILE 'bogus.sp2'",
            f"BOUNDNEST2 WAMNEST 'far.lst' FREE {LON0} {LAT0}",
            f"BOUNDNEST3 WW3 'notww3.spc' FREE OPEN {LON0} {LAT0}",
            f"BOUNDNEST3 WW3 'one.spc' FREE BOGUS {LON0} {LAT0}",
        ],
    )
    (case / "tpar.bnd").write_text("TPAR\n20240101.000000 1.0 8.0 270. 20.\n", encoding="ascii")
    nest = [(0.0, 0.0), (0.0, 2000.0)]
    swan_file(case / "lonlat.nst", locations=("LONLAT", [to_lonlat(x, y) for x, y in nest]))
    swan_file(case / "noloc.nst", locations=None)
    swan_file(case / "nofreq.nst", locations=("LOCATIONS", nest), freqs=None)
    swan_file(case / "far.nst", locations=("LOCATIONS", [(9000.0, 9000.0), (9000.0, 9500.0)]))
    swan_file(case / "single.nst", locations=("LOCATIONS", [(0.0, 1000.0)]))
    swan_file(case / "down-up.sp2", dirs=("NDIR", [270.0, 255.0, 260.0]))
    swan_file(case / "up-down.sp2", dirs=("NDIR", [240.0, 255.0, 250.0]))
    swan_file(case / "nquant.sp2", quantities=[("VaDens", "m2/Hz/degr"), ("NDIR", "degr")])
    swan_file(
        case / "names.sp1",
        dirs=None,
        quantities=[("Bogus", "m2/Hz"), ("Bogus", "degr"), ("Bogus", "degr")],
    )
    swan_file(
        case / "degr.sp1",
        dirs=None,
        quantities=[("VaDens", "m2/Hz"), ("NDIR", "degr"), ("POWER", "DEGR")],
    )
    swan_file(case / "bogus.sp2", head=("BOGUS",))
    write_wam(case, "FREE", ["2401010000"], "far", [(LON0 + 1.0, LAT0), (LON0 + 1.0, LAT0 + 0.5)])
    corners = [to_lonlat(x, y) for x, y in outline_xy()]
    write_ww3(case / "notww3.spc", True, corners[:2], title="WAVEWATCH 3 SPECTRA  ")
    write_ww3(case / "one.spc", True, corners[:1])
    # An angle of a frame in degrees, nest locations in metres, and time
    # output of a nest in a stationary run.
    case = basin(
        "errors-spherical",
        [
            f"FRAME 'F' {LON0} {LAT0} 10. 0.1 0.1 5 5",
            "NGRID 'sub' 3.05 50.03 0. 0.05 0.04 5 4",
            "NESTOUT 'sub' 'sub.nst' OUTPUT 20240101.000000 10 MIN",
        ],
        boundary=["BOUNDNEST1 NEST 'loc.nst'"],
        spherical=True,
    )
    swan_file(case / "loc.nst", locations=("LOCATIONS", nest))
    # On a line: the point sets and output it can't have, a boundary file
    # of time levels in a stationary run, and a curve read at the test level
    # of the input that writes its points.
    case = write_case(
        "errors-oned",
        [
            "PROJECT 'BCU' 'ERR1'",
            "SET LEVEL 0.0",
            "MODE STATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0. 0. 0. {MX * DX:.2f} 0. {MX} 0 CIRCLE 24 0.05 1.0 23",
            f"INPGRID BOTTOM REGULAR 0. 0. 0. {MX} 0 {DX} {DX}",
            "READINP BOTTOM 1.0 'line.bot' 3 0 FREE",
            "INTES 50",
            "CURVE 'C' 100. 0. 10 2900. 0.",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE WEST CONSTANT FILE 'time.sp2'",
            "FRAME",
            "GROUP",
            "RAY",
            "ISOLINE",
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(case / "line.bot", [[depth(DX * i, 0.0) for i in range(MX + 1)]])
    swan_file(case / "time.sp2", head=("SWAN   1", "TIME", "     1"))
    # On a mesh: a group and nesting in WAM and WAVEWATCH III output, which
    # SWAN doesn't run there, a test point outside the mesh, and time
    # output in a stationary run.
    mesh_case(
        "errors-unstructured",
        [
            "POINTS 'P0' 500. 1000. 1500. 1000.",
            "GROUP",
            "BOUNDNEST2 WAMNEST",
            "BOUNDNEST3 WW3",
            "TEST 1,0 POINTS XY 1000. 2500.",
            "SPEC 'P0' SPEC1D 'P0.sp1' OUTPUT 20240101.000000 10 MIN",
        ],
    )
    # The first point set, which only a command before CGRID makes: CGRID
    # then fails in SWAN, so these decks stop without a grid.
    first = {
        "frame": "FRAME 'F' 200. 200. 0. 2600. 1600. 4 3",
        "group": "GROUP 'G' SUBGRID 0 3 0 3",
        "curve": "CURVE 'C' 100. 1100. 14 2900. 1100.",
        "points": "POINTS 'P' 600. 1000. 1600. 1000.",
        "ray": "RAY 'R' 2900. 100. 100. 100. 9 2900. 1900. 100. 1900.",
        "test": "TEST 1,0 POINTS IJ",
    }
    for name, command in first.items():
        write_case(f"first-{name}", [f"PROJECT 'BCU' 'F{name[:3].upper()}'", command, "STOP"])


# Every quantity a table or block takes but DIST, a curve's, and those of
# ADDDIS, the partitions, surf beat and time.
EVERY = (
    "XP YP DEPTH VEL UBOT QB HSIGN TM01 RTP DIR PDIR TDIR DSPR WLEN STEEPNESS TRANSP FORCE "
    "WIND FRCOEF RTM01 DHSIGN DRTM01 TM02 FSPR URMS UFRIC ZLEN TAUW CDRAG SETUP PER RPER "
    "HSWELL URSELL ASTD TMM10 RTMM10 DIFPAR TMBOT WATLEV BOTLEV TPS QP BFI NPLANTS LWAVP "
    "TURB AICE HICE GAMMA BIPH"
).split()


def tables(quantities: Sequence[str]) -> list[str]:
    """Tables at the points P of 26 quantities each: SWTABP writes a table's
    line in 720 characters (swanout2.ftn:202) and would overrun them."""
    return [
        f"TABLE 'P' HEAD 'P{k // 26}.tbl' {listed(quantities[k : k + 26])}"
        for k in range(0, len(quantities), 26)
    ]


def field(case: Path, name: str, *functions: Callable[[float, float], float]) -> None:
    """Each function on the basin's input grid, row by row from y = 0, one
    after the other."""
    generate.write_bottom(
        case / name,
        [[f(DX * i, DX * j) for i in range(MX + 1)] for f in functions for j in range(MY + 1)],
    )


def inputs(*names: str) -> list[str]:
    """INPGRID and READINP for each input field, on the basin's grid."""
    return [
        line
        for name in names
        for line in (
            f"INPGRID {name} {BASIN}",
            f"READINP {name} 1.0 'basin.{name.lower()}' 3 0 FREE",
        )
    ]


FIELDS: dict[str, tuple[Callable[[float, float], float], ...]] = {
    "CURRENT": (lambda x, y: 0.3 + 0.1 * x / (MX * DX), lambda x, y: 0.05),
    "WIND": (lambda x, y: 12.0 + 4.0 * x / (MX * DX), lambda x, y: 6.0 * y / (MY * DX)),
    "FRICTION": (lambda x, y: 0.038 + 0.02 * y / (MY * DX),),
    "NPLANTS": (lambda x, y: 20.0 + 60.0 * x / (MX * DX),),
    "TURBVISC": (lambda x, y: 0.001 + 0.002 * y / (MY * DX),),
    "ASTD": (lambda x, y: -2.0 + 4.0 * x / (MX * DX),),
    "WLEVEL": (lambda x, y: 0.2 + 0.3 * x / (MX * DX),),
    "AICE": (lambda x, y: 0.3 + 0.2 * y / (MY * DX),),
    "HICE": (lambda x, y: 0.1 + 0.1 * x / (MX * DX),),
}


def with_fields(case: Path, *names: str) -> Path:
    for name in names:
        field(case, f"basin.{name.lower()}", *FIELDS[name])
    return case


def quantities() -> None:
    """Every quantity: at the output test level that writes each one's
    pointers, with the physics and input that give each its own field;
    without them, where SWAN writes their exception values or constants;
    and on a mesh, those that SWAN interpolates from the vertices, with
    ADDDIS's and with options that only the host runs there."""
    variable = ("CURRENT", "FRICTION", "NPLANTS", "TURBVISC", "ASTD", "WLEVEL")
    with_fields(
        basin(
            "quantities-test",
            [
                "OUTES 50",
                "INTES 10",
                points(),
                "FRAME 'F' 200. 200. 0. 2600. 1600. 4 3",
                "GROUP 'G' SUBGRID 5 5 0 9",
                f"BLOCK 'F' NOHEAD 'F.dat' {listed(EVERY + ADDDIS_OUTPUT)}",
                *tables(EVERY),
                "BLOCK 'G' NOHEAD 'G.dat' HSIGN DIR",
                "SPEC 'P' SPEC1D REL 'P-rel.sp1'",
                "SPEC 'P' SPEC2D ABS 'P-abs.sp2'",
            ],
            physics=(
                "GEN3 JANSSEN",
                "BREAKING BKD",
                "FRICTION JONSWAP",
                "TRIAD",
                "VEGETATION 2 8.0 0.01 50 0.5",
                "TURBULENCE 0.01",
                "SETUP",
                "DIFFRACTION 1 0.2 5 1",
                *inputs(*variable),
            ),
        ),
        *variable,
    )
    # No Janssen, set-up, air-sea temperature, plants, turbulence, BKD or
    # ASYM breaking, diffraction, ice or friction field; SET INRHOG's
    # energies; a table of SWAN's form with a vector, and blocks printed at
    # a scale SWAN chooses, of raw partitions with a heading, and to VTK
    # under an upper-case name.
    basin(
        "quantities-defaults",
        [
            points(),
            *tables(EVERY),
            "TABLE 'P' SWAN 'P.tbs' HSIGN TRANSP",
            "SPEC 'P' SPEC1D 'P.sp1'",
            "QUANTITY DIR hexp=1.E10",
            "QUANTITY TRANSP hexp=1.E10",
            "BLOCK 'COMPGRID' HEAD 'grid.blk' DIR TRANSP",
            f"BLOCK 'COMPGRID' HEAD 'grid.raw' {listed(RAW.split())}",
            "BLOCK 'COMPGRID' NOHEAD 'grid.VTK' HSIGN DIR",
        ],
        head=["SET INRHOG 1"],
    )
    # On a mesh, the bottom level and the energy transport too, at points off
    # the vertices, and blocks to VTK under an upper-case and a lower-case
    # name.
    outline = mesh_outline(False)
    plain = (
        "UBOT URMS TMBOT WIND DHSIGN DRTM01 UFRIC URSELL BIPH ASTD FRCOEF WATLEV FORCE "
        "BOTLEV TDIR TRANSP"
    )
    case = mesh_case(
        "quantities-mesh",
        [
            *inputs("WIND", "FRICTION", "WLEVEL", "ASTD"),
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDNEST1 NEST 'outline.nst' CLOSED",
            *PHYSICS,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            "OUTES 10",
            points(),
            f"TABLE 'P' HEAD 'P.tbl' {listed(plain.split())}",
            "BLOCK 'COMPGRID' NOHEAD 'grid.VTK' HSIGN DIR",
            "BLOCK 'COMPGRID' NOHEAD 'levels.vtk' BOTLEV",
        ],
    )
    with_fields(case, "WIND", "FRICTION", "WLEVEL", "ASTD")
    nest_file(case / "outline.nst", "LOCATIONS", outline)
    mesh_physics = "ZLEN TAUW CDRAG UFRIC DIFPAR NPLANTS TURB GAMMA AICE HICE"
    case = mesh_case(
        "quantities-mesh-physics",
        [
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.2 7.0 10.0 25.0",
            "GEN3 JANSSEN",
            "BREAKING BKD",
            "FRICTION JONSWAP",
            "VEGETATION 2 8.0 0.01 50 0.5",
            "TURBULENCE 0.01",
            "DIFFRACTION 1 0.2 5 1",
            *inputs("NPLANTS", "TURBVISC", "AICE", "HICE"),
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            points(),
            f"TABLE 'P' HEAD 'P.tbl' {listed(mesh_physics.split())}",
        ],
    )
    with_fields(case, "NPLANTS", "TURBVISC", "AICE", "HICE")
    mesh_case(
        "quantities-mesh-adddis",
        [
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.2 7.0 10.0 25.0",
            *PHYSICS,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            points(),
            f"TABLE 'P' HEAD 'P.tbl' {listed(ADDDIS_OUTPUT)}",
        ],
    )
    # A nest in degrees on a mesh in degrees, read at the test level that
    # writes the boundary points it finds.
    case = mesh_case(
        "boundnest1-mesh-spherical",
        [
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "TEST 80,0",
            "BOUNDNEST1 NEST 'outline.nst' CLOSED",
            "TEST 1,0",
            *PHYSICS,
            "OFF REFRAC",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            points(spherical=True),
            "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR",
        ],
        spherical=True,
        refuses=ERRPTS,
    )
    nest_file(case / "outline.nst", "LONLAT", mesh_outline(True))


def mesh_outline(spherical: bool) -> list[tuple[float, float]]:
    """The basin's outline in metres, or in degrees on the spherical mesh."""
    if spherical:
        return [
            (LON0 + x / DX * MESH_DEGREES, LAT0 + y / DX * MESH_DEGREES) for x, y in outline_xy()
        ]
    return outline_xy()


def nest_file(path: Path, kind: str, places: Sequence[tuple[float, float]]) -> None:
    """A stationary SWAN nest file with a swell from the west at each place,
    a little higher at each."""
    curvilinear.write_nest(
        path,
        kind,
        places,
        [curvilinear.nest_spectrum(1.0 + 0.05 * k, 8.0, 260.0) for k in range(len(places))],
    )


def island(x: float, y: float) -> float:
    """depth(), with land 1 m above the water from 2400 to 2600 m in x and
    400 to 600 m in y, the exception value -99 from 1200 to 1600 m in x and
    y, and a flat 4 m from 400 to 1000 m in x and 1600 to 2000 m in y."""
    if 400.0 <= x <= 1000.0 and y >= 1600.0:
        return 4.0
    if 1200.0 <= x <= 1600.0 and 1200.0 <= y <= 1600.0:
        return -99.0
    if 2400.0 <= x <= 2600.0 and 400.0 <= y <= 600.0:
        return -1.0
    return depth(x, y)


def values() -> None:
    """Output where values take SWAN's rarer branches: integral parameters
    over a band without energy, with a current that shifts no frequency,
    partitions without wind sea, points among exception values, beside dry
    points or obstacles, outside the grid, within a mesh of it, where SWAN
    extrapolates the depth but no spectrum, and between its rows, a test
    point on land, a table of no quantities and spectra as the first
    request, isolines from a flat at their depth; tails beyond the highest
    frequency, a peak at the lowest, a frequency spread over a band with a
    current, isolines at a depth over a water level, output on a ray set; a
    boundary spectrum with negative densities; and a spectral tail power
    that a moment's exceeds, which SET can make."""
    band = "FMIN=0.03 FMAX=0.045"
    files = "PAR 'tst.par' S1D 'tst.s1d' S2D 'tst.s2d'"
    places = [(600.0, 1000.0), (1400.0, 1400.0), (2300.0, 500.0), (3500.0, 1000.0)]
    places += [(1050.0, 1000.0), (1000.0, 260.0), (-50.0, 1000.0)]
    case = basin(
        "values-swell",
        [
            *(f"QUANTITY {q} {band}" for q in ("PER", "TM01", "TMM10", "WLEN", "STEEPNESS")),
            "OBSTACLE TRANSM 0.5 LINE 1100. 300. 1100. 1700.",
            f"TEST 1,0 POINTS IJ 3 5 12 2 {files}",
            f"POINTS 'P' {generate.coordinates(places)}",
            "SPEC 'P' SPEC2D 'P.sp2'",
            "TABLE 'P' HEAD 'P.tbl' HSIGN PER TM01 TMM10 WLEN STEEPNESS FORCE",
            "TABLE 'P' HEAD 'P-part.tbl' PTHSIGN PTRTP NPART",
            "TABLE 'P' HEAD 'P-none.tbl'",
            # Rays from the flat, whose first two depths both equal the
            # isoline's.
            "RAY 'RF' 600. 1800. 2900. 1800. 1 600. 2000. 2900. 2000.",
            "ISOLINE 'IF' 'RF' BOTTOM 4.",
            "TABLE 'IF' HEAD 'IF.tbl' HSIGN DEPTH",
        ],
        boundary=("BOUNDSPEC SIDE WEST CONSTANT PAR 1.0 4.0 0.0 25.0",),
        spectrum="CIRCLE 24 0.03 1.0 30",
        # Without shifts in frequency, the current leaves the band empty.
        physics=(
            "OFF QUAD",
            "OFF WCAP",
            "OFF FSHIFT",
            "BREAKING",
            "FRICTION JONSWAP",
            *inputs("CURRENT"),
        ),
        wind=(),
        bottom=island,
        exception="-99.",
    )
    with_fields(case, "CURRENT")
    with_fields(
        basin(
            "values-current",
            [
                "QUANTITY TM01 FMAX=2.0",
                "QUANTITY TMM10 FMAX=20.0",
                "QUANTITY FSPR FMIN=0.06 FMAX=0.3",
                points(),
                "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 TMM10 FSPR RTP TPS",
                "RAY 'R' 2900. 100. 100. 100. 9 2900. 1900. 100. 1900.",
                "ISOLINE 'I' 'R' DEPTH 4.",
                "TABLE 'I' HEAD 'I.tbl' HSIGN DEPTH",
                # SWAN takes output on a ray set: SWODDC reports that the
                # set has no type, and its points stay at the origin.
                "TABLE 'R' HEAD 'R.tbl' HSIGN DEPTH XP YP",
            ],
            boundary=("BOUNDSPEC SIDE WEST CONSTANT PAR 1.0 25.0 0.0 25.0",),
            physics=(*PHYSICS, *inputs("CURRENT", "WLEVEL")),
        ),
        "CURRENT",
        "WLEVEL",
    )
    case = basin(
        "values-negative",
        [
            "QUANTITY HSWELL FSWELL=0.1",
            "POINTS 'P' 0. 1000. 0. 600.",
            "TABLE 'P' HEAD 'P.tbl' HSIGN HSWELL PTHSIGN PTRTP NPART",
        ],
        boundary=("BOUNDSPEC SIDE WEST CONSTANT FILE 'negative.sp2'",),
        # Without wind no partition is wind sea, so the negative one's height
        # (NaN) is a swell's. SWAN computes no quadruplets without wind.
        physics=("GEN3 WESTH", "OFF QUAD", "BREAKING", "FRICTION JONSWAP"),
        wind=(),
    )
    freqs = [0.05 * 1.1**k for k in range(24)]
    dirs = [15.0 * k for k in range(24)]
    lines = [
        "SWAN   1",
        "$   Data produced by BarraCUDA outputs corpus",
        labelled("LOCATIONS", "locations in x-y-space"),
        labelled("     1", "number of locations"),
        f"{0.0:15.2f} {1000.0:15.2f}",
        labelled("AFREQ", "absolute frequencies in Hz"),
        labelled(f"{len(freqs):6d}", "number of frequencies"),
        *(f"{f:12.6f}" for f in freqs),
        labelled("NDIR", "spectral nautical directions in degr"),
        labelled(f"{len(dirs):6d}", "number of directions"),
        *(f"{d:12.4f}" for d in dirs),
        "QUANT",
        labelled("     1", "number of quantities in table"),
        labelled("VaDens", "variance densities in m2/Hz/degr"),
        labelled("m2/Hz/degr", "unit"),
        labelled("   -0.9900E+02", "exception value"),
        "FACTOR",
        "  0.10000000E-03",
    ]
    # A swell from the west above 0.12 Hz; below, densities of -9999 but
    # for a lobe from the east whose densities rise to -2000, a partition
    # of its own whose energy is negative.
    for f in freqs:
        if f >= 0.12:
            peak = math.exp(-(((f - 0.14) / 0.03) ** 2))
            row = [9999 * peak * max(math.cos(math.radians(d - 270.0)), 0.0) ** 4 for d in dirs]
        else:
            peak = math.exp(-(((f - 0.07) / 0.01) ** 2))
            row = [
                -9999 + 7999 * peak * max(math.cos(math.radians(d - 90.0)), 0.0) ** 4 for d in dirs
            ]
        lines.append(" ".join(f"{round(v):6d}" for v in row))
    (case / "negative.sp2").write_text("\n".join(lines) + "\n", encoding="ascii")
    # SET after the physics, whose commands set the tail's power. SET calls a
    # power of 1 or less a severe error but keeps it, and MAXERR 3 lets the
    # run past.
    basin(
        "values-pwtail",
        ["SET PWTAIL=0.9", "QUANTITY HSIGN FMAX=2.0", points(), "TABLE 'P' HEAD 'P.tbl' HSIGN"],
        head=["SET MAXERR 3"],
        physics=("OFF QUAD", "OFF WCAP", "OFF BREAKING"),
        wind=(),
    )


def nesting_options() -> None:
    """Nesting read at the test levels that write its steps, with test
    points on the nest's boundary, from several files and one whose origin
    SWAN takes from the file; WAM's nest in degrees, with raw partitions at
    each step; and output of blocks and partitions at each step."""
    raw = f"{listed(RAW.split())} OUTPUT 20240101.000000 10 MIN"
    # 2010 dates that CRAY's REAL dates hold exactly, in all three files.
    case = basin(
        "wamnest-test",
        nest_requests("20100101.004800"),
        boundary=[
            "TEST 30,0 POINTS IJ 0 5 15 5",
            "TEST 80,0",
            f"BOUNDNEST2 WAMNEST 'free.lst' FREE {LON0} {LAT0}",
            f"BOUNDNEST2 WAMNEST 'cray.lst' UNFORMATTED CRAY {LON0} {LAT0}",
            "BOUNDNEST2 WAMNEST 'wk.lst' UNFORMATTED WK",
            "TEST 1,0",
        ],
        compute=nonstationary("20100101.004800", "8 MIN", "20100101.011200"),
        refuses=ERRPTS,
    )
    write_wam(case, "FREE", ["1001010048", "1001010112"], "free")
    write_wam(case, "CRAY", ["1001010048", "1001010112"], "cray")
    write_wam(case, "WK", ["100101004800", "100101011200"], "wk")
    # WAVEWATCH III's nest requires its origin, and without one SWAN puts
    # longitude and latitude 0 at the grid's, an error that MAXERR 3 lets
    # the run past.
    case = basin(
        "nest-test",
        nest_requests("20240101.000000"),
        head=["SET MAXERR 3"],
        boundary=[
            "TEST 30,0 POINTS XY 0. 1000. 3000. 1000.",
            "TEST 80,0",
            "BOUNDNEST1 NEST 'outline.nst' CLOSED",
            f"BOUNDNEST3 WW3 'ww3.spc' FREE CLOSED {LON0} {LAT0}",
            "BOUNDNEST3 WW3 'origin.spc' UNFORMATTED OPEN",
            "TEST 1,0",
        ],
        compute=nonstationary("20240101.000000", "10 MIN", "20240101.003000"),
        refuses=ERRPTS,
    )
    nest_file(case / "outline.nst", "LOCATIONS", outline_xy())
    write_ww3(case / "ww3.spc", True, [to_lonlat(x, y) for x, y in outline_xy()])
    write_ww3(case / "origin.spc", False, [(x / LENDEG, y / LENDEG) for x, y in outline_xy()])
    case = basin(
        "wamnest-spherical",
        [
            *nest_requests("20240101.000000", spherical=True),
            f"BLOCK 'COMPGRID' HEAD 'grid.raw' {raw}",
        ],
        boundary=["BOUNDNEST2 WAMNEST 'wam.lst' FREE"],
        compute=nonstationary("20240101.000000", "10 MIN", "20240101.003000"),
        spherical=True,
    )
    write_wam(
        case,
        "FREE",
        ["2401010000", "2401010020", "2401010040"],
        locations=mesh_outline(True),
    )
    basin(
        "blocks-nonstationary",
        [
            "BLOCK 'COMPGRID' NOHEAD 'grid.mat' TRANSP OUTPUT 20240101.000000 10 MIN",
            "BLOCK 'COMPGRID' HEAD 'grid.blk' HSIGN OUTPUT 20240101.000000 10 MIN",
            f"BLOCK 'COMPGRID' HEAD 'grid.raw' {raw}",
        ],
        compute=nonstationary("20240101.000000", "10 MIN", "20240101.003000"),
    )
    # Spherical test points, a table in SWAN's form, the force between grid
    # points and a raw partition block with a heading.
    basin(
        "spherical-outputs",
        [
            "TEST 1,0 POINTS IJ 3 5 12 8 PAR 'tst.par' S1D 'tst.s1d' S2D 'tst.s2d'",
            points(spherical=True),
            "TABLE 'P' SWAN 'P.tbs' HSIGN DIR",
            "TABLE 'P' HEAD 'P.tbl' FORCE",
            f"BLOCK 'COMPGRID' HEAD 'grid.raw' {listed(RAW.split())}",
        ],
        spherical=True,
    )


def wam_lists() -> None:
    """WAM's nests from lists of data files, which SWAN opens one after the
    other, unformatted and free, and from WK files whose dates fill 14
    characters with blanks after 10 or 12: SWAN reads the dates in a local of
    14 characters, which is otherwise all NULs after 12. Then the three
    errors that end a run in the next file: data it can't read, and a file
    that is missing or empty."""
    times = ("20100101.004800", "8 MIN", "20100101.011200")
    case = basin(
        "wamnest-lists",
        nest_requests(times[0]),
        boundary=[
            f"BOUNDNEST2 WAMNEST 'cray.lst' UNFORMATTED CRAY {LON0} {LAT0}",
            f"BOUNDNEST2 WAMNEST 'free.lst' FREE {LON0} {LAT0}",
            f"BOUNDNEST2 WAMNEST 'wk10.lst' UNFORMATTED WK {LON0} {LAT0} 14",
            f"BOUNDNEST2 WAMNEST 'wk12.lst' UNFORMATTED WK {LON0} {LAT0} 14",
        ],
        compute=nonstationary(*times),
    )
    # 2010 dates that CRAY's REAL dates hold exactly.
    dates = ["1001010048", "1001010112"]
    write_wam(case, "CRAY", dates, "cray", files=(1, 1))
    write_wam(case, "FREE", dates, "free", files=(1, 1))
    write_wam(case, "WK", [f"{d:<14}" for d in dates], "wk10")
    write_wam(case, "WK", [f"{d}00  " for d in dates], "wk12")
    times = ("20240101.000000", "10 MIN", "20240101.003000")
    dates = ["2401010000", "2401010020", "2401010040"]
    for name, fault in (("read", "bad"), ("missing", "missing"), ("empty", "empty")):
        case = basin(
            f"wamnest-{name}-file",
            nest_requests(times[0]),
            boundary=[f"BOUNDNEST2 WAMNEST 'wam.lst' FREE {LON0} {LAT0}"],
            compute=nonstationary(*times),
        )
        write_wam(case, "FREE", dates, files=(2, 1))
        second = case / "wam-2.dat"
        if fault == "bad":
            # A location that list-directed input can't read as a number.
            text = second.read_text(encoding="ascii").splitlines()
            text[1] = "x" + text[1]
            second.write_text("\n".join(text) + "\n", encoding="ascii")
        elif fault == "missing":
            second.unlink()
        else:
            second.write_text("", encoding="ascii")


def oned(name: str, requests: Sequence[str], *, repeating: bool = False, mx: int = MX) -> Path:
    """The basin's line at y = 1000 m, with mx meshes of 200 m, repeating or
    with a sea from the west."""
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{name[:4].upper()}'",
            "SET LEVEL 0.0",
            "MODE STATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN" + (" REPEATING" if repeating else ""),
            f"CGRID REGULAR 0. 0. 0. {mx * DX:.2f} 0. {mx} 0 CIRCLE 24 0.05 1.0 23",
            f"INPGRID BOTTOM REGULAR 0. 0. 0. {mx} 0 {DX} {DX}",
            "READINP BOTTOM 1.0 'line.bot' 3 0 FREE",
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            *([] if repeating else ["BOUNDSPEC SIDE WEST CONSTANT PAR 1.2 7.0 10.0 25.0"]),
            *PHYSICS,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            *requests,
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(case / "line.bot", [[depth(DX * i, 1000.0) for i in range(mx + 1)]])
    return case


def forces() -> None:
    """FORCE between grid points, which SWAN differentiates from the
    spectra around them: on a line, on grids that repeat every two meshes,
    where a point's neighbours either side are the same, and a line that
    repeats so."""
    oned("force-oned", ["POINTS 'P' 1000. 0. 1700. 0.", "TABLE 'P' HEAD 'P.tbl' HSIGN FORCE"])
    oned(
        "force-oned-repeating",
        ["POINTS 'P' 60. 0. 200. 0.", "TABLE 'P' HEAD 'P.tbl' HSIGN FORCE"],
        repeating=True,
        mx=2,
    )
    case = write_case(
        "force-repeating",
        [
            "PROJECT 'BCU' 'FREP'",
            "SET LEVEL 0.0",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN REPEATING",
            f"CGRID REGULAR 0. 0. 0. {2 * DX:.2f} {MY * DX:.2f} 2 {MY} CIRCLE 24 0.05 1.0 23",
            f"INPGRID BOTTOM REGULAR 0. 0. 0. 2 {MY} {DX} {DX}",
            "READINP BOTTOM 1.0 'strip.bot' 3 0 FREE",
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE SOUTH CONSTANT PAR 1.2 7.0 80.0 25.0",
            *PHYSICS,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            "POINTS 'P' 200. 1000. 60. 1060.",
            "TABLE 'P' HEAD 'P.tbl' HSIGN FORCE",
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(
        case / "strip.bot", [[depth(DX * i, DX * j) for i in range(3)] for j in range(MY + 1)]
    )


def test_points() -> None:
    """Test points of ST6, whose swell dissipation the files add, with a
    current, which makes the 1-D file's frequencies relative, and of the
    semi-implicit DIA, one of them on land."""
    files = "PAR 'tst.par' S1D 'tst.s1d' S2D 'tst.s2d'"
    with_fields(
        basin(
            "test-points-st6",
            [
                f"TEST 1,0 POINTS IJ 3 5 12 2 {files}",
                points(),
                "TABLE 'P' HEAD 'P.tbl' HSIGN TM01 DIR",
            ],
            physics=(
                "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 UP ECMWF VECTAU TRUE10",
                "SSWELL ROGERS 1.2 0.007",
                "QUADRUPL 1",
                "BREAKING",
                "FRICTION JONSWAP",
                *inputs("CURRENT"),
            ),
            bottom=island,
        ),
        "CURRENT",
    )


def tiny(
    name: str,
    requests: Sequence[str],
    *,
    level: int,
    grid: Sequence[str] = ("CGRID REGULAR 0. 0. 0. 800. 600. 4 3 CIRCLE 8 0.08 0.5 6",),
    bottom: Sequence[str] = ("INPGRID BOTTOM REGULAR 0. 0. 0. 4 3 200. 200.",),
    shape: str = "PEAK",
    physics: Sequence[str] = ("GEN3 WESTH", "OFF QUAD"),
    points_at: str = "IJ " + " &\n".join(" ".join(f"{i} {j}" for i in range(5)) for j in range(4)),
) -> Path:
    """A grid of 4 by 3 meshes of 200 m, 8 directions and 7 frequencies,
    one iteration at TEST level, for the output that SWAN writes at test
    levels from 80, which the CUDA backend refuses: a test point at every
    grid point, so that the last one the sweeps reach is one."""
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{name[:4].upper()}'",
            "SET LEVEL 0.0",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            *grid,
            *bottom,
            "READINP BOTTOM 1.0 'tiny.bot' 3 0 FREE",
            "WIND 10.0 0.0",
            f"BOUND SHAPESPEC JONSWAP 3.3 {shape} DSPR DEGREES",
            "BOUNDSPEC SEGMENT IJ 0 0 0 3 CONSTANT PAR 1.0 6.0 0.0 25.0",
            *physics,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 1",
            f"TEST {level},0 POINTS {points_at}",
            *requests,
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(
        case / "tiny.bot", [[12.0 - 1.5 * i - 0.5 * j for i in range(5)] for j in range(4)]
    )
    (case / "cuda-refuses").write_text(f"{TEST_LEVEL.format(level)}\n", encoding="ascii")
    return case


def test_levels() -> None:
    """The output that SWAN writes at test levels from 80: its arrays of
    output quantities, the spectra of test points, the interpolation's
    weights and the points' grid coordinates, the block's factors, and on a
    curvilinear grid and a mesh, their own."""
    table = [
        "POINTS 'P' 300. 300. 500. 300.",
        "TABLE 'P' HEAD 'P.tbl' HSIGN HSWELL DIR",
        "BLOCK 'COMPGRID' HEAD 'grid.blk' HSIGN",
    ]
    tiny(
        "test-levels-regular",
        [*table, "TABLE 'P' HEAD 'P-ig.tbl' HSIGN HBIG"],
        level=150,
        physics=("GEN3 WESTH", "OFF QUAD", "SURFBEAT 0.01 50000 0.05 UNIFORM"),
        points_at="XY "
        + generate.coordinates([(200.0 * i, 200.0 * j) for j in range(4) for i in range(5)]),
    )
    case = tiny(
        "test-levels-curvilinear",
        [*table, "GROUP 'G' SUBGRID 1 3 1 2", "BLOCK 'G' NOHEAD 'G.dat' HSIGN"],
        level=250,
        grid=(
            "CGRID CURVILINEAR 4 3 CIRCLE 8 0.08 0.5 6",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
        ),
        bottom=("INPGRID BOTTOM CURVILINEAR 0 0 4 3",),
        shape="MEAN",
    )
    write_curvilinear(case / "grid.crd", 4, 3)
    case = write_case(
        "test-levels-mesh",
        [
            "PROJECT 'BCU' 'TLME'",
            "SET LEVEL 0.0",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            "CGRID UNSTRUCTURED CIRCLE 8 0.08 0.5 6",
            "READGRID UNSTRUCTURED TRIANGLE 'mesh'",
            "INPGRID BOTTOM REGULAR 0. 0. 0. 4 3 200. 200.",
            "READINP BOTTOM 1.0 'tiny.bot' 3 0 FREE",
            "WIND 10.0 0.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.0 6.0 0.0 25.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 1",
            f"TEST 100,0 POINTS IJ {' '.join(str(n) for n in range(1, 21))}",
            "POINTS 'P' 300. 300. 500. 300.",
            "TABLE 'P' HEAD 'P.tbl' TIME HSIGN DIR OUTPUT 20240101.000000 10 MIN",
            "COMPUTE NONSTATIONARY 20240101.000000 10 MIN 20240101.002000",
            "STOP",
        ],
    )
    m = meshes.mesh(4, 3, 200.0, 5, lambda i, j: 1)
    (case / "mesh.node").write_text(meshes.node_text(m), encoding="ascii")
    (case / "mesh.ele").write_text(meshes.ele_text(m), encoding="ascii")
    generate.write_bottom(
        case / "tiny.bot", [[12.0 - 1.5 * i - 0.5 * j for i in range(5)] for j in range(4)]
    )
    (case / "cuda-refuses").write_text(f"{TEST_LEVEL.format(100)}\n", encoding="ascii")


def write_curvilinear(path: Path, mx: int, my: int) -> None:
    """A curvilinear grid of mx by my meshes of 200 m, sheared 20 m a row
    in x: every x, then every y, row by row."""
    xs = [[200.0 * i + 20.0 * j for i in range(mx + 1)] for j in range(my + 1)]
    ys = [[200.0 * j for _ in range(mx + 1)] for j in range(my + 1)]
    generate.write_bottom(path, xs + ys)


def curvilinear_groups() -> None:
    """Groups on a curvilinear grid at the output test level that writes
    their frames: one column, one row, one over an inactive point, and one
    beyond the grid, whose error MAXERR 3 lets the run past."""
    mx, my = 6, 5
    case = write_case(
        "curvilinear-groups",
        [
            "PROJECT 'BCU' 'CGRP'",
            "SET LEVEL 0.0 MAXERR 3",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {mx} {my} CIRCLE 24 0.05 1.0 23",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my} EXCEPTION -99.",
            "READINP BOTTOM 1.0 'curv.bot' 3 0 FREE",
            "WIND 14.0 25.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            f"BOUNDSPEC SEGMENT IJ 0 0 0 {my} CONSTANT PAR 1.2 7.0 10.0 25.0",
            *PHYSICS,
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
            "OUTES 20",
            "GROUP 'G1' SUBGRID 2 2 0 5",
            "GROUP 'G2' SUBGRID 0 6 3 3",
            "GROUP 'G3' SUBGRID 1 4 1 4",
            "GROUP 'G4' SUBGRID 0 9 0 3",
            *(f"BLOCK 'G{k}' NOHEAD 'G{k}.dat' HSIGN" for k in range(1, 5)),
            "COMPUTE",
            "STOP",
        ],
    )
    write_curvilinear(case / "grid.crd", mx, my)
    rows = [[14.0 - 1.5 * i for i in range(mx + 1)] for _ in range(my + 1)]
    rows[3][2] = -99.0
    generate.write_bottom(case / "curv.bot", rows)


def traces_and_surf_beat() -> None:
    """TRACE through block and spectral output, and surf beat's output: the
    bound infragravity wave height and spectra of the infragravity band."""
    basin(
        "trace-outputs",
        [
            "TEST 1,10",
            points(),
            "BLOCK 'COMPGRID' NOHEAD 'grid.dat' HSIGN",
            "SPEC 'P' SPEC1D 'P.sp1'",
        ],
        refuses="TRACE",
    )
    basin(
        "surfbeat-outputs",
        [
            points(),
            "TABLE 'P' HEAD 'P.tbl' HSIGN HBIG",
            "SPEC 'P' SPEC1D REL L 'P-rel-l.sp1'",
            "SPEC 'P' SPEC2D ABS L 'P-abs-l.sp2'",
        ],
        physics=("GEN3 WESTH", "BREAKING", "FRICTION", "SURFBEAT 0.01 50000 0.05 UNIFORM"),
    )


GENERATORS: list[Callable[[], None]] = [
    requests,
    obsolete,
    test_output,
    split_sweep,
    adddis,
    adddis_environment,
    nesting,
    errors,
    quantities,
    values,
    nesting_options,
    wam_lists,
    forces,
    test_points,
    test_levels,
    curvilinear_groups,
    traces_and_surf_beat,
]


def main() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    for generator in GENERATORS:
        generator()


if __name__ == "__main__":
    main()
