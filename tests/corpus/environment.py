# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate slice C's corpus in tests/corpus/environment/: currents and the
environment of the waves.

Each case is a small run on synthetic bathymetry, stationary but for one,
with a command or option of slice C (Bragg scattering, obstacles, input
fields, ice, turbulence, the numerics of currents, diffraction, set-up, and
mud with the S&L scheme) that no case of another set runs; the last ones run
the code that no other case reaches, from values at the edge of SWAN's
formulas to the input errors that its commands report. The CUDA backend
runs every one of them but test-output, whose TEST level it refuses
(cuda-refuses).

Run from the repository root:

    python3 tests/corpus/environment.py
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import generate

ROOT = Path(__file__).resolve().parent / "environment"

NDIR, FLOW, FHIGH, MSC = 24, 0.05, 0.5, 24


def write_case(name: str, commands: list[str]) -> Path:
    case = ROOT / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "INPUT").write_text("\n".join([*commands, ""]), encoding="ascii")
    return case


def grid_rows(
    mx: int, my: int, dx: float, dy: float, value: Callable[[float, float], float]
) -> list[list[float]]:
    """A field on a regular grid of mx by my meshes, row by row from y = 0."""
    return [[value(dx * i, dy * j) for i in range(mx + 1)] for j in range(my + 1)]


# Bragg scattering: a flat bed 6 m deep with a patch of ripples across the
# waves' path, 29 m long, half the length of 8 s waves there, which scatter
# them back. The depths are on a 4 m grid, fine enough for the region of
# NREG by NREG points that SWBRBOT takes the bottom spectrum of; the waves on
# a 20 m grid.
BRAGG_LX, BRAGG_LY = 600.0, 240.0
BRAGG_DX, BRAGG_DXG = 20.0, 4.0
RIPPLE_LENGTH = 29.0


def ripples(x: float, y: float) -> float:
    patch = 0.5 * (math.tanh((x - 200.0) / 20.0) - math.tanh((x - 420.0) / 20.0))
    phase = 2.0 * math.pi * (x + 0.1 * y) / RIPPLE_LENGTH
    return 6.0 - 0.3 * patch * math.cos(phase)


def bragg_commands(
    project: str,
    bragg: Sequence[str],
    msc: int = MSC,
    origin: float = 0.0,
    exception: str = "",
) -> list[str]:
    """The waves over the ripples with the commands bragg, on a computational
    grid from (origin, origin), and the depths' exception value if given."""
    mx, my = int((BRAGG_LX - origin) // BRAGG_DX), int((BRAGG_LY - origin) // BRAGG_DX)
    mxg, myg = round(BRAGG_LX / BRAGG_DXG), round(BRAGG_LY / BRAGG_DXG)
    points = [(60.0 * k, 120.0) for k in range(1, 10)]
    return [
        f"PROJECT 'BCU' '{project}'",
        "SET LEVEL 0.0 NAUTICAL",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR {origin:.1f} {origin:.1f} 0.0 {BRAGG_DX * mx:.1f} {BRAGG_DX * my:.1f} "
        f"{mx} {my} CIRCLE {NDIR} {FLOW} {FHIGH} {msc}",
        f"INPGRID BOTTOM REGULAR 0.0 0.0 0.0 {mxg} {myg} {BRAGG_DXG:.1f} {BRAGG_DXG:.1f}"
        f"{exception}",
        "READINP BOTTOM 1.0 'ripples.bot' 3 0 FREE",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 0.8 8.0 270.0 20.0",
        "GEN3 WESTH",
        "OFF QUAD",
        "BREAKING",
        *bragg,
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 12",
        f"POINTS 'BP' {generate.coordinates(points)}",
        "TABLE 'BP' NOHEAD 'BP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
        "SPEC 'BP' SPEC1D 'BP.sp1'",
        "COMPUTE",
        "STOP",
    ]


def bragg_case(
    name: str,
    project: str,
    bragg: Sequence[str],
    msc: int = MSC,
    origin: float = 0.0,
    exception: str = "",
    depth: Callable[[float, float], float] = ripples,
) -> Path:
    mxg, myg = round(BRAGG_LX / BRAGG_DXG), round(BRAGG_LY / BRAGG_DXG)
    case = write_case(name, bragg_commands(project, bragg, msc, origin, exception))
    generate.write_bottom(case / "ripples.bot", grid_rows(mxg, myg, BRAGG_DXG, BRAGG_DXG, depth))
    return case


def bottom_spectrum(path: Path, mkx: int, mky: int, dk: float) -> None:
    """The ripples' spectrum (m4) on MKX + 1 by MKY + 1 wave numbers dk apart,
    centred on zero, row by row from the lowest ky (IDLA 3): a peak at each of
    the ripples' wave numbers +-(kb, 0.1 kb)."""
    kb = 2.0 * math.pi / RIPPLE_LENGTH
    width = 0.02
    rows = []
    for jk in range(mky + 1):
        ky = (jk - mky // 2) * dk
        row = []
        for ik in range(mkx + 1):
            kx = (ik - mkx // 2) * dk
            peaks = sum(
                math.exp(-((kx - s * kb) ** 2 + (ky - s * 0.1 * kb) ** 2) / (2.0 * width**2))
                for s in (-1.0, 1.0)
            )
            row.append(12.0 * peaks if peaks > 1.0e-12 else 0.0)
        rows.append(row)
    path.write_text(
        "".join(" ".join(f"{value:.5e}" for value in row) + "\n" for row in rows), encoding="ascii"
    )


def bragg() -> None:
    """BRAGG with each scheme: IBRAG 1 with the spectrum SWBRBOT computes, 2
    with one from a file, and 3, for the full circle at once, also with 40
    frequencies, more than a GPU's 32 lanes, which share them out."""
    bragg_case("bragg-computed", "BRG1", ["BRAGG 1 16 5.0"])
    case = bragg_case("bragg-file", "BRG2", ["BRAGG 2 12 5.0 FILE 'ripples.spc' 3 32 32 0.02 0.02"])
    bottom_spectrum(case / "ripples.spc", 32, 32, 0.02)
    bragg_case("bragg-full-circle", "BRG3", ["BRAGG 3 16 3.0"])
    bragg_case("bragg-full-circle-msc40", "BRG4", ["BRAGG 3 16 3.0"], msc=40)


# The basin: 1200 m by 600 m on 50 m meshes, 30 m deep at its western
# boundary, where the waves come in, and 5 m at its eastern end, with a
# breakwater across its middle for the obstacles.
BASIN_LX, BASIN_LY, BASIN_DX = 1200.0, 600.0, 50.0
BASIN_MX, BASIN_MY = round(BASIN_LX / BASIN_DX), round(BASIN_LY / BASIN_DX)
BASIN_FIELD = f"REGULAR 0.0 0.0 0.0 {BASIN_MX} {BASIN_MY} {BASIN_DX:.1f} {BASIN_DX:.1f}"
BREAKWATER = "LINE 600.0 100.0 600.0 500.0"
# In front of the breakwater, behind it, beside it and behind its end.
BASIN_POINTS = [(400.0, 300.0), (800.0, 300.0), (800.0, 40.0), (1000.0, 520.0)]


def basin_depth(x: float, y: float) -> float:
    return 30.0 - 25.0 * x / BASIN_LX + 1.5 * math.sin(math.pi * y / BASIN_LY)


def basin(
    name: str,
    project: str,
    commands: list[str],
    *,
    spectrum: tuple[int, float, float, int] = (NDIR, FLOW, FHIGH, MSC),
    numeric: str = "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 10",
    inputs: Sequence[str] = (),
    depth: Callable[[float, float], float] = basin_depth,
    outputs: Sequence[str] = (),
    sector: tuple[float, float] | None = None,
    maxerr: int | None = None,
) -> Path:
    """The basin with waves from the west, the input grids and commands
    given, NUMERIC as given, and the outputs given beside the table and the
    spectra at the points; its directions a sector from the first direction
    of sector to the second if given, and SET's MAXERR if given."""
    ndir, flow, fhigh, msc = spectrum
    directions = f"SECTOR {sector[0]:.1f} {sector[1]:.1f} {ndir}" if sector else f"CIRCLE {ndir}"
    level = f"SET LEVEL 0.0 MAXERR {maxerr} NAUTICAL" if maxerr else "SET LEVEL 0.0 NAUTICAL"
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{project}'",
            level,
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.0 0.0 0.0 {BASIN_LX:.1f} {BASIN_LY:.1f} {BASIN_MX} {BASIN_MY} "
            f"{directions} {flow} {fhigh} {msc}",
            f"INPGRID BOTTOM {BASIN_FIELD}",
            "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
            *inputs,
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 270.0 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            *commands,
            numeric,
            f"POINTS 'OP' {generate.coordinates(BASIN_POINTS)}",
            "TABLE 'OP' NOHEAD 'OP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "SPEC 'OP' SPEC1D 'OP.sp1'",
            *outputs,
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(
        case / "basin.bot", grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, depth)
    )
    return case


def basin_field(case: Path, name: str, value: Callable[[float, float], float]) -> None:
    generate.write_bottom(case / name, grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, value))


def continued(words: list[str], per_line: int = 10) -> str:
    """Words on lines of per_line, joined by SWAN's continuation mark."""
    lines = [" ".join(words[i : i + per_line]) for i in range(0, len(words), per_line)]
    return " &\n".join(lines)


def obstacles() -> None:
    """The obstacles' options that no case runs: transmission that depends on
    frequency (TRANS1D) or on frequency and direction (TRANS2D), the
    infragravity waves an obstacle radiates (FIG), with parameters uniform or
    from input grids (HSS, TSS, DSS), reflection that depends on frequency
    (RFD), and freeboard, of a dam or a quay."""
    msc = MSC + 1
    trans1d = [f"{0.9 - 0.8 * k / (msc - 1):.3f}" for k in range(msc)]
    basin("obstacle-trans1d", "TR1D", [f"OBSTACLE TRANS1D {continued(trans1d)} {BREAKWATER}"])
    trans2d = [
        f"{0.2 + 0.6 * abs(math.cos(2.0 * math.pi * (i + 0.5) / NDIR)) * (1.0 - k / (msc - 1)):.3f}"
        for i in range(NDIR)
        for k in range(msc)
    ]
    basin("obstacle-trans2d", "TR2D", [f"OBSTACLE TRANS2D {continued(trans2d)} {BREAKWATER}"])
    # Infragravity waves need a frequency grid from 0.01 Hz.
    infragravity = (NDIR, 0.01, FHIGH, 30)
    basin(
        "obstacle-fig",
        "FIG",
        [f"OBSTACLE FIG 0.01 1.5 8.0 270.0 2.0 0.015 1.5 {BREAKWATER}"],
        spectrum=infragravity,
    )
    case = basin(
        "obstacle-fig-fields",
        "FIGF",
        [f"OBSTACLE FIG 0.01 {BREAKWATER}"],
        spectrum=infragravity,
        inputs=[
            f"INPGRID HSS {BASIN_FIELD}",
            "READINP HSS 1.0 'hss.dat' 3 0 FREE",
            f"INPGRID TSS {BASIN_FIELD}",
            "READINP TSS 1.0 'tss.dat' 3 0 FREE",
            f"INPGRID DSS {BASIN_FIELD}",
            "READINP DSS 1.0 'dss.dat' 3 0 FREE",
        ],
    )
    basin_field(case, "hss.dat", lambda x, y: 1.2 + 0.4 * y / BASIN_LY)
    basin_field(case, "tss.dat", lambda x, y: 7.0 + 2.0 * x / BASIN_LX)
    basin_field(case, "dss.dat", lambda x, y: 260.0 + 20.0 * y / BASIN_LY)
    basin(
        "obstacle-rfd",
        "RFD",
        [f"OBSTACLE TRANSM 0.3 REFL 0.5 RSPEC RFD 0.565 0.75 -21.0 0.066 {BREAKWATER}"],
    )
    # SWAN applies the freeboard's factors only to constant coefficients.
    basin("obstacle-freeboard", "FREE", [f"OBSTACLE TRANSM 0.5 FREEBOARD 0.8 1.2 0.9 {BREAKWATER}"])
    basin(
        "obstacle-quay",
        "QUAY",
        [f"OBSTACLE TRANSM 0.1 REFL 0.7 FREEBOARD 0.4 1.0 1.0 QUAY {BREAKWATER}"],
    )


def fields() -> None:
    """Input grids that no case reads: the friction coefficient, the wind's
    components on grids of their own, and the air-sea temperature
    difference, which only output reads."""
    case = basin(
        "friction-field",
        "FRIC",
        [],
        inputs=[f"INPGRID FRICTION {BASIN_FIELD}", "READINP FRICTION 1.0 'friction.dat' 3 0 FREE"],
    )
    basin_field(case, "friction.dat", lambda x, y: 0.038 + 0.04 * x / BASIN_LX)
    case = basin(
        "wind-components",
        "WXWY",
        [],
        inputs=[
            f"INPGRID WX {BASIN_FIELD}",
            f"INPGRID WY {BASIN_FIELD}",
            "READINP WIND 1.0 'wind.dat' 3 0 FREE",
        ],
    )
    generate.write_bottom(
        case / "wind.dat",
        grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y: 8.0 + 4.0 * x / BASIN_LX)
        + grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y: 3.0 * y / BASIN_LY),
    )
    case = basin(
        "astd-field",
        "ASTD",
        ["BLOCK 'COMPGRID' NOHEADER 'astd.mat' LAYOUT 1 ASTD HSIGN"],
        inputs=[f"INPGRID ASTD {BASIN_FIELD}", "READINP ASTD 1.0 'astd.dat' 3 0 FREE"],
    )
    basin_field(case, "astd.dat", lambda x, y: -2.0 + 4.0 * x / BASIN_LX)


STOPC = "STOPC 0.005 0.01 0.005 99.5 STATIONARY 10"


def current_case(
    name: str,
    project: str,
    commands: list[str],
    numeric: str,
    spectrum: tuple[int, float, float, int] = (NDIR, FLOW, FHIGH, MSC),
) -> Path:
    """The basin with a current against the waves, strengthening eastward
    until it blocks the shortest of them, and a cross-flow."""
    case = basin(
        name,
        project,
        commands,
        spectrum=spectrum,
        numeric=numeric,
        inputs=[f"INPGRID CURRENT {BASIN_FIELD}", "READINP CURRENT 1.0 'current.dat' 3 0 FREE"],
    )
    generate.write_bottom(
        case / "current.dat",
        grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y: -0.2 - 1.3 * x / BASIN_LX)
        + grid_rows(
            BASIN_MX,
            BASIN_MY,
            BASIN_DX,
            BASIN_DX,
            lambda x, y: 0.3 * math.sin(math.pi * x / BASIN_LX),
        ),
    )
    return case


def numerics() -> None:
    """Frequency shifting in a current with the implicit scheme in frequency
    space, its parameters and the limits on the propagation velocities in
    theta and sigma (CT, CS), and with the explicit one (SIGEXPL), which
    marks some bins blocked and propagates others, also with 40 frequencies
    and without the shift; a current faster than the shortest waves; and the
    set-up's solver (NUMERIC SETUP). The filter (FIL) is physics/current-filter."""
    current_case(
        "current-sigimpl",
        "SIGI",
        [],
        f"NUMERIC {STOPC} SIGIMPL 0.6 1.E-4 1.E-4 0 25 CTHETA 0.8 CSIGMA 0.7",
    )
    current_case("current-sigexpl", "SIGE", [], f"NUMERIC {STOPC} SIGEXPL 0.5 0.5")
    current_case(
        "current-sigexpl-msc40",
        "SIG4",
        [],
        f"NUMERIC {STOPC} SIGEXPL 0.5 0.5",
        spectrum=(NDIR, FLOW, FHIGH, 40),
    )
    # Without the frequency shift, STRSSB marks no bin blocked, and SOLMT1
    # reads them as their array starts, all false.
    current_case(
        "current-sigexpl-noshift", "SIGN", ["OFF FSHIFT"], f"NUMERIC {STOPC} SIGEXPL 0.5 0.5"
    )
    # A current faster than the shortest waves' group velocity, across the
    # basin: in a sweep, their frequencies propagate in every direction, the
    # others in sectors across the first direction, so the sweep's range of
    # directions is longer than the circle of 36.
    case = basin(
        "current-sectors",
        "SECT",
        [],
        spectrum=(36, FLOW, FHIGH, MSC),
        inputs=[f"INPGRID CURRENT {BASIN_FIELD}", "READINP CURRENT 1.0 'current.dat' 3 0 FREE"],
    )
    generate.write_bottom(
        case / "current.dat",
        grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y: 1.8)
        + grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y: 1.8),
    )
    basin("setup-numeric", "STUP", ["SETUP"], numeric=f"NUMERIC {STOPC} SETUP 1.E-5 0 60")


def beach_depth(x: float, y: float) -> float:
    """A beach: the bed rises out of the water in the east of the basin."""
    return 6.0 - 7.0 * x / BASIN_LX + 0.5 * math.sin(math.pi * y / BASIN_LY)


def diffraction_and_setup() -> None:
    """Diffraction around the breakwater without the reduction of the
    propagation velocities (CGMOD 0), and with it in a current; and the
    set-up on a beach, which floods points that were dry as it rises over
    the iterations."""
    breakwater = f"OBSTACLE TRANSM 0.0 {BREAKWATER}"
    basin("diffraction-cgmod0", "DIF0", ["DIFFRACTION 1 0.2 5 0", breakwater])
    current_case(
        "diffraction-current", "DIFC", ["DIFFRACTION 1 0.2 5 1", breakwater], f"NUMERIC {STOPC}"
    )
    basin(
        "setup-wetdry",
        "WTDR",
        ["SETUP"],
        numeric="NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 15",
        depth=beach_depth,
        outputs=["BLOCK 'COMPGRID' NOHEAD 'setup.dat' LAY 3 SETUP DEPTH"],
    )


def series(case: Path, name: str, times: int, value: Callable[[int, float, float], float]) -> None:
    """A field on the basin's input grid at each of `times` times, with a
    heading line before each, as READINP reads it with NHEDT 1."""
    lines = []
    for t in range(times):
        lines.append(f"time level {t + 1}")
        rows = grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, lambda x, y, t=t: value(t, x, y))
        lines.extend(" ".join(f"{v:.3f}" for v in row) for row in rows)
    (case / name).write_text("\n".join(lines) + "\n", encoding="ascii")


def mud_sandl() -> None:
    """Mud in a nonstationary run, whose S&L scheme takes the old time
    level's group velocities from the old depths and layers of mud: a tide,
    and a layer of mud that thickens, both changing in time."""
    when = "NONSTATIONARY 20240101.000000 1 MIN 20240101.000300"
    every_minute = "OUTPUT 20240101.000000 1 MIN"
    case = write_case(
        "mud-sandl",
        [
            "PROJECT 'BCU' 'MSL'",
            "SET LEVEL 0.0 NAUTICAL",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.0 0.0 0.0 {BASIN_LX:.1f} {BASIN_LY:.1f} {BASIN_MX} {BASIN_MY} "
            f"CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"INPGRID BOTTOM {BASIN_FIELD}",
            "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
            f"INPGRID WLEVEL {BASIN_FIELD} {when}",
            "READINP WLEVEL 1.0 'wlev.dat' 3 0 1 FREE",
            f"INPGRID MUDLAYER {BASIN_FIELD} {when}",
            "READINP MUDLAYER 1.0 'mud.dat' 3 0 1 FREE",
            "MUD 0.5 1300. 0.0076",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 270.0 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            f"POINTS 'OP' {generate.coordinates(BASIN_POINTS)}",
            f"TABLE 'OP' HEADER 'OP.tbl' TIME TSEC HSIGN RTP TM01 DIR DSPR DEPTH {every_minute}",
            f"SPEC 'OP' SPEC1D 'OP.sp1' {every_minute}",
            "COMPUTE NONSTATIONARY 20240101.000000 10 SEC 20240101.000300",
            "STOP",
        ],
    )
    generate.write_bottom(
        case / "basin.bot", grid_rows(BASIN_MX, BASIN_MY, BASIN_DX, BASIN_DX, basin_depth)
    )
    series(
        case, "wlev.dat", 4, lambda t, x, y: 0.4 * math.sin(math.pi * t / 6.0) - 0.1 * x / BASIN_LX
    )
    series(case, "mud.dat", 4, lambda t, x, y: (0.1 + 0.05 * t) * (0.5 + 0.5 * x / BASIN_LX))


def ice_and_turbulence() -> None:
    """Sea ice from a coupled ice model (CICE, with or without ADCICE), which
    stand-alone SWAN only reports, the deprecated IC4M2 (Rogers' R19), and
    turbulence from the current (TURBULENCE CURRENT)."""
    basin("cice", "CICE", ["CICE"])
    basin("cice-adcice", "CICA", ["CICE ADCICE 60.0"])
    basin("ic4m2", "IC42", ["IC4M2 0.5 0.0 0.0 1.06E-3 0.0 2.3E-2 0.0 0.0"])
    current_case(
        "turbulence-current", "TURB", ["TURBULENCE 0.01 CURRENT 0.004"], f"NUMERIC {STOPC}"
    )


def sinks() -> None:
    """The dissipation by vegetation, mud, turbulence and sea ice where the
    options' decks don't take it: three layers of vegetation after Suzuki
    (IVEG 1), whose top lies above the water in the east, within the layers
    in the middle and below it in the west; Jacobsen's canopy (IVEG 2), with
    a density of plants that varies; and mud of varying thickness,
    turbulence and sea ice together. The last two have 40 frequencies, more
    than a GPU's 32 lanes, which share them out. Then vegetation of an IVEG
    that SVEG has no formula for."""
    basin(
        "vegetation-layers",
        "VEG1",
        ["VEGETATION 1 6.0 0.01 50 0.5 2.0 0.005 100 0.4 2.0 0.003 200 0.3"],
    )
    case = basin(
        "vegetation-canopy",
        "VEG2",
        [
            "VEGETATION 2 8.0 0.01 50 0.5",
            f"INPGRID NPLANTS {BASIN_FIELD}",
            "READINP NPLANTS 1.0 'nplants.dat' 3 0 FREE",
        ],
        spectrum=(NDIR, FLOW, FHIGH, 40),
    )
    basin_field(case, "nplants.dat", lambda x, y: 20.0 + 60.0 * x / BASIN_LX)
    case = basin(
        "mud-ice-turbulence",
        "MIT",
        [
            "MUD 0.5 1300. 0.0076",
            f"INPGRID MUDLAYER {BASIN_FIELD}",
            "READINP MUDLAYER 1.0 'mud.dat' 3 0 FREE",
            "TURBULENCE 0.01",
            f"INPGRID TURBVISC {BASIN_FIELD}",
            "READINP TURBVISC 1.0 'turb.dat' 3 0 FREE",
            "ICE 0.5 0.1",
            "SICE R21B",
        ],
        spectrum=(NDIR, FLOW, FHIGH, 40),
    )
    basin_field(case, "mud.dat", lambda x, y: 0.3 * x / BASIN_LX)
    basin_field(case, "turb.dat", lambda x, y: 0.001 + 0.002 * y / BASIN_LY)
    # An IVEG that SWREAD takes but SVEG has no formula for: SWAN's rate is
    # then its zeroed local, no dissipation.
    basin("vegetation-iveg3", "VEG3", ["VEGETATION 3 6.0 0.01 50 0.5"])


# The node of the depths with the exception value in bragg-file-mud.
BRAGG_HOLE = (400.0, 60.0)


def bragg_mud() -> None:
    """IBRAG 1 with its bottom spectrum from a file, which BRAGG reads in
    layout 1 and then, given again, in layout 4, which replaces it; mud of
    varying thickness, which SWFBXY takes at each point; and the exception
    value at one node of the depths. The computational grid lies 3 m off the
    depths' grid, so that each of its points is near the far corner of its
    cell of depths: the point by that node stays active, but its region of
    NREG 2, the node alone, has no depth, so SWBRBOT makes it a dry point
    with the exception value as its depth."""
    spectrum = "'ripples.spc' {} 32 32 0.02 0.02"
    case = bragg_case(
        "bragg-file-mud",
        "BRGM",
        [
            f"BRAGG 1 2 5.0 FILE {spectrum.format(1)}",
            f"BRAGG 1 2 5.0 FILE {spectrum.format(4)}",
            "MUD 0.3 1300. 0.0076",
            "INPGRID MUDLAYER REGULAR 0.0 0.0 0.0 30 12 20.0 20.0",
            "READINP MUDLAYER 1.0 'mud.dat' 3 0 FREE",
        ],
        origin=3.0,
        exception=" EXCEPTION -99.0",
        depth=lambda x, y: -99.0 if (x, y) == BRAGG_HOLE else ripples(x, y),
    )
    bottom_spectrum(case / "ripples.spc", 32, 32, 0.02)
    generate.write_bottom(
        case / "mud.dat", grid_rows(30, 12, 20.0, 20.0, lambda x, y: 0.05 + 0.3 * x / BRAGG_LX)
    )


def mud_extreme() -> None:
    """Mud along the basin's eastern end, of 10,000 kg/m3 and 100 m2/s under
    water of 1.E6 m2/s, where Ng's wave number times the depth exceeds 35
    for waves whose own is under 10: KSCIP2 then takes the limit of
    2 kd / sinh(2 kd)."""
    case = basin(
        "mud-extreme",
        "MUDX",
        [
            "MUD 0.05 10000. 100. 1025. 1.E6",
            f"INPGRID MUDLAYER {BASIN_FIELD}",
            "READINP MUDLAYER 1.0 'mud.dat' 3 0 FREE",
        ],
    )
    basin_field(case, "mud.dat", lambda x, y: 0.05 if x >= 1100.0 else 0.0)


def setup_case(
    name: str,
    project: str,
    grid: tuple[int, int, float],
    depth: Callable[[float, float], float],
    commands: Sequence[str],
    numeric: str,
    maxerr: int | None = None,
) -> Path:
    """The set-up on a grid of mx by my meshes of dx, with the boundaries and
    SETUP in commands, NUMERIC as given, and SET's MAXERR if given."""
    mx, my, dx = grid
    level = f"SET LEVEL 0.0 MAXERR {maxerr} NAUTICAL" if maxerr else "SET LEVEL 0.0 NAUTICAL"
    points = [(dx * mx * f, dx * my / 2.0) for f in (0.25, 0.5, 0.75)]
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{project}'",
            level,
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.0 0.0 0.0 {dx * mx:.1f} {dx * my:.1f} {mx} {my} "
            f"CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"INPGRID BOTTOM REGULAR 0.0 0.0 0.0 {mx} {my} {dx:.1f} {dx:.1f}",
            "READINP BOTTOM 1.0 'setup.bot' 3 0 FREE",
            *commands,
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            numeric,
            f"POINTS 'SP' {generate.coordinates(points)}",
            "TABLE 'SP' NOHEAD 'SP.tbl' HSIGN RTP DIR SETUP DEPTH",
            "BLOCK 'COMPGRID' NOHEAD 'setup.dat' LAY 3 SETUP DEPTH",
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(case / "setup.bot", grid_rows(mx, my, dx, dx, depth))
    return case


def channelled_beach(x: float, y: float) -> float:
    """A beach rising out of the water westward, dry along x = 0, cut by
    channels 1.5 m deep and one mesh wide: along y = 240 m from x = 20 m,
    and along x = 60 m from y = 100 m to 400 m."""
    beach = -1.5 + 9.0 * x / 800.0
    if (y == 240.0 and x >= 20.0) or (x == 60.0 and 100.0 <= y <= 400.0):
        return max(1.5, beach)
    return beach


def setup_solver() -> None:
    """The set-up's solver on grids of each size SETUP2D relaxes by. On 81
    points, fewer than 100, shallowest in the north-west where the waves from
    the south-east break, it stops after 3 iterations short of convergence,
    writing its residual after each (NUMERIC SETUP outp 2). On 1066 points,
    more than 1000, a beach dry along the grid's west side, into which
    channels one mesh wide run from the east and from the north, it
    converges, writing its residuals (outp 3). Then a flat bed with one
    shallow point, where the solver takes no iterations (niter 0) and the
    set-up is lowered to -0.3 m at the deepest point (SETUP -0.3): that dries
    the shallow point, which keeps its set-up, since its neighbours were all
    lowered too and none floods it, and the solver's first iteration would
    have zeroed it, an error that MAXERR 2 lets the run go past."""
    stopc = "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY"
    setup_case(
        "setup-small",
        "STSM",
        (8, 8, 25.0),
        lambda x, y: 1.0 + 2.5 * (x + 200.0 - y) / 200.0,
        [
            "BOUNDSPEC SIDE E CCW CONSTANT PAR 1.0 6.0 135.0 20.0",
            "BOUNDSPEC SIDE S CCW CONSTANT PAR 1.0 6.0 135.0 20.0",
            "SETUP",
        ],
        f"{stopc} 10 SETUP 1.E-5 2 3",
    )
    setup_case(
        "setup-large",
        "STLG",
        (40, 25, 20.0),
        channelled_beach,
        ["BOUNDSPEC SIDE E CCW CONSTANT PAR 1.2 8.0 90.0 20.0", "SETUP"],
        f"{stopc} 10 SETUP 1.E-5 3 500",
    )
    setup_case(
        "setup-dry",
        "STDR",
        (20, 10, 20.0),
        lambda x, y: 0.2 if (x, y) == (200.0, 100.0) else 2.0,
        ["BOUNDSPEC SIDE E CCW CONSTANT PAR 0.5 6.0 90.0 20.0", "SETUP -0.3"],
        f"{stopc} 3 SETUP 1.E-5 0 0",
        maxerr=2,
    )


def diffraction_curvilinear() -> None:
    """Diffraction on a curvilinear grid in spherical coordinates, its meshes
    about 10 m, an eighth of the waves' length, so that past the end of a
    breakwater the energy changes between neighbours fast enough for DIFPAR
    to set the diffraction parameter to 0 where its square root's argument
    is negative."""
    mx, my = 30, 20
    lon0, lat0, dlon, dlat = 4.0, 52.0, 0.00015, 0.00009

    def point(i: float, j: float) -> tuple[float, float]:
        return (
            lon0 + dlon * (i + 0.3 * math.sin(math.pi * j / my)),
            lat0 + dlat * (j + 0.2 * math.sin(math.pi * i / mx)),
        )

    def text(pairs: Sequence[tuple[float, float]]) -> str:
        return " &\n".join(f"{x:.7f} {y:.7f}" for x, y in pairs)

    case = write_case(
        "diffraction-curvilinear",
        [
            "PROJECT 'BCU' 'DIFS'",
            "SET LEVEL 0.0 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL",
            f"CGRID CURVILINEAR {mx} {my} CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my}",
            "READINP BOTTOM 1.0 'curv.bot' 3 0 FREE",
            f"BOUNDSPEC SEGMENT IJ 0 0 0 {my} CONSTANT PAR 0.5 10.0 270.0 10.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            f"OBSTACLE TRANSM 0.0 LINE {text([point(10.5, -1.0), point(10.5, 12.0)])}",
            "DIFFRACTION 1 0.2 1 1",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 10",
            f"POINTS 'DP' {text([point(15.0, 15.0), point(20.0, 10.0), point(25.0, 5.0)])}",
            "TABLE 'DP' NOHEAD 'DP.tbl' HSIGN RTP DIR DSPR",
            "COMPUTE",
            "STOP",
        ],
    )
    rows = [[point(i, j) for i in range(mx + 1)] for j in range(my + 1)]
    (case / "grid.crd").write_text(
        "".join(" ".join(f"{p[0]:.7f}" for p in row) + "\n" for row in rows)
        + "".join(" ".join(f"{p[1]:.7f}" for p in row) + "\n" for row in rows),
        encoding="ascii",
    )
    generate.write_bottom(case / "curv.bot", [[8.0] * (mx + 1) for _ in range(my + 1)])


def obstacle_details() -> None:
    """Obstacles that no case crosses: dams after d'Angremond and Van der Meer
    with a crest of no width, and with one 4 m under water and 15 m wide,
    about 10 of the waves' heights, between SWTRCF's narrow and wide crests;
    and a reflecting obstacle of three corners, whose second side the links
    cross. Then on a sector of directions, for which SWAN reports reflection
    and FIG's source as errors that MAXERR 3 lets the run go past, a
    reflecting obstacle and FIG's, with a directional spreading (DD) of 20,
    for which SWTRCF approximates its normalisation as for large powers."""
    basin(
        "obstacle-shapes",
        "OBSH",
        [
            "OBSTACLE DAM DANGREMOND 0.5 30.0 0.0 LINE 425.0 50.0 425.0 250.0",
            "OBSTACLE DAM DANGREMOND -4.0 30.0 15.0 LINE 425.0 350.0 425.0 550.0",
            "OBSTACLE TRANSM 0.3 REFL 0.5 LINE 825.0 100.0 825.0 300.0 1025.0 300.0",
        ],
    )
    basin(
        "obstacle-sector",
        "OBSE",
        [
            "OBSTACLE TRANSM 0.3 REFL 0.5 LINE 500.0 100.0 800.0 400.0",
            "OBSTACLE FIG 0.01 1.5 8.0 270.0 20.0 0.015 1.5 LINE 1000.0 100.0 1000.0 500.0",
        ],
        spectrum=(20, 0.01, FHIGH, 30),
        sector=(150.0, 300.0),
        maxerr=3,
    )


def refused(case: Path, reason: str) -> Path:
    (case / "cuda-refuses").write_text(f"{reason}\n", encoding="ascii")
    return case


def diffraction_test() -> None:
    """Diffraction behind the breakwater with test points, at which DIFPAR
    writes its parameters at any TEST level."""
    basin(
        "diffraction-test",
        "DIFT",
        [
            "DIFFRACTION 1 0.2 5 1",
            f"OBSTACLE TRANSM 0.0 {BREAKWATER}",
            "TEST 1,0 POINTS IJ 14 6 16 2",
        ],
    )


def test_output() -> None:
    """SWAN's test output at level 140, at test points beside four obstacles:
    a quay with freeboard; a submerged dam after Goda that also reflects,
    more than the waves it lets through leave room for (Kt^2 + Kr^2 above 1,
    an error that MAXERR 3 lets the run go past); a dam after d'Angremond and
    Van der Meer; and one that reflects diffusely (RDIFF); with vegetation,
    turbulence and Bragg scattering of IBRAG 3 at the points too."""
    mx, my, dx = 20, 10, 20.0
    case = write_case(
        "test-output",
        [
            "PROJECT 'BCU' 'TEST'",
            "SET LEVEL 0.0 MAXERR 3 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.0 0.0 0.0 {dx * mx:.1f} {dx * my:.1f} {mx} {my} "
            "CIRCLE 12 0.05 0.5 12",
            f"INPGRID BOTTOM REGULAR 0.0 0.0 0.0 {mx} {my} {dx:.1f} {dx:.1f}",
            "READINP BOTTOM 1.0 'flat.bot' 3 0 FREE",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 7.0 270.0 20.0",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            "VEGETATION 1 0.5 0.01 50 0.5",
            "TURBULENCE 0.01",
            "BRAGG 3 2 5.0 FILE 'ripples.spc' 3 8 8 0.1 0.1",
            "OBSTACLE TRANSM 0.1 REFL 0.7 FREEBOARD 0.4 1.0 1.0 QUAY LINE 110.0 10.0 110.0 70.0",
            "OBSTACLE DAM -1.0 REFL 0.9 LINE 110.0 130.0 110.0 190.0",
            "OBSTACLE DAM DANGREMOND 0.5 30.0 4.0 LINE 210.0 10.0 210.0 70.0",
            "OBSTACLE TRANSM 0.3 REFL 0.5 RDIFF 2 LINE 210.0 130.0 210.0 190.0",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STATIONARY 2",
            "TEST 140,0 POINTS IJ 6 2 6 8 11 2 11 8",
            "POINTS 'TP' 300.0 100.0 380.0 100.0",
            "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP DIR DSPR",
            "COMPUTE",
            "STOP",
        ],
    )
    generate.write_bottom(case / "flat.bot", grid_rows(mx, my, dx, dx, lambda x, y: 8.0))
    bottom_spectrum(case / "ripples.spc", 8, 8, 0.1)
    refused(case, "TEST level 140 (the GPU runs levels below 10)")


def reader_errors() -> None:
    """Input errors and warnings of slice C's commands; SWAN stops before
    computing. In 1-D mode, where obstacles are an error: obstacles with each
    coefficient out of range, too few transmission coefficients, a power of
    RDIFF negative and one not whole, RFD rising with frequency, freeboard's
    shape parameters negative or small, and an obstacle of one corner; then
    a bottom spectrum file with text where a number should be. In spherical
    coordinates, where set-up is an error: unknown keywords of CICE and
    SICE, TURBULENCE CURRENT after the turbulent viscosity was read, two
    layers of vegetation for IVEG 2, then one with every value negative; and
    a bottom spectrum file that ends early. The number of an obstacle's
    transmission coefficients is never 0: a deck can't give none, as SWAN
    then deallocates its list's last item, which it never allocated."""
    line = "LINE 400.0 -10.0 400.0 10.0"
    case = write_case(
        "obstacle-errors",
        [
            "PROJECT 'BCU' 'OBER'",
            "SET LEVEL 0.0 MAXERR 3 NAUTICAL",
            "MODE STATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.0 0.0 0.0 800.0 0.0 80 0 CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"OBSTACLE TRANSM 1.5 {line}",
            f"OBSTACLE TRANS1D 1.5 0.5 0.5 {line}",
            f"OBSTACLE TRANS2D 1.5 0.5 {line}",
            f"OBSTACLE TRANSM 0.5 REFL 1.5 {line}",
            f"OBSTACLE TRANSM 0.5 REFL 0.5 RDIFF -1 {line}",
            f"OBSTACLE TRANSM 0.5 REFL 0.5 RDIFF 1.5 {line}",
            f"OBSTACLE TRANSM 0.5 REFL 0.5 RFD 0.565 0.75 21.0 0.066 {line}",
            f"OBSTACLE TRANSM 0.5 FREEBOARD 1.0 -1.0 1.0 {line}",
            f"OBSTACLE TRANSM 0.5 FREEBOARD 1.0 0.05 1.0 {line}",
            f"OBSTACLE TRANSM 0.5 FREEBOARD 1.0 1.0 0.05 {line}",
            "OBSTACLE TRANSM 0.5 LINE 400.0 0.0",
            "BRAGG 1 2 5.0 FILE 'bad.spc' 3 2 2 0.1 0.1",
            "STOP",
        ],
    )
    (case / "bad.spc").write_text("1.0 2.0 x\n", encoding="ascii")
    case = write_case(
        "environment-errors",
        [
            "PROJECT 'BCU' 'ENER'",
            "SET LEVEL 0.0 MAXERR 2 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL",
            f"CGRID REGULAR 4.0 52.0 0.0 0.2 0.12 20 12 CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            "SETUP",
            "CICE BOGUS",
            "SICE BOGUS",
            "INPGRID TURBVISC REGULAR 4.0 52.0 0.0 20 12 0.01 0.01",
            "READINP TURBVISC 1.0 'turb.dat' 3 0 FREE",
            "TURBULENCE 0.01 CURRENT 0.004",
            "VEGETATION 2 1.0 0.01 50 0.5 0.8 0.02 60 0.6",
            "VEGETATION 1 -2.0 -0.01 0 -0.5",
            "BRAGG 1 2 5.0 FILE 'short.spc' 3 2 2 0.1 0.1",
            "STOP",
        ],
    )
    generate.write_bottom(case / "turb.dat", [[0.001] * 21 for _ in range(13)])
    (case / "short.spc").write_text("1.0 2.0 3.0\n4.0 5.0 6.0\n", encoding="ascii")


def main() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    bragg()
    obstacles()
    fields()
    numerics()
    diffraction_and_setup()
    mud_sandl()
    ice_and_turbulence()
    sinks()
    bragg_mud()
    mud_extreme()
    setup_solver()
    diffraction_curvilinear()
    obstacle_details()
    test_output()
    diffraction_test()
    reader_errors()


if __name__ == "__main__":
    main()
