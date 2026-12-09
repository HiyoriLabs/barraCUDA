# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the nonstationary corpus in tests/corpus/nonstationary/.

Each case runs SWAN in nonstationary mode on the grids and bathymetry of the
synthetic corpus (generate.py), with analytic inputs that change in time:
boundary parameters (TPAR), wind, water level and current fields, read from
one file or a series of files, and a nest file of boundary spectra at several
times. Between them the cases run the time loop with the S&L scheme (with and
without the wave age of GSE), BSBT, and SORDUP in stationary steps, and with
the action densities left as they start (MODE NOUPDATE); start from the
default state (SWINCO), zero, wave parameters with a mean or a peak period,
and hotstart files, which they write and read back within one run; give time
steps and intervals in seconds, minutes, hours and days; and write their
output at a series of times. A case's `cuda-refuses` names what the CUDA
backend refuses in it.

Run from the repository root:

    python3 tests/corpus/nonstationary.py
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import generate as synthetic

ROOT = Path(__file__).resolve().parent / "nonstationary"

# The computational spectral grid: coarser than the synthetic corpus's, so
# that the cases' many time steps stay quick.
SPECTRAL = "CIRCLE 24 0.04 1.0 24"
START = datetime(2024, 1, 1)

# The spectra of the nest file, coarser still, which SWAN interpolates.
NEST_FREQS = [0.04 * (1.0 / 0.04) ** (k / 11) for k in range(12)]
NEST_DIRS = [15.0 + 30.0 * k for k in range(12)]

# An input grid of 5 x 4 points over the outer grid, for wind and currents.
COARSE = (4, 3, 1250.0, 1000.0)

Field = Callable[[int, int, int], float]


def stamp(seconds: int) -> str:
    """The time `seconds` after START, as SWAN reads it."""
    return (START + timedelta(seconds=seconds)).strftime("%Y%m%d.%H%M%S")


def write_case(name: str, commands: list[str], refuses: str | None = None) -> Path:
    """The case's INPUT, and its `cuda-refuses` if the CUDA backend refuses it."""
    case = ROOT / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "INPUT").write_text("\n".join([*commands, "STOP", ""]), encoding="ascii")
    if refuses is not None:
        (case / "cuda-refuses").write_text(refuses + "\n", encoding="ascii")
    return case


def outer_grid(
    project: str, spectral: str = SPECTRAL, settings: str = "", mode: str = "TWODIMENSIONAL"
) -> list[str]:
    """The synthetic outer grid and its bottom, in nonstationary mode, with
    more SET commands' settings and MODE's other options."""
    mx, my, dx = synthetic.OUTER_MX, synthetic.OUTER_MY, synthetic.OUTER_DX
    x0, y0, angle = synthetic.OUTER_X0, synthetic.OUTER_Y0, synthetic.ANGLE
    return [
        f"PROJECT 'BCU' '{project}'",
        "SET LEVEL 0.500 NAUTICAL",
        *([f"SET {settings}"] if settings else []),
        f"MODE NONSTATIONARY {mode}",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {dx * mx:.1f} {dx * my:.1f} "
        f"{mx} {my} {spectral}",
        f"INPGRID BOTTOM REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {mx} {my} {dx:.1f} {dx:.1f} "
        f"EXCEPTION {synthetic.EXCEPTION:.1f}",
        "READINP BOTTOM 1.0 'outer.bot' 3 0 FREE",
    ]


def outer_input(quantity: str, start: int, every: str, end: int) -> str:
    """INPGRID of a quantity on the coarse grid over the outer grid, in time."""
    mx, my, dx, dy = COARSE
    x0, y0, angle = synthetic.OUTER_X0, synthetic.OUTER_Y0, synthetic.ANGLE
    return (
        f"INPGRID {quantity} REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {mx} {my} {dx:.1f} {dy:.1f} "
        f"NONSTATIONARY {stamp(start)} {every} {stamp(end)}"
    )


def outer_files(case: Path, spectra: tuple[int, ...]) -> None:
    """The outer bottom and the constant boundary spectra `spectra` of
    bnd-0.sp2 and bnd-1.sp2."""
    mx, my, dx = synthetic.OUTER_MX, synthetic.OUTER_MY, synthetic.OUTER_DX
    synthetic.write_bottom(
        case / "outer.bot",
        [[synthetic.outer_depth(dx * i, dx * j) for i in range(mx + 1)] for j in range(my + 1)],
    )
    for k in spectra:
        spread = (10.0, 6.0)[k]
        synthetic.write_spectrum(
            case / f"bnd-{k}.sp2", synthetic.jonswap(1.2, 8.0, synthetic.SEAWARD_FROM, spread)
        )


def write_tpar(path: Path, times: list[int]) -> None:
    """Boundary parameters that grow and turn in time."""
    rows = [
        f"{stamp(t)} {1.0 + 0.1 * k:.2f} {8.0 + 0.5 * k:.1f} {100.0 + 5.0 * k:.1f} 20.0"
        for k, t in enumerate(times)
    ]
    path.write_text("TPAR\n" + "\n".join(rows) + "\n", encoding="ascii")


def points(name: str) -> str:
    return f"POINTS '{name}' {synthetic.coordinates(synthetic.inner_points())}"


def outputs(name: str, start: int, every: str) -> list[str]:
    """A table and spectra at the points, and fields on the grid, from start."""
    when = f"OUTPUT {stamp(start)} {every}"
    return [
        points(name),
        f"TABLE '{name}' HEADER '{name}.tbl' TIME TSEC HSIGN RTP TM01 DIR DSPR DEPTH {when}",
        f"SPEC '{name}' SPEC1D '{name}.sp1' {when}",
        f"BLOCK 'COMPGRID' NOHEAD '{name}-field.dat' LAY 4 HSIGN TM01 DIR {when}",
    ]


def write_series(path: Path, mx: int, my: int, times: int, components: list[Field]) -> None:
    """A field on an (mx+1) x (my+1) input grid at each of `times` times: a
    heading line before each time, then each component, rows from y = 0."""
    lines = []
    for t in range(times):
        lines.append(f"time level {t + 1}")
        for component in components:
            lines.extend(
                " ".join(f"{component(t, i, j):.3f}" for i in range(mx + 1)) for j in range(my + 1)
            )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_files(case: Path, name: str, mx: int, my: int, times: int, field: Field) -> None:
    """A scalar field in one file per time, listed in `name`.lst for SERIES."""
    names = []
    for t in range(times):
        names.append(f"{name}-{t + 1}.dat")
        write_series(case / names[-1], mx, my, 1, [lambda _t, i, j, t=t: field(t, i, j)])
    (case / f"{name}.lst").write_text("\n".join(names) + "\n", encoding="ascii")


def wind(which: int) -> Field:
    """A wind field that strengthens and turns in time: x or y component."""

    def component(t: int, i: int, j: int) -> float:
        speed = 9.0 + 1.5 * t + 0.4 * i - 0.3 * j
        direction = math.radians(200.0 + 12.0 * t + 4.0 * j)
        return speed * (math.cos(direction) if which == 0 else math.sin(direction))

    return component


def nested_grid() -> str:
    """NGRID of the synthetic inner grid."""
    x0, y0 = synthetic.to_world(*synthetic.INNER_ORIGIN)
    mx, my, dx = synthetic.INNER_MX, synthetic.INNER_MY, synthetic.INNER_DX
    return (
        f"NGRID 'inner' {x0:.2f} {y0:.2f} {synthetic.ANGLE:.4f} {dx * mx:.1f} {dx * my:.1f} "
        f"{mx} {my}"
    )


def sl_default() -> None:
    """S&L from SWINCO's default state under a uniform wind, with boundary
    parameters that change in time (TPAR), and tables, spectra, fields and
    nest boundaries at a series of times, in each format that marks them."""
    case = write_case(
        "sl-default",
        [
            *outer_grid("NS01"),
            "WIND 12.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd.tpar' 1",
            "BOUNDSPEC SEGMENT IJ 0 0 0 12 CONSTANT FILE 'bnd-1.sp2' 1",
            *outputs("SL", 0, "2 MIN"),
            nested_grid(),
            f"NESTOUT 'inner' 'inner.nst' OUTPUT {stamp(0)} 3 MIN",
            f"TABLE 'SL' SWAN 'SL.swn' HSIGN TM01 DIR OUTPUT {stamp(60)} 3 MIN",
            f"TABLE 'SL' STAB 'SL.stb' HSIGN TM01 DIR OUTPUT {stamp(60)} 3 MIN",
            f"BLOCK 'COMPGRID' NOHEAD 'SL-field.mat' HSIGN DIR OUTPUT {stamp(120)} 2 MIN",
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(360)}",
        ],
    )
    outer_files(case, (1,))
    write_tpar(case / "bnd.tpar", list(range(0, 481, 120)))


def gse_hotstart() -> None:
    """S&L with GSE's wave age and two iterations a time step, from wave
    parameters, under a wind field whose data end before the run does;
    hotfiles written and read back in free format and unformatted."""
    mx, my, _, _ = COARSE
    case = write_case(
        "gse-hotstart",
        [
            *outer_grid("NS02"),
            outer_input("WIND", 0, "2 MIN", 360),
            "READINP WIND 1.0 'wind.dat' 3 0 1 0 FREE",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "PROP GSE 0.5 HR",
            "NUMERIC STOPC NONSTATIONARY 2",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-time.sp2' 1",
            "INITIAL PAR 0.50 6.0 250.0 25.0",
            *outputs("GSE", 0, "1 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(180)}",
            "HOTFILE 'hot-free.dat'",
            "INITIAL HOTSTART 'hot-free.dat'",
            f"COMPUTE NONSTATIONARY {stamp(180)} 1 MIN {stamp(360)}",
            "HOTFILE 'hot-unf.dat' UNFORMATTED",
            "INITIAL HOTSTART SINGLE 'hot-unf.dat' UNFORMATTED",
            f"COMPUTE NONSTATIONARY {stamp(360)} 1 MIN {stamp(540)}",
        ],
    )
    outer_files(case, ())
    write_spectra(
        case / "bnd-time.sp2",
        [(0.0, 0.0)],
        [0, 240, 480],
        lambda k, _p: nest_spectrum(1.0 + 0.3 * k, 8.0 + k, synthetic.SEAWARD_FROM - 5.0 * k),
    )
    write_series(case / "wind.dat", mx, my, 4, [wind(0), wind(1)])


def sordup_steps() -> None:
    """Stationary computations (SORDUP) at two times in nonstationary mode,
    under a wind field that changes in time, then BSBT in time from the last
    of them."""
    mx, my, _, _ = COARSE
    case = write_case(
        "sordup-steps",
        [
            *outer_grid("NS03"),
            outer_input("WIND", 0, "10 MIN", 1200),
            "READINP WIND 1.0 'wind.dat' 3 0 1 0 FREE",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            "BOUNDSPEC SEGMENT IJ 0 0 0 12 CONSTANT FILE 'bnd-1.sp2' 1",
            *outputs("SO", 0, "5 MIN"),
            f"TABLE 'SO' INDEXED 'SO.tbi' TIME HSIGN DIR OUTPUT {stamp(0)} 5 MIN",
            f"COMPUTE STATIONARY {stamp(0)}",
            f"COMPUTE STATIONARY {stamp(600)}",
            "PROP BSBT",
            f"COMPUTE NONSTATIONARY {stamp(600)} 1 MIN {stamp(900)}",
        ],
    )
    outer_files(case, (0, 1))
    write_series(case / "wind.dat", mx, my, 3, [wind(0), wind(1)])


def bsbt_tide_current(
    name: str = "bsbt-tide-current",
    project: str = "NS04",
    numeric: tuple[str, ...] = (),
    end: int = 300,
    refuses: str | None = None,
) -> None:
    """BSBT from SWINCO's default state under a wind field, with a water level
    read from a series of files and a current from one file, all changing in
    time until 4 minutes into the run, and boundary parameters that change in
    time too."""
    mx, my, _, _ = COARSE
    case = write_case(
        name,
        [
            *outer_grid(project),
            outer_input("WIND", 0, "2 MIN", 240),
            "READINP WIND 1.0 'wind.dat' 3 0 1 0 FREE",
            outer_input("WLEVEL", 0, "2 MIN", 240),
            "READINP WLEVEL 1.0 SERIES 'wlev.lst' 3 0 1 FREE",
            outer_input("CURRENT", 0, "2 MIN", 240),
            "READINP CURRENT 1.0 'current.dat' 3 0 1 0 FREE",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "PROP BSBT",
            *numeric,
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd.tpar' 1",
            *outputs("BT", 0, "1 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(end)}",
        ],
        refuses,
    )
    outer_files(case, ())
    write_tpar(case / "bnd.tpar", list(range(0, 301, 150)))
    write_series(case / "wind.dat", mx, my, 3, [wind(0), wind(1)])
    write_files(case, "wlev", mx, my, 3, lambda t, i, j: 0.4 * t - 0.05 * i + 0.03 * j)
    write_series(
        case / "current.dat",
        mx,
        my,
        3,
        [lambda t, i, j: 0.2 * t + 0.05 * j, lambda t, i, j: -0.25 + 0.15 * t - 0.03 * i],
    )


def bsbt_sip_output() -> None:
    """The same for two steps with SIGIMPL's output level 3, at which SWSIP
    writes a summary of each point's solve to PRINT during the sweeps."""
    bsbt_tide_current(
        "bsbt-sip-output",
        "NS12",
        ("NUMERIC SIGIMPL OUTP=3",),
        120,
        "the output of SIGIMPL's solver (OUTP above 0)",
    )


def inner_boundary() -> list[tuple[float, float]]:
    """Every third point of the inner grid's boundary, in NESTOUT's order:
    along x from the origin, up the far side, back along the top and down."""
    mx, my, dx = synthetic.INNER_MX, synthetic.INNER_MY, synthetic.INNER_DX
    mesh = (
        [(k, 0) for k in range(1, mx + 1)]
        + [(mx, k) for k in range(1, my + 1)]
        + [(mx - k, my) for k in range(1, mx + 1)]
        + [(0, my - k) for k in range(1, my + 1)]
    )
    return [
        synthetic.to_world(synthetic.INNER_ORIGIN[0] + dx * i, synthetic.INNER_ORIGIN[1] + dx * j)
        for i, j in mesh[2::3]
    ]


def nest_spectrum(hs: float, tp: float, direction: float) -> list[list[float]]:
    """A JONSWAP spectrum on the nest file's grid, with a cos**20 spread."""
    fp = 1.0 / tp
    rows = []
    for f in NEST_FREQS:
        sigma = 0.07 if f <= fp else 0.09
        peak = 3.3 ** math.exp(-((f - fp) ** 2) / (2.0 * sigma**2 * fp**2))
        rows.append(f**-5 * math.exp(-1.25 * (fp / f) ** 4) * peak)
    weights = [max(math.cos(math.radians(d - direction)), 0.0) ** 20 for d in NEST_DIRS]
    scale = (hs / 4.0) ** 2 / (sum(rows) * 0.05 * sum(weights) * 30.0)
    return [[scale * s * w for w in weights] for s in rows]


def write_spectra(
    path: Path,
    locations: list[tuple[float, float]],
    times: list[int],
    energy: Callable[[int, int], list[list[float]] | None],
) -> None:
    """Spectra at locations at each of times, in SWAN's spectral file format
    on the nest's coarse spectral grid: energy(k, p) at time k and location
    p, or None for NODATA."""
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data produced by BarraCUDA synthetic corpus",
        "TIME                                    time-dependent data",
        "     1                                  time coding option",
        "LOCATIONS                               locations in x-y-space",
        f"{len(locations):6d}                                  number of locations",
        *(f"{x:15.4f} {y:15.4f}" for x, y in locations),
        "AFREQ                                   absolute frequencies in Hz",
        f"{len(NEST_FREQS):6d}                                  number of frequencies",
        *(f"{value:12.6f}" for value in NEST_FREQS),
        "NDIR                                    spectral nautical directions in degr",
        f"{len(NEST_DIRS):6d}                                  number of directions",
        *(f"{value:12.4f}" for value in NEST_DIRS),
        "QUANT",
        "     1                                  number of quantities in table",
        "VaDens                                  variance densities in m2/Hz/degr",
        "m2/Hz/degr                              unit",
        "   -0.9900E+02                          exception value",
    ]
    for k, t in enumerate(times):
        lines.append(f"{stamp(t):<40}date and time")
        for p in range(len(locations)):
            spectrum = energy(k, p)
            if spectrum is None:
                lines.append("NODATA")
                continue
            factor = max(max(row) for row in spectrum) / 99999.0
            lines.extend(["FACTOR", f"{factor:16.8E}"])
            lines.extend(
                " ".join(f"{round(value / factor):6d}" for value in row) for row in spectrum
            )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_nest(path: Path, times: list[int]) -> None:
    """Spectra at the inner boundary at each time: JONSWAP spectra from the
    sea, growing in time; NODATA on land."""
    locations = inner_boundary()
    angle = math.radians(synthetic.ANGLE)

    def energy(k: int, p: int) -> list[list[float]] | None:
        # The location in outer-grid coordinates, for its depth.
        dx, dy = locations[p][0] - synthetic.OUTER_X0, locations[p][1] - synthetic.OUTER_Y0
        xg = dx * math.cos(angle) + dy * math.sin(angle)
        yg = -dx * math.sin(angle) + dy * math.cos(angle)
        if synthetic.outer_depth(xg, yg) <= 0.0:
            return None
        hs = 0.8 + 0.25 * k + 0.01 * p
        return nest_spectrum(hs, 8.0 - 0.5 * k, synthetic.SEAWARD_FROM + 3.0 * k)

    write_spectra(path, locations, times, energy)


def nest_tide_current() -> None:
    """S&L on the inner grid, nested in spectra at three times, from zero,
    with a tide and a current that change in time: S&L reads the depths and
    velocities of two time levels."""
    mx, my, dx = synthetic.INNER_MX, synthetic.INNER_MY, synthetic.INNER_DX
    x0, y0 = synthetic.to_world(*synthetic.INNER_ORIGIN)
    angle = synthetic.ANGLE
    imx, imy, idx = 3, 3, 500.0
    grid = f"REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {imx} {imy} {idx:.1f} {idx:.1f}"
    when = f"NONSTATIONARY {stamp(0)} 1 MIN {stamp(180)}"
    case = write_case(
        "nest-tide-current",
        [
            "PROJECT 'BCU' 'NS05'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {dx * mx:.1f} {dx * my:.1f} "
            f"{mx} {my} {SPECTRAL}",
            f"INPGRID BOTTOM REGULAR {x0:.2f} {y0:.2f} {angle:.4f} {mx} {my} {dx:.1f} {dx:.1f} "
            f"EXCEPTION {synthetic.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'inner.bot' 3 0 FREE",
            f"INPGRID WLEVEL {grid} {when}",
            "READINP WLEVEL 1.0 'wlev.dat' 3 0 1 FREE",
            f"INPGRID CURRENT {grid} {when}",
            "READINP CURRENT 1.0 'current.dat' 3 0 1 0 FREE",
            "BOUNDNEST1 NEST 'inner-ns.nst' CLOSED",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "INITIAL ZERO",
            *outputs("NT", 0, "40 SEC"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 20 SEC {stamp(160)}",
        ],
    )
    synthetic.write_bottom(
        case / "inner.bot",
        [
            [
                synthetic.outer_depth(
                    synthetic.INNER_ORIGIN[0] + dx * i, synthetic.INNER_ORIGIN[1] + dx * j
                )
                for i in range(mx + 1)
            ]
            for j in range(my + 1)
        ],
    )
    write_series(case / "wlev.dat", imx, imy, 4, [lambda t, i, j: 0.3 * t - 0.05 * i + 0.02 * j])
    write_series(
        case / "current.dat",
        imx,
        imy,
        4,
        [lambda t, i, j: 0.15 * t + 0.05 * j, lambda t, i, j: -0.2 + 0.1 * t - 0.03 * i],
    )
    write_nest(case / "inner-ns.nst", [0, 80, 160])


def sl_courant() -> None:
    """S&L in 2-D with a time step that takes the Courant number of the
    deeper points, never the first of a diagonal, over 10, on the synthetic
    corpus's spectral grid of 35 frequencies: MAXERR 2 lets the run go on
    through a second COMPUTE, and SANDL warns once."""
    spectral = f"CIRCLE {synthetic.NDIR} {synthetic.FLOW} {synthetic.FHIGH} {synthetic.MSC}"
    case = write_case(
        "sl-courant",
        [
            *outer_grid("NS09", spectral, "MAXERR 2"),
            "WIND 15.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            *outputs("CO", 0, "15 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 15 MIN {stamp(1800)}",
            f"COMPUTE NONSTATIONARY {stamp(1800)} 15 MIN {stamp(3600)}",
        ],
    )
    outer_files(case, (0,))


def sl_repeating() -> None:
    """S&L on a grid that repeats in x, whose stencils wrap across the seam,
    with a bump in the bottom and a wind field that make the action uneven
    along x."""
    mx, my, dx = 16, 8, 250.0
    case = write_case(
        "sl-repeating",
        [
            "PROJECT 'BCU' 'NS10'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN REPEATING",
            f"CGRID REGULAR 0.00 0.00 0.0000 {dx * mx:.1f} {dx * my:.1f} {mx} {my} {SPECTRAL}",
            f"INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 {mx} {my} {dx:.1f} {dx:.1f} "
            f"EXCEPTION {synthetic.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'channel.bot' 3 0 FREE",
            "INPGRID WIND REGULAR 0.00 0.00 0.0000 4 2 1000.0 1000.0 "
            f"NONSTATIONARY {stamp(0)} 2 MIN {stamp(240)}",
            "READINP WIND 1.0 'wind.dat' 3 0 1 0 FREE",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            # The grid repeats in x, so its last column is the first.
            f"BOUNDSPEC SEGMENT IJ 0 {my} {mx - 1} {my} CONSTANT PAR 1.20 8.0 10.0 20.0",
            "POINTS 'RP' 500.0 1000.0 & \n2000.0 1000.0 & \n3500.0 1500.0 & \n1000.0 400.0",
            f"TABLE 'RP' HEADER 'RP.tbl' TIME HSIGN RTP DIR DSPR OUTPUT {stamp(0)} 1 MIN",
            f"BLOCK 'COMPGRID' NOHEAD 'RP-field.dat' LAY 4 HSIGN DIR OUTPUT {stamp(0)} 2 MIN",
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(300)}",
        ],
    )

    def depth(i: int, j: int) -> float:
        bump = 3.0 * math.exp(-(((i - 5) / 2.0) ** 2) - ((j - 4) / 1.5) ** 2)
        return 4.0 + 2.5 * j - bump

    synthetic.write_bottom(
        case / "channel.bot", [[depth(i, j) for i in range(mx + 1)] for j in range(my + 1)]
    )
    write_series(case / "wind.dat", 4, 2, 3, [wind(0), wind(1)])


def sl_adddis() -> None:
    """S&L with output that needs ADDDIS: the propagation in geographic space
    (PROPXY), from the transport terms SANDL records, the radiation stress
    and the dissipation, which the CUDA backend's diagnostic image runs."""
    case = write_case(
        "sl-adddis",
        [
            *outer_grid("NS11"),
            "WIND 12.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            points("AD"),
            f"TABLE 'AD' HEADER 'AD.tbl' TIME HSIGN PROPXY RADSTR DISSIP OUTPUT {stamp(0)} 1 MIN",
            f"BLOCK 'COMPGRID' NOHEAD 'AD-field.dat' LAY 4 PROPXY RADSTR DISSIP "
            f"OUTPUT {stamp(60)} 2 MIN",
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(240)}",
        ],
    )
    outer_files(case, (0,))


def noupdate_init_mean() -> None:
    """S&L that leaves the action densities as they start (MODE NOUPDATE):
    from wave parameters with a mean period, under a uniform wind."""
    case = write_case(
        "noupdate-init-mean",
        [
            *outer_grid("NS13", mode="TWODIMENSIONAL NOUPDATE"),
            "WIND 12.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            "INITIAL PAR 0.80 MEAN 6.0 250.0 25.0",
            *outputs("NU", 0, "1 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(180)}",
        ],
    )
    outer_files(case, (0,))


def accur_init_peak() -> None:
    """BSBT with NUMERIC ACCUR's limit of three iterations a time step, from
    wave parameters with a peak period, in steps of an hour and then of a
    day, with output every hour."""
    hour, day = 3600, 86400
    case = write_case(
        "accur-init-peak",
        [
            *outer_grid("NS14"),
            "WIND 12.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "PROP BSBT",
            "NUMERIC ACCUR 0.02 0.02 0.02 98 NONSTATIONARY 3",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            "INITIAL PAR 0.80 PEAK 7.0 260.0 20.0",
            *outputs("AP", 0, "1 HR"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 HR {stamp(2 * hour)}",
            f"COMPUTE NONSTATIONARY {stamp(2 * hour)} 1 DAY {stamp(2 * hour + 2 * day)}",
        ],
    )
    outer_files(case, (0,))


def gse_wave_age_units() -> None:
    """S&L with GSE's wave age in days, then, from the state the first
    COMPUTE leaves, in minutes."""
    case = write_case(
        "gse-wave-age-units",
        [
            *outer_grid("NS15"),
            "WIND 12.00 75.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SEGMENT IJ 0 12 20 12 CONSTANT FILE 'bnd-0.sp2' 1",
            "PROP GSE 0.02 DAY",
            *outputs("WA", 0, "1 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(120)}",
            "PROP GSE 20 MIN",
            f"COMPUTE NONSTATIONARY {stamp(120)} 1 MIN {stamp(240)}",
        ],
    )
    outer_files(case, (0,))


def transect(name: str, project: str, extra: list[str], compute: list[str]) -> None:
    """The synthetic transect in nonstationary mode under an onshore wind."""
    dx, mx = 10.0, 80
    case = write_case(
        name,
        [
            f"PROJECT 'BCU' '{project}'",
            *extra,
            "MODE NONSTATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.00 0.00 0.0000 {dx * mx:.1f} 0.0 {mx} 0 {SPECTRAL}",
            f"INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 {mx} 0 {dx:.1f} 0.0 "
            f"EXCEPTION {synthetic.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'transect.bot' 3 0 FREE",
            "BOUNDSPEC SEGMENT IJ 0 0 0 0 CONSTANT FILE 'bnd.sp2' 1",
            "WIND 10.00 270.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            f"POINTS 'TP' {synthetic.coordinates([(100.0 * d, 0.0) for d in range(8)])}",
            f"TABLE 'TP' HEADER 'TP.tbl' TIME HSIGN RTP TM01 DIR DEPTH OUTPUT {stamp(0)} 10 SEC",
            *compute,
        ],
    )
    synthetic.write_bottom(
        case / "transect.bot", [[synthetic.transect_depth(dx * i) for i in range(mx + 1)]]
    )
    synthetic.write_spectrum(case / "bnd.sp2", synthetic.jonswap(1.1, 10.0, 270.0, 12.0))


def transects() -> None:
    """1-D S&L: from SWINCO's default state, asked for by INITIAL, with a time
    step that does not divide the run; with a Courant number over 10, whose
    warning stops the run at the next step; and the same with MAXERR 2, which
    lets it go on through a second COMPUTE and warns once."""
    transect(
        "transect-default",
        "NS06",
        [],
        ["INITIAL DEFAULT", f"COMPUTE NONSTATIONARY {stamp(0)} 7 SEC {stamp(60)}"],
    )
    transect("transect-cfl", "NS07", [], [f"COMPUTE NONSTATIONARY {stamp(0)} 20 SEC {stamp(120)}"])
    transect(
        "transect-cfl-maxerr",
        "NS08",
        ["SET MAXERR 2"],
        [
            f"COMPUTE NONSTATIONARY {stamp(0)} 20 SEC {stamp(80)}",
            f"COMPUTE NONSTATIONARY {stamp(80)} 20 SEC {stamp(160)}",
        ],
    )


# --- closure: what no other case runs of slice D's rows ----------------------
#
# Decks for the lines of the nonstationary, INITIAL, HOTFILE, field-file and
# GSE rows of tests/corpus/features.toml that no other case runs: the
# command reader's errors in times, a run across the end of 1999 before the
# first time read, nonstationary input that ends early, hotfiles that don't
# match the grid, and hotfiles on curvilinear and spherical grids. They run
# on a tiny grid, so they cost the gates little.

# A regular grid of 6 x 4 meshes, and a coarse spectral grid: 11 frequencies
# and 12 directions.
TINY_MX, TINY_MY, TINY_DX = 6, 4, 500.0
TINY_SPECTRAL = "CIRCLE 12 0.05 0.5 10"
TINY_MSC, TINY_MDC = 11, 12
TINY_GRID = f"REGULAR 0.00 0.00 0.0000 {TINY_DX * TINY_MX:.1f} {TINY_DX * TINY_MY:.1f}"
TINY_INPUT = f"REGULAR 0.00 0.00 0.0000 {TINY_MX} {TINY_MY} {TINY_DX:.1f} {TINY_DX:.1f}"
# The tiny grid's exception point, at its south-east corner.
TINY_HOLE = (TINY_MX, 0)
TINY_WAVES = [
    "WIND 10.00 270.00",
    "GEN3 WESTH",
    "BREAKING",
    "FRICTION JONSWAP",
    "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.00 7.0 270.0 2.0",
]


def tiny_depth(i: int, j: int) -> float:
    return synthetic.EXCEPTION if (i, j) == TINY_HOLE else 16.0 - 2.0 * i + 0.5 * j


def tiny_grid(project: str, mode: str = "NONSTATIONARY", settings: str = "") -> list[str]:
    """The tiny grid and its bottom, with SET's settings and MODE's mode."""
    return [
        f"PROJECT 'BCU' '{project}'",
        f"SET LEVEL 0.500 {settings}NAUTICAL",
        f"MODE {mode} TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        f"CGRID {TINY_GRID} {TINY_MX} {TINY_MY} {TINY_SPECTRAL}",
        f"INPGRID BOTTOM {TINY_INPUT} EXCEPTION {synthetic.EXCEPTION:.1f}",
        "READINP BOTTOM 1.0 'tiny.bot' 3 0 FREE",
    ]


def tiny_bottom(case: Path) -> None:
    synthetic.write_bottom(
        case / "tiny.bot",
        [[tiny_depth(i, j) for i in range(TINY_MX + 1)] for j in range(TINY_MY + 1)],
    )


def tiny_outputs(name: str, start: int, every: str) -> list[str]:
    when = f"OUTPUT {stamp(start)} {every}"
    return [
        f"POINTS '{name}' 1250.00 1000.00 &\n2250.00 1000.00",
        f"TABLE '{name}' HEADER '{name}.tbl' TIME HSIGN RTP TM01 DIR {when}",
        f"BLOCK 'COMPGRID' NOHEAD '{name}-field.dat' LAY 4 HSIGN DIR {when}",
    ]


def tiny_points() -> list[tuple[int, int]]:
    """The tiny grid's points in the order hotfiles hold them: y fastest."""
    return [(i, j) for i in range(TINY_MX + 1) for j in range(TINY_MY + 1)]


def tiny_action(i: int, j: int) -> list[list[float]]:
    """An action density spectrum in SWAN's units at grid point (i, j), a
    row of directions for each frequency: a peak at 0.14 Hz travelling
    east, a little higher to the west."""
    freqs = [0.05 * 10.0 ** (k / (TINY_MSC - 1)) for k in range(TINY_MSC)]
    scale = 6.0e-4 * (1.0 - 0.05 * i + 0.02 * j)
    rows = []
    for f in freqs:
        shape = math.exp(-(((f - 0.14) / 0.05) ** 2))
        rows.append(
            [
                scale * shape * max(math.cos(math.radians(15.0 + 30.0 * d)), 0.0) ** 2
                for d in range(TINY_MDC)
            ]
        )
    return rows


def fortran_records(path: Path, records: list[bytes]) -> None:
    """Records as gfortran writes them UNFORMATTED: each one's length in bytes
    before and after it, little-endian."""
    data = bytearray()
    for record in records:
        length = struct.pack("<i", len(record))
        data += length + record + length
    path.write_bytes(bytes(data))


def ints(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def reals(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def hotfile_text(
    *,
    first: str = "SWAN   1",
    time: int | None = None,
    points: int,
    freqs: int,
    dirs: int,
    first_dir: float,
    unit: str,
    spectrum: Callable[[int, int], str | list[list[float]]],
) -> str:
    """A hotfile in free format, as BACKUP writes it, but for the counts,
    directions, unit and lines given, which may not match the tiny grid:
    spectrum(i, j) gives each grid point's spectrum, or a line in its place
    such as NODATA."""
    lines = [f"{first:<40}Swan standard file, version"]
    if time is not None:
        lines += [f"{'TIME':<40}time-dependent data", f"{1:6d}{'':34}time coding option"]
    lines += [f"{'LOCATIONS':<40}locations in x-y-space", f"{points:8d}{'':32}number of locations"]
    lines += [f"{TINY_DX * (k % 7):14.4f}{TINY_DX * (k // 7):14.4f}" for k in range(points)]
    lines += [f"{'RFREQ':<40}relative frequencies in Hz", f"{freqs:6d}"]
    lines += [f"{0.05 * 10.0 ** (k / 10):10.4f}" for k in range(freqs)]
    lines += [f"{'CDIR':<40}spectral Cartesian directions in degr", f"{dirs:6d}"]
    lines += [f"{first_dir + 30.0 * k:10.4f}" for k in range(dirs)]
    lines += ["QUANT", f"{1:6d}", f"{'AcDens':<40}action densities", f"{unit:<40}unit", "0."]
    if time is not None:
        lines.append(f"{stamp(time):<40}date and time")
    for i, j in tiny_points():
        value = spectrum(i, j)
        if isinstance(value, str):
            lines.append(value)
            continue
        # SWAN's units, per Hz and degree, as integers and a factor.
        per_degree = [[v * math.pi**2 / 90.0 for v in row] for row in value]
        factor = max(max(row) for row in per_degree) / 99999.0
        lines += ["FACTOR", f"{factor:18.8E}"]
        lines += [" ".join(f"{round(v / factor):6d}" for v in row) for row in per_degree]
    return "\n".join(lines) + "\n"


def hotfile_records(
    *,
    time: int | None,
    optg: int = 1,
    points: int,
    freqs: int,
    dirs: int,
    index: Callable[[int, int], int],
) -> list[bytes]:
    """An unformatted hotfile's records, as BACKUP writes them, but for the
    grid type and counts given: index(i, j) is the point's number, 1 for
    one without a spectrum. A spectrum's record follows every other number
    but the exception point's, where SWAN reads none."""
    records = [b"41.51".ljust(20), b"BCU".ljust(16) + b"NH01", ints(0 if time is None else 1)]
    if time is not None:
        records.append(ints(1))
    records += [ints(optg), ints(points, TINY_MX + 1, TINY_MY + 1)]
    records += [reals(TINY_DX * (k % 7), TINY_DX * (k // 7)) for k in range(points)]
    records += [ints(freqs), *(reals(0.05 * 10.0 ** (k / 10)) for k in range(freqs))]
    records += [ints(dirs), *(reals(15.0 + 30.0 * k) for k in range(dirs))]
    if time is not None:
        records.append(stamp(time).ljust(20).encode("ascii"))
    for i, j in tiny_points():
        n = index(i, j)
        records.append(ints(n))
        if n != 1 and (i, j) != TINY_HOLE:
            # AC2(ID, IS): the directions of each frequency in turn.
            records.append(reals(*(v for row in tiny_action(i, j) for v in row)))
    return records


def ns_reader_errors() -> None:
    """Commands that SWAN reports errors in before computing, until a
    terminating one: HOTFILE before CGRID and before the bottom, INITIAL PAR
    before the bottom and with periods outside the frequencies, NONSTAT on
    an input grid in stationary mode and on the bottom, times read as an
    empty item, as NAME= with no value, as an item after a repetition factor
    ran out (INCTIM's own error) and with a month 13, the wave age of GSE
    with BSBT, and last INITIAL HOTSTART of a missing file before the
    bottom, which ends the run."""
    grid = "REGULAR 0.00 0.00 0.0000 2 2 1500.0 1000.0 NONSTATIONARY"
    write_case(
        "ns-reader-errors",
        [
            "PROJECT 'BCU' 'NE01'",
            "MODE STATIONARY TWODIMENSIONAL",
            "HOTFILE",
            f"CGRID {TINY_GRID} {TINY_MX} {TINY_MY} {TINY_SPECTRAL}",
            "HOTFILE",
            "INITIAL PAR 1.00 7.0 270.0",
            "INITIAL PAR 1.00 30.0 270.0",
            "INITIAL PAR 1.00 1.0 270.0",
            f"INPGRID WIND {grid} {stamp(0)} 25 MIN {stamp(3600)}",
            f"INPGRID BOTTOM {TINY_INPUT} NONSTATIONARY {stamp(0)} 10 MIN {stamp(3600)}",
            f"INPGRID WLEVEL {grid} , 10 MIN {stamp(3600)}",
            f"INPGRID CURRENT {grid} TBEGINP=, 10 MIN {stamp(3600)}",
            f"INPGRID FRICTION {grid} {stamp(0)} 3*10 {stamp(3600)}",
            f"INPGRID AICE {grid} 20241301.000000 10 MIN 20241301.010000",
            "PROP BSBT",
            "PROP GSE 0.5 HR",
            "INITIAL HOTSTART 'missing.hot'",
        ],
    )


# A run across the turn of 1999, before 1 January 2000, the first time it
# reads (an output time), so that its times are negative.
Y2K = datetime(2000, 1, 1)


def y2k(seconds: int) -> str:
    return (Y2K + timedelta(seconds=seconds)).strftime("%Y%m%d.%H%M%S")


def ns_time_fields() -> None:
    """The tiny grid from 23:50 on 31 December 1999, which SWAN reads after an
    output time on 1 January 2000, its reference day, so that its times are
    negative: from SWINCO's default state at test points under a wind field
    whose file ends a time level early; a water level from a series of
    files with a heading line each, whose list ends a file before its last
    time level, after which SWAN reads it no more (reading the list past
    its end again is a runtime error); a current from a series of
    unformatted files with a heading record each; a friction field with an
    error at its second time level, in intervals that don't divide its
    period, errors that MAXERR 2 lets the run go on after; set-up, which
    starts from each new water level; and the wave age of GSE in seconds.
    Then INITIAL PAR with the default spreading in degrees, and a second
    COMPUTE."""
    mx, my = 2, 2
    grid = f"REGULAR 0.00 0.00 0.0000 {mx} {my} 1500.0 1000.0"
    when = f"NONSTATIONARY {y2k(-600)} 10 MIN {y2k(1200)}"
    case = write_case(
        "ns-time-fields",
        [
            *tiny_grid("NT01", settings="MAXERR 2 "),
            "POINTS 'TF' 1250.00 1000.00 &\n2250.00 1000.00",
            f"TABLE 'TF' HEADER 'TF.tbl' TIME HSIGN RTP DIR WIND WATLEV VEL FRCOEF "
            f"OUTPUT {y2k(0)} 10 MIN",
            f"INPGRID WIND {grid} {when}",
            "READINP WIND 1.0 'wind.dat' 3 0 1 0 FREE",
            f"INPGRID WLEVEL {grid} NONSTATIONARY {y2k(-600)} 10 MIN {y2k(600)}",
            "READINP WLEVEL 1.0 SERIES 'wlev.lst' 3 1 0 FREE",
            f"INPGRID CURRENT {grid} {when}",
            "READINP CURRENT 1.0 SERIES 'cur.lst' 3 1 0 0 UNFORMATTED",
            f"INPGRID FRICTION {grid} NONSTATIONARY {y2k(-600)} 7 MIN {y2k(1200)}",
            "READINP FRICTION 1.0 'fric.dat' 3 0 1 FREE",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.00 7.0 270.0 2.0",
            "SETUP",
            "PROP GSE 1800 SEC",
            "TEST 1,0 POINTS IJ 2 2 4 2",
            f"BLOCK 'COMPGRID' NOHEAD 'TF-field.dat' LAY 4 HSIGN DIR OUTPUT {y2k(-600)} 10 MIN",
            f"COMPUTE NONSTATIONARY {y2k(-600)} 5 MIN {y2k(1200)}",
            "BOUND SHAPESPEC JONSWAP PEAK DSPR DEGREES",
            "INITIAL PAR 0.80 6.0 260.0",
            f"COMPUTE NONSTATIONARY {y2k(1200)} 5 MIN {y2k(2400)}",
        ],
    )
    tiny_bottom(case)
    # Two of the four time levels.
    write_series(case / "wind.dat", mx, my, 2, [wind(0), wind(1)])
    # Two of the three files, each a heading line and a time level.
    names = ["wlev-1.dat", "wlev-2.dat"]
    for t, name in enumerate(names):
        rows = [" ".join(f"{0.1 * t + 0.05 * i:.3f}" for i in range(mx + 1)) for _ in range(my + 1)]
        (case / name).write_text(f"water level {t + 1}\n" + "\n".join(rows) + "\n", "ascii")
    (case / "wlev.lst").write_text("\n".join(names) + "\n", encoding="ascii")
    # Every time level, each a file of a heading record and a record for each
    # row of each component.
    names = []
    for t in range(4):
        names.append(f"cur-{t + 1}.bin")
        u = [reals(*(0.1 + 0.05 * t + 0.02 * i for i in range(mx + 1))) for _ in range(my + 1)]
        v = [reals(*(-0.05 + 0.03 * j for _ in range(mx + 1))) for j in range(my + 1)]
        fortran_records(case / names[-1], [f"current {t + 1}".encode("ascii"), *u, *v])
    (case / "cur.lst").write_text("\n".join(names) + "\n", encoding="ascii")
    # The second time level holds an item that isn't a number.
    fric = [" ".join(f"{0.03 + 0.01 * i:.3f}" for i in range(mx + 1)) for _ in range(my + 1)]
    (case / "fric.dat").write_text(
        "\n".join(["friction 1", *fric, "friction 2", "0.04 x 0.04", *fric[1:]]) + "\n", "ascii"
    )


def ns_hotstart() -> None:
    """The tiny grid hotstarted from files that don't match it, which
    MAXERR 3 lets SWAN read: first in free format, read SINGLE, its first
    line not SWAN, without time in a nonstationary run, a point, a
    frequency and a direction more or fewer than the grid has, its
    directions turned by 90 degrees, in energy units, and a spectrum at the
    exception point; then unformatted, read MULTIPLE, stationary, of a
    curvilinear grid, with the same counts, a number at the exception
    point and none at a wet one. Its last hotfile, in free format, writes
    NODATA at the exception point."""
    case = write_case(
        "ns-hotstart",
        [
            *tiny_grid("NH01", settings="MAXERR 3 "),
            *TINY_WAVES,
            "INITIAL HOTSTART SINGLE 'mixed.hot'",
            *tiny_outputs("HS", 0, "10 MIN"),
            f"COMPUTE NONSTATIONARY {stamp(0)} 10 MIN {stamp(1800)}",
            "INITIAL HOTSTART 'mixed.bin' UNFORMATTED",
            f"COMPUTE NONSTATIONARY {stamp(1800)} 10 MIN {stamp(3600)}",
            "HOTFILE 'final.hot'",
        ],
    )
    tiny_bottom(case)
    points = (TINY_MX + 1) * (TINY_MY + 1)

    def spectrum(i: int, j: int) -> str | list[list[float]]:
        if (i, j) == TINY_HOLE:
            return "ZERO"
        if (i, j) == (3, 4):
            return "NODATA"
        # Energy densities, per Hz and degree.
        return [[2.0 * math.pi * 0.1 * v for v in row] for row in tiny_action(i, j)]

    (case / "mixed.hot").write_text(
        hotfile_text(
            first="Not a hotfile",
            points=points + 1,
            freqs=TINY_MSC + 1,
            dirs=TINY_MDC - 1,
            first_dir=105.0,
            unit="m2/Hz/degr",
            spectrum=spectrum,
        ),
        encoding="ascii",
    )

    def index(i: int, j: int) -> int:
        if (i, j) == TINY_HOLE:
            return 7
        return 1 if (i, j) == (2, 2) else 2

    fortran_records(
        case / "mixed.bin",
        hotfile_records(
            time=None,
            optg=3,
            points=points + 1,
            freqs=TINY_MSC + 1,
            dirs=TINY_MDC - 1,
            index=index,
        ),
    )


def ns_hotstart_stationary() -> None:
    """The tiny grid in stationary mode, hotstarted from files with time in
    them, which SWAN ignores, in free format and unformatted."""
    case = write_case(
        "ns-hotstart-stationary",
        [
            *tiny_grid("NH02", mode="STATIONARY"),
            *TINY_WAVES,
            "INITIAL HOTSTART 'time.hot'",
            "INITIAL HOTSTART 'time.bin' UNFORMATTED",
            "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 3",
            "POINTS 'ST' 1250.00 1000.00 &\n2250.00 1000.00",
            "TABLE 'ST' HEADER 'ST.tbl' HSIGN RTP TM01 DIR",
            "COMPUTE",
        ],
    )
    tiny_bottom(case)
    points = (TINY_MX + 1) * (TINY_MY + 1)
    (case / "time.hot").write_text(
        hotfile_text(
            time=0,
            points=points,
            freqs=TINY_MSC,
            dirs=TINY_MDC,
            first_dir=15.0,
            unit="m2s/Hz/degr",
            spectrum=lambda i, j: "NODATA" if (i, j) == TINY_HOLE else tiny_action(i, j),
        ),
        encoding="ascii",
    )
    fortran_records(
        case / "time.bin",
        hotfile_records(
            time=0,
            points=points,
            freqs=TINY_MSC,
            dirs=TINY_MDC,
            index=lambda i, j: 1 if (i, j) == TINY_HOLE else 2 + i * (TINY_MY + 1) + j,
        ),
    )


def ns_curvilinear() -> None:
    """S&L on a curvilinear grid, which SWAN warns of, with an exception point
    named by its coordinates, a water level on a staggered input grid of 2
    x 2 points, each an exception value, so that every point beyond the
    first row and column takes SVALQI's branches for the edge, and a
    current, at INTES level 30, from before the grid's setup, which then
    writes its points; output points from a file read before the grid,
    whose first sets the offsets of the coordinates; an obstacle that
    transmits; a stationary computation first, whose first guess SET CURV
    corrects for the grid; then hotfiles of it in both formats. The first
    point is the origin: SWAN offsets the exception value of the
    coordinates but not the exception point, which the hotfiles find by its
    coordinates only when the offsets are zero."""
    mx, my = TINY_MX, TINY_MY
    exception = -9999.0
    case = write_case(
        "ns-curvilinear",
        [
            "PROJECT 'BCU' 'NC01'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {mx} {my} EXCEPTION {exception:.1f} {exception:.1f} "
            f"{TINY_SPECTRAL}",
            "INTES 30",
            "POINTS 'PF' FILE 'points.dat'",
            f"TABLE 'PF' HEADER 'PF.tbl' TIME HSIGN DIR OUTPUT {stamp(0)} 1 MIN",
            "READGRID COORDINATES 1.0 'grid.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my} EXCEPTION {synthetic.EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'curv.bot' 3 0 FREE",
            "INPGRID WLEVEL CURVILINEAR 0.5 0.5 1 1 EXCEPTION 0.05",
            "READINP WLEVEL 1.0 'wlev.dat' 3 0 FREE",
            "WIND 10.00 270.00",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            f"INPGRID CURRENT CURVILINEAR 0 0 {mx} {my}",
            "READINP CURRENT 1.0 'cur.dat' 3 0 FREE",
            f"BOUNDSPEC SEGMENT IJ 0 0 0 {my} CONSTANT PAR 1.00 7.0 270.0 2.0",
            "OBSTACLE TRANSM 0.5 LINE 1250.0 -100.0 1250.0 2400.0",
            "SET CURV",
            *tiny_outputs("CV", 0, "1 MIN"),
            f"COMPUTE STATIONARY {stamp(0)}",
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(180)}",
            "HOTFILE 'curv.hot'",
            "HOTFILE 'curv.bin' UNFORMATTED",
        ],
    )
    # A grid of 500 m meshes, sheared northward along x.
    xs = [[TINY_DX * i for i in range(mx + 1)] for _ in range(my + 1)]
    ys = [[TINY_DX * j + 40.0 * i for i in range(mx + 1)] for j in range(my + 1)]
    xs[my][mx] = ys[my][mx] = exception
    synthetic.write_bottom(case / "grid.crd", xs + ys)
    synthetic.write_bottom(
        case / "curv.bot",
        [[16.0 - 2.0 * i + 0.5 * j for i in range(mx + 1)] for j in range(my + 1)],
    )
    synthetic.write_bottom(case / "wlev.dat", [[0.05, 0.05], [0.05, 0.05]])
    (case / "points.dat").write_text("0.0 0.0\n2250.0 1000.0\n", encoding="ascii")
    synthetic.write_bottom(
        case / "cur.dat",
        [[0.2 + 0.02 * i for i in range(mx + 1)] for _ in range(my + 1)]
        + [[0.05 * j for _ in range(mx + 1)] for j in range(my + 1)],
    )


def ns_spherical_test() -> None:
    """S&L with GSE's wave age in spherical coordinates, at TEST level 150 at
    a test point, where SANDL writes its coefficients and the cosines of
    latitude; under a current in time that FROUDMAX caps, which SNEXTI
    reports to ERRPTS; then a hotfile in free format, of locations on the
    globe. The test point is 3 meshes from every side: closer, S&L's
    stencil leaves the grid, and SWAN takes BSBT there."""
    mx, my = 6, 6
    case = write_case(
        "ns-spherical-test",
        [
            "PROJECT 'BCU' 'NS16'",
            "SET LEVEL 0.000 NAUTICAL",
            "MODE NONSTATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL CCM",
            f"CGRID REGULAR 3.60 51.95 0.0 {0.01 * mx:.2f} {0.01 * my:.2f} {mx} {my} "
            f"{TINY_SPECTRAL}",
            f"INPGRID BOTTOM REGULAR 3.60 51.95 0.0 {mx} {my} 0.01 0.01",
            "READINP BOTTOM 1.0 'shelf.bot' 3 0 FREE",
            "SET FROUDMAX 0.02",
            f"INPGRID CURRENT REGULAR 3.60 51.95 0.0 2 2 0.03 0.03 NONSTATIONARY {stamp(0)} "
            f"1 MIN {stamp(120)}",
            "READINP CURRENT 1.0 'globe.cur' 3 0 1 0 FREE",
            "WIND 12.0 240.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 9.0 260.0 2.0",
            "PROP GSE 2 HR",
            "TEST 150,0 POINTS IJ 3 3",
            "POINTS 'SP' 3.630 51.970",
            f"TABLE 'SP' HEADER 'SP.tbl' TIME HSIGN RTP DIR OUTPUT {stamp(0)} 1 MIN",
            f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(120)}",
            "HOTFILE 'globe.hot'",
        ],
        "TEST level 150 (the GPU runs levels below 10)",
    )
    synthetic.write_bottom(
        case / "shelf.bot",
        [[20.0 - 2.0 * i + 0.5 * j for i in range(mx + 1)] for j in range(my + 1)],
    )
    levels = []
    for t in range(3):
        levels.append(f"time level {t + 1}")
        levels += [" ".join([f"{0.4 + 0.1 * t:.3f}"] * 3)] * 3
        levels += [" ".join(["0.100"] * 3)] * 3
    (case / "globe.cur").write_text("\n".join(levels) + "\n", encoding="ascii")


def closure() -> None:
    ns_reader_errors()
    ns_time_fields()
    ns_hotstart()
    ns_hotstart_stationary()
    ns_curvilinear()
    ns_spherical_test()


def main() -> None:
    sl_default()
    gse_hotstart()
    sordup_steps()
    bsbt_tide_current()
    nest_tide_current()
    transects()
    sl_courant()
    sl_repeating()
    sl_adddis()
    bsbt_sip_output()
    noupdate_init_mean()
    accur_init_peak()
    gse_wave_age_units()
    closure()


if __name__ == "__main__":
    main()
