# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the synthetic slice-A corpus in tests/corpus/synthetic/.

Each case is a SWAN command file (INPUT) with its bottom and boundary files,
written in the shapes the Hiyori nearshore study generates: a 1-D cross-shore
transect, and an outer 2-D grid nesting an inner one. Bathymetry and spectra
are analytic, so the cases are small enough for CI and need no downloads.

The inner case reads `inner.nst`, which the outer case writes. Parity runs
copy it from the reference run of `outer` instead of committing it.

Another set's generator, tests/corpus/<set>.py, imports this module and writes
its cases with these functions, giving them its own directory as `root`.

Run from the repository root:

    python3 tests/corpus/generate.py
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "synthetic"

FLOW, FHIGH, MSC = 0.035, 1.0, 34
NDIR = 36
FREQS = [FLOW * (FHIGH / FLOW) ** (k / MSC) for k in range(MSC + 1)]
INPUT_DIRS = [5.0 * k for k in range(72)]
EXCEPTION = -999.0

# Outer grid, rotated like the study grids (grid y points seaward).
OUTER_X0, OUTER_Y0, ANGLE = 5000.0, 8000.0, -100.5223
OUTER_DX, OUTER_MX, OUTER_MY = 250.0, 20, 12
# Inner grid, placed in outer-grid coordinates.
INNER_ORIGIN = (1500.0, 250.0)
INNER_DX, INNER_MX, INNER_MY = 50.0, 30, 24
SEAWARD_FROM = 100.5


def outer_depth(xg: float, yg: float) -> float:
    """Depth in metres at outer-grid coordinates; negative values are land."""
    across = yg / (OUTER_DX * OUTER_MY)
    along = xg / (OUTER_DX * OUTER_MX)
    shoal = 4.0 * math.exp(-(((along - 0.55) / 0.12) ** 2) - ((across - 0.35) / 0.1) ** 2)
    return -1.5 + 31.5 * across**1.1 + 1.2 * math.sin(2.0 * math.pi * 2.0 * along) - shoal


def transect_depth(x: float) -> float:
    """Depth along the 1-D transect, with a bar about 450 m from the boundary."""
    bar = 1.8 * math.exp(-(((x - 450.0) / 60.0) ** 2))
    return 15.0 - 16.0 * (x / 800.0) ** 0.9 - bar


def outer_current(xg: float, yg: float) -> tuple[float, float]:
    """Current in m/s at outer-grid coordinates, as x and y components: an eddy
    over the middle of the grid, turning anticlockwise, fastest 1 km out."""
    ex, ey = xg - OUTER_DX * OUTER_MX / 2.0, yg - OUTER_DX * OUTER_MY / 2.0
    r = math.hypot(ex, ey)
    if r == 0.0:
        return 0.0, 0.0
    speed = 0.8 * min(r / 1000.0, 1000.0 / r)
    u, v = -speed * ey / r, speed * ex / r
    angle = math.radians(ANGLE)
    return u * math.cos(angle) - v * math.sin(angle), u * math.sin(angle) + v * math.cos(angle)


def to_world(xg: float, yg: float) -> tuple[float, float]:
    angle = math.radians(ANGLE)
    return (
        OUTER_X0 + xg * math.cos(angle) - yg * math.sin(angle),
        OUTER_Y0 + xg * math.sin(angle) + yg * math.cos(angle),
    )


def jonswap(hs: float, tp: float, direction: float, spread: float) -> list[list[float]]:
    """Variance density in m2/Hz/degr on FREQS x INPUT_DIRS, scaled to `hs`."""
    fp = 1.0 / tp
    shape = []
    for f in FREQS:
        sigma = 0.07 if f <= fp else 0.09
        peak = 3.3 ** math.exp(-((f - fp) ** 2) / (2.0 * sigma**2 * fp**2))
        shape.append(f**-5 * math.exp(-1.25 * (fp / f) ** 4) * peak)
    m0 = sum(
        0.5 * (shape[k] + shape[k + 1]) * (FREQS[k + 1] - FREQS[k]) for k in range(len(FREQS) - 1)
    )
    scale = (hs / 4.0) ** 2 / m0
    weights = [math.cos(math.radians(d - direction) / 2.0) ** (2.0 * spread) for d in INPUT_DIRS]
    total = sum(weights) * 5.0
    return [[scale * s * w / total for w in weights] for s in shape]


def write_spectrum(
    path: Path,
    energy: list[list[float]],
    *,
    quantity: tuple[str, str] = ("VaDens", "variance densities in m2/Hz/degr"),
    unit: str = "m2/Hz/degr",
    directions: tuple[str, str] = ("NDIR", "spectral nautical directions in degr"),
    frequencies: tuple[str, str] = ("AFREQ", "absolute frequencies in Hz"),
) -> None:
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data produced by BarraCUDA synthetic corpus",
        "LOCATIONS                               locations in x-y-space",
        "     1                                  number of locations",
        f"{0.0:15.3f} {0.0:15.3f}",
        f"{frequencies[0]:<40}{frequencies[1]}",
        f"{len(FREQS):6d}                                  number of frequencies",
        *(f"{value:12.6f}" for value in FREQS),
        f"{directions[0]:<40}{directions[1]}",
        f"{len(INPUT_DIRS):6d}                                  number of directions",
        *(f"{value:12.4f}" for value in INPUT_DIRS),
        "QUANT",
        "     1                                  number of quantities in table",
        f"{quantity[0]:<40}{quantity[1]}",
        f"{unit:<40}unit",
        "   -0.9900E+02                          exception value",
    ]
    factor = max(max(row) for row in energy) / 99999.0
    lines.extend(["FACTOR", f"{factor:16.8E}"])
    lines.extend(" ".join(f"{round(value / factor):6d}" for value in row) for row in energy)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_bottom(path: Path, rows: list[list[float]]) -> None:
    path.write_text(
        "".join(" ".join(f"{value:.3f}" for value in row) + "\n" for row in rows),
        encoding="ascii",
    )


def write_case(name: str, commands: list[str], root: Path = ROOT) -> Path:
    case = root / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "INPUT").write_text("\n".join([*commands, ""]), encoding="ascii")
    return case


def coordinates(pairs: list[tuple[float, float]]) -> str:
    return " &\n".join(f"{x:.2f} {y:.2f}" for x, y in pairs)


def physics(wind: tuple[float, float] | None, breaking: str, friction: str) -> list[str]:
    lines = []
    if wind is None:
        lines.extend(["GEN3 WESTH", "OFF QUAD"])
    else:
        lines.extend([f"WIND {wind[0]:.2f} {wind[1]:.2f}", "GEN3 WESTH"])
    return [*lines, breaking, friction, "TRIAD"]


def transect(name: str, breaking: str, root: Path = ROOT, extra: Sequence[str] = ()) -> Path:
    """The transect, with the commands extra before COMPUTE."""
    dx, mx = 10.0, 80
    distances = [100.0 * k for k in range(8)]
    case = write_case(
        name,
        [
            "PROJECT 'BCU' 'XSHR'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY ONEDIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR 0.00 0.00 0.0000 {dx * mx:.1f} 0.0 {mx} 0 "
            f"CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"INPGRID BOTTOM REGULAR 0.00 0.00 0.0000 {mx} 0 {dx:.1f} 0.0 "
            f"EXCEPTION {EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'transect.bot' 3 0 FREE",
            "BOUNDSPEC SEGMENT IJ 0 0 0 0 CONSTANT FILE 'bnd.sp2' 1",
            *physics(None, breaking, "FRICTION JONSWAP"),
            f"POINTS 'TP' {coordinates([(d, 0.0) for d in distances])}",
            "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            *extra,
            "COMPUTE",
            "STOP",
        ],
        root,
    )
    write_bottom(case / "transect.bot", [[transect_depth(dx * i) for i in range(mx + 1)]])
    write_spectrum(case / "bnd.sp2", jonswap(1.1, 10.0, 270.0, 12.0))
    return case


def inner_points() -> list[tuple[float, float]]:
    local = [(750.0, 300.0), (750.0, 600.0), (750.0, 900.0), (300.0, 600.0), (1200.0, 600.0)]
    return [to_world(INNER_ORIGIN[0] + x, INNER_ORIGIN[1] + y) for x, y in local]


def table_and_spec(name: str) -> list[str]:
    return [
        f"POINTS '{name}' {coordinates(inner_points())}",
        f"TABLE '{name}' NOHEAD '{name}.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
        f"SPEC '{name}' SPEC2D '{name}.sp2'",
    ]


def outer(
    name: str,
    wind: tuple[float, float] | None,
    friction: str,
    root: Path = ROOT,
    current: bool = False,
) -> Path:
    mx, my, dx = OUTER_MX, OUTER_MY, OUTER_DX
    inner_x0, inner_y0 = to_world(*INNER_ORIGIN)
    edges = [(0, my, mx, my), (0, 0, 0, my), (mx, 4, mx, my)]
    case = write_case(
        name,
        [
            "PROJECT 'BCU' 'OUTR'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR {OUTER_X0:.2f} {OUTER_Y0:.2f} {ANGLE:.4f} "
            f"{dx * mx:.1f} {dx * my:.1f} {mx} {my} CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"INPGRID BOTTOM REGULAR {OUTER_X0:.2f} {OUTER_Y0:.2f} {ANGLE:.4f} "
            f"{mx} {my} {dx:.1f} {dx:.1f} EXCEPTION {EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'outer.bot' 3 0 FREE",
            *(
                [
                    f"INPGRID CURRENT REGULAR {OUTER_X0:.2f} {OUTER_Y0:.2f} {ANGLE:.4f} "
                    f"{mx} {my} {dx:.1f} {dx:.1f}",
                    "READINP CURRENT 1.0 'outer.cur' 3 0 FREE",
                ]
                if current
                else []
            ),
            *physics(wind, "BREAKING", friction),
            *(
                f"BOUNDSPEC SEGMENT IJ {i1} {j1} {i2} {j2} CONSTANT FILE 'bnd-{k}.sp2' 1"
                for k, (i1, j1, i2, j2) in enumerate(edges)
            ),
            f"NGRID 'inner' {inner_x0:.2f} {inner_y0:.2f} {ANGLE:.4f} "
            f"{INNER_DX * INNER_MX:.1f} {INNER_DX * INNER_MY:.1f} {INNER_MX} {INNER_MY}",
            "NESTOUT 'inner' 'inner.nst'",
            *table_and_spec("OP"),
            "COMPUTE",
            "STOP",
        ],
        root,
    )
    write_bottom(
        case / "outer.bot",
        [[outer_depth(dx * i, dx * j) for i in range(mx + 1)] for j in range(my + 1)],
    )
    if current:
        rows = [[outer_current(dx * i, dx * j) for i in range(mx + 1)] for j in range(my + 1)]
        # READINP reads every x component, then every y component.
        write_bottom(
            case / "outer.cur",
            [[u for u, _ in row] for row in rows] + [[v for _, v in row] for row in rows],
        )
    for k, spread in enumerate((10.0, 6.0, 6.0)):
        write_spectrum(case / f"bnd-{k}.sp2", jonswap(1.4, 9.0, SEAWARD_FROM, spread))
    return case


def inner(name: str) -> None:
    mx, my, dx = INNER_MX, INNER_MY, INNER_DX
    x0, y0 = to_world(*INNER_ORIGIN)
    case = write_case(
        name,
        [
            "PROJECT 'BCU' 'INNR'",
            "SET LEVEL 0.500 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID REGULAR {x0:.2f} {y0:.2f} {ANGLE:.4f} {dx * mx:.1f} {dx * my:.1f} "
            f"{mx} {my} CIRCLE {NDIR} {FLOW} {FHIGH} {MSC}",
            f"INPGRID BOTTOM REGULAR {x0:.2f} {y0:.2f} {ANGLE:.4f} {mx} {my} "
            f"{dx:.1f} {dx:.1f} EXCEPTION {EXCEPTION:.1f}",
            "READINP BOTTOM 1.0 'inner.bot' 3 0 FREE",
            "BOUNDNEST1 NEST 'inner.nst' CLOSED",
            *physics(None, "BREAKING", "FRICTION JONSWAP"),
            *table_and_spec("IP"),
            "COMPUTE",
            "STOP",
        ],
    )
    write_bottom(
        case / "inner.bot",
        [
            [outer_depth(INNER_ORIGIN[0] + dx * i, INNER_ORIGIN[1] + dx * j) for i in range(mx + 1)]
            for j in range(my + 1)
        ],
    )


def main() -> None:
    transect("transect", "BREAKING")
    transect("transect-breaking-constant", "BREAKING CONSTANT 1.0 0.6")
    outer("outer", None, "FRICTION JONSWAP")
    outer("outer-wind", (8.0, 75.0), "FRICTION JONSWAP CONSTANT 0.067")
    # Wind brings DIA's quadruplets, which with a current read each point's own
    # range of directions.
    outer("outer-current", (8.0, 75.0), "FRICTION JONSWAP", current=True)
    inner("inner")


if __name__ == "__main__":
    main()
