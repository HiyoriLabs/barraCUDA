# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate slice E's corpus in tests/corpus/curvilinear/: curvilinear grids
and spherical coordinates.

The cases add what tests/corpus/options/ doesn't run: a stationary run on a
grid that repeats in longitude, a curvilinear grid with a current and with
output on frames, subgrids, curves, points and a nest, a curvilinear grid
nested in a larger model, a spherical grid that writes a nest file and one
that reads one, a nonstationary run on a spherical grid, a curvilinear grid
in spherical coordinates, and a 1-D transect whose boundary is a segment
given in coordinates. Bathymetry,
currents and spectra are analytic, and nest files are written here rather
than by another case's run, so the cases are small enough for CI and need no
downloads.

Run from the repository root:

    python3 tests/corpus/curvilinear.py
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import generate

ROOT = Path(__file__).resolve().parent / "curvilinear"

SPECTRAL = f"CIRCLE {generate.NDIR} {generate.FLOW} {generate.FHIGH} {generate.MSC}"
EXCEPTION = f"EXCEPTION {generate.EXCEPTION:.1f}"

# The bay: a curvilinear grid of MX by MY cells around a centre offshore of
# it, from the shore at radius R0 out to radius R1, between the angles T0 and
# T1, its rays leaning as they leave the shore so that its cells are skewed.
MX, MY = 20, 14
CENTRE = (5000.0, -2000.0)
R0, R1 = 3000.0, 6500.0
T0, T1, LEAN = 60.0, 140.0, 6.0


def write_rows(path: Path, rows: Sequence[Sequence[float]], decimals: int = 3) -> None:
    path.write_text(
        "".join(" ".join(f"{value:.{decimals}f}" for value in row) + "\n" for row in rows),
        encoding="ascii",
    )


# The spectral grid of the nest files: coarser than the computation's, which
# SWAN interpolates them to, so that the files stay small.
NEST_FREQS = [0.04 * (0.6 / 0.04) ** (k / 17) for k in range(18)]
NEST_DIRS = [15.0 * k for k in range(24)]


def nest_spectrum(hs: float, tp: float, direction: float) -> list[list[float]]:
    """A JONSWAP spectrum of variance density on NEST_FREQS x NEST_DIRS, as
    generate.jonswap gives it, scaled to hs."""
    fp = 1.0 / tp
    shape = []
    for f in NEST_FREQS:
        sigma = 0.07 if f <= fp else 0.09
        peak = 3.3 ** math.exp(-((f - fp) ** 2) / (2.0 * sigma**2 * fp**2))
        shape.append(f**-5 * math.exp(-1.25 * (fp / f) ** 4) * peak)
    m0 = sum(
        0.5 * (shape[k] + shape[k + 1]) * (NEST_FREQS[k + 1] - NEST_FREQS[k])
        for k in range(len(NEST_FREQS) - 1)
    )
    scale = (hs / 4.0) ** 2 / m0
    weights = [math.cos(math.radians(d - direction) / 2.0) ** 20.0 for d in NEST_DIRS]
    total = sum(weights) * 15.0
    return [[scale * s * w / total for w in weights] for s in shape]


def write_nest(
    path: Path, kind: str, points: Sequence[tuple[float, float]], energy: list[list[list[float]]]
) -> None:
    """A stationary SWAN spectral file of variance densities, one spectrum on
    NEST_FREQS x NEST_DIRS per point, its locations LOCATIONS (Cartesian) or
    LONLAT (spherical)."""
    decimals = 6 if kind == "LONLAT" else 2
    space = "spherical coordinates" if kind == "LONLAT" else "x-y-space"
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data produced by BarraCUDA curvilinear corpus",
        f"{kind:<40s}locations in {space}",
        f"{len(points):6d}                                  number of locations",
        *(f"{x:15.{decimals}f} {y:15.{decimals}f}" for x, y in points),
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
    for spectrum in energy:
        factor = max(max(row) for row in spectrum) / 99999.0
        lines.extend(["FACTOR", f"{factor:16.8E}"])
        lines.extend(" ".join(f"{round(value / factor):6d}" for value in row) for row in spectrum)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def points_command(name: str, points: Sequence[tuple[float, float]], decimals: int = 2) -> str:
    return f"POINTS '{name}' " + " &\n".join(
        f"{x:.{decimals}f} {y:.{decimals}f}" for x, y in points
    )


def bay_point(i: float, j: float) -> tuple[float, float]:
    """Grid point (i, j) of the bay, i along the shore and j offshore."""
    r = R0 + (R1 - R0) * j / MY
    t = math.radians(T0 + (T1 - T0) * i / MX + LEAN * j / MY)
    return CENTRE[0] + r * math.cos(t), CENTRE[1] + r * math.sin(t)


def bay_depth(x: float, y: float) -> float:
    """Depth in the bay: deepening offshore, with a channel cut across it."""
    r = math.hypot(x - CENTRE[0], y - CENTRE[1])
    t = math.degrees(math.atan2(y - CENTRE[1], x - CENTRE[0]))
    channel = 3.0 * math.exp(-(((t - 100.0) / 8.0) ** 2))
    return 1.5 + 22.0 * (max(r - R0, 0.0) / (R1 - R0)) ** 1.2 + channel


def bay_grid(case: Path, mx: int = MX, my: int = MY) -> list[list[tuple[float, float]]]:
    """Writes the bay's grid coordinates and returns its points, by row."""
    points = [[bay_point(i * MX / mx, j * MY / my) for i in range(mx + 1)] for j in range(my + 1)]
    write_rows(
        case / "bay.crd",
        [[x for x, _ in row] for row in points] + [[y for _, y in row] for row in points],
    )
    return points


def shoreward(x: float, y: float) -> float:
    """The nautical direction that waves at (x, y) come from when they head
    for the bay's centre."""
    return (90.0 - math.degrees(math.atan2(CENTRE[1] - y, CENTRE[0] - x)) + 180.0) % 360.0


def repeating() -> None:
    """A stationary run on a band of the southern ocean that repeats in
    longitude, so that each sweep's stencils wrap across the seam at 0
    degrees: wind from the west-southwest over a ridge, and a swell from the
    south. An island in the last column shelters the first columns across the
    seam. The output points lie on both sides of the seam and in the cell that
    joins the last column to the first."""
    mx, my, dlon, dlat = 24, 8, 15.0, 5.0
    lon0, lat0 = 0.0, -60.0
    case = generate.write_case(
        "repeating",
        [
            "PROJECT 'BCU' 'REPT'",
            "SET LEVEL 0.000 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL CCM REPEATING",
            f"CGRID REGULAR {lon0:.2f} {lat0:.2f} 0.0 {dlon * mx:.2f} {dlat * my:.2f} {mx} {my} "
            f"{SPECTRAL}",
            f"INPGRID BOTTOM REGULAR {lon0:.2f} {lat0:.2f} 0.0 {mx} {my} {dlon:.1f} {dlat:.1f} "
            f"{EXCEPTION}",
            "READINP BOTTOM 1.0 'band.bot' 3 0 FREE",
            "WIND 14.0 250.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SIDE S CCW CONSTANT PAR 2.5 13.0 190.0 15.0",
            points_command(
                "SEAM",
                [(352.5, -47.5), (352.5, -40.0), (7.5, -40.0), (0.0, -45.0), (180.0, -30.0)],
            ),
            "TABLE 'SEAM' NOHEAD 'SEAM.tbl' HSIGN RTP TM01 DIR DSPR DEPTH WIND",
            "SPEC 'SEAM' SPEC2D 'SEAM.sp2'",
            "BLOCK 'COMPGRID' NOHEAD 'band.dat' LAY 4 HSIGN DIR TM01",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )

    def depth(lon: float, lat: float) -> float:
        ridge = 3700.0 * math.exp(-(((lon - 105.0) / 20.0) ** 2))
        island = 4500.0 * math.exp(-(((lon - 345.0) / 9.0) ** 2) - ((lat + 40.0) / 4.0) ** 2)
        return 4000.0 - ridge - island

    write_rows(
        case / "band.bot",
        [[depth(lon0 + dlon * i, lat0 + dlat * j) for i in range(mx + 1)] for j in range(my + 1)],
    )


def curvilinear_current() -> None:
    """The bay with a current along its shore and wind, its bottom read on a
    regular grid and its current on the computational grid; its boundary is a
    segment given in coordinates along the offshore edge, which CVMESH
    locates, and a varying one along the first ray. The output: a frame over
    the bay, a subgrid, a curve across it, points, the computational grid in a
    MATLAB file, and a nest."""
    case = generate.write_case(
        "curvilinear-current",
        [
            "PROJECT 'BCU' 'CCUR'",
            "SET LEVEL 0.300 NAUTICAL",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {MX} {MY} {SPECTRAL}",
            "READGRID COORDINATES 1.0 'bay.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM REGULAR -1500.00 -1000.00 0.0 44 28 250.0 250.0 {EXCEPTION}",
            "READINP BOTTOM 1.0 'bay.bot' 3 0 FREE",
            f"INPGRID CURRENT CURVILINEAR 0 0 {MX} {MY} {EXCEPTION}",
            "READINP CURRENT 1.0 'bay.cur' 3 0 FREE",
            "WIND 10.0 200.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "TRIAD",
            "BOUNDSPEC SEGMENT XY {:.2f} {:.2f} {:.2f} {:.2f} CONSTANT PAR 1.6 9.0 {:.1f} 20.0".format(
                *bay_point(0, MY), *bay_point(MX, MY), shoreward(*bay_point(MX / 2, MY))
            ),
            "BOUNDSPEC SEGMENT IJ 0 0 0 {} VARIABLE PAR 0.0 0.8 7.0 {:.1f} 15.0 "
            "3500.0 1.4 9.0 {:.1f} 20.0".format(
                MY, shoreward(*bay_point(0, 0)), shoreward(*bay_point(0, MY))
            ),
            "FRAME 'FR' -1000.00 -500.00 0.0 10500.0 6500.0 21 13",
            "BLOCK 'FR' NOHEAD 'FR.dat' LAY 4 HSIGN DIR VEL DEPTH",
            f"GROUP 'GR' SUBGRID 4 16 0 {MY}",
            "BLOCK 'GR' HEADER 'GR.dat' LAY 3 XP YP HSIGN TM01 DIR TRANSP FORCE",
            "CURVE 'CV' {:.2f} {:.2f} 24 {:.2f} {:.2f} 10 {:.2f} {:.2f}".format(
                *bay_point(10, 0.5), *bay_point(9, 10), *bay_point(14, 13.5)
            ),
            "TABLE 'CV' HEADER 'CV.tbl' DIST XP YP HSIGN DIR VEL DEPTH",
            points_command("PT", [bay_point(5, 3), bay_point(10, 7), bay_point(15.5, 11.2)]),
            "TABLE 'PT' NOHEAD 'PT.tbl' HSIGN RTP TM01 DIR DSPR DEPTH VEL UBOT",
            "SPEC 'PT' SPEC1D 'PT.sp1'",
            "SPEC 'PT' SPEC2D 'PT.sp2'",
            "BLOCK 'COMPGRID' NOHEAD 'CG.mat' LAY 3 XP YP HSIGN DIR VEL FORCE",
            "NGRID 'nest' 3000.00 1500.00 15.0 2400.0 1600.0 12 8",
            "NESTOUT 'nest' 'nest.nst'",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )
    points = bay_grid(case)
    write_rows(
        case / "bay.bot",
        [
            [bay_depth(-1500.0 + 250.0 * i, -1000.0 + 250.0 * j) for i in range(45)]
            for j in range(29)
        ],
    )

    def current(x: float, y: float) -> tuple[float, float]:
        """Along the shore, counterclockwise, strongest just off it."""
        dx, dy = x - CENTRE[0], y - CENTRE[1]
        r = math.hypot(dx, dy)
        speed = 0.6 * math.exp(-(((r - 3800.0) / 1200.0) ** 2))
        return -speed * dy / r, speed * dx / r

    write_rows(
        case / "bay.cur",
        [[current(x, y)[0] for x, y in row] for row in points]
        + [[current(x, y)[1] for x, y in row] for row in points],
    )


def curvilinear_nest() -> None:
    """The bay nested in a larger model: its open boundary, the first ray,
    the offshore edge and the last ray, from a nest file whose locations are
    every second boundary point of the bay, the swell turning and growing
    along it. SPREDT's first estimate solves the equation as on a rectangular
    grid (SET CURVILINEAR), reading the propagation velocities of the
    stencil's upwind points."""
    case = generate.write_case(
        "curvilinear-nest",
        [
            "PROJECT 'BCU' 'CNST'",
            "SET LEVEL 0.300 NAUTICAL",
            # SPREDT's first estimate as on a rectangular grid. SET reads
            # CURVILINEAR only in place of NAUTICAL, hence a SET of its own.
            "SET CURVILINEAR",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES CARTESIAN",
            f"CGRID CURVILINEAR {MX} {MY} {SPECTRAL}",
            "READGRID COORDINATES 1.0 'bay.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM CURVILINEAR 0 0 {MX} {MY} {EXCEPTION}",
            "READINP BOTTOM 1.0 'bay.bot' 3 0 FREE",
            "BOUNDNEST1 NEST 'bay.nst' OPEN",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            points_command("NP", [bay_point(4, 2), bay_point(10, 6), bay_point(17, 9)]),
            "TABLE 'NP' NOHEAD 'NP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "SPEC 'NP' SPEC2D 'NP.sp2'",
            "BLOCK 'COMPGRID' NOHEAD 'NG.dat' LAY 4 HSIGN DIR",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )
    points = bay_grid(case)
    write_rows(case / "bay.bot", [[bay_depth(x, y) for x, y in row] for row in points])
    outline = (
        [(0, j) for j in range(0, MY + 1, 2)]
        + [(i, MY) for i in range(2, MX + 1, 2)]
        + [(MX, j) for j in range(MY - 2, -1, -2)]
    )
    locations = [bay_point(i, j) for i, j in outline]
    spectra = [
        nest_spectrum(1.0 + 0.6 * k / len(outline), 8.0 + 2.0 * k / len(outline), shoreward(x, y))
        for k, (x, y) in enumerate(locations)
    ]
    write_nest(case / "bay.nst", "LOCATIONS", locations, spectra)


def spherical_bottom(lon: float, lat: float) -> float:
    """Deepening westward off a coast near 4.2 E, with a bank off it."""
    bank = 6.0 * math.exp(-(((lon - 3.7) / 0.08) ** 2) - ((lat - 52.05) / 0.05) ** 2)
    return 2.0 + 32.0 * (4.25 - lon) - bank


def spherical_grid(
    name: str,
    lon0: float,
    lat0: float,
    mx: int,
    my: int,
    step: float,
    code: str,
    mode: str = "STATIONARY",
) -> tuple[list[str], Callable[[Path], None]]:
    """The commands for a regular spherical grid and a writer of its bottom."""
    commands = [
        f"PROJECT 'BCU' '{code}'",
        "SET LEVEL 0.000 NAUTICAL",
        f"MODE {mode} TWODIMENSIONAL",
        "COORDINATES SPHERICAL CCM",
        f"CGRID REGULAR {lon0:.2f} {lat0:.2f} 0.0 {step * mx:.2f} {step * my:.2f} {mx} {my} "
        f"{SPECTRAL}",
        f"INPGRID BOTTOM REGULAR {lon0:.2f} {lat0:.2f} 0.0 {mx} {my} {step} {step} {EXCEPTION}",
        f"READINP BOTTOM 1.0 '{name}.bot' 3 0 FREE",
    ]

    def bottom(case: Path) -> None:
        write_rows(
            case / f"{name}.bot",
            [
                [spherical_bottom(lon0 + step * i, lat0 + step * j) for i in range(mx + 1)]
                for j in range(my + 1)
            ],
        )

    return commands, bottom


def spherical_nestout() -> None:
    """A spherical grid with wind and a swell from the west, which writes a
    nest file in longitude and latitude for a grid inside it, and spectra at
    points."""
    commands, bottom = spherical_grid("coast", 3.0, 51.8, 24, 12, 0.05, "SNSO")
    case = generate.write_case(
        "spherical-nestout",
        [
            *commands,
            "WIND 12.0 240.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 10.0 260.0 15.0",
            "BOUNDSPEC SIDE N CCW CONSTANT PAR 1.2 8.0 300.0 10.0",
            "NGRID 'inner' 3.60 51.95 0.0 0.30 0.20 15 10",
            "NESTOUT 'inner' 'inner.nst'",
            points_command("SP", [(3.25, 52.0), (3.7, 52.05), (4.1, 52.15)], 3),
            "TABLE 'SP' HEADER 'SP.tbl' XP YP HSIGN RTP TM01 DIR DSPR DEPTH",
            "SPEC 'SP' SPEC2D 'SP.sp2'",
            "BLOCK 'COMPGRID' NOHEAD 'coast.dat' LAY 4 XP YP HSIGN DIR",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )
    bottom(case)


def spherical_nest() -> None:
    """A spherical grid nested in a larger model, its closed boundary from a
    nest file in longitude and latitude, the swell turning along it."""
    lon0, lat0, mx, my, step = 3.6, 51.95, 30, 20, 0.01
    commands, bottom = spherical_grid("inner", lon0, lat0, mx, my, step, "SNST")
    case = generate.write_case(
        "spherical-nest",
        [
            *commands,
            "BOUNDNEST1 NEST 'inner.nst' CLOSED",
            "GEN3 WESTH",
            "OFF QUAD",
            "BREAKING",
            "FRICTION JONSWAP",
            points_command("IP", [(3.65, 52.05), (3.75, 52.0), (3.85, 52.1)], 3),
            "TABLE 'IP' NOHEAD 'IP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "SPEC 'IP' SPEC1D 'IP.sp1'",
            "BLOCK 'COMPGRID' NOHEAD 'inner.dat' LAY 4 HSIGN DIR",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )
    bottom(case)
    # Every fifth grid point around the outline, counterclockwise from the
    # south-west corner.
    corners = [(0, 0), (mx, 0), (mx, my), (0, my)]
    outline: list[tuple[int, int]] = []
    for (i1, j1), (i2, j2) in zip(corners, corners[1:] + corners[:1], strict=True):
        n = max(abs(i2 - i1), abs(j2 - j1)) // 5
        outline.extend((i1 + (i2 - i1) * k // n, j1 + (j2 - j1) * k // n) for k in range(n))
    locations = [(lon0 + step * i, lat0 + step * j) for i, j in outline]
    spectra = [
        nest_spectrum(
            1.2 + 0.4 * math.sin(math.pi * k / len(outline)), 9.0, 250.0 + 30.0 * k / len(outline)
        )
        for k in range(len(outline))
    ]
    write_nest(case / "inner.nst", "LONLAT", locations, spectra)


def spherical_nonstationary() -> None:
    """A nonstationary run on a spherical grid, five steps of a minute from
    the default initial state, with wind and a swell from the west. Its
    scheme, S&L by default, scales the stencil's y transports by the cosines
    of their latitudes, and refraction turns the rays on the sphere."""
    commands, bottom = spherical_grid(
        "shelf", 3.6, 51.95, 20, 12, 0.01, "SNSL", mode="NONSTATIONARY"
    )
    start, every = "20240101.000000", "1 MIN"
    case = generate.write_case(
        "spherical-nonstationary",
        [
            *commands,
            "WIND 12.0 240.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 9.0 260.0 15.0",
            points_command("SN", [(3.65, 52.0), (3.75, 52.0), (3.7, 52.05)], 3),
            f"TABLE 'SN' HEADER 'SN.tbl' TIME HSIGN RTP TM01 DIR DSPR DEPTH OUTPUT {start} {every}",
            f"BLOCK 'COMPGRID' NOHEAD 'shelf.dat' LAY 4 HSIGN DIR OUTPUT {start} 5 MIN",
            f"COMPUTE NONSTATIONARY {start} {every} 20240101.000500",
            "STOP",
        ],
        ROOT,
    )
    bottom(case)


def spherical_curvilinear() -> None:
    """A curvilinear grid in longitude and latitude, bent along a coast, its
    bottom read on a regular spherical grid; its boundary is a segment given
    in coordinates, which CVMESH locates in degrees, and the output a frame,
    a curve and points located on it the same way. SPREDT's first estimate
    is that of SET CURVILINEAR, on spherical coordinates."""
    mx, my = 16, 12

    def point(i: float, j: float) -> tuple[float, float]:
        lon = 3.2 + 0.05 * i + 0.04 * math.sin(math.pi * j / my)
        lat = 51.85 + 0.03 * j + 0.02 * math.sin(math.pi * i / mx)
        return lon, lat

    points = [[point(i, j) for i in range(mx + 1)] for j in range(my + 1)]
    case = generate.write_case(
        "spherical-curvilinear",
        [
            "PROJECT 'BCU' 'SCRV'",
            "SET LEVEL 0.000 NAUTICAL",
            "SET CURVILINEAR",
            "MODE STATIONARY TWODIMENSIONAL",
            "COORDINATES SPHERICAL",
            f"CGRID CURVILINEAR {mx} {my} {SPECTRAL}",
            "READGRID COORDINATES 1.0 'coast.crd' 3 0 0 FREE",
            f"INPGRID BOTTOM REGULAR 3.00 51.70 0.0 30 25 0.05 0.03 {EXCEPTION}",
            "READINP BOTTOM 1.0 'coast.bot' 3 0 FREE",
            "WIND 9.0 230.0",
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "BOUNDSPEC SEGMENT XY {:.6f} {:.6f} {:.6f} {:.6f} CONSTANT PAR 1.5 9.0 255.0 15.0".format(
                *point(0, 0), *point(0, my)
            ),
            "FRAME 'SF' 3.20 51.85 0.0 0.80 0.36 16 12",
            "BLOCK 'SF' NOHEAD 'SF.dat' LAY 4 HSIGN DIR DEPTH",
            "CURVE 'SC' {:.6f} {:.6f} 20 {:.6f} {:.6f}".format(*point(1, 6), *point(15, 6)),
            "TABLE 'SC' HEADER 'SC.tbl' DIST XP YP HSIGN DIR DEPTH",
            points_command("SP", [point(4, 4), point(8.5, 6.5), point(12, 9)], 6),
            "TABLE 'SP' NOHEAD 'SP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
            "SPEC 'SP' SPEC2D 'SP.sp2'",
            "COMPUTE",
            "STOP",
        ],
        ROOT,
    )
    write_rows(
        case / "coast.crd",
        [[x for x, _ in row] for row in points] + [[y for _, y in row] for row in points],
        6,
    )
    write_rows(
        case / "coast.bot",
        [[spherical_bottom(3.0 + 0.05 * i, 51.7 + 0.03 * j) for i in range(31)] for j in range(26)],
    )


def transect_segment_xy() -> None:
    """The synthetic set's transect, its boundary a segment given in
    coordinates from its first grid point to its second. CVMESH locates them
    on the 1-D grid with NEWT1D, and BOUNPT takes the second as a boundary
    point because the grid has a single row."""
    case = generate.transect("transect-segment-xy", "BREAKING", ROOT)
    (case / "bnd.sp2").unlink()
    path = case / "INPUT"
    text = path.read_text(encoding="ascii")
    old = "BOUNDSPEC SEGMENT IJ 0 0 0 0 CONSTANT FILE 'bnd.sp2' 1"
    if old not in text:
        raise ValueError(f"no {old!r} in the transect's INPUT")
    new = "BOUNDSPEC SEGMENT XY 0.00 0.00 10.00 0.00 CONSTANT PAR 1.1 10.0 270.0 12.0"
    path.write_text(text.replace(old, new), encoding="ascii")


# The reason the CUDA backend gives for a run that TEST at 30 or above has
# opened the ERRPTS file for: the test output that SWAN prints at those levels
# runs on the CPU backend only.
ERRPTS = "the ERRPTS file of TEST"


def test_output() -> None:
    """The test output and trace of locating points on a curvilinear grid.
    TEST 30 at CGRID prints the curvilinear mode's warning and the grid's
    summary. TEST 200 with a trace around one-point segments in coordinates
    prints what CVMESH, NEWTON and INMESH do for points on the grid's sides,
    for one just outside its outline, which CVMESH puts on it, and for points
    inside it, which are errors and some of which take NEWTON a second
    attempt. A last segment ends outside the grid, an error that INTES 20 and
    TEST 70 print: SWBOUN prints a segment point's grid coordinates from TEST
    80, which it reads outside its arrays for a point outside the grid. Every
    segment has a grid point: SWBOUN deallocates a pointer it last set in an
    earlier command when a segment has none. A bay of 10 by 7 meshes keeps
    NEWTON's listing of the grid short."""
    mx, my = 10, 7
    case = generate.write_case("test-output", [], ROOT)
    points = bay_grid(case, mx, my)
    write_rows(case / "bay.bot", [[bay_depth(x, y) for x, y in row] for row in points])

    def midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        return 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])

    # Just outside the offshore edge between its third and fourth points, by
    # 0.5% of that segment's length: within the 1% that CVMESH accepts.
    a, b = points[my][2], points[my][3]
    mid = midpoint(a, b)
    out = (mid[0] - CENTRE[0], mid[1] - CENTRE[1])
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    scale = 0.005 * length / math.hypot(*out)
    west = midpoint(points[0][0], points[1][0])
    located = [
        west,
        midpoint(points[my - 1][mx], points[my][mx]),
        (mid[0] + scale * out[0], mid[1] + scale * out[1]),
        bay_point(5, 3),
        bay_point(10, 7),
        bay_point(15, 10),
    ]

    def boundspec(*xy: tuple[float, float]) -> str:
        where = " ".join(f"{x:.2f} {y:.2f}" for x, y in xy)
        return f"BOUNDSPEC SEGMENT XY {where} CONSTANT PAR 1.0 8.0 {shoreward(*xy[0]):.1f} 20.0"

    (case / "INPUT").write_text(
        "\n".join(
            [
                "PROJECT 'BCU' 'CTST'",
                "SET LEVEL 0.300 MAXERR 2 NAUTICAL",
                "MODE STATIONARY TWODIMENSIONAL",
                "COORDINATES CARTESIAN",
                "TEST 30 0",
                f"CGRID CURVILINEAR {mx} {my} {SPECTRAL}",
                "TEST 0 0",
                "READGRID COORDINATES 1.0 'bay.crd' 3 0 0 FREE",
                f"INPGRID BOTTOM CURVILINEAR 0 0 {mx} {my} {EXCEPTION}",
                "READINP BOTTOM 1.0 'bay.bot' 3 0 FREE",
                "TEST 200 1",
                *(boundspec(xy) for xy in located),
                "TEST 70 0",
                "INTES 20",
                boundspec(west, CENTRE),
                "INTES 0",
                "TEST 0 0",
                "GEN3 WESTH",
                "OFF QUAD",
                "BREAKING",
                "FRICTION JONSWAP",
                points_command("TP", [bay_point(5, 3), bay_point(10, 7), bay_point(15, 10)]),
                "TABLE 'TP' NOHEAD 'TP.tbl' HSIGN RTP TM01 DIR DSPR DEPTH",
                "COMPUTE",
                "STOP",
                "",
            ]
        ),
        encoding="ascii",
    )
    (case / "cuda-refuses").write_text(f"{ERRPTS}\n", encoding="ascii")


def test_output_oned() -> None:
    """The test output and trace of locating points on a 1-D grid: TEST 150
    with a trace around the transect's segment in coordinates, then, with
    INTES 20 only (see test_output), a segment that ends beyond the
    transect's end, which NEWT1D can't place on any of its steps, an error."""
    case = generate.transect("test-output-oned", "BREAKING", ROOT)
    (case / "bnd.sp2").unlink()
    path = case / "INPUT"
    text = path.read_text(encoding="ascii")
    old = "BOUNDSPEC SEGMENT IJ 0 0 0 0 CONSTANT FILE 'bnd.sp2' 1"
    if old not in text:
        raise ValueError(f"no {old!r} in the transect's INPUT")
    new = "\n".join(
        [
            "TEST 150 1",
            "BOUNDSPEC SEGMENT XY 0.00 0.00 10.00 0.00 CONSTANT PAR 1.1 10.0 270.0 12.0",
            "TEST 0 0",
            "INTES 20",
            "BOUNDSPEC SEGMENT XY 10.00 0.00 -50.00 0.00 CONSTANT PAR 1.1 10.0 270.0 12.0",
            "INTES 0",
        ]
    )
    text = text.replace(old, new).replace(
        "SET LEVEL 0.500 NAUTICAL", "SET LEVEL 0.500 MAXERR 2 NAUTICAL"
    )
    path.write_text(text, encoding="ascii")
    (case / "cuda-refuses").write_text(f"{ERRPTS}\n", encoding="ascii")


def main() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    repeating()
    curvilinear_current()
    curvilinear_nest()
    spherical_nestout()
    spherical_nest()
    spherical_nonstationary()
    spherical_curvilinear()
    transect_segment_xy()
    test_output()
    test_output_oned()


if __name__ == "__main__":
    main()
