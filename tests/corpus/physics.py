# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate slice B's corpus in tests/corpus/physics/: the stationary physics options.

Each case is a stationary 2-D basin of 15 by 10 cells of 200 m, with a JONSWAP
sea entering from the west boundary, a uniform wind and a beach in the east, so
that wind input, whitecapping, quadruplets, triads, depth-induced breaking and
bottom friction all act within a few iterations. Each case turns on a different
combination of the physics options of SWAN 41.51, so that together they cover
every option of the GEN1, GEN2 and GEN3 wind and whitecapping formulations,
the drag laws, linear growth, swell dissipation, the quadruplets, the triads
and their biphase and transfer functions, the breaking and friction
formulations, the limiter, the flux limiter in directional space and the OFF
switches. The bathymetry is analytic and the boundary spectrum parametric, so
the cases are small enough for CI and need no downloads.

A case the CUDA backend refuses holds `cuda-refuses`, with the reason
backend::cuda::unsupported() gives.

Run from the repository root:

    python3 tests/corpus/physics.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import generate
import unstructured

ROOT = Path(__file__).resolve().parent / "physics"

MX, MY, DX = 15, 10, 200.0
POINTS = [(600.0, 1000.0), (1600.0, 1000.0), (2400.0, 800.0), (2800.0, 1200.0)]

# The output quantities every case writes, and those of the processes a case
# turns on. None of them needs SWAN's ADDDIS.
OUTPUT = ["HSIGN", "RTP", "TM01", "DIR", "DSPR", "DEPTH"]
WIND = ["WIND", "UFRIC", "TM02", "FSPR"]
SURF = ["QB", "UBOT", "URSELL", "TMBOT"]

# The reasons backend::cuda::unsupported() gives.
NEGATIVE_BKD = "BKD breaking with negative action densities, from a hotstart or a boundary spectrum"


@dataclass
class Case:
    physics: list[str]
    output: list[str] = field(default_factory=list)
    wind: bool = True
    # A current from basin.cur, and a nonstationary run of three steps from
    # a zero spectrum.
    current: bool = False
    nonstationary: bool = False
    # CIRCLE's directions and frequencies.
    ndir: int = 24
    msc: int = 23
    refuses: str = ""
    # The depth in metres at (x, y), if not depth()'s.
    bottom: Callable[[float, float], float] | None = None
    # The commands between a first COMPUTE and a second, for a case of two
    # computations.
    then: list[str] | None = None
    # The output locations, if not POINTS.
    points: list[tuple[float, float]] | None = None
    # The other files the case reads, by name: what writes each.
    files: dict[str, Callable[[], str]] = field(default_factory=dict)
    # A SECTOR of directions in place of the CIRCLE, and the mean direction of
    # the waves at the west boundary.
    sector: tuple[float, float] | None = None
    direction: float = 10.0
    # Quantities the block output writes besides HSIGN, TM01 and DIR.
    block: list[str] = field(default_factory=list)


ST6 = "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0"

CASES = {
    "gen1": Case(["GEN1", "BREAKING", "FRICTION JONSWAP"], WIND + SURF),
    "gen2": Case(["GEN2", "BREAKING VARIABLE", "FRICTION COLLINS"], WIND + SURF),
    "komen-implicit-dia": Case(
        [
            "GEN3 KOMEN DRAG WU",
            "QUADRUPL 1",
            "BREAKING CONSTANT 1.0 0.73",
            "FRICTION COLLINS 0.015",
            "TRIAD LTA 1.0 -1. 60. TRANSFER FG",
        ],
        WIND + SURF,
    ),
    "janssen-explicit-quad": Case(
        [
            "GEN3 JANSSEN DRAG FIT",
            "QUADRUPL 3",
            "BREAKING RUESSINK",
            "FRICTION MADSEN 0.05",
            "TRIAD SPB TRANSFER MS",
        ],
        [*WIND, *SURF, "ZLEN", "TAUW", "CDRAG"],
    ),
    "yan-piecewise-quad": Case(
        [
            "GEN3 YAN DRAG SWELL",
            "WCAPPING LHIG",
            "QUADRUPL 8",
            "BREAKING TG",
            "FRICTION RIPPLES",
            "TRIAD FTIM BIPHASE SAPRYKINA TRANSFER BR",
        ],
        WIND + SURF,
    ),
    "komen-growth-mdia": Case(
        [
            "GEN3 KOMEN AGROW",
            "WCAPPING BJ",
            "QUADRUPL 4",
            "MDIA LAMBDA 0.22 0.32 CNL4 3.0E7 2.0E7",
            "BREAKING BKD",
            "TRIAD DCTA BIPHASE DEWIT",
        ],
        WIND + SURF,
    ),
    "dcta-noncollinear": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "TRIAD DCTA NONCOLLINEAR"],
        SURF,
        ndir=16,
        msc=15,
    ),
    "st6-hwang-ardhuin": Case(
        [
            f"{ST6} UP HWANG VECTAU U10P 32.0 DEBIAS 1.1",
            "SSWELL ARDHUIN",
            "BREAKING VARIABLE",
            "FRICTION JONSWAP VARIABLE",
            "TRIAD DCTA BIPHASE ELDEBERKY",
            "LIMITER 10.0 1.0",
        ],
        [*WIND, *SURF, "CDRAG"],
    ),
    "st6-fan-zieger": Case(
        [
            f"{ST6} DOWN FAN SCATAU TRUE10",
            "SSWELL ZIEGER",
            "NEGATINP 0.4",
            "BREAKING ASYM",
            "FRICTION JONSWAP",
            "PROP FLUXLIM",
        ],
        [*WIND, *SURF, "CDRAG"],
    ),
    "st6-ecmwf-rogers": Case(
        [
            f"{ST6} UP ECMWF VECTAU TRUE10",
            "SSWELL ROGERS 1.2 0.007",
            "BREAKING",
            "FRICTION JONSWAP",
        ],
        [*WIND, *SURF, "CDRAG"],
    ),
    "babanin-growth-freqdep": Case(
        [
            "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW",
            "BREAKING CONSTANT 1.0 0.73 FREQDEP 2.0",
            "FRICTION JONSWAP",
        ],
        WIND + SURF,
    ),
    "komen-wcap-janssen": Case(
        ["GEN3 KOMEN", "WCAPPING JANSSEN 4.5 0.5", "BREAKING", "FRICTION JONSWAP"],
        WIND,
    ),
    "yan-growth-wcap-ab": Case(
        [
            "GROWTH G3 YAN AGROW 0.0015",
            "WCAPPING AB 5.0E-5 1.75E-3 CURRENT 0.8",
            "BREAKING",
            "FRICTION JONSWAP",
        ],
        WIND,
    ),
    "westh-kbj-off": Case(
        [
            "GEN3 WESTH",
            "WCAPPING KBJ",
            "OFF QUAD",
            "OFF FSHIFT",
            "OFF BNDCHK",
            "OFF RESCALE",
            "BREAKING CONSTANT 1.0 0.73 DIRECTIONAL 10.0",
            "FRICTION JONSWAP CONSTANT 0.038",
            "TRIAD",
        ],
        WIND + SURF,
    ),
    "lta-eldeberky": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "TRIAD ITRIAD=11 TRANSFER QUADRATIC"],
        SURF,
    ),
    "komen-wcap-komen": Case(
        ["GEN3 KOMEN", "WCAPPING KOMEN 2.36E-5 3.02E-3 2.0 1.0 1.0", "BREAKING", "FRICTION"],
        WIND,
    ),
    "babanin-down-vectau": Case(
        [
            "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 DOWN VECTAU TRUE10",
            "BREAKING",
            "FRICTION",
        ],
        WIND + SURF,
    ),
    "growth-g1": Case(["GROWTH G1", "BREAKING", "FRICTION"], WIND),
    "growth-g2": Case(["GROWTH G2", "BREAKING", "FRICTION"], WIND),
    "growth-g3-janssen": Case(
        ["GROWTH G3 JANSSEN", "WCAPPING JANSSEN", "BREAKING", "FRICTION"],
        WIND,
    ),
    "janssen-nonstationary": Case(
        ["GEN3 JANSSEN", "BREAKING", "FRICTION", "PROP BSBT"],
        WIND,
        nonstationary=True,
    ),
    "mdia-cnl4-12": Case(
        [
            "GEN3 WESTH",
            "QUADRUPL 4",
            "MDIA LAMBDA 0.22 0.32 CNL4_12 3.0E7 2.0E7 2.5E7 1.5E7",
            "BREAKING",
            "FRICTION",
        ],
        WIND,
    ),
    # MDIA where land covers the first point of each anti-diagonal of the
    # first sweep, along the east boundary and the second row, and the one
    # point where the last sweep runs MDIA's loop over its lambdas after the
    # first iteration: the first guess runs the loop nowhere, the first sweep
    # after it only at points that are not the first of their anti-diagonal,
    # and the last sweep of each later iteration nowhere. Then DIA, whose
    # lambda, PQUAD(1), MDIA's loop leaves at its last.
    "mdia-land": Case(
        [
            "GEN3 KOMEN",
            "QUADRUPL 4",
            "MDIA LAMBDA 0.22 0.32 CNL4 3.0E7 2.0E7",
            "BREAKING",
            "FRICTION",
        ],
        WIND,
        bottom=lambda x, y: land(x, y),
        then=["QUADRUPL 2"],
    ),
    # De Wit's biphase averaged over two peak wave lengths, in two
    # computations of two time steps each: the time steps of a computation
    # carry the unaveraged biphase from one to the next.
    "dewit-lpar": Case(
        [
            "GEN3 KOMEN",
            "BREAKING",
            "FRICTION",
            "TRIAD DCTA BIPHASE DEWIT 2.0",
            "PROP BSBT",
        ],
        WIND + SURF,
        nonstationary=True,
        then=[],
    ),
    # The flux limiter in directional space on a sector of directions that
    # leaves out the beach's normal, 0°: refraction turns the waves out
    # through its lower edge, where SWFLXD makes them leak. FLUXLIM sets
    # DIRIMPL's kappa to 0, and the case sets it again after.
    "fluxlim-sector": Case(
        [
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION JONSWAP",
            "PROP BSBT",
            "PROP FLUXLIM",
            "NUMERIC DIRIMPL 0.5",
        ],
        WIND + SURF,
        ndir=12,
        sector=(20.0, 80.0),
        direction=50.0,
    ),
    # The leak through the sector's edges over the grid, which only ADDDIS
    # gives, so that the CUDA backend runs SWFLXD in its diagnostic image.
    "fluxlim-leak": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION JONSWAP", "PROP FLUXLIM"],
        ndir=12,
        sector=(20.0, 80.0),
        direction=50.0,
        block=["LEAK"],
    ),
    "current-dia": Case(["GEN3 WESTH", "BREAKING", "FRICTION"], WIND + SURF, current=True),
    "current-dia-implicit": Case(
        ["GEN3 WESTH", "QUADRUPL 1", "BREAKING", "FRICTION"],
        WIND + SURF,
        current=True,
    ),
    "current-csigma": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "NUMERIC CSIGMA 0.9"], WIND, current=True
    ),
    "current-filter": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "NUMERIC FILTER 0.01"], WIND, current=True
    ),
    "dirimpl-wnum-ctheta": Case(
        [
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION",
            "NUMERIC DIRIMPL 0.5 -1. WNUM",
            "NUMERIC CTHETA 0.9",
        ],
        SURF,
    ),
    "dirimpl-depth-refrl": Case(
        [
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION",
            "NUMERIC DIRIMPL 0.5 -1. DEPTH",
            "NUMERIC REFRL 0.3 2.0",
        ],
        SURF,
    ),
    "surfbeat-uniform": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "SURFBEAT 0.01 50000 0.05 UNIFORM"], SURF
    ),
    "surfbeat-log": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "SURFBEAT 0.01 50000 0.05 LOG"], SURF
    ),
    "surfbeat-obstacle": Case(
        [
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION",
            "OBSTACLE TRANSM 0.3 REFL 0.5 LINE 1500.0 500.0 1500.0 1500.0",
            "SURFBEAT 0.01 50000 0.05 LOG",
        ],
        SURF,
        then=[],
    ),
    "off-sources": Case(["GEN3 KOMEN", "OFF SOURCES"], WIND),
    "off-swell": Case(
        [
            "GEN3 KOMEN",
            "OFF WINDGROWTH",
            "OFF QUAD",
            "OFF REFRAC",
            "OFF BREAKING",
            "OFF WCAPPING",
            "FRICTION COLLINS 0.015",
        ],
        SURF,
        wind=False,
    ),
    # BKD breaking with negative action densities. SSURF takes BKD's mean
    # frequency from M_WCAP's SIGM_WAM, which SINTGRL sets only where EDRKTOT
    # is positive. Negative action densities at low frequencies give a point
    # energy without it, so SSURF reads an earlier point's SIGM_WAM: SWAN's
    # previous point's, on a device that of the previous point its warp ran.
    # The first computation converges, which freezes BKD's breaker index
    # (MODGAM), so that the negative densities don't take the breaking away,
    # and the second starts from them: a hotstart's, or a boundary spectrum's
    # read from a file. Wind, whitecapping and the quadruplets would make NaNs
    # of them. The hotstart's computation stops after its first iteration,
    # where the hotstart's densities are.
    "bkd-negative-hotstart": Case(
        ["GEN3", "BREAKING BKD", "FRICTION", "OFF WCAPPING", "OFF QUAD"],
        ["QB"],
        wind=False,
        refuses=NEGATIVE_BKD,
        then=["INITIAL HOTSTART 'hot.dat' FREE", "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 1"],
        points=[(2200.0, 1400.0), (2000.0, 1400.0), (2200.0, 1200.0), (600.0, 1000.0)],
        files={"hot.dat": lambda: hotstart()},
    ),
    "bkd-negative-boundary": Case(
        ["GEN3", "BREAKING BKD", "FRICTION", "OFF WCAPPING", "OFF QUAD"],
        ["QB"],
        wind=False,
        refuses=NEGATIVE_BKD,
        then=["BOUNDSPEC SIDE SOUTH CONSTANT FILE 'bnd.sp2' 1"],
        points=[(2200.0, 0.0), (2000.0, 0.0), (2200.0, 200.0), (1800.0, 0.0)],
        files={"bnd.sp2": lambda: boundary()},
    ),
}


def depth(x: float, y: float) -> float:
    """Depth in metres: a beach from 18 m at the west boundary to 0.6 m in the east, with a bar."""
    across = x / (MX * DX)
    along = y / (MY * DX)
    bar = 1.2 * math.exp(-(((across - 0.7) / 0.08) ** 2))
    return 18.0 - 17.0 * across**0.8 - bar + 0.8 * math.sin(math.pi * along)


def land(x: float, y: float) -> float:
    """depth() with land 1 m high along the east boundary and along the second
    row from the south, but for its point on the west boundary."""
    if x == MX * DX or (y == DX and x > 0.0):
        return -1.0
    return depth(x, y)


def directions(case: Case) -> str:
    """CGRID's directions: the full circle, or the case's sector."""
    if case.sector is None:
        return "CIRCLE"
    return f"SECTOR {case.sector[0]:.1f} {case.sector[1]:.1f}"


def commands(name: str, case: Case) -> list[str]:
    fields = " ".join(["HSIGN", "TM01", "DIR", *case.block])
    return [
        f"PROJECT 'BCU' '{name[:4].upper()}'",
        "SET LEVEL 0.0",
        f"MODE {'NONSTATIONARY' if case.nonstationary else 'STATIONARY'} TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR 0. 0. 0. {MX * DX:.1f} {MY * DX:.1f} {MX} {MY} "
        f"{directions(case)} {case.ndir} 0.05 1.0 {case.msc}",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {MX} {MY} {DX:.1f} {DX:.1f}",
        "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
        *(
            [
                f"INPGRID CURRENT REGULAR 0. 0. 0. {MX} {MY} {DX:.1f} {DX:.1f}",
                "READINP CURRENT 1.0 'basin.cur' 3 0 FREE",
            ]
            if case.current
            else []
        ),
        *(["WIND 14.0 25.0"] if case.wind else []),
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        f"BOUNDSPEC SIDE WEST CONSTANT PAR 1.2 7.0 {case.direction:.1f} 25.0",
        *case.physics,
        *(["INITIAL ZERO"] if case.nonstationary else []),
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 8",
        f"POINTS 'P' {generate.coordinates(case.points or POINTS)}",
        f"TABLE 'P' HEAD 'P.tbl' {' '.join(OUTPUT + case.output)}",
        "SPEC 'P' SPEC2D 'P.sp2'",
        f"BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 {fields}",
        *computations(case),
        "STOP",
    ]


def computations(case: Case) -> list[str]:
    """The COMPUTE commands: one, or two with case.then between them. A
    nonstationary run computes three time steps of 10 minutes, or two in each
    of its two computations."""
    if case.nonstationary:
        ends = ["003000"] if case.then is None else ["002000", "004000"]
        starts = ["000000", *ends[:-1]]
        computes = [
            f"COMPUTE NONSTATIONARY 20260601.{start} 10 MIN 20260601.{end}"
            for start, end in zip(starts, ends, strict=True)
        ]
    else:
        computes = ["COMPUTE"] * (1 if case.then is None else 2)
    return [*computes[:1], *(case.then or []), *computes[1:]]


def current(x: float, y: float) -> tuple[float, float]:
    """A current in m/s: a jet along the basin that meanders, so that the
    directions each point sweeps differ along a diagonal."""
    across = x / (MX * DX)
    along = y / (MY * DX)
    jet = 1.6 * math.exp(-(((along - 0.5) / 0.22) ** 2)) * (0.5 + 0.5 * math.cos(math.pi * across))
    return jet, 0.7 * math.sin(2.0 * math.pi * across) * math.cos(math.pi * along)


# The frequencies and directions of the cases' spectra, and SWAN's ratio of
# one frequency to the next as a logarithm.
FREQUENCIES = [0.05 * (1.0 / 0.05) ** (i / 23) for i in range(24)]
DIRECTIONS = [7.5 + 15.0 * i for i in range(24)]
FRINTF = math.log(1.0 / 0.05) / 23

Spectrum = list[list[float]]


def spectrum(etot: float, bins: dict[int, float], dirs: list[int]) -> Spectrum:
    """A variance density in m2/Hz/degr, by frequency then direction: in directions dirs, at
    each frequency bin of bins in proportion to its weight, with energy etot."""
    width = [len(dirs) * f * FRINTF * 15.0 for f in FREQUENCIES]
    scale = etot / sum(weight * width[i] for i, weight in bins.items())
    return [
        [scale * bins.get(i, 0.0) if d in dirs else 0.0 for d in range(len(DIRECTIONS))]
        for i in range(len(FREQUENCIES))
    ]


def negative(etot: float, dirs: list[int]) -> Spectrum:
    """Energy etot, as twice etot at 0.35 to 0.46 Hz less etot at 0.05 to 0.065 Hz: in water a
    few metres deep or more, EDRKTOT is negative."""
    low = sum(FREQUENCIES[i] for i in range(3))
    high = sum(FREQUENCIES[i] for i in range(15, 18))
    bins = {i: -1.0 / low for i in range(3)} | {i: 2.0 / high for i in range(15, 18)}
    return spectrum(etot, bins, dirs)


def spectral_file(
    locations: list[tuple[float, float]], quantity: list[str], spectra: list[Spectrum | None]
) -> str:
    """SWAN's standard spectral file of 2-D spectra, ZERO where a spectrum is None."""
    lines = [
        "SWAN   1                                Swan standard spectral file, version",
        "$   Data written by tests/corpus/physics.py",
        "LOCATIONS                               locations in x-y-space",
        f"{len(locations):6d}                                  number of locations",
        *[f"{x:14.4f}{y:14.4f}" for x, y in locations],
        "AFREQ                                   absolute frequencies in Hz",
        f"{len(FREQUENCIES):6d}                                  number of frequencies",
        *[f"{f:10.4f}" for f in FREQUENCIES],
        "CDIR                                    spectral Cartesian directions in degr",
        f"{len(DIRECTIONS):6d}                                  number of directions",
        *[f"{d:10.4f}" for d in DIRECTIONS],
        "QUANT",
        "     1                                  number of quantities in table",
        *quantity,
    ]
    for values in spectra:
        if values is None:
            lines.append("ZERO")
            continue
        factor = max(abs(v) for row in values for v in row) / 9999.0
        lines += ["FACTOR", f"{factor:18.8E}"]
        lines += ["".join(f"{round(v / factor):6d}" for v in row) for row in values]
    return "\n".join([*lines, ""])


def hotstart() -> str:
    """bkd-negative-hotstart's hotstart: point (12, 8) with energy but negative densities in
    two directions, and SWAN's previous point (11, 8) and the device's (12, 7) with energy at
    different frequencies, which set different SIGM_WAMs."""
    locations = [(DX * i, DX * j) for i in range(MX + 1) for j in range(MY + 1)]
    special = {
        (11, 7): negative(1.5, [0, 1]),
        (10, 7): spectrum(0.05, {i: 1.0 for i in range(7, 10)}, [0, 1, 2]),
        (11, 6): spectrum(0.05, {i: 1.0 for i in range(12, 15)}, [0, 1, 2]),
    }
    sigmas = [2.0 * math.pi * f for f in FREQUENCIES]
    action: list[Spectrum | None] = []
    for i in range(MX + 1):
        for j in range(MY + 1):
            energy = special.get((i, j))
            action.append(
                None
                if energy is None
                else [[e / s for e in row] for row, s in zip(energy, sigmas, strict=True)]
            )
    quantity = [
        "AcDens                                  action densities",
        "m2s/Hz/deg                              unit",
        "0.                                      exception value",
    ]
    return spectral_file(locations, quantity, action)


def boundary() -> str:
    """bkd-negative-boundary's boundary spectrum."""
    quantity = [
        "VaDens                                  variance densities in m2/Hz/degr",
        "m2/Hz/degr                              unit",
        "   -0.9900E+02                          exception value",
    ]
    return spectral_file([(2200.0, 0.0)], quantity, [negative(1.2, [4, 5])])


# The quasi-coherent model's cases: a smaller basin, 24 by 16 cells of 50 m,
# with a sector of directions, where a shoal scatters the waves by depth, a
# vortex scatters them by current, and a beach makes GEN4's QC surf breaking
# act.
QC_MX, QC_MY, QC_DX = 24, 16, 50.0
QC_POINTS = [(600.0, 400.0), (900.0, 300.0), (1150.0, 500.0)]
# The CUDA backend runs QC scattering, but not GEN4's QC surf breaking.
QC_SURF_BREAKING = "the quasi-coherent model's surf breaking (GEN4 with BREAKING)"


def shoal(x: float, y: float) -> float:
    return 12.0 - 7.0 * math.exp(-(((x - 600.0) / 150.0) ** 2) - ((y - 400.0) / 120.0) ** 2)


def flat(x: float, y: float) -> float:
    return 10.0


def beach(x: float, y: float) -> float:
    return 8.0 - 7.6 * x / (QC_MX * QC_DX) + 0.3 * math.sin(math.pi * y / (QC_MY * QC_DX))


def vortex(x: float, y: float, peak: float = 0.6) -> tuple[float, float]:
    """A current in m/s that turns anticlockwise around the basin's centre."""
    dx, dy = (x - 600.0) / 150.0, (y - 400.0) / 150.0
    speed = peak * math.exp(-(dx * dx + dy * dy))
    return -speed * dy, speed * dx


@dataclass
class QcCase:
    physics: list[str]
    bottom: Callable[[float, float], float]
    current: bool = False
    output: list[str] = field(default_factory=list)
    refuses: str = ""
    spectral: str = "SECTOR -45. 45. 18 0.06 0.25 16"
    # The vortex's scale: its speed peaks at 0.43 times it, 106 m from the
    # centre.
    peak: float = 0.6


QC_CASES = {
    "qc-depth": QcCase(
        ["OFF QUAD", "OFF WCAP", "OFF BREAK", "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 24 24 TRUNC 3."],
        shoal,
    ),
    "qc-width": QcCase(
        ["OFF QUAD", "OFF WCAP", "OFF BREAK", "SCAT 1 GRID WIDTH 1.5 TRUNC 2.0 0.5"], shoal
    ),
    "qc-current": QcCase(
        ["OFF QUAD", "OFF WCAP", "OFF BREAK", "SCAT 2 GRID K -0.3 -0.3 0.6 0.6 24 24 TRUNC 3."],
        flat,
        current=True,
    ),
    "qc-surf": QcCase(
        ["GEN4", "BREAKING CONSTANT 1.0 0.73", "SCAT 1 GRID K -0.4 -0.4 0.8 0.8 24 24 TRUNC 3."],
        beach,
        output=["QB"],
        refuses=QC_SURF_BREAKING,
    ),
    # Scattering by current on 8 directions of the full circle, so that a
    # sweep's directions wrap past the eighth, and with refraction, so that
    # SOLMAT solves for them: frequencies up to 1 Hz, whose waves a vortex of
    # up to 1.5 m/s outruns from 0.52 Hz, have no direction in the sweeps
    # against it, where SWAN starts SOLMAT's back substitution in the previous
    # frequency.
    "qc-current-8dir": QcCase(
        ["OFF QUAD", "OFF WCAP", "OFF BREAK", "SCAT 2 GRID K -0.3 -0.3 0.6 0.6 24 24 TRUNC 3."],
        flat,
        current=True,
        spectral="CIRCLE 8 0.06 1.0 24",
        peak=3.5,
    ),
}


def qc_commands(name: str, case: QcCase) -> list[str]:
    grid = f"0. 0. 0. {QC_MX} {QC_MY} {QC_DX:.1f} {QC_DX:.1f}"
    return [
        f"PROJECT 'BCU' '{name[3:7].upper()}'",
        "SET LEVEL 0.0",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR 0. 0. 0. {QC_MX * QC_DX:.1f} {QC_MY * QC_DX:.1f} {QC_MX} {QC_MY} "
        f"{case.spectral}",
        f"INPGRID BOTTOM REGULAR {grid}",
        "READINP BOTTOM 1.0 'qc.bot' 3 0 FREE",
        *(
            [f"INPGRID CURRENT REGULAR {grid}", "READINP CURRENT 1.0 'qc.cur' 3 0 FREE"]
            if case.current
            else []
        ),
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE WEST CONSTANT PAR 1.0 10.0 0.0 10.0",
        *case.physics,
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 6",
        f"POINTS 'P' {generate.coordinates(QC_POINTS)}",
        f"TABLE 'P' HEAD 'P.tbl' {' '.join(OUTPUT + case.output)}",
        "SPEC 'P' SPEC2D 'P.sp2'",
        "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 HSIGN TM01 DIR",
        "COMPUTE",
        "STOP",
    ]


# The exact quadruplets' cases (QUADRUPL 51 to 53). XNL_INIT writes a binary
# grid of interactions for each 0.1 m class of the depths, and each point
# integrates over every pair of wave numbers, so the grids are small: 5 by 4
# points of 1000 m for deep water, for WAM's depth scaling and for finite
# depth, and a transect of 7 points, one dry, for finite depth, which writes
# six grid files. The spectra keep the grids' arrays above glibc's mmap
# threshold of 128 KiB, so that the reference's ALLOCATE gets fresh zeroed
# pages: XNL_INIT writes elements of them that it never sets. Its later
# ALLOCATEs may get memory that the reference used before, so a second
# COMPUTE makes no grid of a new class: it reads those of the first.
@dataclass
class XnlCase:
    iquad: int
    depths: list[list[float]]
    # The depths of a second COMPUTE, which reads them first, if any.
    second: list[list[float]] | None = None


def xnl_commands(case: XnlCase) -> list[str]:
    iquad, depths = case.iquad, case.depths
    oned = len(depths) == 1
    mx, my = len(depths[0]) - 1, len(depths) - 1
    dx = 200.0 if oned else 1000.0
    output = [
        f"POINTS 'P' {generate.coordinates([(200.0, 0.0), (600.0, 0.0), (1000.0, 0.0)])}"
        if oned
        else f"POINTS 'P' {generate.coordinates([(2000.0, 1500.0), (3500.0, 2500.0)])}",
        f"TABLE 'P' HEAD 'P.tbl' {' '.join(OUTPUT)}",
        "SPEC 'P' SPEC1D 'P.sp1'" if oned else "SPEC 'P' SPEC2D 'P.sp2'",
        "TABLE 'COMPGRID' NOHEAD 'grid.tbl' XP HSIGN TM01 DEPTH"
        if oned
        else "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 HSIGN TM01 DIR",
    ]
    return [
        f"PROJECT 'BCU' 'XN{iquad}'",
        "SET LEVEL 0.0 NAUTICAL",
        f"MODE STATIONARY {'ONEDIMENSIONAL' if oned else 'TWODIMENSIONAL'}",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR 0. 0. 0. {mx * dx:.1f} {my * dx:.1f} {mx} {my} CIRCLE 24 0.05 0.6 17",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {mx} {my} {dx:.1f} {1.0 if oned else dx:.1f}",
        "READINP BOTTOM 1.0 'xnl.bot' 3 0 FREE",
        f"WIND {10.0 if oned else 12.0:.1f} {270.0 if oned else 250.0:.1f}",
        "GEN3 KOMEN",
        f"QUADRUPL {iquad}",
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 4",
        *output,
        "COMPUTE",
        *(
            [
                "READINP BOTTOM 1.0 'xnl2.bot' 3 0 FREE",
                "BLOCK 'COMPGRID' NOHEAD 'grid2.dat' LAY 3 HSIGN TM01 DIR",
                "COMPUTE",
            ]
            if case.second is not None
            else []
        ),
        "STOP",
    ]


XNL_CASES = {
    "xnl-deep": XnlCase(51, [[40.0 + 5.0 * i + 2.0 * j for i in range(5)] for j in range(4)]),
    "xnl-depth-scaled": XnlCase(
        52, [[4.0 + 2.0 * i + 0.5 * j for i in range(5)] for j in range(4)]
    ),
    "xnl-finite-depth": XnlCase(53, [[10.0, 8.0, 6.0, 5.0, 4.0, 3.0, -1.0]]),
    # Six classes of depth, which cross the anti-diagonals that a GPU computes
    # at once, one of them with points at 6.0 and 6.02 m, of one class but
    # different depths; and three dry points.
    "xnl-finite-depth-2d": XnlCase(
        53,
        [
            [10.0, 8.0, 6.0, 5.0, 4.0],
            [8.0, 6.0, 5.0, 4.0, 3.0],
            [8.0, 6.02, 4.0, 3.0, -1.0],
            [6.0, 5.0, 3.0, -1.0, -1.0],
        ],
    ),
    # Two computations, whose XNL_INITs warn of their dry points in
    # xnl4v5.err, the second counting on from the first's warnings. The
    # second wets an interior point again, at the depth of a class of the
    # first, and dries two others: a device that kept the first's tables
    # would compute there without its grid, which the conformance test sees
    # in MEMNL4. It has no class of depth that the first lacks.
    "xnl-dry-two-computes": XnlCase(
        53,
        [
            [8.0, 8.0, 6.0, 5.0, 4.0],
            [8.0, -1.0, 5.0, 4.0, 4.0],
            [6.0, 5.0, 4.0, 4.0, 4.0],
            [5.0, 4.0, 4.0, -1.0, -1.0],
        ],
        [
            [8.0, 8.0, 6.0, 5.0, 4.0],
            [8.0, 6.0, 5.0, -1.0, 4.0],
            [6.0, 5.0, -1.0, 4.0, 4.0],
            [5.0, 4.0, 4.0, -1.0, -1.0],
        ],
    ),
}


# --- The closure decks ---------------------------------------------------------
#
# Decks for the reference lines of slice B's rows that the cases above leave
# unrun: input errors, values and SWAN's test output of the quasi-coherent
# model, Babanin's wind input, surf beat, the triads' biphases and the
# multiple DIA. Test output runs on the CPU only: the CUDA backend refuses
# TEST from level 10.


def test_level(level: int) -> str:
    return f"TEST level {level} (the GPU runs levels below 10)"


CLOSURE_CASES = {
    # Surf beat with an energy threshold (EMIN) above 0.1, which ends the run
    # with a terminating error after the computation.
    "surfbeat-emin": Case(
        ["GEN3 WESTH", "BREAKING", "FRICTION", "SURFBEAT 0.01 50000 0.2"],
        SURF,
    ),
    # Test output at a test point: Babanin's wind input, its linear growth and
    # its reduction by sea ice, and De Wit's biphase.
    "st6-test": Case(
        [
            "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW",
            "SICE",
            "ICE 0.3 0.4",
            "BREAKING",
            "FRICTION",
            "TRIAD DCTA BIPHASE DEWIT 2.0",
            "TEST 120,0 POINTS IJ 8 5",
        ],
        WIND + SURF,
        refuses=test_level(120),
    ),
    # Errors that would change the computation, which doesn't start:
    # Saprykina's biphase with A 0, and a keyword MDIA doesn't know, after
    # which it leaves its coefficients without values. Each command stops at
    # its error, so it stands alone on its line.
    "errors-stop": Case(
        [
            "GEN3 WESTH",
            "BREAKING",
            "FRICTION",
            "TRIAD DCTA BIPHASE SAPRYKINA 0.",
            "MDIA BOGUS",
        ],
    ),
}


# The quasi-coherent model's surf breaking on 8 by 6 meshes of 50 m over a
# steep beach from 50 m deep to 2 m, whose interpolations land exactly on the
# last points of their grids at the deep points (over 37 m). The wave number
# grid ends at k = 0.25. FHIGH makes the highest sigma equal to that k's sigma
# in deep water, and with 16 meshes FRINTF divides exactly (SWQCSURF 2531).
# FLOW makes SWAN's own k at FHIGH 0.25 too.
QCS_MX, QCS_MY, QCS_DX = 8, 6, 50.0


def steep_beach(x: float, y: float) -> float:
    return 50.0 - 48.0 * x / (QCS_MX * QCS_DX)


def qc_surf_exact_commands() -> list[str]:
    grid = f"0. 0. 0. {QCS_MX} {QCS_MY} {QCS_DX:.1f} {QCS_DX:.1f}"
    return [
        "PROJECT 'BCU' 'SURF'",
        "SET LEVEL 0.0",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        f"CGRID REGULAR 0. 0. 0. {QCS_MX * QCS_DX:.1f} {QCS_MY * QCS_DX:.1f} "
        f"{QCS_MX} {QCS_MY} SECTOR 0. 180. 18 0.05053 0.24924396 16",
        f"INPGRID BOTTOM REGULAR {grid}",
        "READINP BOTTOM 1.0 'qc.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        f"BOUNDSPEC SEGMENT IJ 0 0 0 {QCS_MY} CONSTANT PAR 1.0 10.0 30.0 10.0",
        "GEN4",
        "BREAKING CONSTANT 1.0 0.73",
        "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 16 16",
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 3",
        f"POINTS 'P' {generate.coordinates([(200.0, 150.0), (300.0, 100.0)])}",
        f"TABLE 'P' HEAD 'P.tbl' {' '.join([*OUTPUT, 'QB'])}",
        "SPEC 'P' SPEC2D 'P.sp2'",
        "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 HSIGN TM01 DIR",
        "COMPUTE",
        "STOP",
    ]


# The quasi-coherent model on a mesh of 10 by 6 squares of 100 m: its surf
# breaking at TEST 101, at which VARCHK writes at every vertex, on a bottom that
# breaks the waves within a few vertices. There the integral of
# the dissipation in wave number space strays from the bulk value, so VARCHK
# corrects it at some vertices and reports it at others. Also De Wit's
# averaged biphase, which an unstructured grid doesn't have: an error that
# leaves the computation as it is, MAXERR 2.
QCU_NX, QCU_NY, QCU_DX = 10, 6, 100.0
QC_MESH = "the quasi-coherent model on an unstructured grid"


def mesh_beach(x: float, y: float) -> float:
    return 12.0 - 11.5 * x / (QCU_NX * QCU_DX)


def qc_unstructured_commands() -> list[str]:
    interior = 3 * (QCU_NX + 1) + 5 + 1
    return [
        "PROJECT 'BCU' 'QCUN'",
        "SET LEVEL 0.0 MAXERR 2",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES CARTESIAN",
        "CGRID UNSTRUCTURED SECTOR -45. 45. 12 0.06 0.25 10",
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {QCU_NX} {QCU_NY} {QCU_DX:.1f} {QCU_DX:.1f}",
        "READINP BOTTOM 1.0 'mesh.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 2.0 8.0 0.0 10.0",
        "GEN4",
        "BREAKING CONSTANT 1.0 0.73",
        "SCAT 1 GRID K -0.25 -0.25 0.5 0.5 16 16 TRUNC 3.",
        "TRIAD DCTA BIPHASE DEWIT 2.0",
        f"TEST 101,0 POINTS IJ 1 {interior}",
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 3",
        f"POINTS 'P' {generate.coordinates([(300.0, 300.0), (700.0, 200.0)])}",
        f"TABLE 'P' HEAD 'P.tbl' {' '.join([*OUTPUT, 'QB'])}",
        "SPEC 'P' SPEC2D 'P.sp2'",
        "BLOCK 'COMPGRID' NOHEAD 'grid.dat' LAY 3 HSIGN TM01 DIR",
        "COMPUTE",
        "STOP",
    ]


def write_closure() -> None:
    """Writes the closure decks other than the basin's (CLOSURE_CASES)."""

    def deck(name: str, lines: list[str], refuses: str) -> Path:
        directory = ROOT / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "INPUT").write_text("\n".join([*lines, ""]), encoding="ascii")
        (directory / "cuda-refuses").write_text(refuses + "\n", encoding="ascii")
        return directory

    directory = deck("qc-surf-exact", qc_surf_exact_commands(), QC_SURF_BREAKING)
    generate.write_bottom(
        directory / "qc.bot",
        [
            [steep_beach(QCS_DX * i, QCS_DX * j) for i in range(QCS_MX + 1)]
            for j in range(QCS_MY + 1)
        ],
    )
    directory = deck("qc-unstructured", qc_unstructured_commands(), QC_MESH)
    mesh = unstructured.mesh(QCU_NX, QCU_NY, QCU_DX, 41, unstructured.west_open)
    (directory / "mesh.node").write_text(unstructured.node_text(mesh), encoding="ascii")
    (directory / "mesh.ele").write_text(unstructured.ele_text(mesh), encoding="ascii")
    (directory / "mesh.bot").write_text(
        unstructured.grid_text([mesh_beach], QCU_NX, QCU_NY, QCU_DX, QCU_DX), encoding="ascii"
    )


def main() -> None:
    for name, case in {**CASES, **CLOSURE_CASES}.items():
        directory = ROOT / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "INPUT").write_text("\n".join([*commands(name, case), ""]), encoding="ascii")
        bottom = case.bottom or depth
        generate.write_bottom(
            directory / "basin.bot",
            [[bottom(DX * i, DX * j) for i in range(MX + 1)] for j in range(MY + 1)],
        )
        if case.current:
            fields = [[current(DX * i, DX * j) for i in range(MX + 1)] for j in range(MY + 1)]
            generate.write_bottom(
                directory / "basin.cur",
                [[u for u, _ in row] for row in fields] + [[v for _, v in row] for row in fields],
            )
        for filename, write in case.files.items():
            (directory / filename).write_text(write(), encoding="ascii")
        refusal = directory / "cuda-refuses"
        if case.refuses:
            refusal.write_text(case.refuses + "\n", encoding="ascii")
        elif refusal.exists():
            refusal.unlink()
    for name, qc_case in QC_CASES.items():
        directory = ROOT / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "INPUT").write_text(
            "\n".join([*qc_commands(name, qc_case), ""]), encoding="ascii"
        )
        points = range(QC_MX + 1), range(QC_MY + 1)
        generate.write_bottom(
            directory / "qc.bot",
            [[qc_case.bottom(QC_DX * i, QC_DX * j) for i in points[0]] for j in points[1]],
        )
        if qc_case.current:
            fields = [
                [vortex(QC_DX * i, QC_DX * j, qc_case.peak) for i in points[0]] for j in points[1]
            ]
            generate.write_bottom(
                directory / "qc.cur",
                [[u for u, _ in row] for row in fields] + [[v for _, v in row] for row in fields],
            )
        refusal = directory / "cuda-refuses"
        if qc_case.refuses:
            refusal.write_text(qc_case.refuses + "\n", encoding="ascii")
        elif refusal.exists():
            refusal.unlink()
    for name, xnl_case in XNL_CASES.items():
        directory = ROOT / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "INPUT").write_text("\n".join([*xnl_commands(xnl_case), ""]), encoding="ascii")
        generate.write_bottom(directory / "xnl.bot", xnl_case.depths)
        if xnl_case.second is not None:
            generate.write_bottom(directory / "xnl2.bot", xnl_case.second)
        (directory / "cuda-refuses").unlink(missing_ok=True)
    write_closure()


if __name__ == "__main__":
    main()
