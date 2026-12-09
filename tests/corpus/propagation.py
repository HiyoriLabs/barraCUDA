# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the propagation corpus in tests/corpus/propagation/.

Each case runs SWAN's propagation on a small basin whose real depths are all
positive, with an island and a headland of exception points inside the grid,
at a DEPMIN below -1, the depth of the dummy grid point. There the stopping
criteria take each exception point as a wet point, all of them at the dummy
point's index, and SORDUP's and S&L's stencils keep exception points, in
Cartesian and spherical coordinates and on a grid that repeats in x. A case's
`cuda-refuses` names what the CUDA backend refuses in it.

Run from the repository root:

    python3 tests/corpus/propagation.py
"""

from __future__ import annotations

import math
from pathlib import Path

import generate as synthetic

ROOT = Path(__file__).resolve().parent / "propagation"

MX, MY, DX = 20, 14, 200.0
SPECTRAL = "CIRCLE 24 0.05 1.0 20"
DAY = "20240101"
# A negative DABS makes SWSTPC's convergence take its curvature path.
STOPC = "NUMERIC STOPC -2.0 0.01 0.005 99.5 STAT 12"
ACCUR = "NUMERIC ACCUR 0.02 0.02 0.02 98 STAT 12"


def write_case(name: str, commands: list[str], refuses: str | None = None) -> Path:
    """The case's INPUT, and its `cuda-refuses` if the CUDA backend refuses it."""
    case = ROOT / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "INPUT").write_text("\n".join([*commands, "STOP", ""]), encoding="ascii")
    if refuses is not None:
        (case / "cuda-refuses").write_text(refuses + "\n", encoding="ascii")
    return case


def exception(i: int, j: int, repeating: bool) -> bool:
    """An island in the middle of the basin and a headland on its coast; on a
    grid that repeats in x, more exception points on either side of the seam,
    where the stencils across it reach them."""
    island = 9 <= i <= 11 and 6 <= j <= 8
    headland = j <= 1 and 3 <= i <= 6
    seam = repeating and j in (4, 5, 10) and i in (1, MX - 2)
    return island or headland or seam


def depth(i: int, j: int) -> float:
    """Shoaling towards the coast at j 0, with a mound off the island."""
    mound = 3.0 * math.exp(-(((i - 14) / 2.5) ** 2) - ((j - 9) / 2.0) ** 2)
    return 3.0 + 1.6 * j - mound + 0.4 * math.sin(0.7 * i)


def write_basin(
    case: Path, repeating: bool = False, shoal: tuple[int, int, float] | None = None
) -> None:
    """The basin's bottom; with shoal (i, j, d), the point (i, j) at depth d."""
    rows = [
        [synthetic.EXCEPTION if exception(i, j, repeating) else depth(i, j) for i in range(MX + 1)]
        for j in range(MY + 1)
    ]
    if shoal is not None:
        i, j, d = shoal
        rows[j][i] = d
    synthetic.write_bottom(case / "basin.bot", rows)


def number(value: float) -> str:
    """value with the decimals it needs, at least one."""
    text = f"{value:.4f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def basin(
    project: str,
    mode: str = "STATIONARY",
    coordinates: str = "CARTESIAN",
    origin: tuple[float, float] = (0.0, 0.0),
    spacing: float = DX,
) -> list[str]:
    """The basin's grid, bottom and forcing at DEPMIN -2, with waves from the
    north."""
    x0, y0 = origin
    return [
        f"PROJECT 'BCU' '{project}'",
        "SET LEVEL 0.0 DEPMIN -2.0",
        f"MODE {mode} TWODIMENSIONAL",
        f"COORDINATES {coordinates}",
        f"CGRID REGULAR {x0:.2f} {y0:.2f} 0.0 {number(spacing * MX)} {number(spacing * MY)} "
        f"{MX} {MY} {SPECTRAL}",
        f"INPGRID BOTTOM REGULAR {x0:.2f} {y0:.2f} 0.0 {MX} {MY} {number(spacing)} "
        f"{number(spacing)} EXCEPTION {synthetic.EXCEPTION:.1f}",
        "READINP BOTTOM 1.0 'basin.bot' 3 0 FREE",
        "WIND 12.0 250.0",
        "GEN3 WESTH",
        "BREAKING",
        "FRICTION JONSWAP",
    ]


def north(repeating: bool = False) -> str:
    """Waves from the north; on a grid that repeats in x, whose last column is
    its first, along that side's segment."""
    side = f"SEGMENT IJ 0 {MY} {MX - 1} {MY}" if repeating else "SIDE NORTH"
    return f"BOUNDSPEC {side} CONSTANT PAR 1.5 8.0 270.0 25.0"


def outputs(
    name: str, origin: tuple[float, float] = (0.0, 0.0), spacing: float = DX, when: str = ""
) -> list[str]:
    """A table and spectra at points behind the island and near the coast,
    and fields over the grid."""
    x0, y0 = origin
    pairs = [(x0 + spacing * i, y0 + spacing * j) for i, j in ((10, 4), (13, 7), (5, 3), (16, 12))]
    return [
        f"POINTS '{name}' {synthetic.coordinates(pairs)}",
        f"TABLE '{name}' HEADER '{name}.tbl' HSIGN RTP TM01 DIR DSPR DEPTH {when}".rstrip(),
        f"SPEC '{name}' SPEC2D '{name}.sp2' {when}".rstrip(),
        f"BLOCK 'COMPGRID' NOHEAD '{name}-field.dat' LAY 4 HSIGN TM01 DIR {when}".rstrip(),
    ]


def stamp(seconds: int) -> str:
    hours, rest = divmod(seconds, 3600)
    return f"{DAY}.{hours:02d}{rest // 60:02d}{rest % 60:02d}"


def stationary(
    name: str,
    project: str,
    out: str,
    commands: list[str],
    refuses: str | None = None,
    shoal: tuple[int, int, float] | None = None,
) -> None:
    """A stationary case on the basin, with its outputs named out."""
    case = write_case(
        name, [*basin(project), north(), *commands, *outputs(out), "COMPUTE"], refuses
    )
    write_basin(case, shoal=shoal)


def main() -> None:
    # BSBT, which never reads the dummy point, with both stopping criteria.
    stationary("bsbt-depmin", "PR01", "BD", ["PROP BSBT", STOPC])
    stationary("bsbt-depmin-accur", "PR02", "BD", ["PROP BSBT", ACCUR])
    # SORDUP, the stationary default, whose stencil keeps exception points
    # upwind of a point, with both criteria, and with the propagation's
    # transport in x and y as output, which the CUDA backend's diagnostic
    # image computes in ADDDIS.
    stationary("sordup-depmin", "PR03", "SD", [STOPC])
    stationary("sordup-depmin-accur", "PR04", "SD", [ACCUR])
    stationary(
        "sordup-depmin-transport",
        "PR05",
        "TR",
        [STOPC, "BLOCK 'COMPGRID' NOHEAD 'TR-propxy.dat' LAY 4 PROPXY HSIGN"],
    )
    # SORDUP in spherical coordinates, where SWGEOM leaves the cosine of an
    # exception point's latitude from an earlier point.
    origin, spacing = (3.0, 52.0), 0.003
    case = write_case(
        "sordup-depmin-spherical",
        [
            *basin("PR06", coordinates="SPHERICAL", origin=origin, spacing=spacing),
            north(),
            STOPC,
            *outputs("SP", origin, spacing),
            "COMPUTE",
        ],
    )
    write_basin(case)
    # S&L from SWINCO's default state, with GSE's wave age, which reads the
    # old level at the stencil's corners, exception points among them; and on
    # a grid that repeats in x, whose stencils reach exception points across
    # the seam.
    when = f"OUTPUT {stamp(0)} 2 MIN"
    run = f"COMPUTE NONSTATIONARY {stamp(0)} 1 MIN {stamp(360)}"
    case = write_case(
        "sl-depmin",
        [
            *basin("PR07", "NONSTATIONARY"),
            north(),
            "PROP GSE 0.5 HR",
            *outputs("SL", when=when),
            run,
        ],
    )
    write_basin(case)
    case = write_case(
        "sl-depmin-repeating",
        [
            *basin("PR08", "NONSTATIONARY", "CARTESIAN REPEATING"),
            north(repeating=True),
            *outputs("RP", when=when),
            run,
        ],
    )
    write_basin(case, repeating=True)
    # A wet point of negative depth, above DEPMIN, where KSCIP1's wave numbers
    # are NaN.
    stationary(
        "wet-negative-depth",
        "PR09",
        "WN",
        ["PROP BSBT", STOPC],
        "wet grid points of non-positive depth",
        shoal=(16, 2, -0.5),
    )


if __name__ == "__main__":
    main()
