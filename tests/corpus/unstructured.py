# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the unstructured corpus in tests/corpus/unstructured/.

Each case is a SWAN command file, INPUT, with a Triangle mesh, mesh.node and
mesh.ele, and its bottom and current on regular input grids; a few read the
mesh in ADCIRC's or Easymesh's format, their input at the vertices, or a
nest grid's vertices. The mesh is a
regular grid of squares whose vertices are moved at random, each square cut
along a random diagonal, with blocks of squares left out for an island or a
bay. Bottom and current are analytic. Each case has a fixed seed, so it is the
same on every run, and runs in seconds. The vertex-order experiment
(docs/parity-evidence.md) runs them, and slice F's port is checked on them. A
case that the CUDA backend refuses holds cuda-refuses with its reason
(REFUSALS). The cases with output of ADDDIS's quantities run in the CUDA
backend's mesh diagnostic image, and the others in its mesh image.

The cases come in sections by what they cover, each with its own CASES and
REFUSALS: first the meshes' own, then those that lift the CUDA backend's
refusals of options on a mesh, in the groups of unverified_on_meshes
(src/backend/cuda/unsupported.cpp), then those that run what no other case
runs of the inventory's rows (tests/corpus/features.toml). A new case goes in
the section of what it verifies.

Run from the repository root:

    python3 tests/corpus/unstructured.py
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "unstructured"

# A block of squares (i0, i1, j0, j1): squares i0 <= i < i1, j0 <= j < j1.
Block = tuple[int, int, int, int]
# A boundary vertex's marker from its grid indices: 1 is SIDE 1, and so on.
Marker = Callable[[int, int], int]
# A case's files, by name.
Case = Callable[[], dict[str, str]]


@dataclass(frozen=True)
class Mesh:
    # x, y and boundary marker (0 inside) of each vertex, numbered from 1.
    nodes: tuple[tuple[float, float, int], ...]
    # The vertex numbers of each triangle, counterclockwise.
    cells: tuple[tuple[int, int, int], ...]


def mesh(
    nx: int, ny: int, spacing: float, seed: int, marker: Marker, holes: Sequence[Block] = ()
) -> Mesh:
    """The mesh of nx by ny squares of side spacing, from (0, 0).

    Each vertex moves by up to a fifth of spacing in x and y, a vertex on the
    outer boundary only along it, and the corners not at all. Each square is
    cut along a random diagonal. The squares in holes are left out. marker
    gives each boundary vertex its marker from its grid indices.
    """
    rng = random.Random(seed)
    shift = 0.2 * spacing
    points = {}
    for j in range(ny + 1):
        for i in range(nx + 1):
            dx, dy = rng.uniform(-shift, shift), rng.uniform(-shift, shift)
            if i in (0, nx):
                dx = 0.0
            if j in (0, ny):
                dy = 0.0
            points[i, j] = (round(i * spacing + dx, 2), round(j * spacing + dy, 2))
    removed = {(i, j) for i0, i1, j0, j1 in holes for i in range(i0, i1) for j in range(j0, j1)}
    triangles = []
    for j in range(ny):
        for i in range(nx):
            diagonal = rng.random() < 0.5
            if (i, j) in removed:
                continue
            p00, p10, p11, p01 = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            if diagonal:
                triangles += [(p00, p10, p11), (p00, p11, p01)]
            else:
                triangles += [(p00, p10, p01), (p10, p11, p01)]
    used = sorted({p for triangle in triangles for p in triangle}, key=lambda p: (p[1], p[0]))
    number = {p: n for n, p in enumerate(used, start=1)}
    edges: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for triangle in triangles:
        for a, b in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    boundary = {p for (a, b), count in edges.items() if count == 1 for p in (a, b)}
    nodes = tuple((*points[p], marker(*p) if p in boundary else 0) for p in used)
    cells = tuple((number[a], number[b], number[c]) for a, b, c in triangles)
    return Mesh(nodes, cells)


def node_text(m: Mesh) -> str:
    lines = [f"{len(m.nodes)} 2 0 1"]
    lines += [f"{n} {x:.2f} {y:.2f} {mark}" for n, (x, y, mark) in enumerate(m.nodes, start=1)]
    return "\n".join(lines) + "\n"


def ele_text(m: Mesh) -> str:
    lines = [f"{len(m.cells)} 3 0"]
    lines += [f"{n} {a} {b} {c}" for n, (a, b, c) in enumerate(m.cells, start=1)]
    return "\n".join(lines) + "\n"


def easymesh_node_text(m: Mesh) -> str:
    """Easymesh's .n file: vertices numbered from 0, read with FORMAT
    (6X,2E22.15,I3)."""
    lines = [f"{len(m.nodes)}"]
    lines += [f"{n:4d}: {x:22.15e}{y:22.15e}{mark:3d}" for n, (x, y, mark) in enumerate(m.nodes)]
    return "\n".join(lines) + "\n"


def easymesh_element_text(m: Mesh) -> str:
    """Easymesh's .e file: the vertices of each cell, numbered from 0, read
    with FORMAT (5X,3I5,A)."""
    lines = [f"{len(m.cells)}"]
    lines += [f"{n:4d}:{a - 1:5d}{b - 1:5d}{c - 1:5d}" for n, (a, b, c) in enumerate(m.cells)]
    return "\n".join(lines) + "\n"


def adcirc_text(m: Mesh, depth: Callable[[float, float], float]) -> str:
    """ADCIRC's fort.14: the vertices with their depths, the cells, then the
    boundaries, whose vertices take the segment's number as their marker:
    the open one, marker 1, then the land, marker 2."""
    lines = ["mesh", f"{len(m.cells)} {len(m.nodes)}"]
    lines += [
        f"{n} {x:.2f} {y:.2f} {depth(x, y):.3f}" for n, (x, y, _) in enumerate(m.nodes, start=1)
    ]
    lines += [f"{n} 3 {a} {b} {c}" for n, (a, b, c) in enumerate(m.cells, start=1)]
    open_side = [n for n, (_, _, mark) in enumerate(m.nodes, start=1) if mark == 1]
    land = [n for n, (_, _, mark) in enumerate(m.nodes, start=1) if mark == 2]
    lines += ["1", f"{len(open_side)}", f"{len(open_side)} 0", *map(str, open_side)]
    lines += ["1", f"{len(land)}", f"{len(land)} 0", *map(str, land)]
    return "\n".join(lines) + "\n"


def vertex_text(m: Mesh, values: Iterable[Callable[[float, float], float]]) -> str:
    """Each function at the vertices, one a line, as READINP reads it on an
    unstructured input grid; one function after the other."""
    return "".join(f"{f(x, y):.3f}\n" for f in values for x, y, _ in m.nodes)


def grid_text(
    values: Iterable[Callable[[float, float], float]], mx: int, my: int, dx: float, dy: float
) -> str:
    """Each function on the regular grid of mx by my meshes, row by row from
    y = 0, as READINP reads it with IDLA 3; one function after the other."""
    rows = []
    for function in values:
        for j in range(my + 1):
            rows.append(" ".join(f"{function(i * dx, j * dy):.3f}" for i in range(mx + 1)))
    return "\n".join(rows) + "\n"


# --- the cases ---------------------------------------------------------------

NX, NY, SPACING = 30, 20, 100.0
LENGTH, WIDTH = NX * SPACING, NY * SPACING


def sloping(x: float, y: float) -> float:
    """20 m deep at x = 0, 2 m at the far side, with a bar along y = 1300 m."""
    return 20.0 - 18.0 * x / LENGTH - 3.0 * math.exp(-(((y - 1300.0) / 250.0) ** 2))


def shoal(x: float, y: float) -> float:
    """sloping() with a shoal around (2200, 700) that rises 2 m out of the water."""
    return sloping(x, y) - 9.0 * math.exp(
        -(((x - 2200.0) / 300.0) ** 2) - ((y - 700.0) / 300.0) ** 2
    )


def tidal_shoal(x: float, y: float) -> float:
    """sloping() with a shoal around (2200, 700) whose top stands 0.2 m out of
    the water at rest, so that a tide of 0.6 m wets and dries it."""
    return sloping(x, y) - 7.0 * math.exp(
        -(((x - 2200.0) / 300.0) ** 2) - ((y - 700.0) / 300.0) ** 2
    )


def eddy_u(x: float, y: float) -> float:
    return (
        -0.8
        * (y - 1000.0)
        / 600.0
        * math.exp(-(((x - 1500.0) / 600.0) ** 2) - ((y - 1000.0) / 600.0) ** 2)
    )


def eddy_v(x: float, y: float) -> float:
    return (
        0.8
        * (x - 1500.0)
        / 600.0
        * math.exp(-(((x - 1500.0) / 600.0) ** 2) - ((y - 1000.0) / 600.0) ** 2)
    )


def west_open(i: int, j: int) -> int:
    """SIDE 1 along x = 0, closed elsewhere (2)."""
    return 1 if i == 0 else 2


def west_and_south_open(i: int, j: int) -> int:
    """SIDE 1 along x = 0, SIDE 3 along y = 0, closed elsewhere (2)."""
    return 1 if i == 0 else 3 if j == 0 else 2


GRIDS = (
    "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24\n"
    "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n"
    f"INPGRID BOTTOM REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n"
    "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n"
)
WAVES = (
    "BOUND SHAPESPEC JONSWAP PEAK DSPR DEGREES\nBOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.0 6. 10. 25.\n"
)
# Without wind, SWAN refuses its default quadruplets.
CALM = "OFF QUAD\nOFF WCAP\n"
OUTPUT = (
    "BLOCK 'COMPGRID' NOHEAD 'block.mat' LAY 3 HSIGN TM01 DIR DSPR QB DISSIP\n"
    "POINTS 'P' 500. 1000. 1500. 1000. 2500. 1000. 1500. 300.\n"
    "TABLE 'P' HEAD 'points.tab' HSIGN TM01 DIR DSPR QB DISSIP\n"
    "SPEC 'P' SPEC2D 'points.sp2'\n"
)


# The output without ADDDIS's quantities, whose cases the CUDA backend runs in
# its mesh image, and not in the mesh diagnostic image.
PLAIN_OUTPUT = OUTPUT.replace(" DISSIP", "")
# Twelve time steps of five minutes.
NONSTATIONARY = "COMPUTE NONSTAT 20261201.000000 5 MIN 20261201.010000\n"


def command_file(name: str, *parts: str) -> str:
    """The command file of a case; SWAN takes project names of up to 16 characters."""
    return f"PROJ '{name}' 'F'\n" + "".join(parts) + "COMPUTE\nSTOP\n"


def plain(seed: int, holes: Sequence[Block] = (), marker: Marker = west_open) -> Mesh:
    return mesh(NX, NY, SPACING, seed, marker, holes)


def files(
    m: Mesh, command: str, bottom: Callable[[float, float], float] = sloping
) -> dict[str, str]:
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": grid_text([bottom], NX, NY, SPACING, SPACING),
    }


def wind() -> dict[str, str]:
    """Stationary, with wind and the third-generation physics: four sweeps,
    then one sweep over the full circle from the fourth iteration."""
    command = command_file(
        "wind",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nTRIADS\nNUM STOPC STAT 25\n",
        OUTPUT,
    )
    return files(plain(11), command)


def current() -> dict[str, str]:
    """An eddy: frequency shifting, refraction and the SIP solver, with the
    ACCUR stopping criterion."""
    command = command_file(
        "current",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM ACCUR STAT 25\n",
        OUTPUT,
    )
    return {
        **files(plain(12), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def island() -> dict[str, str]:
    """An island, a bay in the far boundary, waves on two sides, and a shoal
    whose top is dry, so its vertices are inactive; vertices sorted along 57
    degrees."""
    command = command_file(
        "island",
        "SET SORT 57.\n",
        GRIDS,
        "WIND 10. 60.\n",
        WAVES,
        "BOUNDSPEC SIDE 3 CCW CONSTANT PAR 0.5 4. 80. 30.\n",
        "GEN3 WESTH\nBREAKING\nFRICTION\nTRIADS\nNUM STOPC STAT 25\n",
        OUTPUT,
    )
    holes = [(8, 12, 12, 16), (20, 26, 16, 20)]
    return files(plain(13, holes, west_and_south_open), command, shoal)


def crest() -> dict[str, str]:
    """One sweep over the full circle in every iteration (SET NSWEEP 1)."""
    command = command_file(
        "crest",
        "SET NSWEEP 1\n",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        OUTPUT,
    )
    return files(plain(14), command)


def nonstationary() -> dict[str, str]:
    """Nonstationary: twelve time steps of five minutes, up to three iterations each."""
    command = command_file(
        "nonstationary",
        "MODE NONSTATIONARY TWODIMENSIONAL\n",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC NONST 3\n",
        OUTPUT.replace("DISSIP\n", "DISSIP OUTPUT 20261201.000000 20 MIN\n"),
    ).replace("COMPUTE\n", "COMPUTE NONSTAT 20261201.000000 5 MIN 20261201.010000\n")
    return files(plain(15), command)


def obstacle() -> dict[str, str]:
    """An obstacle across the middle that transmits and reflects."""
    command = command_file(
        "obstacle",
        GRIDS,
        WAVES,
        "OBSTACLE TRANSM 0.5 REFL 0.2 LINE 1730. 420. 1670. 1580.\n",
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        OUTPUT,
    )
    return files(plain(16), command)


def eddywind() -> dict[str, str]:
    """Wind over the eddy, without output of ADDDIS's quantities: the
    quadruplets (DIA) with a current, frequency shifting, refraction and the
    SIP solver."""
    command = command_file(
        "eddywind",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        "WIND 12. 45.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM ACCUR STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(17), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def gse() -> dict[str, str]:
    """Nonstationary with one iteration a time step, so that the transport
    reads the present action density, and the garden-sprinkler correction of
    a wave age of two hours, without output of ADDDIS's quantities."""
    command = command_file(
        "gse",
        "MODE NONSTATIONARY TWODIMENSIONAL\n",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nPROP GSE 2. HR\nNUM STOPC NONST 1\n",
        PLAIN_OUTPUT.replace("QB\n", "QB OUTPUT 20261201.000000 20 MIN\n"),
    ).replace("COMPUTE\n", NONSTATIONARY)
    return files(plain(18), command)


def tide() -> dict[str, str]:
    """Nonstationary, up to three iterations a time step, with a tide of
    0.6 m every hour that wets and dries the top of a shoal, so that vertices
    change from active to inactive and back, without output of ADDDIS's
    quantities."""
    levels = [0.6 * math.sin(2.0 * math.pi * k / 6.0) for k in range(7)]

    def flat(level: float) -> Callable[[float, float], float]:
        return lambda x, y: level

    fields = "".join(grid_text([flat(level)], NX, NY, SPACING, SPACING) for level in levels)
    command = command_file(
        "tide",
        "MODE NONSTATIONARY TWODIMENSIONAL\n",
        GRIDS,
        f"INPGRID WLEV REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING} "
        "NONSTAT 20261201.000000 10 MIN 20261201.010000\n",
        "READINP WLEV 1. 'mesh.wl' 3 0 FREE\n",
        "WIND 10. 60.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC NONST 3\n",
        PLAIN_OUTPUT.replace("QB\n", "QB OUTPUT 20261201.000000 20 MIN\n"),
    ).replace("COMPUTE\n", NONSTATIONARY)
    return {**files(plain(19), command, tidal_shoal), "mesh.wl": fields}


def swell() -> dict[str, str]:
    """Swell on a sector of directions, without wind, refraction, quadruplets,
    breaking, whitecapping or friction, as the upstream a21sho02 runs."""
    command = command_file(
        "swell",
        GRIDS.replace("CIRCLE 36", "SECTOR -60. 80. 28"),
        WAVES,
        "OFF REFRAC\nOFF QUAD\nOFF BREA\nOFF WCAP\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(20), command)


def triads() -> dict[str, str]:
    """Wind over an island and a shoal whose top stays dry at a raised water
    level, with the default third-generation physics, Wu's drag, the triads,
    breaking, friction and stopping criterion, as the upstream f32har01
    runs."""
    command = command_file(
        "triads",
        "SET LEVEL 0.30\n",
        GRIDS,
        "WIND 12. 8.8\n",
        WAVES,
        "GEN3 DRAG WU\nBREAKING\nFRICTION\nTRIADS\n",
        PLAIN_OUTPUT,
    )
    holes = [(8, 12, 12, 16)]
    return files(plain(21, holes), command, shoal)


def adcirc() -> dict[str, str]:
    """The mesh and its depths from ADCIRC's fort.14, with wind, without
    refraction or frequency shifting, so that no system is solved."""
    command = command_file(
        "adcirc",
        GRIDS.split("READGRID")[0],
        "READGRID UNSTRUCTURED ADCIRC\n",
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nOFF REFRAC\nOFF FSHIFT\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {"INPUT": command, "fort.14": adcirc_text(plain(22), sloping)}


def easymesh() -> dict[str, str]:
    """The mesh from Easymesh's files, nonstationary, with wind over the eddy."""
    m = plain(23)
    command = command_file(
        "easymesh",
        "MODE NONSTATIONARY TWODIMENSIONAL\n",
        GRIDS.replace("TRIANGLE 'mesh'", "EASYMESH 'mesh'"),
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        "WIND 12. 45.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC NONST 2\n",
        PLAIN_OUTPUT.replace("QB\n", "QB OUTPUT 20261201.000000 20 MIN\n"),
    ).replace("COMPUTE\n", NONSTATIONARY)
    return {
        "INPUT": command,
        "mesh.n": easymesh_node_text(m),
        "mesh.e": easymesh_element_text(m),
        "mesh.bot": grid_text([sloping], NX, NY, SPACING, SPACING),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def turning_u(x: float, y: float) -> float:
    return 12.0 + 4.0 * x / LENGTH


def turning_v(x: float, y: float) -> float:
    return 6.0 * math.sin(math.pi * y / WIDTH)


def vertexinput() -> dict[str, str]:
    """The bottom and a wind that turns over the mesh, given at its vertices
    (INPGRID UNSTRUCTURED)."""
    m = plain(24)
    command = command_file(
        "vertexinput",
        GRIDS.split("INPGRID")[0],
        "INPGRID BOTTOM UNSTRUCTURED\n",
        "READINP BOTTOM 1. 'mesh.bot' 1 0 FREE\n",
        "INPGRID WIND UNSTRUCTURED\n",
        "READINP WIND 1. 'mesh.wnd' 1 0 FREE\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": vertex_text(m, [sloping]),
        "mesh.wnd": vertex_text(m, [turning_u, turning_v]),
    }


# The nests' output, the spectra on their boundaries.
NEST_OUTPUT = "NESTOUT 'nest' 'nest.bnd'\n"


def nest() -> Mesh:
    """A nest grid of 10 by 8 squares of 100 m from (900, 600), every
    boundary vertex marked."""
    m = mesh(10, 8, SPACING, 25, lambda i, j: 1)
    return Mesh(tuple((x + 900.0, y + 600.0, mark) for x, y, mark in m.nodes), m.cells)


def ngridtriangle() -> dict[str, str]:
    """The spectra on the boundary of a nest grid that Triangle's .node file
    gives (NGRID UNSTRUCTURED TRIANGLE)."""
    command = command_file(
        "ngridtriangle",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
        "NGRID 'nest' UNSTRUCTURED TRIANGLE 'nest'\n",
        NEST_OUTPUT,
    )
    return {**files(plain(26), command), "nest.node": node_text(nest())}


# The vertices of an Easymesh .n file of an NGRID. SWAN reads each into the
# element before its arrays, which keep what malloc gave them: so many that
# malloc maps them afresh, zero, from 128 KiB. After the nest's own, blank
# records, which FORMAT (6X,2E22.15,I3) reads as (0, 0) without a marker,
# keep the file small and leave the last write before the arrays zero, as
# malloc's header there was.
EASYMESH_NEST_VERTICES = 100000


def ngrideasymesh() -> dict[str, str]:
    """A nest grid from Easymesh's .n file (NGRID UNSTRUCTURED EASYMESH),
    which SWAN reads without keeping a vertex: the nest has no boundary
    points."""
    command = command_file(
        "ngrideasymesh",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
        "NGRID 'nest' UNSTRUCTURED EASYMESH 'nest'\n",
        NEST_OUTPUT,
    )
    own = easymesh_node_text(nest()).splitlines()[1:]
    blank = EASYMESH_NEST_VERTICES - len(own)
    text = f"{EASYMESH_NEST_VERTICES}\n" + "".join(f"{line}\n" for line in own) + "\n" * blank
    return {**files(plain(27), command), "nest.n": text}


# The quasi-coherent model's sector and frequencies, as the physics corpus's
# QC cases take them, and its stopping criterion.
QC_GRIDS = GRIDS.replace("CIRCLE 36 0.05 1.0 24", "SECTOR -45. 45. 18 0.06 0.25 16")
QC_NUMERIC = "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 6\n"


def qcscatter() -> dict[str, str]:
    """The quasi-coherent model's scattering by the bottom and the eddy
    (SCAT 2), without the other sources."""
    command = command_file(
        "qcscatter",
        QC_GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "OFF BREAK\n",
        "SCAT 2 GRID K -0.25 -0.25 0.5 0.5 24 24 TRUNC 3.\n",
        QC_NUMERIC,
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(28), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def qcsurf() -> dict[str, str]:
    """The quasi-coherent model with its surf breaking (GEN4 and BREAKING) on
    the slope."""
    command = command_file(
        "qcsurf",
        QC_GRIDS,
        WAVES,
        "GEN4\nBREAKING CONSTANT 1.0 0.73\n",
        "SCAT 1 GRID K -0.4 -0.4 0.8 0.8 24 24 TRUNC 3.\n",
        QC_NUMERIC,
        PLAIN_OUTPUT,
    )
    return files(plain(29), command)


# The source terms at two test points, in each of PLTSRC's files.
TEST_POINTS = (
    "TEST 1,0 POINTS XY 1500. 1000. 2500. 1000. PAR 'test.par' S1D 'test.s1d' S2D 'test.s2d'\n"
)


def testpoints() -> dict[str, str]:
    """The source terms at test points after each iteration."""
    command = command_file(
        "testpoints",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nTRIADS\n",
        TEST_POINTS,
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(30), command)


def testpointsnonst() -> dict[str, str]:
    """The source terms at test points after each time step."""
    command = command_file(
        "testpointsnonst",
        "MODE NONSTATIONARY TWODIMENSIONAL\n",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\n",
        TEST_POINTS,
        "NUM STOPC NONST 2\n",
        PLAIN_OUTPUT.replace("QB\n", "QB OUTPUT 20261201.000000 20 MIN\n"),
    ).replace("COMPUTE\n", NONSTATIONARY)
    return files(plain(31), command)


def onesweep() -> dict[str, str]:
    """One sweep over the full circle in every iteration (SET NSWEEP 1), as
    the case crest, without output of ADDDIS's quantities."""
    command = command_file(
        "onesweep",
        "SET NSWEEP 1\n",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(32), command)


def sorted_vertices() -> dict[str, str]:
    """The vertices sorted along 57 degrees (SET SORT), with the island, the
    bay, the waves on two sides and the dry shoal of the case island, without
    output of ADDDIS's quantities."""
    command = command_file(
        "sorted",
        "SET SORT 57.\n",
        GRIDS,
        "WIND 10. 60.\n",
        WAVES,
        "BOUNDSPEC SIDE 3 CCW CONSTANT PAR 0.5 4. 80. 30.\n",
        "GEN3 WESTH\nBREAKING\nFRICTION\nTRIADS\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    holes = [(8, 12, 12, 16), (20, 26, 16, 20)]
    return files(plain(33, holes, west_and_south_open), command, shoal)


# The meshes' own cases: the sweeps, the mesh formats, nest grids, and the
# routines that other slices ported, on a mesh. Seeds 11 to 39.
MESH_CASES: dict[str, Case] = {
    "wind": wind,
    "current": current,
    "island": island,
    "crest": crest,
    "nonstationary": nonstationary,
    "obstacle": obstacle,
    "eddywind": eddywind,
    "gse": gse,
    "tide": tide,
    "swell": swell,
    "triads": triads,
    "adcirc": adcirc,
    "easymesh": easymesh,
    "vertexinput": vertexinput,
    "ngridtriangle": ngridtriangle,
    "ngrideasymesh": ngrideasymesh,
    "qcscatter": qcscatter,
    "qcsurf": qcsurf,
    "testpoints": testpoints,
    "testpointsnonst": testpointsnonst,
    "onesweep": onesweep,
    "sorted": sorted_vertices,
}

MESH_REFUSALS: dict[str, str] = {
    "qcscatter": "the quasi-coherent model on an unstructured grid",
    "qcsurf": "the quasi-coherent model on an unstructured grid",
}


# The cases that lift the CUDA backend's refusals of options on a mesh. A case
# goes in the section of the option it verifies, with a seed from the
# section's range; it writes no output of ADDDIS's quantities (PLAIN_OUTPUT),
# so that the mesh image, whose refusal it lifts, runs it, and runs no option
# that the device still refuses on a mesh for another section.

# The vertex's plumbing: options whose code at a vertex the device gains with
# their cases. Seeds 80 to 90, and 120.


def terraced_shoal(x: float, y: float) -> float:
    """shoal() without depths between -0.3 m and 0.2 m: at a DEPMIN of
    -0.25 m, each vertex is dry or at least 0.2 m deep."""
    depth = shoal(x, y)
    if -0.3 < depth < 0.2:
        return 0.2 if depth >= -0.05 else -0.3
    return depth


def depmin() -> dict[str, str]:
    """A negative DEPMIN, over a shoal whose top lies below it, with the
    bottom at the vertices, so that no wet vertex is 0 m deep or less."""
    m = plain(80)
    command = command_file(
        "depmin",
        "SET DEPMIN -0.25\n",
        GRIDS.split("INPGRID")[0],
        "INPGRID BOTTOM UNSTRUCTURED\n",
        "READINP BOTTOM 1. 'mesh.bot' 1 0 FREE\n",
        "WIND 12. 8.8\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": vertex_text(m, [terraced_shoal]),
    }


def sigexpl() -> dict[str, str]:
    """The eddy with the explicit scheme in frequency space (SIGEXPL)."""
    command = command_file(
        "sigexpl",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "NUM STOPC 0.005 0.01 0.005 99.5 STAT 25 SIGEXPL 0.5 0.5\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(81), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def mud() -> dict[str, str]:
    """A layer of mud under the waves (MUD), which damps them and changes
    their wave numbers."""
    command = command_file(
        "mud",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nMUD 0.5 1300. 0.0076\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(82), command)


def breakwater() -> dict[str, str]:
    """An obstacle across the middle that transmits and reflects, as the
    case obstacle, and one further east that radiates infragravity energy
    seaward (FIG), without output of ADDDIS's quantities."""
    command = command_file(
        "breakwater",
        GRIDS,
        WAVES,
        "OBSTACLE TRANSM 0.5 REFL 0.2 LINE 1730. 420. 1670. 1580.\n"
        "OBSTACLE FIG 0.01 1.5 8.0 270.0 2.0 0.015 1.5 LINE 2330. 300. 2270. 1700.\n",
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(83), command)


def mdia() -> dict[str, str]:
    """Wind with the multiple DIA (QUAD 4) of two lambdas."""
    command = command_file(
        "mdia",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nQUADRUPL 4\nMDIA LAMBDA 0.22 0.32 CNL4 3.0E7 2.0E7\n",
        "BREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(84), command)


def diffraction() -> dict[str, str]:
    """Swell that diffracts around an island and into a bay (DIFFRACTION)."""
    command = command_file(
        "diffraction",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nDIFFRACTION 1 0.2 5 0\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    holes = [(8, 12, 12, 16), (20, 26, 16, 20)]
    return files(plain(85, holes), command)


def dewit() -> dict[str, str]:
    """Wind over the shoal of the case triads, with the triads' biphase of De
    Wit (BIPHASE DEWIT)."""
    command = command_file(
        "dewit",
        "SET LEVEL 0.30\n",
        GRIDS,
        "WIND 12. 8.8\n",
        WAVES,
        "GEN3 DRAG WU\nBREAKING\nFRICTION\nTRIAD DCTA BIPHASE DEWIT\n",
        PLAIN_OUTPUT,
    )
    holes = [(8, 12, 12, 16)]
    return files(plain(86, holes), command, shoal)


# The rippled bed's mesh, for Bragg scattering: 600 m by 400 m, on a bottom
# grid of 4 m, fine enough for ripples half as long as the waves.
RIPPLE_NX, RIPPLE_NY, RIPPLE_SPACING, RIPPLE_DXG = 30, 20, 20.0, 4.0


def rippled(x: float, y: float) -> float:
    """A flat bed 6 m deep, with ripples 16 m long and 0.3 m high across
    200 m < x < 400 m."""
    if 200.0 < x < 400.0:
        return 6.0 - 0.3 * math.sin(2.0 * math.pi * (x - 200.0) / 16.0)
    return 6.0


def bragg_case(name: str, seed: int, bragg: str) -> dict[str, str]:
    """Waves of 5 s from the west across the ripples, with the command bragg."""
    m = mesh(RIPPLE_NX, RIPPLE_NY, RIPPLE_SPACING, seed, west_open)
    mx = round(RIPPLE_NX * RIPPLE_SPACING / RIPPLE_DXG)
    my = round(RIPPLE_NY * RIPPLE_SPACING / RIPPLE_DXG)
    command = command_file(
        name,
        "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24\n",
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {mx} {my} {RIPPLE_DXG} {RIPPLE_DXG}\n",
        "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n",
        "BOUND SHAPESPEC JONSWAP PEAK DSPR DEGREES\n",
        "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 0.5 5. 0. 10.\n",
        CALM,
        f"FRICTION\n{bragg}\nNUM STOPC STAT 15\n",
        "BLOCK 'COMPGRID' NOHEAD 'block.mat' LAY 3 HSIGN TM01 DIR DSPR\n",
        "POINTS 'P' 100. 200. 300. 200. 500. 200.\n",
        "TABLE 'P' HEAD 'points.tab' HSIGN TM01 DIR DSPR\n",
        "SPEC 'P' SPEC2D 'points.sp2'\n",
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": grid_text([rippled], mx, my, RIPPLE_DXG, RIPPLE_DXG),
    }


def bragg2() -> dict[str, str]:
    """Bragg scattering, the bottom spectrum interpolated per sweep (IBRAG 2)."""
    return bragg_case("bragg2", 87, "BRAGG 2 16 5.0")


def braggcircle() -> dict[str, str]:
    """Bragg scattering over the full circle per iteration (IBRAG 3)."""
    return bragg_case("braggcircle", 88, "BRAGG 3 16 3.0")


def trace() -> dict[str, str]:
    """The trace of the routines (TEST's ITRACE), whose lines the vertices
    write as they run, which the device runs only in the serial mode."""
    command = command_file(
        "trace",
        "TEST 1,10\n",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 3\n",
        PLAIN_OUTPUT,
    )
    return files(plain(89), command)


def testlevel() -> dict[str, str]:
    """The case testpoints at TEST level 5, where SWLTA writes the triads'
    terms at the test points, which the device runs only in the serial
    mode."""
    command = command_file(
        "testlevel",
        GRIDS,
        "WIND 15. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nTRIADS\n",
        TEST_POINTS.replace("TEST 1,0", "TEST 5,0"),
        "NUM STOPC STAT 3\n",
        PLAIN_OUTPUT,
    )
    return files(plain(90), command)


# A small mesh of 6 by 4 squares of 500 m, for the cases whose output grows
# with the vertices.
SMALL_NX, SMALL_NY, SMALL_SPACING = 6, 4, 500.0


def small(seed: int) -> Mesh:
    return mesh(SMALL_NX, SMALL_NY, SMALL_SPACING, seed, west_open)


def testdebug() -> dict[str, str]:
    """TEST level 40 from the start, on a small mesh, for two iterations: the
    boundary's polygon, the sweeps' levels, and after each iteration the
    vertices where the spectrum was rescaled or limited, which the device
    runs only in the serial mode."""
    command = command_file(
        "testdebug",
        "TEST 40,0\n",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 2\n",
        PLAIN_OUTPUT,
    )
    return files(small(120), command)


PLUMBING_CASES: dict[str, Case] = {
    "depmin": depmin,
    "sigexpl": sigexpl,
    "mud": mud,
    "breakwater": breakwater,
    "mdia": mdia,
    "diffraction": diffraction,
    "dewit": dewit,
    "bragg2": bragg2,
    "braggcircle": braggcircle,
    "trace": trace,
    "testlevel": testlevel,
    "testdebug": testdebug,
}
PLUMBING_REFUSALS: dict[str, str] = {
    "trace": "TRACE",
    "testlevel": "test points",
    "testdebug": "TEST level 40 (the GPU runs levels below 10)",
}


# Source terms and spherical coordinates. Seeds 60 to 79. Each case runs a
# set of source terms with wind on a mesh, or spherical coordinates. MDIA, De
# Wit's biphase and the flux limiter are left to their own sections.

# Wind, and up to eight iterations, as the physics corpus's cases take them.
SOURCE_WIND = "WIND 15. 30.\n"
SOURCE_NUMERIC = "NUM STOPC 0.005 0.01 0.005 99.5 STAT 8\n"


def source_case(name: str, seed: int, *physics: str) -> dict[str, str]:
    """A case of the mesh with wind and the given physics commands."""
    command = command_file(
        name,
        GRIDS,
        SOURCE_WIND,
        WAVES,
        *(f"{line}\n" for line in physics),
        SOURCE_NUMERIC,
        PLAIN_OUTPUT,
    )
    return files(plain(seed), command)


def gen1() -> dict[str, str]:
    """The first-generation model, with JONSWAP's friction."""
    return source_case("gen1", 60, "GEN1", "BREAKING", "FRICTION JONSWAP")


def gen2() -> dict[str, str]:
    """The second-generation model, with the breaking of Battjes and Janssen
    whose breaker index varies, and Collins's friction."""
    return source_case("gen2", 61, "GEN2", "BREAKING VARIABLE", "FRICTION COLLINS")


def komen() -> dict[str, str]:
    """Komen's wind input and whitecapping with Wu's drag, the semi-implicit
    DIA (QUAD 1), Collins's friction and the LTA triads."""
    return source_case(
        "komen",
        62,
        "GEN3 KOMEN DRAG WU",
        "QUADRUPL 1",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION COLLINS 0.015",
        "TRIAD LTA 1.0 -1. 60. TRANSFER FG",
    )


def janssen() -> dict[str, str]:
    """Janssen's wind input and whitecapping with the fitted drag, the
    explicit DIA (QUAD 3), Ruessink's breaking, Madsen's friction and the
    SPB triads."""
    return source_case(
        "janssen",
        63,
        "GEN3 JANSSEN DRAG FIT",
        "QUADRUPL 3",
        "BREAKING RUESSINK",
        "FRICTION MADSEN 0.05",
        "TRIAD SPB TRANSFER MS",
    )


def yan() -> dict[str, str]:
    """Yan's wind input with the swell's drag, the whitecapping of Longuet-
    Higgins, the piecewise DIA (QUAD 8), Thornton and Guza's breaking, the
    ripples' friction, and the FTIM triads with Saprykina's biphase."""
    return source_case(
        "yan",
        64,
        "GEN3 YAN DRAG SWELL",
        "WCAPPING LHIG",
        "QUADRUPL 8",
        "BREAKING TG",
        "FRICTION RIPPLES",
        "TRIAD FTIM BIPHASE SAPRYKINA TRANSFER BR",
    )


def komengrowth() -> dict[str, str]:
    """Komen's wind input with linear growth, the whitecapping of Battjes and
    Janssen, BKD breaking and the non-collinear DCTA triads."""
    return source_case(
        "komengrowth",
        65,
        "GEN3 KOMEN AGROW",
        "WCAPPING BJ",
        "BREAKING BKD",
        "FRICTION",
        "TRIAD DCTA NONCOLLINEAR",
    )


def st6hwang() -> dict[str, str]:
    """ST6 with Hwang's drag, Ardhuin's swell dissipation, the breaking whose
    breaker index varies, JONSWAP's friction whose coefficient varies, and the
    limiter."""
    return source_case(
        "st6hwang",
        66,
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 UP HWANG VECTAU U10P 32.0 DEBIAS 1.1",
        "SSWELL ARDHUIN",
        "BREAKING VARIABLE",
        "FRICTION JONSWAP VARIABLE",
        "TRIAD DCTA BIPHASE ELDEBERKY",
        "LIMITER 10.0 1.0",
    )


def st6fan() -> dict[str, str]:
    """ST6 with Fan's drag, Zieger's swell dissipation, negative wind input,
    and the breaking of the surf's asymmetry, which takes Saprykina's biphase
    without triads."""
    return source_case(
        "st6fan",
        67,
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 DOWN FAN SCATAU TRUE10",
        "SSWELL ZIEGER",
        "NEGATINP 0.4",
        "BREAKING ASYM",
        "FRICTION JONSWAP",
    )


def st6ecmwf() -> dict[str, str]:
    """ST6 with ECMWF's drag and Rogers's swell dissipation, and Eldeberky's
    original LTA triads (ITRIAD 11)."""
    return source_case(
        "st6ecmwf",
        68,
        "GEN3 ST6 4.7E-7 6.6E-6 4.0 4.0 UP ECMWF VECTAU TRUE10",
        "SSWELL ROGERS 1.2 0.007",
        "BREAKING",
        "FRICTION JONSWAP",
        "TRIAD ITRIAD=11 TRANSFER QUADRATIC",
    )


def babaninfreqdep() -> dict[str, str]:
    """Babanin's wind input with linear growth, and frequency-dependent
    breaking."""
    return source_case(
        "babaninfreqdep",
        69,
        "GEN3 BABANIN 5.7E-7 8.0E-6 4.0 4.0 1.2 0.0060 UP AGROW",
        "BREAKING CONSTANT 1.0 0.73 FREQDEP 2.0",
        "FRICTION JONSWAP",
    )


def westhkbj() -> dict[str, str]:
    """KBJ's whitecapping, without the quadruplets, frequency shift, boundary
    check or rescaling, and directional breaking."""
    return source_case(
        "westhkbj",
        70,
        "GEN3 WESTH",
        "WCAPPING KBJ",
        "OFF QUAD",
        "OFF FSHIFT",
        "OFF BNDCHK",
        "OFF RESCALE",
        "BREAKING CONSTANT 1.0 0.73 DIRECTIONAL 10.0",
        "FRICTION JONSWAP CONSTANT 0.038",
        "TRIAD",
    )


# The spherical case's mesh: plain()'s, from LON0 and LAT0, with squares of
# DLON by DLAT degrees, about SPACING metres at LAT0.
LON0, LAT0, DLON, DLAT = 4.0, 52.0, 0.0015, 0.0009


def spherical() -> dict[str, str]:
    """Spherical coordinates, with GEN3 WESTH."""

    def degrees(x: float, y: float) -> tuple[float, float]:
        return LON0 + x * DLON / SPACING, LAT0 + y * DLAT / SPACING

    m = plain(71)
    nodes = [f"{len(m.nodes)} 2 0 1"]
    for n, (x, y, mark) in enumerate(m.nodes, start=1):
        lon, lat = degrees(x, y)
        nodes.append(f"{n} {lon:.6f} {lat:.6f} {mark}")
    points = " ".join(
        f"{lon:.6f} {lat:.6f}"
        for lon, lat in (
            degrees(500.0, 1000.0),
            degrees(1500.0, 1000.0),
            degrees(2500.0, 1000.0),
            degrees(1500.0, 300.0),
        )
    )
    grids = GRIDS.replace(
        f"REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}",
        f"REGULAR {LON0} {LAT0} 0. {NX} {NY} {DLON} {DLAT}",
    )
    output = PLAIN_OUTPUT.replace("500. 1000. 1500. 1000. 2500. 1000. 1500. 300.", points)
    command = command_file(
        "spherical",
        "COORDINATES SPHERICAL\n",
        grids,
        SOURCE_WIND,
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\n",
        SOURCE_NUMERIC,
        output,
    )
    return {**files(m, command), "mesh.node": "\n".join(nodes) + "\n"}


SOURCE_CASES: dict[str, Case] = {
    "gen1": gen1,
    "gen2": gen2,
    "komen": komen,
    "janssen": janssen,
    "yan": yan,
    "komengrowth": komengrowth,
    "st6hwang": st6hwang,
    "st6fan": st6fan,
    "st6ecmwf": st6ecmwf,
    "babaninfreqdep": babaninfreqdep,
    "westhkbj": westhkbj,
    "spherical": spherical,
}
SOURCE_REFUSALS: dict[str, str] = {}


# The environment and numerics: the media that the waves cross and the
# numerical schemes in spectral space. Seeds 40 to 49.


def shallows(x: float, y: float) -> float:
    """0 west of x = 1200 m, rising to 1 at the far side, where it is shallow,
    and more to the north."""
    return max(0.0, (x - 1200.0) / (LENGTH - 1200.0)) * (0.6 + 0.4 * y / WIDTH)


def vegetation() -> dict[str, str]:
    """Three layers of vegetation (IVEG 1) whose density of plants varies over
    the shallow side."""
    command = command_file(
        "vegetation",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "VEGETATION 1 6.0 0.01 50 0.5 2.0 0.005 100 0.4 2.0 0.003 200 0.3\n",
        f"INPGRID NPLANTS REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP NPLANTS 1. 'mesh.npl' 3 0 FREE\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(40), command),
        "mesh.npl": grid_text([shallows], NX, NY, SPACING, SPACING),
    }


def turbulence() -> dict[str, str]:
    """Turbulent dissipation, with the viscosity from the eddy's speed
    (TURBULENCE CURRENT)."""
    command = command_file(
        "turbulence",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "TURBULENCE 0.01 CURRENT 0.004\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(41), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def ice_concentration(x: float, y: float) -> float:
    """Up to 0.8 in a band around y = 1400 m, from none at the open boundary."""
    return 0.8 * math.exp(-(((y - 1400.0) / 600.0) ** 2)) * min(1.0, x / 1500.0)


def ice_thickness(x: float, y: float) -> float:
    """0.2 m at the open boundary, 0.8 m at the far side."""
    return 0.2 + 0.6 * x / LENGTH


def seaice() -> dict[str, str]:
    """Sea ice after Rogers et al.'s R21B, which reads both the concentration
    and the thickness, from input grids."""
    command = command_file(
        "seaice",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "SICE R21B\n",
        f"INPGRID AICE REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP AICE 1. 'mesh.aic' 3 0 FREE\n",
        f"INPGRID HICE REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP HICE 1. 'mesh.hic' 3 0 FREE\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(42), command),
        "mesh.aic": grid_text([ice_concentration], NX, NY, SPACING, SPACING),
        "mesh.hic": grid_text([ice_thickness], NX, NY, SPACING, SPACING),
    }


# Bragg scattering: as the environment set's bragg-computed, a flat bed 6 m
# deep with a patch of ripples 29 m long, half the length of 8 s waves there,
# on a 4 m grid of depths, fine enough for SWBRBOT's region of 16 by 16 depths
# around each vertex; the waves on a mesh of 30 by 12 squares of 20 m.
BRAGG_NX, BRAGG_NY, BRAGG_SPACING, BRAGG_DX = 30, 12, 20.0, 4.0
RIPPLE_LENGTH = 29.0


def ripples(x: float, y: float) -> float:
    patch = 0.5 * (math.tanh((x - 200.0) / 20.0) - math.tanh((x - 420.0) / 20.0))
    phase = 2.0 * math.pi * (x + 0.1 * y) / RIPPLE_LENGTH
    return 6.0 - 0.3 * patch * math.cos(phase)


def bragg() -> dict[str, str]:
    """Bragg scattering from the bottom spectra that SWBRBOT computes around
    each vertex (IBRAG 1)."""
    mxg = round(BRAGG_NX * BRAGG_SPACING / BRAGG_DX)
    myg = round(BRAGG_NY * BRAGG_SPACING / BRAGG_DX)
    m = mesh(BRAGG_NX, BRAGG_NY, BRAGG_SPACING, 43, west_open)
    command = command_file(
        "bragg",
        "CGRID UNSTRUCTURED CIRCLE 24 0.05 0.5 24\n",
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {mxg} {myg} {BRAGG_DX} {BRAGG_DX}\n",
        "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n",
        WAVES.replace("PAR 1.0 6. 10. 25.", "PAR 0.8 8. 0. 20."),
        "GEN3 WESTH\nOFF QUAD\nBREAKING\n",
        "BRAGG 1 16 5.0\n",
        "NUM STOPC STAT 12\n",
        PLAIN_OUTPUT.replace(
            "POINTS 'P' 500. 1000. 1500. 1000. 2500. 1000. 1500. 300.",
            "POINTS 'P' 100. 120. 300. 120. 500. 120. 300. 40.",
        ),
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": grid_text([ripples], mxg, myg, BRAGG_DX, BRAGG_DX),
    }


def fluxlim() -> dict[str, str]:
    """Wind over the eddy with PROP FLUXLIM. SWAN limits the fluxes only on a
    regular grid, in ACTION, but FLUXLIM also sets CDD to 0, so the directional
    transport (STRSD) at each vertex takes central differences."""
    command = command_file(
        "fluxlim",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        "WIND 12. 45.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nPROP FLUXLIM\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(44), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def frequency_filter() -> dict[str, str]:
    """Wind over the eddy with the explicit scheme in frequency space that
    filters (FIL), for which SwanCompUnstruc transports nothing in frequency
    space and solves no system: each vertex keeps the first iteration's
    estimate (SPREDT), and the run stops at the second iteration."""
    command = command_file(
        "filter",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        "WIND 12. 45.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUMERIC FILTER 0.01\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(45), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def ripple_spectrum(mk: int, dk: float) -> str:
    """The ripples' spectrum (m4) on mk + 1 by mk + 1 wave numbers dk apart,
    centred on zero, row by row from the lowest ky, as the environment set's:
    a peak at each of the ripples' wave numbers +-(kb, 0.1 kb)."""
    kb = 2.0 * math.pi / RIPPLE_LENGTH
    rows = []
    for jk in range(mk + 1):
        ky = (jk - mk // 2) * dk
        row = []
        for ik in range(mk + 1):
            kx = (ik - mk // 2) * dk
            peaks = sum(
                math.exp(-((kx - s * kb) ** 2 + (ky - s * 0.1 * kb) ** 2) / (2.0 * 0.02**2))
                for s in (-1.0, 1.0)
            )
            row.append(12.0 * peaks if peaks > 1.0e-12 else 0.0)
        rows.append(" ".join(f"{value:.5e}" for value in row))
    return "\n".join(rows) + "\n"


def bragg_file() -> dict[str, str]:
    """Bragg scattering of IBRAG 1 from a bottom spectrum in a file, with the
    depths' exception value at the node below and west of one vertex, near
    the far corner of its cell: the vertex keeps a depth, but its region of
    NREG 2, that node alone, has none, so SWBRBOT makes it a dry point with
    the exception value as its depth."""
    mxg = round(BRAGG_NX * BRAGG_SPACING / BRAGG_DX)
    myg = round(BRAGG_NY * BRAGG_SPACING / BRAGG_DX)
    m = mesh(BRAGG_NX, BRAGG_NY, BRAGG_SPACING, 46, west_open)

    def inside(x: float, y: float) -> bool:
        fx, fy = x / BRAGG_DX % 1.0, y / BRAGG_DX % 1.0
        return 300.0 < x < 500.0 and 60.0 < y < 180.0 and 0.6 <= fx <= 0.9 and 0.6 <= fy <= 0.9

    x, y = next((x, y) for x, y, mark in m.nodes if mark == 0 and inside(x, y))
    hole = (math.floor(x / BRAGG_DX), math.floor(y / BRAGG_DX))

    def depth(xg: float, yg: float) -> float:
        node = (round(xg / BRAGG_DX), round(yg / BRAGG_DX))
        return -99.0 if node == hole else ripples(xg, yg)

    command = command_file(
        "braggfile",
        "CGRID UNSTRUCTURED CIRCLE 24 0.05 0.5 24\n",
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {mxg} {myg} {BRAGG_DX} {BRAGG_DX} EXCEPTION -99.\n",
        "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n",
        WAVES.replace("PAR 1.0 6. 10. 25.", "PAR 0.8 8. 0. 20."),
        "GEN3 WESTH\nOFF QUAD\nBREAKING\n",
        "BRAGG 1 2 5.0 FILE 'ripples.spc' 3 32 32 0.02 0.02\n",
        "NUM STOPC STAT 12\n",
        PLAIN_OUTPUT.replace(
            "POINTS 'P' 500. 1000. 1500. 1000. 2500. 1000. 1500. 300.",
            "POINTS 'P' 100. 120. 300. 120. 500. 120. 300. 40.",
        ),
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": grid_text([depth], mxg, myg, BRAGG_DX, BRAGG_DX),
        "ripples.spc": ripple_spectrum(32, 0.02),
    }


def setup() -> dict[str, str]:
    """SETUP on a mesh, which SWAN reports as an error and then ignores: MAXERR
    2 lets the run go past it, and it computes no set-up."""
    command = command_file(
        "setup",
        "SET MAXERR 2\n",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "SETUP\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(47), command)


def dangremond() -> dict[str, str]:
    """A dam after d'Angremond and Van der Meer across the middle, whose
    transmission SWTRCF writes to PRINT at each vertex beside it, with the
    vertex's coordinates. The CUDA backend refuses it, as what the sweeps
    write: its split sweep and serial mode run regular grids only."""
    command = command_file(
        "dangremond",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "OBSTACLE DAM DANGREMOND 0.5 30.0 4.0 LINE 1730. 420. 1670. 1580.\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(48), command)


def reflection() -> dict[str, str]:
    """An obstacle of three corners across the middle that transmits and
    reflects, which SWTRCF finds a link crosses past its first side."""
    command = command_file(
        "reflection",
        GRIDS,
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "OBSTACLE TRANSM 0.5 REFL 0.2 LINE 1730. 420. 1760. 1000. 1670. 1580.\n",
        "NUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(49), command)


ENVIRONMENT_CASES: dict[str, Case] = {
    "vegetation": vegetation,
    "turbulence": turbulence,
    "seaice": seaice,
    "bragg": bragg,
    "fluxlim": fluxlim,
    "filter": frequency_filter,
    "braggfile": bragg_file,
    "setup": setup,
    "dangremond": dangremond,
    "reflection": reflection,
}
ENVIRONMENT_REFUSALS: dict[str, str] = {
    "dangremond": "the transmission of d'Angremond and Van der Meer",
}


# Slice D's closure: what no other case runs of SWAN's computation on a mesh,
# on a smaller one, 10 x 6 squares of 300 m. Seeds 100 to 119.
CLOSURE_NX, CLOSURE_NY, CLOSURE_SPACING = 10, 6, 300.0
CLOSURE_GRIDS = "CGRID UNSTRUCTURED CIRCLE 12 0.05 0.5 10\nREADGRID UNSTRUCTURED TRIANGLE 'mesh'\n"
# Waves from the west, with a spreading that 12 directions represent.
CLOSURE_WAVES = "BOUNDSPEC SIDE 1 CCW CONSTANT PAR 1.0 6. 0. 2.\n"
# The vertex fields that SWRBC reads on a mesh, but for the bottom, water
# level, current and wind, with the physics that use them.
CLOSURE_FIELDS = {
    "FRICTION": lambda x, y: 0.05 + 0.02 * x / 3000.0,
    "ASTD": lambda x, y: -1.0 + 0.5 * y / 1800.0,
    "NPLANTS": lambda x, y: 300.0 + 0.1 * x,
    "TURBVISC": lambda x, y: 1.0e-3 * (1.0 + x / 3000.0),
    "MUDLAYER": lambda x, y: 0.2 + 0.2 * y / 1800.0,
    "AICE": lambda x, y: 0.3 * x / 3000.0,
    "HICE": lambda x, y: 0.05 + 0.05 * y / 1800.0,
    "HSS": lambda x, y: 1.0,
    "TSS": lambda x, y: 8.0,
    "DSS": lambda x, y: 270.0,
}
CLOSURE_PHYSICS = (
    "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nVEGETATION 1 0.5 0.01 400 1.0\n"
    "MUD 0.5 1300. 0.0076\nSICE R19\n"
)
CLOSURE_START = "20261201.000000"


def closure_mesh(seed: int) -> Mesh:
    return mesh(CLOSURE_NX, CLOSURE_NY, CLOSURE_SPACING, seed, west_open)


def closure_depth(x: float, y: float) -> float:
    return 20.0 - 15.0 * x / 3000.0 + 0.5 * math.sin(2.0 * math.pi * y / 1800.0)


def stamp(minutes: int) -> str:
    return f"20261201.{minutes // 60:02d}{minutes % 60:02d}00"


def closure_vertex_fields() -> dict[str, str]:
    """Nonstationary from SWINCO's default state on a mesh with every input
    field at its vertices, in time but for ASTD, which SNEXTI doesn't read
    in time, and writes them at the test points; under a wind in time on a
    regular input grid, calm in the east half, after set-up, which SETUP
    before CGRID keeps; at TEST level 50, at which SWPREP lists the
    boundary's vertices, a level the computations after the first don't
    keep, with test points, one on the boundary; and an isoline of the
    bottom along rays, at the vertices' depths, read after a regular bottom
    grid that gives the rays their step. One COMPUTE only: SwanVertlist
    allocates its fronts again at a second one, a runtime error."""
    m = closure_mesh(100)
    when = f"NONSTATIONARY {CLOSURE_START} 10 MIN {stamp(20)}"
    fields = "".join(
        f"INPGRID {name} UNSTRUCTURED\nREADINP {name} 1. 'mesh.{name.lower()}' 1 0 FREE\n"
        if name == "ASTD"
        else f"INPGRID {name} UNSTRUCTURED {when}\n"
        f"READINP {name} 1. 'mesh.{name.lower()}' 1 0 1 FREE\n"
        for name in CLOSURE_FIELDS
    )
    command = (
        "PROJ 'meshfields' 'F'\n"
        "SETUP\n"
        "MODE NONSTATIONARY TWODIMENSIONAL\n"
        "SET FROUDMAX 0.02\n"
        f"{CLOSURE_GRIDS}"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 10 6 300. 300.\n"
        "READINP BOTTOM 1. 'grid.bot' 3 0 FREE\n"
        "INPGRID BOTTOM UNSTRUCTURED\nREADINP BOTTOM 1. 'mesh.bot' 1 0 FREE\n"
        "RAY 'R1' 100. 300. 2900. 300. 2 100. 1500. 2900. 1500.\n"
        "ISOLINE 'IL' 'R1' BOTTOM 10.\n"
        f"INPGRID WLEV UNSTRUCTURED {when}\nREADINP WLEV 1. 'mesh.wl' 1 0 1 FREE\n"
        f"INPGRID CURRENT UNSTRUCTURED {when}\nREADINP CURRENT 1. 'mesh.cur' 1 0 1 0 FREE\n"
        f"INPGRID WIND REGULAR 0. 0. 0. 2 2 1500. 900. {when}\n"
        "READINP WIND 1. 'mesh.wnd' 3 0 1 0 FREE\n"
        f"{fields}"
        f"{CLOSURE_PHYSICS}"
        "TURBULENCE 0.01\n"
        f"{CLOSURE_WAVES}"
        "TEST 50,0 POINTS XY 0. 0. 1500. 900.\n"
        "POINTS 'P' 600. 900. 1800. 900.\n"
        f"TABLE 'P' HEAD 'meshfields.tab' TIME HSIGN TM01 DIR OUTPUT {CLOSURE_START} 10 MIN\n"
        "TABLE 'IL' HEAD 'isoline.tab' XP YP DEPTH HSIGN\n"
        f"COMPUTE NONSTAT {CLOSURE_START} 10 MIN {stamp(30)}\n"
        "STOP\n"
    )

    def series(*values: Callable[[int, float, float], float]) -> str:
        return "".join(
            f"time {t + 1}\n"
            + "".join(f"{value(t, x, y):.3f}\n" for value in values for x, y, _ in m.nodes)
            for t in range(3)
        )

    def wind(which: int) -> Callable[[int, float, float], float]:
        # Calm from x = 1500, the input grid's middle column, east.
        return lambda t, x, y: (8.0 + t) * max(0.0, 1.0 - x / 1500.0) * (1.0 if which == 0 else 0.3)

    def growing(field: Callable[[float, float], float]) -> Callable[[int, float, float], float]:
        # The field, 10% larger at each time.
        return lambda t, x, y: field(x, y) * (1.0 + 0.1 * t)

    grid_wind = "".join(
        f"time {t + 1}\n"
        + "".join(
            " ".join(f"{wind(c)(t, 1500.0 * i, 900.0 * j):.3f}" for i in range(3)) + "\n"
            for c in range(2)
            for j in range(3)
        )
        for t in range(3)
    )
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": vertex_text(m, [closure_depth]),
        "grid.bot": grid_text([closure_depth], 10, 6, 300.0, 300.0),
        "mesh.wl": series(lambda t, x, y: 0.1 * t + 0.05 * x / 3000.0),
        "mesh.cur": series(
            lambda t, x, y: 0.4 + 0.1 * t, lambda t, x, y: 0.1 * math.sin(math.pi * x / 3000.0)
        ),
        "mesh.wnd": grid_wind,
        **{
            f"mesh.{n.lower()}": vertex_text(m, [f]) if n == "ASTD" else series(growing(f))
            for n, f in CLOSURE_FIELDS.items()
        },
    }


def closure_regular_fields() -> dict[str, str]:
    """Stationary on a mesh with every input field on a regular input grid,
    the bottom's smaller than the mesh, under a current that FROUDMAX caps;
    turbulence read, so that SWAN ignores TURBULENCE's turbulence from the
    current; and Bragg scattering, whose region of 3 bottom points a side
    takes the mean depth at a vertex from the regular bottom (SWAN's
    default region of one point gives no plane through it, which ends the
    run). INITIAL PAR's spectra go to hotfiles in both formats, which SWAN
    reads back; then it computes from a hotfile in energy units with
    vertices of no data and zero, which SWAN lists at TEST level 150."""
    m = closure_mesh(101)
    field = "REGULAR 0. 0. 0. 2 2 1500. 900."
    fields = "".join(
        f"INPGRID {name} {field}\nREADINP {name} 1. 'grid.{name.lower()}' 3 0 FREE\n"
        for name in CLOSURE_FIELDS
    )
    command = (
        "PROJ 'meshregular' 'F'\n"
        "SET FROUDMAX 0.02\n"
        f"{CLOSURE_GRIDS}"
        "INPGRID BOTTOM REGULAR 0. 0. 0. 9 5 300. 300.\n"
        "READINP BOTTOM 1. 'grid.bot' 3 0 FREE\n"
        f"INPGRID WLEV {field}\nREADINP WLEV 1. 'grid.wl' 3 0 FREE\n"
        f"INPGRID CURRENT {field}\nREADINP CURRENT 1. 'grid.cur' 3 0 FREE\n"
        f"{fields}"
        "WIND 10. 0.\n"
        f"{CLOSURE_PHYSICS}"
        "TURBULENCE 0.01 CURRENT 0.5\n"
        "BRAGG 1 3\n"
        f"{CLOSURE_WAVES}"
        "INITIAL PAR 0.5 5. 0.\n"
        "HOTFILE 'mesh.hot'\n"
        "HOTFILE 'mesh.bin' UNFORMATTED\n"
        "INITIAL HOTSTART 'mesh.hot'\n"
        "INITIAL HOTSTART 'mesh.bin' UNFORMATTED\n"
        "TEST 150\n"
        "INITIAL HOTSTART 'energy.hot'\n"
        "TEST 0\n"
        "NUM STOPC STAT 2\n"
        "POINTS 'P' 600. 900. 1800. 900.\n"
        "TABLE 'P' HEAD 'meshregular.tab' HSIGN TM01 DIR\n"
        "COMPUTE\n"
        "STOP\n"
    )

    def grid(*values: Callable[[float, float], float], mx: int = 2, my: int = 2) -> str:
        dx, dy = (1500.0, 900.0) if mx == 2 else (300.0, 300.0)
        return grid_text(values, mx, my, dx, dy)

    hotfile = [
        "SWAN   1",
        "LOCATIONS",
        f"{len(m.nodes):8d}",
        *(f"{x:14.4f}{y:14.4f}" for x, y, _ in m.nodes),
        "RFREQ",
        "    11",
        *(f"{0.05 * 10.0 ** (k / 10):10.4f}" for k in range(11)),
        "CDIR",
        "    12",
        *(f"{15.0 + 30.0 * k:10.4f}" for k in range(12)),
        "QUANT",
        "     1",
        "EnDens",
        "m2/Hz/degr",
        "0.",
    ]
    for n, (x, _, _) in enumerate(m.nodes):
        if n % 11 == 3:
            hotfile.append("NODATA" if n % 2 else "ZERO")
            continue
        hotfile += ["FACTOR", f"{1.0e-6 * (1.0 + x / 3000.0):18.8E}"]
        hotfile += [
            " ".join(
                f"{round(9999 * max(math.cos(math.radians(15.0 + 30.0 * d)), 0.0) ** 2):6d}"
                for d in range(12)
            )
            for _ in range(11)
        ]
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "grid.bot": grid(closure_depth, mx=9, my=5),
        "grid.wl": grid(lambda x, y: 0.1 + 0.05 * x / 3000.0),
        "grid.cur": grid(lambda x, y: 0.4, lambda x, y: 0.05),
        **{f"grid.{n.lower()}": grid(f) for n, f in CLOSURE_FIELDS.items()},
        "energy.hot": "\n".join(hotfile) + "\n",
    }


CLOSURE_CASES: dict[str, Case] = {
    "meshfields": closure_vertex_fields,
    "meshregular": closure_regular_fields,
}
CLOSURE_REFUSALS: dict[str, str] = {
    "meshfields": "wave-induced set-up on an unstructured grid",
    "meshregular": "the ERRPTS file of TEST",
}


# Grid and boundary closure: what slice A's grid and boundary rows run only on
# a mesh. Seeds 91 to 99.


def segments() -> dict[str, str]:
    """Boundary segments on a mesh with an island: in coordinates through
    vertices of the open side, by the indices of two vertices of the south
    side with a VARIABLE spectrum, along the island, and across the corner
    where the boundary's list of vertices starts, both ways round; and the
    spectra on a regular nest grid. Output points and the bottom come before
    the mesh, which is an error that SET MAXERR 3 lets the run past."""
    m = plain(91, holes=[(20, 24, 12, 16)])
    numbered = list(enumerate(m.nodes, start=1))

    def west(y: float) -> float:
        """The y of the vertex on the west side nearest y."""
        return min((v for _, (x, v, _) in numbered if x == 0.0), key=lambda v: abs(v - y))

    def south(x: float) -> float:
        """The x of the vertex on the south side nearest x."""
        return min((u for _, (u, y, _) in numbered if y == 0.0), key=lambda u: abs(u - x))

    def vertex(x: float, y: float) -> int:
        """The index of the vertex nearest (x, y)."""
        return min(numbered, key=lambda n: math.hypot(n[1][0] - x, n[1][1] - y))[0]

    command = command_file(
        "segments",
        "SET MAXERR 3\n",
        "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24\n",
        "POINTS 'early' 1500. 1000.\n",
        f"INPGRID BOTTOM REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n",
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n",
        "WIND 15. 30.\n",
        "BOUND SHAPESPEC JONSWAP PEAK DSPR DEGREES\n",
        f"BOUNDSPEC SEGMENT XY 0.00 0.00 0.00 {west(1000.0):.2f} 0.00 {NY * SPACING:.2f} "
        "CONSTANT PAR 1.0 6. 10. 25.\n",
        f"BOUNDSPEC SEGMENT IJ {vertex(0.0, 0.0)} {vertex(south(1000.0), 0.0)} VARIABLE PAR "
        "0. 0.5 5. 45. 25. 1000. 0.8 6. 30. 25.\n",
        f"BOUNDSPEC SEGMENT IJ {vertex(2000.0, 1200.0)} {vertex(2400.0, 1200.0)} "
        "CONSTANT PAR 0.3 4. 90. 25.\n",
        f"BOUNDSPEC SEGMENT XY 0.00 {west(300.0):.2f} {south(800.0):.2f} 0.00 "
        "CONSTANT PAR 0.6 5. 30. 25.\n",
        f"BOUNDSPEC SEGMENT XY {south(800.0):.2f} 0.00 0.00 {west(300.0):.2f} "
        "CONSTANT PAR 0.6 5. 30. 25.\n",
        "GEN3 WESTH\nBREAKING\nFRICTION\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
        "NGRID 'regular' 600. 400. 0. 1000. 700. 10 7\n",
        "NESTOUT 'regular' 'regular.bnd'\n",
    )
    return files(m, command)


GRID_BOUNDARY_CASES: dict[str, Case] = {"segments": segments}
GRID_BOUNDARY_REFUSALS: dict[str, str] = {}


# The mesh rows' closure: what no other case runs of the rows unstructured
# and readgrid-unstructured, each case small. A case with an input error stops
# at it, before the computation. Seeds 121 to 139.


# The mesh of the cases that stop at an error in it, or in its files.
def broken() -> Mesh:
    return small(139)


def numerics() -> dict[str, str]:
    """The limits of propagation in spectral space over the eddy: refraction
    from the depth's gradient (DIRIMPL DEP), limited at low frequencies
    (REFRL) and by a Courant number (CTHETA), and the frequency shift by a
    Courant number (CSIGMA); the vertices sorted along 200 degrees, so that
    some cells' faces both point past the sweeps' first direction."""
    command = command_file(
        "numerics",
        "SET SORT 200.\n",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "BREAKING\nFRICTION\n",
        "NUM STOPC 0.005 0.01 0.005 99.5 STAT 25 DIRIMPL 0.5 DEP REFRL 0.15 2. "
        "CTHETA 0.9 CSIGMA 0.9\n",
        PLAIN_OUTPUT,
    )
    return {
        **files(plain(127), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


def accuracy() -> dict[str, str]:
    """The ACCUR criterion with test points, whose convergence it prints, and
    output at points outside the mesh: west of it, and in a hole."""
    command = command_file(
        "accuracy",
        GRIDS,
        "WIND 12. 30.\n",
        WAVES,
        "GEN3 WESTH\nBREAKING\nFRICTION\n",
        "TEST 1,0 POINTS XY 1500. 1000. 2500. 1000.\n",
        "NUM ACCUR STAT 25\n",
        "BLOCK 'COMPGRID' NOHEAD 'block.mat' LAY 3 HSIGN TM01 DIR DSPR QB\n",
        "POINTS 'P' 500. 1000. -500. 1000. 1000. 1400. 2500. 1000.\n",
        "TABLE 'P' HEAD 'points.tab' HSIGN TM01 DIR DSPR QB\n",
        "SPEC 'P' SPEC2D 'points.sp2'\n",
    )
    holes = [(8, 12, 12, 16)]
    return files(plain(121, holes), command)


def noenergy() -> dict[str, str]:
    """No waves at the boundary and no wind, so that every vertex has no
    energy when the ACCUR criterion measures it."""
    command = command_file(
        "noenergy",
        GRIDS,
        CALM,
        "BREAKING\nFRICTION\nNUM ACCUR STAT 25\n",
        PLAIN_OUTPUT,
    )
    return files(plain(122), command)


def sipnoconv() -> dict[str, str]:
    """TEST level 30 on the small mesh over the eddy, with SIGIMPL's solver
    allowed one iteration. That iteration checks only the spectrum it starts
    from, so the solver converges at no vertex where the spectrum changes,
    and after each iteration SWAN reports at how many vertices it didn't."""
    command = command_file(
        "sipnoconv",
        GRIDS,
        f"INPGRID CURRENT REGULAR 0. 0. 0. {NX} {NY} {SPACING} {SPACING}\n",
        "READINP CURRENT 1. 'mesh.cur' 3 0 FREE\n",
        WAVES,
        CALM,
        "BREAKING\nFRICTION\nNUM STOPC STAT 2 SIGIMPL NITER=1\n",
        PLAIN_OUTPUT,
        "TEST 30,0\n",
    )
    return {
        **files(small(123), command),
        "mesh.cur": grid_text([eddy_u, eddy_v], NX, NY, SPACING, SPACING),
    }


# A fan: a ring of 12 vertices 1000 m around a centre at (1000, 1000), on
# 10 m of water.
FAN_GRIDS = (
    "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 24\n"
    "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n"
    "INPGRID BOTTOM REGULAR -100. -100. 0. 22 22 100. 100.\n"
    "READINP BOTTOM 1. 'mesh.bot' 3 0 FREE\n"
)


def fan(order: Sequence[int]) -> Mesh:
    """The centre, 1, and the ring, 2 on, whose neighbours k and k + 1 make a
    cell with the centre, the cells in the order of order. SwanCreateEdges
    counts each vertex's faces as their first and as their second vertex, in
    the order of the cells, and stops at more than 10 of either."""
    ring = [
        (
            round(1000.0 + 1000.0 * math.cos(2.0 * math.pi * k / 12), 2),
            round(1000.0 + 1000.0 * math.sin(2.0 * math.pi * k / 12), 2),
            1,
        )
        for k in range(12)
    ]
    cells = tuple((1, 2 + k, 2 + (k + 1) % 12) for k in order)
    return Mesh(((1000.0, 1000.0, 0), *ring), cells)


def fan_files(m: Mesh, command: str) -> dict[str, str]:
    return {
        "INPUT": command,
        "mesh.node": node_text(m),
        "mesh.ele": ele_text(m),
        "mesh.bot": grid_text([lambda x, y: 10.0], 22, 22, 100.0, 100.0),
    }


def error_case(name: str, *parts: str) -> str:
    """The command file of a case that stops at an error before COMPUTE."""
    return command_file(name, *parts, WAVES, CALM, PLAIN_OUTPUT)


def manyfaces1() -> dict[str, str]:
    """A fan whose centre is the first vertex of 11 faces: an error."""
    return fan_files(fan(range(11, -1, -1)), error_case("manyfaces1", FAN_GRIDS))


def manyfaces2() -> dict[str, str]:
    """A fan whose centre is the second vertex of 11 faces: an error."""
    return fan_files(fan(range(12)), error_case("manyfaces2", FAN_GRIDS))


def easymesh_files(name: str, n: str, e: str) -> dict[str, str]:
    command = error_case(name, GRIDS.replace("TRIANGLE 'mesh'", "EASYMESH 'mesh'"))
    return {
        "INPUT": command,
        "mesh.n": n,
        "mesh.e": e,
        "mesh.bot": grid_text([sloping], NX, NY, SPACING, SPACING),
    }


def easymeshbad() -> dict[str, str]:
    """Easymesh's .n with a word for a coordinate: an error."""
    lines = easymesh_node_text(broken()).splitlines()
    lines[3] = lines[3][:6] + "west".rjust(22) + lines[3][28:]
    return easymesh_files("easymeshbad", "\n".join(lines) + "\n", easymesh_element_text(broken()))


ONED_GRID = "CGRID REGULAR 0. 0. 0. 3000. 0. 30 0 CIRCLE 36 0.05 1.0 24\n"


def readgridoned() -> dict[str, str]:
    """READGRID UNSTRUCTURED without CGRID UNSTRUCTURED, in a one-dimensional
    computation: two errors."""
    command = error_case(
        "readgridoned",
        "MODE STATIONARY ONEDIMENSIONAL\n",
        ONED_GRID,
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n",
    )
    return files(broken(), command)


MESH_CLOSURE_CASES: dict[str, Case] = {
    "numerics": numerics,
    "accuracy": accuracy,
    "noenergy": noenergy,
    "sipnoconv": sipnoconv,
    "manyfaces1": manyfaces1,
    "manyfaces2": manyfaces2,
    "easymeshbad": easymeshbad,
    "readgridoned": readgridoned,
}
MESH_CLOSURE_REFUSALS: dict[str, str] = {
    "sipnoconv": "TEST level 30 (the GPU runs levels below 10)",
}


# Degenerate values in the mesh solver: a bin that a current holds still.
# Seeds 50 to 59.

# The group velocity of the highest frequency, 1 Hz, in deep water: 0.5 GRAV
# / SPCSIG(MSC) in single precision, with SPCSIG(MSC) 2 pi.
TOP_GROUP_VELOCITY = "0.780655026"


def deep(x: float, y: float) -> float:
    return 10.0


def stillbin() -> dict[str, str]:
    """A uniform current, given at the vertices, against the highest
    frequency's group velocity in direction 0 in deep water, which leaves that
    bin no velocity: without refraction and frequency shift its diagonal is 0,
    which SwanCompUnstruc replaces with 1e-20."""
    command = command_file(
        "stillbin",
        GRIDS.replace("CIRCLE 36 0.05 1.0 24", "SECTOR 0. 90. 9 0.1 1.0 24"),
        "INPGRID CURRENT UNSTRUCTURED\n",
        "READINP CURRENT 1. 'mesh.cur' 1 0 FREE\n",
        WAVES.replace("10. 25.", "45. 25."),
        CALM,
        "OFF BREAKING\nOFF REFRAC\nOFF FSHIFT\nNUM STOPC STAT 25\n",
        PLAIN_OUTPUT,
    )
    m = plain(50)
    current = [f"-{TOP_GROUP_VELOCITY}\n"] * len(m.nodes) + ["0.\n"] * len(m.nodes)
    return {**files(m, command, deep), "mesh.cur": "".join(current)}


DEGENERATE_CASES: dict[str, Case] = {
    "stillbin": stillbin,
}


CASES = (
    MESH_CASES
    | PLUMBING_CASES
    | SOURCE_CASES
    | ENVIRONMENT_CASES
    | CLOSURE_CASES
    | GRID_BOUNDARY_CASES
    | MESH_CLOSURE_CASES
    | DEGENERATE_CASES
)
# Why the CUDA backend refuses a case, for those it refuses.
REFUSALS = (
    MESH_REFUSALS
    | PLUMBING_REFUSALS
    | SOURCE_REFUSALS
    | ENVIRONMENT_REFUSALS
    | CLOSURE_REFUSALS
    | GRID_BOUNDARY_REFUSALS
    | MESH_CLOSURE_REFUSALS
)


def write(root: Path = ROOT) -> None:
    """Writes every case afresh into root/<case>/."""
    for case, make in CASES.items():
        directory = root / case
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.iterdir():
            path.unlink()
        for name, text in make().items():
            (directory / name).write_text(text)
        if case in REFUSALS:
            (directory / "cuda-refuses").write_text(f"{REFUSALS[case]}\n", encoding="ascii")


if __name__ == "__main__":
    write()
