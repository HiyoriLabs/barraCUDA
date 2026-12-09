#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the orders in which the vertex-order experiment visits vertices.

The trace-* variants of tools/swan_variant.py write to stderr the mesh, as
cells and boundary markers, and each sweep direction's vertex list, once; then,
as SwanCompUnstruc visits each vertex, the iteration, sweep direction, level
(front) and vertex. Two vertices are neighbours if a cell holds both: a vertex's
update reads only its neighbours, so an order that visits every two neighbours
as the reference does sees the same values.

    python3 tools/vertex_orders.py levels LABEL [--cases CASE...]
    python3 tools/vertex_orders.py compare BASE OTHER [--cases CASE...]

`levels` describes the reference's levels in each sweep direction: how many
and how large, how many neighbours share one, and how many neighbour pairs they
visit in another order than the vertex list. It also counts the levels needed
to keep the reference's order of every two neighbours, and nothing else.
`compare` checks that OTHER visits, in each sweep, each vertex that BASE
visits, once, and reports the neighbour pairs it visits in another order.
LABEL, BASE and OTHER are runs in build/feasibility/runs/.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "build" / "feasibility" / "runs"

Edge = tuple[int, int]


class Failure(Exception):
    """A trace that cannot be read, with the reason."""


@dataclass
class Sweep:
    step: int
    iteration: int
    direction: int
    vertices: list[int] = field(default_factory=list)
    levels: list[int] = field(default_factory=list)
    active: list[bool] = field(default_factory=list)


@dataclass
class Trace:
    cells: list[tuple[int, int, int]] = field(default_factory=list)
    # Each vertex's boundary marker, from vertex 1; 0 inside the mesh.
    markers: list[int] = field(default_factory=list)
    # Each sweep direction's vertex list.
    vlists: dict[int, list[int]] = field(default_factory=dict)
    sweeps: list[Sweep] = field(default_factory=list)


def parse(text: str) -> Trace:
    trace = Trace()
    step = 0
    for number, line in enumerate(text.splitlines(), start=1):
        words = line.split()
        if not words:
            continue
        try:
            if words[0] == "CELL":
                trace.cells.append((int(words[2]), int(words[3]), int(words[4])))
            elif words[0] == "VERT":
                trace.markers.append(int(words[2]))
            elif words[0] == "VLIST":
                trace.vlists.setdefault(int(words[1]), []).append(int(words[3]))
            elif words[0] == "STEP":
                step = int(words[1])
            elif words[0] == "VISIT":
                iteration, direction = int(words[1]), int(words[2])
                last = trace.sweeps[-1] if trace.sweeps else None
                if last is None or (last.step, last.iteration, last.direction) != (
                    step,
                    iteration,
                    direction,
                ):
                    last = Sweep(step, iteration, direction)
                    trace.sweeps.append(last)
                last.levels.append(int(words[3]))
                last.vertices.append(int(words[4]))
                last.active.append(words[5] == "T")
        except (IndexError, ValueError) as error:
            raise Failure(f"line {number}: {line!r}: {error}") from error
    if not trace.cells or not trace.sweeps:
        raise Failure("no mesh or no visits: is this a trace-* run?")
    return trace


def edges(cells: Sequence[tuple[int, int, int]]) -> dict[Edge, int]:
    """Each pair of neighbours, lower vertex first, and how many cells hold it."""
    counts: dict[Edge, int] = {}
    for cell in cells:
        for a, b in ((cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])):
            key = (min(a, b), max(a, b))
            counts[key] = counts.get(key, 0) + 1
    return counts


def positions(vertices: Sequence[int]) -> dict[int, int]:
    return {vertex: index for index, vertex in enumerate(vertices)}


def refined_levels(sweep: Sweep, neighbours: dict[int, list[int]]) -> int:
    """How many levels keep the sweep's order of every two neighbours: the
    longest chain of neighbours, each visited after the one before."""
    place = positions(sweep.vertices)
    depth: dict[int, int] = {}
    for vertex in sweep.vertices:
        before = [depth[m] for m in neighbours.get(vertex, []) if place[m] < place[vertex]]
        depth[vertex] = 1 + max(before, default=0)
    return max(depth.values(), default=0)


@dataclass(frozen=True)
class Levels:
    direction: int
    vertices: int
    levels: int
    largest: int
    refined: int
    # Neighbours in one level: all, and those on the mesh's boundary.
    shared: int
    shared_boundary: int
    # Neighbour pairs that the levels visit in another order than the vertex list.
    reordered: int


def levels(trace: Trace) -> list[Levels]:
    """The reference's levels in each sweep direction, from its first sweep."""
    pairs = edges(trace.cells)
    neighbours: dict[int, list[int]] = {}
    for a, b in pairs:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    results = []
    seen = set()
    for sweep in trace.sweeps:
        if sweep.direction in seen:
            continue
        seen.add(sweep.direction)
        level = dict(zip(sweep.vertices, sweep.levels, strict=True))
        place = positions(sweep.vertices)
        listed = positions(trace.vlists.get(sweep.direction, sweep.vertices))
        shared = [(a, b) for a, b in pairs if level[a] == level[b]]
        sizes: dict[int, int] = {}
        for value in sweep.levels:
            sizes[value] = sizes.get(value, 0) + 1
        results.append(
            Levels(
                direction=sweep.direction,
                vertices=len(sweep.vertices),
                levels=len(sizes),
                largest=max(sizes.values()),
                refined=refined_levels(sweep, neighbours),
                shared=len(shared),
                shared_boundary=sum(1 for pair in shared if pairs[pair] == 1),
                reordered=sum(
                    1 for a, b in pairs if (place[a] < place[b]) != (listed[a] < listed[b])
                ),
            )
        )
    return results


@dataclass
class Comparison:
    sweeps: int = 0
    visits: int = 0
    # Visits at another place in their sweep than in the base's.
    moved: int = 0
    # Neighbour pairs visited in the other order than the base's, over all sweeps.
    reordered: int = 0
    # Sweeps that do not match the base's: another iteration or other vertices.
    problems: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        text = f"{self.sweeps} sweeps, {self.moved} of {self.visits} visits at another place"
        text += f", {self.reordered} neighbour pairs in another order"
        return "; ".join([text, *self.problems])


def compare_sweeps(base: Trace, other: Trace) -> Comparison:
    """How other's visits differ from base's, in the sweeps that both make."""
    result = Comparison(sweeps=min(len(base.sweeps), len(other.sweeps)))
    if len(base.sweeps) != len(other.sweeps):
        result.problems.append(
            f"{len(base.sweeps)} sweeps and {len(other.sweeps)}: the first {result.sweeps} compared"
        )
    pairs = edges(base.cells)
    for number, (a, b) in enumerate(zip(base.sweeps, other.sweeps, strict=False), start=1):
        result.visits += len(a.vertices)
        where = f"sweep {number} (step {a.step}, iteration {a.iteration}, direction {a.direction})"
        if (a.step, a.iteration, a.direction) != (b.step, b.iteration, b.direction):
            result.problems.append(f"{where}: the other is step {b.step}, iteration {b.iteration}")
            continue
        if sorted(a.vertices) != sorted(b.vertices) or len(set(b.vertices)) != len(b.vertices):
            result.problems.append(f"{where}: visits other vertices, or one twice")
            continue
        place_a, place_b = positions(a.vertices), positions(b.vertices)
        result.moved += sum(1 for x, y in zip(a.vertices, b.vertices, strict=True) if x != y)
        result.reordered += sum(
            1 for v, w in pairs if (place_a[v] < place_a[w]) != (place_b[v] < place_b[w])
        )
    return result


def load(label: str, case: str, runs: Path = RUNS) -> Trace:
    path = runs / label / case / ".stderr"
    if not path.is_file():
        raise Failure(f"no {path}")
    return parse(path.read_text(errors="replace"))


def main(argv: Sequence[str], runs: Path = RUNS) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    levels_parser = commands.add_parser("levels", help="describe the reference's levels")
    levels_parser.add_argument("label")
    levels_parser.add_argument("--cases", nargs="+", required=True)
    compare_parser = commands.add_parser("compare", help="check another order")
    compare_parser.add_argument("base")
    compare_parser.add_argument("other")
    compare_parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args(argv)
    good = True
    try:
        for case in args.cases:
            if args.command == "levels":
                for row in levels(load(args.label, case, runs)):
                    print(
                        f"{case} direction {row.direction}: {row.vertices} vertices in "
                        f"{row.levels} levels, the largest {row.largest}; {row.refined} levels "
                        f"keep the order of neighbours; {row.shared} neighbour pairs share a "
                        f"level ({row.shared_boundary} on the boundary); {row.reordered} in "
                        "another order than the vertex list"
                    )
            else:
                result = compare_sweeps(load(args.base, case, runs), load(args.other, case, runs))
                print(f"{case}: {result}")
                good = good and not result.problems and not result.reordered
    except Failure as failure:
        print(f"vertex_orders: {failure}", file=sys.stderr)
        return 2
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
