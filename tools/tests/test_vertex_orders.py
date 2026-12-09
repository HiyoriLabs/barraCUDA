# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/vertex_orders.py, which checks the experiment's vertex orders.

The experiment's verdict rests on these checks: that each order visits every
vertex of each sweep once, and which neighbour pairs it visits in another order
than the reference. A check that missed a vertex or a pair would hide the very
difference the experiment looks for. The tests use a mesh of two cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import vertex_orders  # noqa: E402
from vertex_orders import Failure  # noqa: E402

# Two cells share the edge 2-3; vertex 4 is dry. The vertex list puts 3 before
# 2, and the levels put them in one level, visited 2 first.
MESH = """\
MESH       4       2
CELL       1       1       2       3
CELL       2       2       4       3
VERT       1       1
VERT       2       0
VERT       3       0
VERT       4       2
VLIST       1       1       1
VLIST       1       2       3
VLIST       1       3       2
VLIST       1       4       4
"""


def visits(step: int, iteration: int, order: list[tuple[int, int]]) -> str:
    """VISIT lines for one sweep in direction 1: (level, vertex) pairs."""
    return "".join(
        f"VISIT {iteration:7d}       1 {level:7d} {vertex:7d} {'F' if vertex == 4 else 'T'}\n"
        for level, vertex in order
    )


REFERENCE = [(1, 1), (2, 2), (2, 3), (3, 4)]


def trace(*sweeps: list[tuple[int, int]], step: int = 1) -> str:
    return (
        MESH
        + f"STEP {step:7d}\n"
        + "".join(visits(step, iteration, order) for iteration, order in enumerate(sweeps, start=1))
    )


def test_parse_reads_the_mesh_and_each_sweep() -> None:
    parsed = vertex_orders.parse(trace(REFERENCE, REFERENCE))
    assert parsed.cells == [(1, 2, 3), (2, 4, 3)]
    assert parsed.markers == [1, 0, 0, 2]
    assert parsed.vlists == {1: [1, 3, 2, 4]}
    assert [(s.step, s.iteration, s.direction) for s in parsed.sweeps] == [(1, 1, 1), (1, 2, 1)]
    assert parsed.sweeps[0].vertices == [1, 2, 3, 4]
    assert parsed.sweeps[0].levels == [1, 2, 2, 3]
    assert parsed.sweeps[0].active == [True, True, True, False]


def test_parse_rejects_a_bad_line_and_a_trace_without_visits() -> None:
    with pytest.raises(Failure, match="line 2: 'VISIT 1'"):
        vertex_orders.parse("MESH 1 1\nVISIT 1\n")
    with pytest.raises(Failure, match="is this a trace"):
        vertex_orders.parse(MESH)


def test_edges_count_the_cells_that_share_them() -> None:
    assert vertex_orders.edges([(1, 2, 3), (2, 4, 3)]) == {
        (1, 2): 1,
        (2, 3): 2,
        (1, 3): 1,
        (2, 4): 1,
        (3, 4): 1,
    }


def test_levels_report_shared_levels_and_pairs_out_of_vertex_list_order() -> None:
    (row,) = vertex_orders.levels(vertex_orders.parse(trace(REFERENCE, REFERENCE)))
    assert row == vertex_orders.Levels(
        direction=1,
        vertices=4,
        levels=3,
        largest=2,
        # 1, then 2, then 3 after its neighbour 2, then 4 after both.
        refined=4,
        shared=1,
        shared_boundary=0,
        reordered=1,
    )


def test_refined_levels_merge_vertices_that_are_not_neighbours() -> None:
    sweep = vertex_orders.Sweep(1, 1, 1, vertices=[1, 4, 2, 3])
    neighbours = {1: [2], 2: [1], 3: [4], 4: [3]}
    assert vertex_orders.refined_levels(sweep, neighbours) == 2


def test_an_order_that_keeps_every_neighbour_pair() -> None:
    base = vertex_orders.parse(trace(REFERENCE))
    same = vertex_orders.compare_sweeps(base, base)
    assert (same.sweeps, same.visits, same.moved, same.reordered, same.problems) == (1, 4, 0, 0, [])


def test_an_order_that_swaps_neighbours_in_one_level() -> None:
    base = vertex_orders.parse(trace(REFERENCE, REFERENCE))
    other = vertex_orders.parse(trace(REFERENCE, [(1, 1), (2, 3), (2, 2), (3, 4)]))
    result = vertex_orders.compare_sweeps(base, other)
    assert (result.moved, result.reordered, result.problems) == (2, 1, [])
    assert (
        str(result)
        == "2 sweeps, 2 of 8 visits at another place, 1 neighbour pairs in another order"
    )


def test_sweeps_that_do_not_match() -> None:
    base = vertex_orders.parse(trace(REFERENCE, REFERENCE))
    fewer = vertex_orders.compare_sweeps(
        base, vertex_orders.parse(trace([(1, 1), (2, 3), (2, 2), (3, 4)]))
    )
    assert (fewer.sweeps, fewer.reordered) == (1, 1)
    assert fewer.problems == ["2 sweeps and 1: the first 1 compared"]
    other_step = vertex_orders.compare_sweeps(
        base, vertex_orders.parse(trace(REFERENCE, REFERENCE, step=2))
    )
    assert other_step.problems == [
        "sweep 1 (step 1, iteration 1, direction 1): the other is step 2, iteration 1",
        "sweep 2 (step 1, iteration 2, direction 1): the other is step 2, iteration 2",
    ]
    twice = vertex_orders.parse(trace(REFERENCE, [(1, 1), (2, 2), (2, 2), (3, 4)]))
    assert vertex_orders.compare_sweeps(base, twice).problems == [
        "sweep 2 (step 1, iteration 2, direction 1): visits other vertices, or one twice"
    ]


def write(runs: Path, label: str, case: str, text: str) -> None:
    (runs / label / case).mkdir(parents=True)
    (runs / label / case / ".stderr").write_text(text)


def test_main_reports_levels_and_comparisons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, "trace-vertices", "c", trace(REFERENCE))
    write(tmp_path, "trace-kept", "c", trace([(1, 1), (2, 2), (2, 3), (3, 4)]))
    write(tmp_path, "trace-swapped", "c", trace([(1, 1), (2, 3), (2, 2), (3, 4)]))
    assert vertex_orders.main(["levels", "trace-vertices", "--cases", "c"], tmp_path) == 0
    assert capsys.readouterr().out == (
        "c direction 1: 4 vertices in 3 levels, the largest 2; 4 levels keep the order of "
        "neighbours; 1 neighbour pairs share a level (0 on the boundary); 1 in another order "
        "than the vertex list\n"
    )
    assert (
        vertex_orders.main(["compare", "trace-vertices", "trace-kept", "--cases", "c"], tmp_path)
        == 0
    )
    assert (
        vertex_orders.main(["compare", "trace-vertices", "trace-swapped", "--cases", "c"], tmp_path)
        == 1
    )
    assert capsys.readouterr().out.splitlines() == [
        "c: 1 sweeps, 0 of 4 visits at another place, 0 neighbour pairs in another order",
        "c: 1 sweeps, 2 of 4 visits at another place, 1 neighbour pairs in another order",
    ]


def test_main_reports_a_missing_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert vertex_orders.main(["levels", "none", "--cases", "c"], tmp_path) == 2
    assert "vertex_orders: no " in capsys.readouterr().err
