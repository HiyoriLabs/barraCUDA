# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tests/corpus/unstructured.py, which generates the unstructured corpus.

SWAN takes a Triangle mesh only if its cells run counterclockwise and its
boundary vertices carry markers, which name the sides that boundary conditions
use. The committed cases must also be what the generator writes, so that the
corpus can be regenerated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "corpus"))

import unstructured  # noqa: E402


def area(m: unstructured.Mesh, cell: tuple[int, int, int]) -> float:
    (x1, y1, _), (x2, y2, _), (x3, y3, _) = (m.nodes[n - 1] for n in cell)
    return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))


def test_a_mesh_covers_its_squares_counterclockwise_and_marks_its_boundary() -> None:
    m = unstructured.mesh(4, 3, 100.0, 7, unstructured.west_open)
    assert len(m.nodes) == 5 * 4
    assert len(m.cells) == 2 * 4 * 3
    assert all(area(m, cell) > 0.0 for cell in m.cells)
    assert sum(area(m, cell) for cell in m.cells) == pytest.approx(400.0 * 300.0)
    markers = {(round(x), round(y)): mark for x, y, mark in m.nodes if mark}
    assert len(markers) == 2 * (5 + 4) - 4
    # The outer boundary moves only along itself.
    assert all(x in (0, 400) or y in (0, 300) for x, y in markers)
    assert {mark for (x, _), mark in markers.items() if x == 0} == {1}
    assert {mark for (x, _), mark in markers.items() if x > 0} == {2}


def test_a_hole_leaves_out_its_squares_and_its_inner_vertices() -> None:
    m = unstructured.mesh(4, 4, 100.0, 7, unstructured.west_and_south_open, [(1, 3, 1, 3)])
    assert len(m.nodes) == 5 * 5 - 1
    assert len(m.cells) == 2 * (16 - 4)
    assert all(area(m, cell) > 0.0 for cell in m.cells)
    # Every vertex is on the boundary: the outer one or the island's.
    assert all(mark for _, _, mark in m.nodes)
    assert {n for cell in m.cells for n in cell} == set(range(1, 25))


def test_markers_name_the_open_sides() -> None:
    assert unstructured.west_open(0, 5) == 1
    assert unstructured.west_open(3, 0) == 2
    assert unstructured.west_and_south_open(0, 0) == 1
    assert unstructured.west_and_south_open(3, 0) == 3
    assert unstructured.west_and_south_open(3, 4) == 2


def test_the_files_are_in_the_formats_swan_reads() -> None:
    m = unstructured.Mesh(((0.0, 0.0, 1), (100.0, 0.0, 2), (0.0, 100.5, 1)), ((1, 2, 3),))
    assert unstructured.node_text(m) == (
        "3 2 0 1\n1 0.00 0.00 1\n2 100.00 0.00 2\n3 0.00 100.50 1\n"
    )
    assert unstructured.ele_text(m) == "1 3 0\n1 1 2 3\n"
    # Rows from y = 0, as READINP reads them with IDLA 3, one function after the other.
    assert unstructured.grid_text([lambda x, y: x + y, lambda x, y: 2 * y], 1, 1, 10.0, 20.0) == (
        "0.000 10.000\n20.000 30.000\n0.000 0.000\n40.000 40.000\n"
    )


def test_the_other_formats_are_those_swan_reads() -> None:
    m = unstructured.Mesh(((0.0, 0.0, 1), (100.0, 0.0, 2), (0.0, -100.5, 1)), ((1, 2, 3),))
    # FORMAT (6X,2E22.15,I3) and (5X,3I5,A), numbered from 0.
    assert unstructured.easymesh_node_text(m).splitlines() == [
        "3",
        "   0:  0.000000000000000e+00 0.000000000000000e+00  1",
        "   1:  1.000000000000000e+02 0.000000000000000e+00  2",
        "   2:  0.000000000000000e+00-1.005000000000000e+02  1",
    ]
    assert unstructured.easymesh_element_text(m) == "1\n   0:    0    1    2\n"
    assert unstructured.adcirc_text(m, lambda x, y: 5.0).splitlines() == [
        "mesh",
        "1 3",
        "1 0.00 0.00 5.000",
        "2 100.00 0.00 5.000",
        "3 0.00 -100.50 5.000",
        "1 3 1 2 3",
        "1",
        "2",
        "2 0",
        "1",
        "3",
        "1",
        "1",
        "1 0",
        "2",
    ]
    assert unstructured.vertex_text(m, [lambda x, y: x, lambda x, y: 1.0]) == (
        "0.000\n100.000\n0.000\n1.000\n1.000\n1.000\n"
    )


@pytest.mark.parametrize("case", list(unstructured.CASES))
def test_each_committed_case_is_what_the_generator_writes(case: str) -> None:
    files = unstructured.CASES[case]()
    directory = unstructured.ROOT / case
    refused = case in unstructured.REFUSALS
    expected = [*files, "cuda-refuses"] if refused else list(files)
    assert sorted(expected) == sorted(path.name for path in directory.iterdir())
    for name, text in files.items():
        assert (directory / name).read_text() == text, name
    if refused:
        assert (directory / "cuda-refuses").read_text() == f"{unstructured.REFUSALS[case]}\n"
    assert files["INPUT"].startswith(f"PROJ '{case}' 'F'\n")
    assert files["INPUT"].endswith("STOP\n")


def test_the_lifts_cases_run_in_the_mesh_image() -> None:
    lifts = unstructured.PLUMBING_CASES | unstructured.SOURCE_CASES | unstructured.ENVIRONMENT_CASES
    for case, make in lifts.items():
        assert " DISSIP" not in make()["INPUT"], case
    assert set(unstructured.REFUSALS) <= set(unstructured.CASES)


def test_write_replaces_each_case(tmp_path: Path) -> None:
    (tmp_path / "qcsurf").mkdir()
    (tmp_path / "qcsurf" / "stale").write_text("")
    unstructured.write(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(unstructured.CASES)
    assert sorted(path.name for path in (tmp_path / "qcsurf").iterdir()) == [
        "INPUT",
        "cuda-refuses",
        "mesh.bot",
        "mesh.ele",
        "mesh.node",
    ]
