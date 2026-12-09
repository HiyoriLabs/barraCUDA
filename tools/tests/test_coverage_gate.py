# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/coverage_gate.py, which holds each coverage gate to its floors.

A gate that passed on a report missing some files, or on totals that include
files outside the gate, would hide unmeasured code. Each test builds a small
repository with a baseline and a report, and checks the verdict and what the
gate prints.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "coverage_gate.py"
sys.path.insert(0, str(REPO / "tools"))

import coverage_gate  # noqa: E402

BASELINE = {
    "_comment": "Floors.",
    "cpu": {"line_min": 95, "function_min": 95, "branch_min": None},
    "cuda": {"line_min": 95, "function_min": 95},
    "python": {"line_min": 95},
}


def summary(name: str, line: tuple[int, int], function: tuple[int, int]) -> dict[str, Any]:
    return {
        "filename": name,
        "line_covered": line[0],
        "line_total": line[1],
        "function_covered": function[0],
        "function_total": function[1],
        "branch_covered": 1,
        "branch_total": 4,
    }


def traced(name: str, *functions: tuple[str, int, list[int]]) -> dict[str, Any]:
    """A file of gcovr's --json report: each function's name, the line that
    gcov gives it, and the counts of its lines from there on."""
    lines: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for label, start, counts in functions:
        entries.append({"demangled_name": label, "lineno": start, "execution_count": counts[0]})
        lines += [
            {"line_number": start + offset, "function_name": label, "count": count}
            for offset, count in enumerate(counts)
        ]
    return {"file": name, "lines": lines, "functions": entries}


def host_code(repo: Path, *names: str) -> None:
    for name in names:
        (repo / name).write_text("// host code\n" * 60)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    files = [
        "src/app/cli.cpp",
        "src/app/cli.hpp",
        "src/fortran/io.cpp",
        "src/backend/cuda/launch.cpp",
        "src/backend/cuda/sweep.cu",
        "src/backend/cuda/sweep.hpp",
        "tests/unit/cli_test.cpp",
        "tools/bootstrap.py",
        "tools/tests/test_bootstrap.py",
    ]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", *files], cwd=tmp_path, check=True)
    (tmp_path / "coverage-baseline.json").write_text(json.dumps(BASELINE))
    return tmp_path


def gate(repo: Path, name: str, report: dict[str, Any], *flags: str) -> int:
    path = repo / "report.json"
    path.write_text(json.dumps(report))
    return coverage_gate.main([name, str(path), *flags], root=repo)


def test_cpu_totals_count_only_the_gate_and_meet_the_floors(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {
        "files": [
            summary("src/app/cli.cpp", (19, 20), (2, 2)),
            summary("src/app/cli.hpp", (1, 1), (1, 1)),
            summary("src/fortran/io.cpp", (100, 100), (17, 17)),
            # Outside the gate: the CUDA backend has a gate of its own, and
            # tests do not count.
            summary("src/backend/cuda/launch.cpp", (0, 50), (0, 5)),
            summary("tests/unit/cli_test.cpp", (0, 50), (0, 5)),
        ]
    }
    assert gate(repo, "cpu", report) == 0
    out = capsys.readouterr().out
    assert "3 files measured" in out
    assert "  line 99.17% (120 of 121), floor 95.00%: met\n" in out
    assert "  function 100.00% (20 of 20), floor 95.00%: met\n" in out
    assert "  branch 25.00% (3 of 12), no floor\n" in out
    assert "Every eligible file is in the report." in out
    assert "Files below a floor (0):" in out


def test_floors_apply_to_the_totals_and_files_below_them_are_listed(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {
        "files": [
            summary("src/app/cli.cpp", (100, 100), (9, 10)),
            summary("src/fortran/io.cpp", (100, 100), (10, 10)),
        ]
    }
    assert gate(repo, "cpu", report) == 0
    out = capsys.readouterr().out
    assert "  function 95.00% (19 of 20), floor 95.00%: met\n" in out
    assert "Files below a floor (1):\n" in out
    assert "  src/app/cli.cpp: line 100.00% (100 of 100), function 90.00% (9 of 10)\n" in out
    assert "src/fortran/io.cpp:" not in out


def test_a_total_below_a_floor_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = {
        "files": [
            summary("src/app/cli.cpp", (90, 100), (1, 1)),
            summary("src/fortran/io.cpp", (94, 100), (1, 1)),
        ]
    }
    assert gate(repo, "cpu", report) == 1
    captured = capsys.readouterr()
    assert "  line 92.00% (184 of 200), floor 95.00%: BELOW\n" in captured.out
    assert "FAIL: the cpu gate is below a floor or misses files." in captured.err


def test_an_eligible_file_missing_from_the_report_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Fully covered, but src/fortran/io.cpp produced no data at all.
    report = {"files": [summary("src/app/cli.cpp", (10, 10), (1, 1))]}
    assert gate(repo, "cpu", report) == 1
    out = capsys.readouterr().out
    assert "Missing from the report, so unmeasured (1):\n  src/fortran/io.cpp\n" in out


def test_report_only_prints_the_same_verdict_but_passes(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"files": [summary("src/app/cli.cpp", (1, 10), (0, 1))]}
    assert gate(repo, "cpu", report, "--report-only") == 0
    out = capsys.readouterr().out
    assert "BELOW" in out
    assert "src/fortran/io.cpp" in out
    assert "Report only: the cpu gate is not enforced." in out


def test_cuda_measures_the_backend_alone_without_a_branch_metric(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    host_code(
        repo,
        "src/backend/cuda/launch.cpp",
        "src/backend/cuda/sweep.cu",
        "src/backend/cuda/sweep.hpp",
        "src/app/cli.cpp",
        "tests/unit/cli_test.cpp",
    )
    report = {
        "files": [
            traced("src/backend/cuda/launch.cpp", ("start()", 1, [1] * 20), ("stop()", 30, [1, 0])),
            traced("src/backend/cuda/sweep.cu", ("run()", 1, [1] * 18 + [0])),
            # A header counts where host code that it holds was compiled.
            traced("src/backend/cuda/sweep.hpp", ("step()", 3, [1, 1])),
            # The cpu gate's code and the tests do not count.
            traced("src/app/cli.cpp", ("main()", 1, [0] * 50)),
            traced("tests/unit/cli_test.cpp", ("test()", 1, [0] * 50)),
        ]
    }
    assert gate(repo, "cuda", report) == 0
    out = capsys.readouterr().out
    assert "3 files measured" in out
    assert "  line 95.35% (41 of 43), floor 95.00%: met\n" in out
    assert "  function 100.00% (4 of 4), floor 95.00%: met\n" in out
    assert "branch" not in out
    assert "Every eligible file is in the report." in out
    assert "Left out" not in out


SWEEP_CU = """\
#include "backend/cuda/sweep.hpp"

namespace {

// Counts as a __device__ function would, but on the host.
int count(int n) {
    return n;
}

__device__ int g_points = 0;
void launch() {
    count(1);
}

}  // namespace

template <typename T>
__global__ void sweep(T* points) {
    points[0] = T(1);
}

__device__ int square(int x) {
    return x * x;
}

__host__ __device__ int twice(int x) {
    return 2 * x;
}
"""


def test_cuda_leaves_out_device_codes_host_shadows_by_their_declarations(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "src/backend/cuda/sweep.cu").write_text(SWEEP_CU)
    report = {
        "files": [
            traced("src/backend/cuda/launch.cpp", ("start()", 1, [1, 1, 1])),
            traced(
                "src/backend/cuda/sweep.cu",
                ("count(int)", 6, [3, 3, 3]),
                ("launch()", 11, [1, 1, 1]),
                # A kernel's wrapper, run by a launch with <<<>>>, and a device
                # function's stub, which never runs.
                ("void sweep<float>(float*)", 18, [1, 1]),
                ("square(int)", 22, [0, 0]),
                ("twice(int)", 26, [1, 1, 1]),
            ),
        ]
    }
    assert gate(repo, "cuda", report) == 0
    out = capsys.readouterr().out
    assert "  line 100.00% (12 of 12), floor 95.00%: met\n" in out
    assert "  function 100.00% (4 of 4), floor 95.00%: met\n" in out
    assert (
        "Left out, device code's host shadows (2, 4 lines):\n"
        "  src/backend/cuda/sweep.cu:18: void sweep<float>(float*), 2 lines\n"
        "  src/backend/cuda/sweep.cu:22: square(int), 2 lines\n"
    ) in out


def test_cuda_needs_each_cu_file_in_the_report(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # nvcc compiled no host code of sweep.cu with coverage, or nothing ran it.
    report = {"files": [traced("src/backend/cuda/launch.cpp", ("start()", 1, [1]))]}
    assert gate(repo, "cuda", report) == 1
    out = capsys.readouterr().out
    assert "Missing from the report, so unmeasured (1):\n  src/backend/cuda/sweep.cu\n" in out


def test_cuda_lists_the_files_compiled_for_the_device_alone_apart(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The kernels of a device image, which nvcc compiles with -fatbin alone.
    kernels = "src/backend/cuda/kernels.cu"
    (repo / kernels).write_text('extern "C" __global__ void kernel() {}\n')
    subprocess.run(["git", "add", kernels], cwd=repo, check=True)
    host_code(repo, "src/backend/cuda/launch.cpp", "src/backend/cuda/sweep.hpp")
    (repo / "src/backend/cuda/sweep.cu").write_text("// host code\n" * 60)
    build = repo / "build"

    def compiled(name: str, *outputs: str) -> list[dict[str, str]]:
        return [
            {"directory": str(build), "file": str(repo / name), "output": output}
            for output in outputs
        ]

    commands = build / "compile_commands.json"
    build.mkdir()
    commands.write_text(
        json.dumps(
            [
                *compiled("src/backend/cuda/launch.cpp", "launch.cpp.o"),
                # sweep.cu also goes into a device image, but its host code counts.
                *compiled("src/backend/cuda/sweep.cu", "sweep.cu.o", "image/sweep.cu.fatbin"),
                *compiled(kernels, "image/kernels.cu.fatbin"),
            ]
        )
    )
    report = {
        "files": [
            traced("src/backend/cuda/launch.cpp", ("start()", 1, [1, 1])),
            traced("src/backend/cuda/sweep.cu", ("run()", 1, [1, 1])),
            traced("src/backend/cuda/sweep.hpp", ("step()", 3, [1])),
        ]
    }
    assert gate(repo, "cuda", report, "--compile-commands", str(commands)) == 0
    out = capsys.readouterr().out
    assert "Every eligible file that the build compiles for the host is in the report.\n" in out
    assert "Compiled for the device alone, so not in the report (1):\n  " + kernels in out
    # Without the database, or with a host file missing, the inventory fails.
    assert gate(repo, "cuda", report) == 1
    assert "Missing from the report, so unmeasured (1):\n  " + kernels in capsys.readouterr().out
    report["files"].pop(1)
    assert gate(repo, "cuda", report, "--compile-commands", str(commands)) == 1
    out = capsys.readouterr().out
    assert "Missing from the report, so unmeasured (1):\n  src/backend/cuda/sweep.cu\n" in out


def test_python_reads_coverage_py_with_absolute_or_relative_names(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def lines(covered: int, total: int) -> dict[str, Any]:
        return {"summary": {"covered_lines": covered, "num_statements": total}}

    report = {
        "files": {
            str(repo / "tools" / "bootstrap.py"): lines(96, 100),
            "tools/tests/test_bootstrap.py": lines(0, 100),
        }
    }
    assert gate(repo, "python", report) == 0
    out = capsys.readouterr().out
    assert "  line 96.00% (96 of 100), floor 95.00%: met\n" in out
    assert "Every eligible file is in the report." in out


def test_a_floor_for_a_metric_the_gate_lacks_is_an_error(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = {"python": {"line_min": 95, "function_min": 95}}
    (repo / "coverage-baseline.json").write_text(json.dumps(baseline))
    assert gate(repo, "python", {"files": {}}) == 2
    assert "the python gate does not measure function_min" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gate_name", "pathspecs"),
    [
        ("python", ["tools/*.py", ":!tools/tests/*"]),
        ("cuda", ["src/backend/cuda/*.cpp", "src/backend/cuda/*.cu"]),
    ],
)
def test_command_line_checks_this_repository_against_its_baseline(
    tmp_path: Path, gate_name: str, pathspecs: list[str]
) -> None:
    listed = subprocess.run(
        ["git", "ls-files", *pathspecs],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    report: dict[str, Any] = (
        {"files": {name: {"summary": {"covered_lines": 1, "num_statements": 1}} for name in listed}}
        if gate_name == "python"
        else {"files": [traced(name, ("f()", 1, [1])) for name in listed]}
    )
    path = tmp_path / f"{gate_name}.json"
    path.write_text(json.dumps(report))
    result = subprocess.run(
        [sys.executable, str(TOOL), gate_name, str(path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{len(listed)} files measured" in result.stdout
