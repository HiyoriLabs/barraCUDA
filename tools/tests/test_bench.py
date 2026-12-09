# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/bench.py, the CPU/GPU benchmark's harness.

A benchmark that ran other inputs than it says, timed or counted a failed run
as a completed one, pinned workers to the wrong CPUs, or compared outputs more
loosely than the parity contract allows would publish numbers that mean
something else. The tests use stand-ins for the programs, nvidia-smi, mpirun
and the host's /sys, so they need neither SWAN, a GPU nor MPI.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
needs_linux = pytest.mark.skipif(sys.platform != "linux", reason="uses live Linux process APIs")

import bench  # noqa: E402
from bench import Config, Failure, Plan, Pool, Setting, Task  # noqa: E402


def stand_in(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def sys_root(tmp_path: Path) -> Path:
    """A /sys with two P cores of two threads each and two E cores."""
    root = tmp_path / "sys"
    cpu = root / "devices" / "system" / "cpu"
    write(cpu / "online", "0-5\n")
    for n, siblings in enumerate(["0-1", "0-1", "2-3", "2-3", "4", "5"]):
        write(cpu / f"cpu{n}" / "topology" / "thread_siblings_list", siblings)
        write(cpu / f"cpu{n}" / "cpufreq" / "scaling_cur_freq", str(3000000 if n < 4 else 2000000))
        write(cpu / f"cpu{n}" / "cpufreq" / "cpuinfo_max_freq", "5000000")
    write(cpu / "cpu0" / "cpufreq" / "scaling_governor", "powersave")
    write(root / "devices" / "cpu_core" / "cpus", "0-3")
    write(root / "devices" / "cpu_atom" / "cpus", "4-5")
    write(root / "class" / "thermal" / "thermal_zone0" / "type", "acpitz")
    write(root / "class" / "thermal" / "thermal_zone0" / "temp", "30000")
    write(root / "class" / "thermal" / "thermal_zone1" / "type", "x86_pkg_temp")
    write(root / "class" / "thermal" / "thermal_zone1" / "temp", "55000")
    cgroup = root / "fs" / "cgroup"
    write(cgroup / "memory.current", str(3 * 2**30))
    write(cgroup / "memory.stat", "anon 1073741824\nfile 5\nbad line here\n")
    write(cgroup / "memory.events", "low 0\noom 0\noom_kill 0\n")
    write(cgroup / "memory.peak", str(4 * 2**30))
    rapl = root / "class" / "powercap" / "intel-rapl:0"
    write(rapl / "energy_uj", "1000000")
    write(rapl / "max_energy_range_uj", "10000000")
    return root


@pytest.fixture
def one_cpu(tmp_path: Path) -> Path:
    """A /sys with CPU 0 only, which every host has, for runs that pin."""
    root = tmp_path / "one"
    write(root / "devices" / "system" / "cpu" / "online", "0")
    write(root / "devices" / "system" / "cpu" / "cpu0" / "topology" / "thread_siblings_list", "0")
    return root


@pytest.fixture
def no_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory for stand-ins of nvidia-smi and the MPS control daemon,
    which the tool looks for there and finds only if a test puts them there."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setattr(bench, "NVIDIA_SMI", str(bin_dir / "nvidia-smi"))
    monkeypatch.setattr(bench, "MPS_CONTROL", str(bin_dir / "nvidia-cuda-mps-control"))
    monkeypatch.setattr(
        bench,
        "MPS",
        {
            "CUDA_MPS_PIPE_DIRECTORY": str(tmp_path / "pipe"),
            "CUDA_MPS_LOG_DIRECTORY": str(tmp_path / "log"),
        },
    )
    monkeypatch.setattr(bench, "MPS_TIMEOUT", 5.0)
    monkeypatch.delenv("BARRACUDA_MEM", raising=False)
    monkeypatch.delenv("BARRACUDA_POWER_PROFILE", raising=False)
    return bin_dir


# --- inputs ------------------------------------------------------------------


def test_the_table_is_the_studys() -> None:
    assert bench.heights(2.0) == [0.25, 0.702]
    assert bench.heights(4.0) == [0.25, 1.0, 2.5, 2.81]
    assert bench.heights(20.0) == [0.25, 1.0, 2.5, 4.5, 7.0]
    assert sum(len(bench.heights(p)) for p in bench.PERIODS) == 49
    assert len(bench.table_rows()) == 15 * 49 * 3 == 2205
    assert bench.STUDY_JOBS == 17640
    assert (bench.spread(8.0), bench.spread(10.0)) == (15, 10)


def test_sample_draws_rows_at_random_within_each_shape() -> None:
    members = bench.sample(6, 132)
    assert members == bench.sample(6, 132) and members != bench.sample(6, 133)
    assert [sum(m.shape == s for m in members) for s in bench.SHAPES] == [6] * 8
    rows = set(bench.table_rows())
    assert all((m.direction, m.period, m.height, m.level) in rows for m in members)
    assert len({m.name for m in members}) == 48 and [m.index for m in members] == list(range(48))
    assert members[0].name.startswith("00-s1-d") and members[6].shape.name == "s2"
    winds = bench.sample(5, 133, bench.WIND_SPEEDS)
    for shape in bench.SHAPES:
        assert {m.wind for m in winds if m.shape == shape} == set(bench.WIND_SPEEDS)
    assert winds[1].name.endswith("-w10")


def test_shapes_shrink_for_tiny_runs_but_keep_the_output_points_inside() -> None:
    assert bench.SHAPES[1].tiny() == bench.Shape("s2", (21, 11), (26, 48))
    assert bench.SHAPES[4].tiny() == bench.Shape("s5", (16, 11), (26, 20))
    assert bench.SHAPES[3].nodes() == 215 * 112 + 201 * 113


@pytest.mark.parametrize("tiny", [False, True])
def test_the_output_points_are_wet_at_low_water_on_every_grid(tmp_path: Path, tiny: bool) -> None:
    # The corpus generator's depths scale with the grid, which put the study-size
    # grids' output points on land: the benchmark's depths are in metres.
    corpus = bench.corpus
    for shape in bench.SHAPES:
        size = shape.tiny() if tiny else shape
        with bench.corpus_grids(size.outer, 250.0, size.inner, tmp_path):
            angle = math.radians(corpus.ANGLE)
            for x, y in corpus.inner_points():
                dx, dy = x - corpus.OUTER_X0, y - corpus.OUTER_Y0
                xg = dx * math.cos(angle) + dy * math.sin(angle)
                yg = -dx * math.sin(angle) + dy * math.cos(angle)
                assert bench.depth(xg, yg) + min(bench.LEVELS) > 0.5, (shape.name, xg, yg)
    assert bench.depth(1.0, 10.0) < 0.0


def test_write_nested_writes_the_outer_and_inner_runs(tmp_path: Path) -> None:
    saved = (
        bench.corpus.OUTER_MX,
        bench.corpus.INNER_ORIGIN,
        bench.corpus.write_case,
        bench.corpus.outer_depth,
    )
    corpus_inner = (bench.corpus.ROOT / "inner" / "INPUT").read_bytes()
    member = bench.Member(3, bench.SHAPES[3], 15.0, 8.0, 2.5, 1.2, wind=10.0)
    bench.write_nested(tmp_path / "job", member, tiny=True, iterations=2)
    assert saved == (
        bench.corpus.OUTER_MX,
        bench.corpus.INNER_ORIGIN,
        bench.corpus.write_case,
        bench.corpus.outer_depth,
    )
    assert (bench.corpus.ROOT / "inner" / "INPUT").read_bytes() == corpus_inner
    outer = (tmp_path / "job" / "outer" / "INPUT").read_text()
    inner = (tmp_path / "job" / "inner" / "INPUT").read_text()
    assert "SET LEVEL 1.200 NAUTICAL" in outer and "SET LEVEL 1.200 NAUTICAL" in inner
    assert f"WIND 10.00 {member.mean_direction:.2f}\nGEN3 WESTH" in outer
    assert f"WIND 10.00 {member.mean_direction:.2f}\nGEN3 WESTH\nBREAKING" in inner
    assert "NUM STOPC npnts=101. STAT mxitst=2\nCOMPUTE" in inner
    assert " 21 11 CIRCLE 36 0.035 1.0 34" in outer and " 26 20 CIRCLE" in inner
    spectra = sorted((tmp_path / "job" / "outer").glob("bnd-*.sp2"))
    assert len(spectra) == 3 and len({p.read_text() for p in spectra}) == 1
    assert bench.wet_fraction(tmp_path / "job" / "inner", 1.2) > 0.9


def test_corpus_grids_refuses_an_inner_grid_that_does_not_fit(tmp_path: Path) -> None:
    with (
        pytest.raises(Failure, match="does not fit"),
        bench.corpus_grids((20, 4), 250.0, (30, 24), tmp_path),
    ):
        pass


def test_edit_input_names_a_missing_text(tmp_path: Path) -> None:
    path = write(tmp_path / "INPUT", "COMPUTE\n")
    with pytest.raises(Failure, match="has no 'STOP'"):
        bench.edit_input(path, [("STOP", "x")])


def test_write_large_keeps_one_problem_at_every_scale(tmp_path: Path) -> None:
    bench.write_large(tmp_path / "s08" / "k2", 8, 2, tiny=True)
    text = (tmp_path / "s08" / "k2" / "INPUT").read_text()
    assert " 5250.0 2750.0 168 88 CIRCLE" in text
    assert " 168 88 31.2500 31.2500 EXCEPTION" in text
    assert "BOUNDSPEC SEGMENT IJ 168 32 168 88 CONSTANT" in text
    assert "NUM STOPC npnts=101. STAT mxitst=2\nCOMPUTE" in text
    bench.write_large(tmp_path / "s01" / "conv", 1, None, tiny=True)
    assert "STOPC" not in (tmp_path / "s01" / "conv" / "INPUT").read_text()
    assert [bench.large_iterations(s) for s in bench.SCALES] == [3, 3, 3, 2, 1]


def test_products_and_wet_fraction(tmp_path: Path) -> None:
    text = "TABLE 'OP' NOHEAD 'OP.tbl' HSIGN\nSPEC 'OP' SPEC2D 'OP.sp2'\nNESTOUT 'inner' 'in.nst'\nTABLEX 'a' 'b'\n"
    assert bench.products(text) == ["OP.tbl", "OP.sp2", "in.nst"]
    write(tmp_path / "INPUT", "READINP BOTTOM 1.0 'b.bot' 3 0 FREE\n")
    write(tmp_path / "b.bot", "-1.0 0.0 1.0 2.0\n")
    assert bench.wet_fraction(tmp_path, 0.5) == 0.75
    write(tmp_path / "INPUT", "COMPUTE\n")
    with pytest.raises(Failure, match="reads no bottom"):
        bench.wet_fraction(tmp_path, 0.0)


@pytest.mark.parametrize(
    ("workload", "count"), [("ensemble", 8), ("wind", 8), ("tune", 8), ("large", 3)]
)
def test_write_workload_writes_every_job_and_the_manifest(
    tmp_path: Path, workload: str, count: int
) -> None:
    directory = bench.write_workload(workload, tmp_path, tiny=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["workload"] == workload and manifest["size"] == "tiny"
    assert len(manifest["jobs"]) == count
    for job in manifest["jobs"]:
        for spec in job["steps"]:
            assert (directory / job["name"] / spec["dir"] / "INPUT").is_file()
            assert "OP.tbl" in spec["products"] or "IP.tbl" in spec["products"]
            assert 0.5 < spec["wet"] <= 1.0
    nodes = [job["nodes"] for job in manifest["jobs"]]
    assert nodes == sorted(nodes, reverse=True)
    if workload == "tune":
        assert all(s["iterations"] == 2 for job in manifest["jobs"] for s in job["steps"])


def test_study_workloads_have_their_sizes() -> None:
    assert len(bench.workload_jobs("ensemble", False)) == 48
    assert len(bench.workload_jobs("wind", False)) == 40
    large = bench.workload_jobs("large", False)
    assert [job["name"] for job in large] == ["s10", "s08", "s04", "s02", "s02-conv", "s01"]
    assert large[0]["nodes"] == 2141 * 1111
    assert [s["dir"] for s in large[0]["steps"]] == ["k0", "k1"]
    assert [s["iterations"] for s in large[4]["steps"]] == [None]
    with pytest.raises(Failure, match="no workload 'other'"):
        bench.workload_jobs("other", False)


def test_revision_names_the_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    assert bench.revision() != ""
    monkeypatch.setattr(bench, "command_output", lambda argv: None)
    assert bench.revision() == "unknown"


# --- the machine --------------------------------------------------------------


def test_cpu_list() -> None:
    assert bench.cpu_list("0-2,5,7-8\n") == [0, 1, 2, 5, 7, 8]
    assert bench.cpu_list(None) == []


def test_topology_orders_the_cpus(sys_root: Path) -> None:
    top = bench.topology(sys_root)
    assert (top.p, top.e) == ([0, 1, 2, 3], [4, 5])
    assert top.order("physical") == [0, 2, 4, 5, 1, 3]
    assert top.order("p-first") == [0, 1, 2, 3, 4, 5]
    assert top.order("e-first") == [4, 5, 0, 2, 1, 3]
    with pytest.raises(Failure, match="no placement 'other'"):
        top.order("other")


def test_topology_without_core_types_treats_every_cpu_alike(tmp_path: Path) -> None:
    write(tmp_path / "devices" / "system" / "cpu" / "online", "0-1")
    assert bench.topology(tmp_path).p == [0, 1]


@needs_linux
def test_machine_records_the_host_and_the_builds(
    sys_root: Path, tmp_path: Path, no_gpu: Path
) -> None:
    program = write(tmp_path / "swan-ref", "binary")
    record = bench.machine({"swan": str(program), "bcuda": str(tmp_path / "none")}, sys_root)
    assert record["cpu"]["p_cpus"] == [0, 1, 2, 3] and record["cpu"]["governor"] == "powersave"
    assert record["cpu"]["max_khz"][4] == "5000000" and record["cpu"]["affinity"]
    assert record["sha256"]["swan"] == bench.sha256(program) and record["sha256"]["bcuda"] is None
    assert record["gpu"] is None and record["tools"]["bcuda"] == [] and not record["exclusive"]
    assert set(record["builds"]) == {"cpu/cpu-release", "cpu/ref-omp", "cuda/release-native"}
    assert record["power"] == {
        "ac": None,
        "batteries": {},
        "profile": None,
        "energy_performance_preference": [],
    }
    json.dumps(record)


def test_power_state_reads_ac_the_batteries_and_the_power_profile(
    sys_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supplies = sys_root / "class" / "power_supply"
    write(supplies / "AC" / "type", "Mains\n")
    write(supplies / "AC" / "online", "1\n")
    write(supplies / "BAT0" / "type", "Battery\n")
    write(supplies / "BAT0" / "status", "Not charging\n")
    write(supplies / "BAT0" / "capacity", "100\n")
    write(supplies / "ucsi-source-psy-USBC000:001" / "type", "USB\n")
    write(supplies / "ucsi-source-psy-USBC000:001" / "online", "0\n")
    cpu = sys_root / "devices" / "system" / "cpu"
    for n in range(6):
        write(cpu / f"cpu{n}" / "cpufreq" / "energy_performance_preference", "balance_performance")
    monkeypatch.setenv("BARRACUDA_POWER_PROFILE", "balanced")
    assert bench.power_state(sys_root) == {
        "ac": True,
        "batteries": {"BAT0": {"status": "Not charging", "capacity": "100"}},
        "profile": "balanced",
        "energy_performance_preference": ["balance_performance"],
    }
    write(supplies / "AC" / "online", "0\n")
    write(cpu / "cpu5" / "cpufreq" / "energy_performance_preference", "power")
    state = bench.power_state(sys_root)
    assert state["ac"] is False
    assert state["energy_performance_preference"] == ["balance_performance", "power"]


def test_csv_field_reads_nvidia_smis_csv_by_name() -> None:
    text = "name, driver_version, power.default_limit [W]\nRTX, 595.112.07, 80.00 W\n"
    assert bench.csv_field(text, "driver_version") == "595.112.07"
    assert bench.csv_field(text, "pstate") is None
    assert bench.csv_field("name\n", "name") is None and bench.csv_field(None, "name") is None


def test_build_settings_read_each_trees_cache(tmp_path: Path) -> None:
    write(
        tmp_path / "build" / "cpu" / "cpu-release" / "CMakeCache.txt",
        "CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_Fortran_FLAGS:STRING=-O2 x\nOTHER:BOOL=ON\n"
        "BARRACUDA_SWAN_OPT:STRING=-O2\n",
    )
    settings = bench.build_settings(tmp_path)
    assert settings["cpu/cpu-release"] == {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_Fortran_FLAGS": "-O2 x",
        "BARRACUDA_SWAN_OPT": "-O2",
    }
    assert settings["cpu/ref-omp"] == {}


def test_command_output_of_a_failing_or_missing_command() -> None:
    assert bench.command_output(["false"]) is None
    assert bench.command_output(["/no/such/command"]) is None
    assert bench.command_output(["echo", "x"]) == "x"


# --- configurations ------------------------------------------------------------


def test_parse_config_checks_each_pool() -> None:
    config = bench.parse_config(
        {"name": "x", "pools": [{"program": "swan-mpi", "ranks": 4}], "mps": True}
    )
    assert config == Config("x", (Pool("swan-mpi", ranks=4),), mps=True)
    assert config.mpi() and not config.parity() and not config.uses_gpu()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"pools": [{"program": "other"}]}, "no program 'other'"),
        ({"pools": [{"program": "swan", "ranks": 2}]}, "swan runs one process, not 2"),
        ({"pools": [{"program": "bcuda-cpu", "threads": 2}]}, "bcuda-cpu has no OpenMP threads"),
        ({"pools": [{"program": "swan", "bind": "socket"}]}, "no binding 'socket'"),
        ({}, "no pools, and not the best of a family"),
    ]
    for data, message in cases:
        with pytest.raises(Failure, match=message):
            bench.parse_config({"name": "x", **data})
    assert bench.parse_config({"name": "y", "best_of": "gpu", "rank": 2}).rank == 2


def test_config_runs_the_jobs_its_patterns_name_and_counts_its_cpus() -> None:
    config = Config("x", (Pool("swan", 2), Pool("swan-omp", 3, threads=4)), jobs=("s0[12]*",))
    assert config.runs({"name": "s01"}) and not config.runs({"name": "s04"})
    assert config.cpus() == 14 and config.parity() is False
    hybrid = Config("y", (Pool("bcuda-cuda", 16), Pool("bcuda-cpu", 4)))
    assert (
        hybrid.runs({"name": "any"})
        and hybrid.uses_gpu()
        and hybrid.parity()
        and hybrid.cpus() == 4
    )


def plan_file(tmp_path: Path, data: dict[str, Any]) -> Path:
    return write(tmp_path / "plan.json", json.dumps(data))


SWAN_CONFIG = {"name": "swan", "pools": [{"program": "swan"}]}


def test_load_plan_checks_the_plan(tmp_path: Path) -> None:
    plan = bench.load_plan(
        plan_file(tmp_path, {"workload": "large", "unit": "job", "configs": [SWAN_CONFIG]})
    )
    assert (plan.workload, plan.size, plan.reps, plan.unit, plan.baseline) == (
        "large",
        "study",
        3,
        "job",
        ["swan"],
    )
    assert len(plan.digest) == 64
    cases: list[tuple[dict[str, Any], str]] = [
        ({"configs": [SWAN_CONFIG, SWAN_CONFIG]}, "a configuration name repeats"),
        ({"unit": "batch", "configs": [SWAN_CONFIG]}, "unit is workload or job"),
        ({"size": "huge", "configs": [SWAN_CONFIG]}, "size is study or tiny"),
        (
            {"configs": [{"name": "gpu", "pools": [{"program": "bcuda-cuda"}]}, SWAN_CONFIG]},
            "must be the baseline, swan",
        ),
        (
            {
                "baseline": ["gpu"],
                "configs": [{"name": "gpu", "pools": [{"program": "bcuda-cuda"}]}],
            },
            "must be a configuration of the swan program",
        ),
    ]
    for data, message in cases:
        with pytest.raises(Failure, match=message):
            bench.load_plan(plan_file(tmp_path, {"workload": "x", **data}))


def test_every_plan_in_the_data_directory_loads() -> None:
    plans = [
        p for p in sorted((REPO / "tools" / "bench").glob("*.json")) if p.name != "prices.json"
    ]
    assert len(plans) >= 6
    for path in plans:
        plan = bench.load_plan(path)
        assert plan.workload in ("ensemble", "wind", "large", "tune"), path
        assert all(
            config.family or config.best_of or config.name in plan.baseline
            for config in plan.configs
        ), path


def measurement_record(
    name: str, rep: int, makespan: float, pools: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    config = {
        "name": name,
        "pools": pools,
        "mps": False,
        "family": extra.pop("family", ""),
        "jobs": [],
        "note": "",
    }
    record = {
        "type": "measurement",
        "id": f"run/{name}/r{rep}",
        "run": "run",
        "workload": "ensemble",
        "size": "study",
        "manifest": "m" * 64,
        "unit": "workload",
        "config": config,
        "rep": rep,
        "makespan_s": makespan,
        "jobs": ["a", "b"],
        "failed": 0,
        "parity_failures": [],
        "jobs_per_hour": round(2 / makespan * 3600, 2),
        "tail_free_jobs_per_hour": round(2 / makespan * 3600 * 1.1, 2),
        "exclusive": True,
        "cooldown": {"waited_s": 0.0, "passed": True},
        "before": {"gpu_processes": None},
        "leftover_processes": 0,
        "host": {"anon_bytes": {"max": 2**31}, "gpu": None, "oom_kills": 0},
    }
    return {**record, **extra}


def test_resolve_takes_the_best_of_each_family(tmp_path: Path) -> None:
    template = plan_file(
        tmp_path,
        {
            "workload": "ensemble",
            "configs": [
                SWAN_CONFIG,
                {"name": "omp-best", "best_of": "omp", "jobs": ["a"]},
                {"name": "omp-second", "best_of": "omp", "rank": 2},
            ],
        },
    )
    omp = [{"program": "swan-omp", "workers": 5, "threads": 4}]
    small = [{"program": "swan-omp", "workers": 2, "threads": 2}]
    records = [
        measurement_record("omp-5x4", 1, 100.0, omp, family="omp"),
        measurement_record("omp-5x4", 2, 100.0, omp, family="omp"),
        # Within 1% of the best and on fewer CPUs, so it wins.
        measurement_record("omp-2x2", 1, 100.8, small, family="omp"),
        measurement_record("omp-broken", 1, 10.0, small, family="omp", failed=1),
        measurement_record("omp-differs", 1, 10.0, small, family="omp", parity_failures=["a"]),
        # A single run's record, in a plan of batches, never wins.
        measurement_record("omp-big", 1, 1.0, small, family="omp", unit="job", run_s=1.0),
        measurement_record("mpi", 1, 10.0, small, family="mpi"),
    ]
    plan = bench.resolve(bench.load_plan(template), [("stage 1", records)])
    best, second = plan.configs[1], plan.configs[2]
    assert best.pools == (Pool("swan-omp", 2, threads=2),) and best.jobs == ("a",)
    assert best.selected == "omp-2x2 (71.43, stage 1)" and best.family == "omp"
    assert second.pools == (Pool("swan-omp", 5, threads=4),)
    write(
        template,
        json.dumps(
            {"workload": "ensemble", "configs": [SWAN_CONFIG, {"name": "g", "best_of": "gpu"}]}
        ),
    )
    with pytest.raises(Failure, match="no valid measurement of family gpu"):
        bench.resolve(bench.load_plan(template), [("stage 1", records)])


def test_resolve_ranks_a_family_within_the_first_records_that_measured_it(
    tmp_path: Path,
) -> None:
    entries = [{"name": f"{f}-best", "best_of": f} for f in ("omp", "gpu")]
    template = plan_file(tmp_path, {"workload": "ensemble", "configs": [SWAN_CONFIG, *entries]})
    omp = [{"program": "swan-omp", "workers": 5, "threads": 4}]
    gpu = [{"program": "bcuda-cuda", "workers": 16}]
    screening = [
        measurement_record("omp-fast-proxy", 1, 10.0, omp, family="omp"),
        measurement_record("gpu-16", 1, 10.0, gpu, family="gpu"),
    ]
    finalists = [measurement_record("omp-1", 1, 100.0, [{**omp[0], "workers": 2}], family="omp")]
    sources = [("finalists", finalists), ("screening", screening)]
    plan = bench.resolve(bench.load_plan(template), sources)
    # The finalists measured omp, so its proxy score never competes; gpu was not extended.
    assert plan.configs[1].selected == "omp-1 (72.00, finalists)"
    assert plan.configs[2].selected == "gpu-16 (720.00, screening)"


def test_resolve_ranks_single_runs_by_time(tmp_path: Path) -> None:
    def template(rank: int) -> Plan:
        configs = [SWAN_CONFIG, {"name": "m", "best_of": "mpi", "rank": rank}]
        return bench.load_plan(
            plan_file(tmp_path, {"workload": "large", "unit": "job", "configs": configs})
        )

    records = [
        # Scored by the run with iterations, not the pair's makespan.
        measurement_record(
            "mpi-4",
            1,
            30.0,
            [{"program": "swan-mpi", "ranks": 4}],
            family="mpi",
            unit="job",
            run_s=25.0,
        ),
        measurement_record(
            "mpi-8",
            1,
            40.0,
            [{"program": "swan-mpi", "ranks": 8}],
            family="mpi",
            unit="job",
            run_s=20.0,
        ),
        measurement_record(
            "mpi-12",
            1,
            10.0,
            [{"program": "swan-mpi", "ranks": 12}],
            family="mpi",
            unit="job",
            run_s=5.0,
            size="tiny",
        ),
    ]
    assert bench.resolve(template(1), [("r", records)]).configs[1].pools == (
        Pool("swan-mpi", ranks=8),
    )
    with pytest.raises(Failure, match="family mpi has 2 candidates"):
        bench.resolve(template(3), [("r", records)])


def test_placements_pin_pools_in_turn(sys_root: Path) -> None:
    top = bench.topology(sys_root)
    config = Config(
        "x", (Pool("bcuda-cuda", 2), Pool("swan-omp", 2, threads=2, placement="physical"))
    )
    assert bench.placements(config, top) == [None, [[0, 2], [4, 5]]]
    two = Config(
        "y",
        (
            Pool("swan", 2, placement="e-first"),
            Pool("swan-mpi", 1, ranks=3, placement="physical", bind="hwthread"),
        ),
    )
    assert bench.placements(two, top) == [[[4], [5]], [[0, 2, 1]]]
    with pytest.raises(Failure, match="no placement 'other'"):
        bench.placements(Config("z", (Pool("swan"), Pool("swan", placement="other"))), top)
    with pytest.raises(Failure, match="7 CPUs for swan, 6 left"):
        bench.placements(Config("w", (Pool("swan", 7, placement="physical"),)), top)
    with pytest.raises(Failure, match="binding to cores needs one CPU a core"):
        bench.placements(
            Config("v", (Pool("swan-mpi", 1, ranks=6, placement="physical", bind="core"),)), top
        )


def test_command_lines(tmp_path: Path, sys_root: Path) -> None:
    top = bench.topology(sys_root)
    programs = bench.default_programs(tmp_path)
    assert programs["swan"] == str(tmp_path / "build" / "cpu" / "cpu-release" / "bin" / "swan-ref")
    argv, env = bench.command(Pool("swan"), programs, [3], False, top)
    assert argv == ["taskset", "-c", "3", programs["swan"]] and env == {"OMP_NUM_THREADS": "1"}
    argv, env = bench.command(Pool("swan-omp", threads=4, bind="close"), programs, None, False, top)
    assert argv == [programs["swan-omp"]]
    assert env == {"OMP_NUM_THREADS": "4", "OMP_PROC_BIND": "close", "OMP_PLACES": "threads"}
    # Each MPI process pins itself to its rank's CPUs: a core's threads, or one.
    mpirun = [
        "mpirun", "-np", "4", "--mca", "pml", "ob1", "--mca", "btl", "self,vader",
        "--use-hwthread-cpus", "--bind-to", "none",
    ]  # fmt: skip
    argv, env = bench.command(
        Pool("swan-mpi", ranks=4, bind="core"), programs, [0, 2, 4, 5], False, top
    )
    pin = ["-x", "BENCH_RANK_CPUS", "/bin/sh", "-c", bench.PIN_RANK, "sh"]
    assert argv == [*mpirun, *pin, programs["swan-mpi"]]
    assert env["BENCH_RANK_CPUS"] == "0,1 2,3 4 5"
    argv, env = bench.command(
        Pool("swan-mpi-omp", ranks=2, threads=2, bind="hwthread"),
        programs,
        [0, 1, 4, 5],
        False,
        top,
    )
    assert env == {"OMP_NUM_THREADS": "2", "BENCH_RANK_CPUS": "0,1 4,5"}
    argv, _ = bench.command(Pool("swan-mpi", ranks=4), programs, [0, 2, 4, 5], False, top)
    assert argv == ["taskset", "-c", "0,2,4,5", *mpirun, programs["swan-mpi"]]
    argv, _ = bench.command(Pool("swan-mpi"), programs, None, False, top, ["probe"])
    assert argv[-3:] == ["--bind-to", "none", "probe"]
    argv, env = bench.command(Pool("bcuda-cuda"), programs, None, True, top)
    assert argv == [programs["bcuda"], "--backend", "cuda"] and env["CUDA_MPS_PIPE_DIRECTORY"]
    argv, env = bench.command(Pool("bcuda-cpu"), programs, [1], True, top, ["probe"])
    assert argv == ["taskset", "-c", "1", "probe"] and "CUDA_MPS_PIPE_DIRECTORY" not in env


@needs_linux
def test_preflight_names_a_missing_program(tmp_path: Path, no_gpu: Path) -> None:
    programs = {
        "swan": str(stand_in(tmp_path / "swan", "#!/bin/sh\n")),
        "bcuda": str(tmp_path / "none"),
    }
    bench.preflight(Config("ok", (Pool("swan", placement="physical"),)), programs)
    with pytest.raises(Failure, match="none is not an executable program"):
        bench.preflight(Config("gpu", (Pool("bcuda-cuda"),)), programs)
    with pytest.raises(Failure, match="nvidia-cuda-mps-control is not an executable program"):
        bench.preflight(Config("mps", (Pool("swan"),), mps=True), programs)


# --- the host's state ----------------------------------------------------------------

GPU_LOG = """\
2026/12/03 05:00:00.000, 1200, 61, 2100, 8001, 55.5, 0x0000000000000000, P2, 80.00, 80.00
2026/12/03 05:00:01.000, 3400, 70, 1900, 8001, 79.9, 0x0000000000000004, P2, 95.00, 80.00
2026/12/03 05:00:02.000, 3300, 72, 1500, 8001, 79.0, 0x0000000000000020, P2, 80.00, 80.00
not a sample
2026/12/03 05:00:03.000, [N/A], 72, 1500, 8001, 60.0, [N/A], P2, [N/A], 80.00
"""


def test_gpu_summary_reads_each_field_where_it_is_given() -> None:
    assert bench.gpu_summary(GPU_LOG, 3.0, 1.0) == {
        "samples": 4,
        "power_limit_w": [80.0, 95.0],
        "default_limit_w": 80.0,
        "memory_mib_max": 3400.0,
        "temp_c_max": 72.0,
        "temp_c_mean": 68.8,
        "sm_mhz_mean": 1750,
        "power_w_mean": 68.6,
        "energy_j": 214.4,
        "covered_s": 3.0,
        "power_capped": 0.333,
        "heat_slowed": 0.333,
        "hw_slowdown": 0.0,
    }
    # Samples covering too little of the measurement give no energy.
    short = bench.gpu_summary(GPU_LOG, 30.0, 1.0)
    assert short is not None and short["energy_j"] is None
    assert bench.gpu_summary("", 1.0, 1.0) is None


def test_cpu_temperature(sys_root: Path, tmp_path: Path) -> None:
    assert bench.cpu_temperature(sys_root) == 55.0
    assert bench.cpu_temperature(tmp_path) is None


def test_gpu_temperature_and_processes(no_gpu: Path) -> None:
    assert bench.gpu_temperature() is None and bench.gpu_processes() is None
    stand_in(
        no_gpu / "nvidia-smi",
        '#!/bin/sh\ncase "$*" in *--id=1) echo 51 ;; --query-gpu*) echo 48 ;; '
        '*) echo "12, 300 MiB, x" ;; esac\n',
    )
    assert bench.gpu_temperature() == 48.0 and bench.gpu_processes() == "12, 300 MiB, x"
    assert bench.gpu_temperature("1") == 51.0
    stand_in(no_gpu / "nvidia-smi", "#!/bin/sh\n")
    assert bench.gpu_processes() == ""


def test_sampler_records_memory_clocks_and_energy(
    sys_root: Path, tmp_path: Path, no_gpu: Path
) -> None:
    sampler = bench.Sampler(tmp_path / "gpu.csv", interval=0.05, sys_root=sys_root)
    with sampler:
        time.sleep(0.2)
        # The counter wrapped, and a process met the memory cap.
        write(sys_root / "class" / "powercap" / "intel-rapl:0" / "energy_uj", "500000")
        write(sys_root / "fs" / "cgroup" / "memory.events", "oom_kill 2\n")
    result = sampler.summary()
    assert result["samples"] >= 3
    assert result["memory_bytes"] == {"mean": 3 * 2**30, "max": 3 * 2**30}
    assert result["anon_bytes"]["max"] == 2**30
    assert result["container_peak_since_start_bytes"] == 4 * 2**30
    assert result["p_core_mhz"]["mean"] == 3000 and result["e_core_mhz"]["mean"] == 2000
    assert result["cpu_package_c"]["max"] == 55.0
    assert (
        result["cpu_package_joules"] == 9.5 and result["oom_kills"] == 2 and result["gpu"] is None
    )


@needs_linux
def test_sampler_runs_nvidia_smi_beside_it(sys_root: Path, tmp_path: Path, no_gpu: Path) -> None:
    stand_in(no_gpu / "nvidia-smi", f"#!/bin/sh\ncat <<'EOF'\n{GPU_LOG}EOF\nexec sleep 30\n")
    (sys_root / "class" / "powercap" / "intel-rapl:0" / "energy_uj").unlink()
    with bench.Sampler(tmp_path / "gpu.csv", interval=0.05, sys_root=sys_root) as sampler:
        time.sleep(0.3)
    result = sampler.summary()
    assert result["gpu"]["memory_mib_max"] == 3400.0 and result["cpu_package_joules"] is None


def test_cool_down_waits_for_stable_readings(
    sys_root: Path, no_gpu: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert bench.cool_down({}, sys_root)["passed"]
    result = bench.cool_down({"max_wait": 5.0, "cpu_c": 60.0}, sys_root, poll=0.01)
    assert result["passed"] and result["cpu_c"] == 55.0 and result["waited_s"] < 1.0
    hot = bench.cool_down({"max_wait": 0.2, "cpu_c": 50.0}, sys_root, poll=0.05)
    assert not hot["passed"] and 0.2 <= hot["waited_s"] < 2.0
    # The GPU's limit cannot be checked without nvidia-smi, so it never passes.
    assert not bench.cool_down({"max_wait": 0.1, "gpu_c": 90.0}, sys_root, poll=0.05)["passed"]
    # A GPU other than the first, where one is named.
    read: list[str | None] = []

    def temperature(gpu_id: str | None) -> float:
        read.append(gpu_id)
        return 40.0

    monkeypatch.setattr(bench, "gpu_temperature", temperature)
    limits = {"max_wait": 1.0, "gpu_c": 50.0}
    assert bench.cool_down(limits, sys_root, poll=0.01, gpu_id="1")["passed"]
    assert set(read) == {"1"}


# --- running jobs -------------------------------------------------------------------


# A stand-in for SWAN: PRINT with the start time and its iterations, norm_end,
# and the products of an outer, inner or single run, from the step's name.
SWAN = """\
#!/bin/sh
[ "${1:-}" = --version ] && { echo "stand-in"; exit 0; }
step=$(basename "$PWD")
[ "${FAIL:-}" = "$step" ] && exit 4
echo "SWAN is preparing computation"
printf '1\\n\\n                    Execution started at %s         \\n' "$(date +%Y%m%d.%H%M%S)" > PRINT
i=1
while [ "$i" -le "${ITERATIONS:-3}" ]; do echo " iteration    $i; sweep 1" >> PRINT; i=$((i + 1)); done
[ "${ABNORMAL:-}" = "$step" ] || echo "  Normal end of run" > norm_end
case "$step" in
  outer) echo nest > inner.nst; echo " 0.1000E+01   0.2${SHIFT:-5}00E+01" > OP.tbl ;;
  inner) cat inner.nst > IP.tbl ;;
  *) echo " 0.1000E+01" > OP.tbl ;;
esac
"""


@needs_linux
def test_descendants_and_kill_tree_reach_grandchildren(tmp_path: Path) -> None:
    process = subprocess.Popen(
        ["/bin/sh", "-c", "sleep 30 & sleep 30 & wait"], start_new_session=True
    )
    deadline = time.monotonic() + 5
    while len(bench.descendants(process.pid)) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    children = bench.descendants(process.pid)
    assert len(children) == 2
    bench.kill_tree(process.pid)
    process.wait(timeout=5)
    time.sleep(0.1)
    assert not any(
        Path(f"/proc/{pid}/stat").is_file() and "Z" not in (bench.read(f"/proc/{pid}/stat") or "Z")
        for pid in children
    )
    bench.kill_tree(process.pid)


def test_run_step_records_the_status_time_and_memory(tmp_path: Path) -> None:
    program = stand_in(tmp_path / "swan", SWAN)
    step = bench.run_step([str(program)], {"ITERATIONS": "7"}, tmp_path, 60)
    assert (
        step["status"] == 0
        and step["seconds"] > 0
        and step["maxrss_kib"] > 0
        and not step["timed_out"]
    )
    assert "iteration    7; sweep 1" in (tmp_path / "PRINT").read_text()


@pytest.mark.skipif(shutil.which("setsid") is None, reason="requires setsid")
def test_run_step_kills_a_run_and_its_children_past_its_timeout(tmp_path: Path) -> None:
    program = stand_in(tmp_path / "slow", "#!/bin/sh\nsetsid sleep 30 &\necho $! > child\nwait\n")
    step = bench.run_step([str(program)], {}, tmp_path, 0.3)
    assert step["timed_out"] and step["status"] == -9 and step["seconds"] < 10


def test_check_step_names_every_way_a_step_fails(tmp_path: Path) -> None:
    ok = {"timed_out": False, "status": 0}
    spec = {"products": ["OP.tbl", "empty"], "iterations": 3}
    assert bench.check_step(tmp_path, spec, {"timed_out": True, "status": -9}) == [
        "timed out", "exit status -9", "no norm_end", "no OP.tbl", "no empty", "None iterations, not 3",
    ]  # fmt: skip
    # Every process's print file counts.
    write(tmp_path / "PRINT-001", " iteration    2; sweep 1\n")
    write(tmp_path / "PRINT-002", " ** Error : x\n")
    write(tmp_path / "norm_end", "x")
    write(tmp_path / "OP.tbl", "1\n")
    write(tmp_path / "empty", "")
    assert bench.check_step(tmp_path, spec, ok) == [
        "PRINT-002 says '** Error'",
        "no empty",
        "2 iterations, not 3",
    ]
    (tmp_path / "PRINT-002").unlink()
    write(tmp_path / "PRINT", "fine\n")
    assert bench.check_step(tmp_path, {"iterations": None}, ok) == ["no iterations"]
    assert bench.check_step(tmp_path, {"iterations": 0}, ok) == []


def nested_job(directory: Path, name: str | None = None) -> dict[str, Any]:
    for step in ("outer", "inner"):
        write(directory / step / "INPUT", "COMPUTE\n")
    return {
        "name": name or directory.name,
        "nodes": 1,
        "steps": [
            {"dir": "outer", "iterations": None, "products": ["OP.tbl", "inner.nst"]},
            {
                "dir": "inner",
                "iterations": None,
                "products": ["IP.tbl"],
                "uses": {"inner.nst": "outer"},
            },
        ],
    }


def test_run_job_links_the_nest_file_and_checks_after_the_clock(tmp_path: Path) -> None:
    program = stand_in(tmp_path / "swan", SWAN)
    task = Task(nested_job(tmp_path / "job"), tmp_path / "job")
    bench.run_job(task, [str(program)], {}, 60)
    assert "ok" not in task.record and [s["dir"] for s in task.record["steps"]] == [
        "outer",
        "inner",
    ]
    assert (tmp_path / "job" / "inner" / "inner.nst").is_symlink()
    assert (tmp_path / "job" / "inner" / "IP.tbl").read_text() == "nest\n"
    bench.check_job(task)
    assert task.record["ok"] and task.record["steps"][1]["iterations"] == 3
    # A step that ends abnormally fails the job; one that exits with an error ends it.
    abnormal = Task(nested_job(tmp_path / "abnormal"), tmp_path / "abnormal")
    bench.run_job(abnormal, [str(program)], {"ABNORMAL": "outer"}, 60)
    bench.check_job(abnormal)
    assert not abnormal.record["ok"] and abnormal.record["steps"][0]["problems"] == ["no norm_end"]
    failing = Task(nested_job(tmp_path / "failing"), tmp_path / "failing")
    bench.run_job(failing, [str(program)], {"FAIL": "outer"}, 60)
    bench.check_job(failing)
    assert len(failing.record["steps"]) == 1 and not failing.record["ok"]


def test_check_job_tells_a_converged_run_from_one_at_the_limit(tmp_path: Path) -> None:
    task = Task(nested_job(tmp_path / "job"), tmp_path / "job")
    line = " accuracy OK in  {} % of wet grid points ( 99.50 % required)\n"
    for step, reached in (("outer", "100.00"), ("inner", "97.20")):
        write(
            tmp_path / "job" / step / "PRINT", f" iteration    50; sweep 4\n{line.format(reached)}"
        )
    task.record["steps"] = [{"dir": d, "timed_out": False, "status": 0} for d in ("outer", "inner")]
    bench.check_job(task)
    outer, inner = task.record["steps"]
    assert (outer["accuracy"], outer["converged"]) == ([100.0, 99.5], True)
    assert (inner["accuracy"], inner["converged"]) == ([97.2, 99.5], False)
    assert bench.accuracy(tmp_path) is None


def test_run_pools_shares_one_queue_and_raises_a_workers_error(
    tmp_path: Path, sys_root: Path
) -> None:
    program = stand_in(tmp_path / "swan", SWAN)
    top = bench.topology(sys_root)
    tasks = [Task(nested_job(tmp_path / f"job{n}"), tmp_path / f"job{n}") for n in range(5)]
    config = Config("mixed", (Pool("swan", 2), Pool("bcuda-cpu", 1)))
    programs = {"swan": str(program), "bcuda": str(program)}
    bench.run_pools(tasks, config, [None, None], programs, 60, top)
    assert all(len(task.record["steps"]) == 2 for task in tasks)
    assert {(task.record["pool"], task.record["worker"]) for task in tasks} <= {
        (0, 0),
        (0, 1),
        (1, 0),
    }
    broken = [Task(nested_job(tmp_path / "b"), tmp_path / "b")]
    with pytest.raises(Failure, match="a worker failed"):
        bench.run_pools(
            broken, Config("x", (Pool("swan"),)), [None], {"swan": str(tmp_path / "none")}, 60, top
        )


def test_tail_free_rate_takes_every_completed_job() -> None:
    def task(pool: int, seconds: float, ok: bool = True) -> Task:
        return Task({}, Path(), record={"pool": pool, "seconds": seconds, "ok": ok})

    # One worker running a 100 s and a 1 s job again and again: 2 jobs in 101 s.
    assert bench.tail_free_rate([task(0, 100), task(0, 1)], Config("x", (Pool("swan"),))) == round(
        2 / 101 * 3600, 2
    )
    config = Config("x", (Pool("swan", 2), Pool("bcuda-cuda", 1)))
    tasks = [task(0, 10), task(0, 30), task(1, 5), task(0, 99, ok=False)]
    assert bench.tail_free_rate(tasks, config) == round((2 / 20 + 1 / 5) * 3600, 2)
    assert bench.tail_free_rate(tasks[:2], config) is None


def test_mps_daemon_starts_and_stops_the_control_daemon(tmp_path: Path, no_gpu: Path) -> None:
    log = tmp_path / "mps.log"
    # The daemon logs each client process's connections apart.
    stand_in(
        no_gpu / "nvidia-cuda-mps-control",
        f'#!/bin/sh\necho "$@ $(cat)" >> {log}\n'
        '[ "$1" = -d ] && printf "[x] NEW CLIENT 7 from user 1\\n[x] NEW CLIENT 7 from user 1\\n'
        '[x] New client 9 from user 1\\n" > "$CUDA_MPS_LOG_DIRECTORY/control.log"\n',
    )
    with bench.mps_daemon(False):
        pass
    assert not log.exists()
    with bench.mps_daemon(True):
        assert log.read_text() == "-d \n" and bench.mps_clients() == {7, 9}
    assert log.read_text().splitlines()[1] == " quit"


# --- outputs ----------------------------------------------------------------------

PRINT = "1\n\n   Execution started at 20261203.050000   \n iteration    1; sweep 1\n iteration    4; sweep 1\n"


def run_dir(directory: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        write(directory / name, text)
    return directory


def test_normalised_masks_only_the_start_time() -> None:
    assert (
        bench.normalised("PRINT", PRINT.encode())
        == PRINT.replace("20261203.050000", "YYYYMMDD.HHMMSS").encode()
    )
    changed = PRINT.replace("sweep 1\n iteration    4", "sweep 2\n iteration    4")
    assert bench.normalised("PRINT", changed.encode()) != bench.normalised("PRINT", PRINT.encode())
    assert bench.normalised("PRINT", PRINT.encode()[:-1]) != bench.normalised(
        "PRINT", PRINT.encode()
    )
    assert (
        bench.normalised("OP.tbl", b"Execution started at 20261203.050000")
        == b"Execution started at 20261203.050000"
    )


def test_outputs_read_an_mpi_runs_first_process_as_the_serial_runs(tmp_path: Path) -> None:
    directory = run_dir(
        tmp_path / "run",
        {
            "PRINT-001": "a",
            "PRINT-002": "b",
            "Errfile-001": "c",
            "OP.tbl": "d",
            ".stdout": "e",
            ".stderr": "",
        },
    )
    (directory / "inner.nst").symlink_to(directory / "OP.tbl")
    files, ranks = bench.outputs(directory, mpi=True)
    assert sorted(files) == [".stderr", ".stdout", "Errfile", "OP.tbl", "PRINT"] and ranks == [
        "PRINT-002"
    ]
    files, ranks = bench.outputs(directory)
    assert "PRINT-002" in files and ranks == []
    assert bench.iterations(directory) == 0
    write(directory / "PRINT-001", PRINT)
    assert bench.iterations(directory) == 4


def test_digests_agree_where_only_the_start_time_differs(tmp_path: Path) -> None:
    a = run_dir(tmp_path / "a", {"PRINT": PRINT, "OP.tbl": "1.0\n"})
    b = run_dir(tmp_path / "b", {"PRINT": PRINT.replace("050000", "060000"), "OP.tbl": "1.0\n"})
    assert bench.digests(a) == bench.digests(b)
    write(b / ".stderr", "warning\n")
    assert bench.digests(a) != bench.digests(b)


def test_category() -> None:
    assert [bench.category(n, ["INPUT"], ["OP.tbl"]) for n in ("OP.tbl", "INPUT", "PRINT", ".stdout", "swaninit", "x")] == [
        "output", "input", "log", "stream", "config", "other",
    ]  # fmt: skip


SPECTRA = """\
SWAN   1                                Swan standard spectral file, version
$   Data produced by SWAN version 41.51AB
LOCATIONS                               locations in x-y-space
     3                                  number of locations
     0.0 0.0
     1.0 0.0
     2.0 0.0
AFREQ                                   absolute frequencies in Hz
     2                                  number of frequencies
    0.1000
    0.2000
NDIR                                    spectral nautical directions in degr
     2                                  number of directions
    0.0000
   90.0000
QUANT
     1                                  number of quantities in table
VaDens                                  variance densities in m2/Hz/degr
m2/Hz/degr                              unit
   -0.9900E+02                          exception value
FACTOR
    0.10000000E-03
     1     2
     3     4
ZERO
NODATA
"""


def test_spectra_decode_each_location() -> None:
    decoded = bench.spectra(SPECTRA.encode())
    assert decoded is not None
    head, blocks = decoded
    assert head[:2] == ["SWAN", "1"] and "NDIR" in head and head[-2:] == ["exception", "value"]
    assert blocks == [
        [pytest.approx(1e-4), pytest.approx(2e-4), pytest.approx(3e-4), pytest.approx(4e-4)],
        "ZERO",
        "NODATA",
    ]
    cut = SPECTRA.replace("     3     4\nZERO\nNODATA\n", "     3\n")
    assert bench.spectra(cut.encode()) == (head, ["TRUNCATED"])
    broken = SPECTRA.replace("     3     4\n", "")
    assert bench.spectra(broken.encode()) == (head, ["TRUNCATED"])
    assert bench.spectra(b"1.0 2.0\n") is None
    assert bench.table(b" 0.1E+01  -0.9E+01\n") == [[1.0, -9.0]] and bench.table(b"a b\n") is None


def test_differences_by_kind_of_file() -> None:
    other = SPECTRA.replace("0.10000000E-03", "0.10000001E-03").replace("ZERO", "NODATA", 1)
    detail = bench.differences("OP.sp2", SPECTRA.encode(), other.encode())
    assert (
        detail["kind"] == "spectra"
        and detail["values_differ"] == 4
        and detail["zero_or_nodata_differ"] == 1
    )
    assert detail["max_rel"] == pytest.approx(1e-7, rel=1e-3) and not bench.numerically_equal(
        detail
    )
    assert not detail["header_differs"]
    moved = bench.differences(
        "OP.sp2", SPECTRA.encode(), SPECTRA.replace("1.0 0.0", "1.5 0.0").encode()
    )
    assert moved["header_differs"] and not bench.numerically_equal(moved)
    trailing = bench.differences("OP.tbl", b" 0.1E+01  0.2E+01  \n", b" 0.1E+01  0.2E+01\n")
    assert trailing["kind"] == "table" and bench.numerically_equal(trailing)
    narrower = bench.differences("OP.tbl", b"1 2 3\n", b"1 2\n")
    assert narrower["ragged"] == 1 and not bench.numerically_equal(narrower)
    # Cartesian directions are not nautical ones, whatever the numbers.
    turned = bench.differences("OP.sp2", SPECTRA.encode(), SPECTRA.replace("NDIR", "CDIR").encode())
    assert turned["header_differs"] and not bench.numerically_equal(turned)
    # Truncated spectra never agree, however they were cut.
    one = SPECTRA.replace("     3     4\nZERO\nNODATA\n", "     3\n")
    two = SPECTRA.replace("     3     4\nZERO\nNODATA\n", "     4\n")
    assert not bench.numerically_equal(bench.differences("OP.sp2", one.encode(), two.encode()))
    table = bench.differences("OP.tbl", b" 1.0 -9.0\n 2.0 3.0\n", b" 1.0 0.5\n 2.5 3.0\n")
    assert table["columns"] == {
        0: {"differ": 1, "max_abs": 0.5, "exceptions": 0},
        1: {"differ": 0, "max_abs": 0.0, "exceptions": 1},
    }
    text = bench.differences("PRINT", b"a 1\nb 2.0\n", b"a 1\nb 2.5\nc\n")
    assert text == {
        "kind": "text",
        "first_line": 2,
        "lines": [2, 3],
        "numbers": [2, 2],
        "numbers_differ": 1,
        "max_rel": 0.2,
    }
    assert not bench.numerically_equal(text)


def test_compare_runs_gives_strict_output_and_number_verdicts(tmp_path: Path) -> None:
    a = run_dir(
        tmp_path / "a",
        {
            "PRINT": PRINT,
            "OP.tbl": " 1.0  2.0  \n",
            ".stdout": "x\n",
            "swaninit": "4\n",
            "norm_end": "e",
        },
    )
    mpi = run_dir(
        tmp_path / "mpi",
        {
            "PRINT-001": PRINT,
            "PRINT-002": "",
            "OP.tbl": " 1.0  2.0\n",
            ".stdout": "x\n",
            "swaninit": "4\n100\n",
            "norm_end": "e",
        },
    )
    result = bench.compare_runs(a, mpi, mpi=True, made=["OP.tbl"])
    assert (result["strict"], result["outputs"], result["numbers"]) == (False, False, True)
    assert (
        set(result["differ"]) == {"OP.tbl", "swaninit"}
        and result["differ"]["swaninit"]["category"] == "config"
    )
    assert result["rank_files"] == ["PRINT-002"] and result["iterations"] == [4, 4]
    changed = run_dir(
        tmp_path / "c",
        {
            "PRINT": PRINT,
            "OP.tbl": " 1.0  2.5  \n",
            ".stdout": "x\n",
            "swaninit": "4\n",
            "norm_end": "e",
        },
    )
    result = bench.compare_runs(a, changed)
    assert (result["strict"], result["outputs"], result["numbers"]) == (False, False, False)
    missing = run_dir(
        tmp_path / "d",
        {"PRINT": PRINT, ".stdout": "x\n", "swaninit": "4\n", "norm_end": "e", "new": ""},
    )
    result = bench.compare_runs(a, missing)
    assert (
        result["only_baseline"] == ["OP.tbl"]
        and result["only_other"] == ["new"]
        and not result["numbers"]
    )
    assert bench.compare_runs(a, a)["strict"]
    with pytest.raises(Failure, match="no run in"):
        bench.compare_runs(a, tmp_path / "none")


# --- measurements -------------------------------------------------------------------


def manifest_for(inputs: Path, names: list[str], size: str = "tiny") -> dict[str, Any]:
    jobs = [nested_job(inputs / name) for name in names]
    manifest = {"workload": "ensemble", "size": size, "jobs": jobs}
    write(inputs / "manifest.json", json.dumps(manifest))
    return manifest


def setting_for(tmp_path: Path, sys_root: Path, plan: Plan, **programs: str) -> Setting:
    program = str(stand_in(tmp_path / "swan", SWAN))
    inputs = tmp_path / "inputs"
    manifest = manifest_for(inputs, ["job-a", "job-b", "job-c"])
    defaults = {"swan": program, "bcuda": program, "swan-omp": program}
    prints = {
        job["name"]: bench.fingerprint(job, inputs / job["name"], program)
        for job in manifest["jobs"]
    }
    return Setting(
        plan, manifest, inputs, tmp_path / "results", {**defaults, **programs}, tmp_path / "work",
        keep=True, sys_root=sys_root, run_id="run1", fingerprints=prints,
    )  # fmt: skip


def tiny_plan(*configs: Config, reps: int = 1) -> Plan:
    return Plan("ensemble", [Config("swan", (Pool("swan", 2),)), *configs], size="tiny", reps=reps)


def test_measure_makes_the_reference_runs_and_checks_the_others(
    tmp_path: Path, sys_root: Path, no_gpu: Path
) -> None:
    omp = Config("omp", (Pool("swan-omp", 1, threads=2, bind="close"),), family="omp")
    shifted = stand_in(
        tmp_path / "shifted", "#!/bin/sh\nSHIFT=6 exec " + str(tmp_path / "swan") + "\n"
    )
    setting = setting_for(tmp_path, sys_root, tiny_plan(omp), **{"swan-omp": str(shifted)})
    setting.results.mkdir()
    swan = setting.plan.configs[0]
    reference = bench.measure(setting, swan, 1, 0, setting.manifest["jobs"])
    assert reference["failed"] == 0 and reference["id"] == "run1/swan/r1"
    assert sorted(setting.references) == ["job-a", "job-b", "job-c"]
    assert (bench.reference_run(setting, "job-a") / "inner" / "IP.tbl").is_file()
    # SWAN's OpenMP build is outside the contract: it differs, and the run goes on.
    measurement = bench.measure(setting, omp, 1, 1, setting.manifest["jobs"])
    assert measurement["parity_failures"] == []
    records = bench.load_records([setting.results / "records.jsonl"])
    job = next(r for r in records if r["type"] == "job" and r["config"] == "omp")
    verdict = job["verdict"]
    assert (verdict["strict"], verdict["outputs"], verdict["numbers"], verdict["iterations"]) == (
        False,
        False,
        False,
        True,
    )
    assert verdict["reference"] == "run1/swan/r1"
    assert verdict["steps"][0]["differ"]["OP.tbl"]["columns"]["1"]["max_abs"] == pytest.approx(0.1)
    assert (setting.results / "differences" / "omp" / "job-a").is_dir()
    assert job["steps"][1]["digests"]["IP.tbl"] and job["steps"][0]["rank_files"] == []
    # Each is rounded on its own.
    assert 0 <= job["start"] <= job["end"] <= measurement["makespan_s"] + 0.001
    assert (setting.results / "kept" / "omp" / "job-a" / "inner" / "inner.nst").is_symlink()
    assert not (setting.work / "run1-omp-r1").exists()
    assert not measurement["subset"] and len(measurement["fingerprints"]) == 3
    part = Config("part", (Pool("swan-omp", 1),), jobs=("job-a",))
    assert bench.measure(setting, part, 1, 2, setting.manifest["jobs"][:1])["subset"]


def test_measure_stops_at_a_parity_configuration_that_differs(
    tmp_path: Path, sys_root: Path, no_gpu: Path
) -> None:
    gpu = Config("gpu", (Pool("bcuda-cuda", 1),), family="gpu")
    shifted = stand_in(
        tmp_path / "shifted", "#!/bin/sh\nSHIFT=6 exec " + str(tmp_path / "swan") + "\n"
    )
    setting = setting_for(tmp_path, sys_root, tiny_plan(gpu), bcuda=str(shifted))
    setting.results.mkdir()
    bench.measure(setting, setting.plan.configs[0], 1, 0, setting.manifest["jobs"])
    with pytest.raises(Failure, match="gpu failed or differs from the serial reference in job-a"):
        bench.measure(setting, gpu, 1, 1, setting.manifest["jobs"])
    last = bench.load_records([setting.results / "records.jsonl"])[-1]
    assert last["type"] == "measurement" and last["parity_failures"] == ["job-a", "job-b", "job-c"]
    # A job that BarraCUDA does not complete is a parity failure too; its files are kept.
    broken = stand_in(tmp_path / "broken", f"#!/bin/sh\nABNORMAL=outer exec {tmp_path / 'swan'}\n")
    setting.programs = {**setting.programs, "bcuda": str(broken)}
    with pytest.raises(Failure, match="failed or differs"):
        bench.measure(setting, gpu, 2, 1, setting.manifest["jobs"][:1])
    assert (setting.results / "failures" / "gpu" / "job-a" / "outer" / "PRINT").is_file()


def test_measure_needs_the_reference_runs_first(
    tmp_path: Path, sys_root: Path, no_gpu: Path
) -> None:
    gpu = Config("gpu", (Pool("bcuda-cuda", 1),), family="gpu")
    setting = setting_for(tmp_path, sys_root, tiny_plan(gpu))
    setting.results.mkdir()
    with pytest.raises(
        Failure, match="no reference run of job-a, job-b, job-c; measure swan first"
    ):
        bench.measure(setting, gpu, 1, 0, setting.manifest["jobs"])


def test_measure_refuses_a_shared_gpu_in_a_window(
    tmp_path: Path, sys_root: Path, no_gpu: Path
) -> None:
    stand_in(
        no_gpu / "nvidia-smi",
        '#!/bin/sh\ncase "$1" in --query-compute-apps*) echo "7, 100 MiB, other" ;; esac\n',
    )
    setting = setting_for(tmp_path, sys_root, tiny_plan())
    setting.exclusive = True
    setting.results.mkdir()
    with pytest.raises(Failure, match="the GPU is not free before run1/swan/r1: 7, 100 MiB, other"):
        bench.measure(setting, setting.plan.configs[0], 1, 0, setting.manifest["jobs"])
    # A GPU configuration cannot start if nvidia-smi cannot tell.
    stand_in(no_gpu / "nvidia-smi", "#!/bin/sh\nexit 9\n")
    bench.measure(setting, setting.plan.configs[0], 1, 0, setting.manifest["jobs"])
    gpu = Config("gpu", (Pool("bcuda-cuda", 1),))
    with pytest.raises(Failure, match="the GPU is not free before run1/gpu/r1: nvidia-smi failed"):
        bench.measure(setting, gpu, 1, 1, setting.manifest["jobs"])


def test_orders_and_schedule() -> None:
    a, b, c = (Config(n, (Pool("swan"),)) for n in "abc")
    assert [x.name for x in bench.orders([a, b, c], 1)] == ["a", "b", "c"]
    assert [x.name for x in bench.orders([a, b, c], 2)] == ["c", "b", "a"]
    assert sorted(x.name for x in bench.orders([a, b, c], 3)) == ["a", "b", "c"]
    # A plan split over windows numbers, and alternates, on from where it stopped.
    order = bench.schedule(Plan("ensemble", [a, b], reps=2), [{"name": "j"}], {("a", ""): 3})
    assert [(rep, config.name) for rep, _, config, _ in order] == [
        *((4 if x is a else 1, x.name) for x in bench.orders([a, b], 4)),
        *((5 if x is a else 2, x.name) for x in bench.orders([a, b], 5)),
    ]
    small = Config("small", (Pool("swan"),), jobs=("s01*",), reps=1)
    order = bench.schedule(
        Plan("large", [small, b], reps=2, unit="job"), [{"name": "s02"}, {"name": "s01"}]
    )
    assert [(config.name, rep, [j["name"] for j in jobs]) for rep, _, config, jobs in order] == [
        ("b", 1, ["s02"]), ("b", 2, ["s02"]), ("small", 1, ["s01"]), ("b", 1, ["s01"]), ("b", 2, ["s01"]),
    ]  # fmt: skip
    # A configuration's own repetitions are its most in all.
    order = bench.schedule(
        Plan("large", [small, b], reps=1, unit="job"),
        [{"name": "s01"}],
        {("small", "s01"): 1, ("b", "s01"): 2},
    )
    assert [(config.name, rep) for rep, _, config, _ in order] == [("b", 3)]
    # Only valid measurements of the configuration as it is now, with the same
    # programs and inputs, count: anything else is measured again.
    setting = Setting(
        Plan("large", [b], unit="job"), {"jobs": []}, Path(), Path(), {}, Path(),
        fingerprints={"s01": "f"}, digests={"swan": "d"},
    )  # fmt: skip

    def done(**extra: Any) -> dict[str, Any]:
        settled = {"jobs": ["s01"], "programs": {"swan": "d"}, "fingerprints": ["f"]}
        return measurement_record("b", 1, 10.0, [asdict(Pool("swan"))], **{**settled, **extra})

    records = [
        done(),
        done(),
        done(failed=1),
        done(cooldown={"passed": False}),
        done(fingerprints=["other inputs"]),
        done(programs={"swan": "other build"}),
        done(config={**done()["config"], "mps": True}),
        {"type": "job"},
    ]
    assert bench.done_reps(records, setting) == {("b", "s01"): 2}
    setting.plan = Plan("ensemble", [b])
    assert bench.done_reps(records, setting) == {("b", ""): 2}


@needs_linux
def test_run_plan_measures_continues_and_finds_the_references_again(
    tmp_path: Path, sys_root: Path, no_gpu: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    omp = Config("omp", (Pool("swan-omp", 1, threads=2, bind="close"),), family="omp")
    setting = setting_for(tmp_path, sys_root, tiny_plan(omp, reps=2))
    bench.run_plan(setting, dry_run=False)
    printed = [line.split(":")[0] for line in capsys.readouterr().out.splitlines()]
    assert printed == ["run1/swan/r1", "run1/omp/r1", "run1/omp/r2", "run1/swan/r2"]
    assert json.loads((setting.results / "machine-run1.json").read_text())["cpu"]["e_cpus"] == [
        4,
        5,
    ]
    again = setting_for(tmp_path, sys_root, tiny_plan(omp, reps=1))
    again.run_id = "run2"
    bench.run_plan(again, dry_run=False)
    # The third round of the plan, in the third round's order.
    assert [line.split(":")[0] for line in capsys.readouterr().out.splitlines()] == [
        f"run2/{config.name}/r3" for config in bench.orders(again.plan.configs, 3)
    ]
    assert again.references == {name: "run1/swan/r1" for name in ("job-a", "job-b", "job-c")}
    text = bench.summary(bench.load_records([setting.results / "records.jsonl"]), None)
    assert "| omp | 3 | 3 |" in text and "| 9/9/9/9 of 9 |" in text and "| 6/6/6/6 of 6 |" in text
    assert "Validation on small inputs: these times are not benchmark results." in text
    # A later window that measures one job finds that job's reference.
    part = setting_for(tmp_path, sys_root, Plan("ensemble", [omp], size="tiny", reps=1))
    part.manifest = {**part.manifest, "jobs": part.manifest["jobs"][:1]}
    part.run_id, part.subset = "run3", True
    bench.run_plan(part, dry_run=False)
    assert part.references == {"job-a": "run1/swan/r1"}


def test_fingerprint_follows_the_inputs_and_the_reference_program(tmp_path: Path) -> None:
    job = nested_job(tmp_path / "job")
    program = stand_in(tmp_path / "swan", SWAN)
    first = bench.fingerprint(job, tmp_path / "job", str(program))
    assert bench.fingerprint(job, tmp_path / "job", str(program)) == first
    write(tmp_path / "job" / "outer" / "INPUT", "COMPUTE 2\n")
    second = bench.fingerprint(job, tmp_path / "job", str(program))
    stand_in(program, SWAN + "\n")
    assert len({first, second, bench.fingerprint(job, tmp_path / "job", str(program))}) == 3


def test_run_plan_dry_run_prints_the_commands(
    tmp_path: Path, sys_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hybrid = Config("gpu", (Pool("bcuda-cuda", 2), Pool("swan", 1, placement="e-first")), mps=True)
    setting = setting_for(tmp_path, sys_root, tiny_plan(hybrid))
    bench.run_plan(setting, dry_run=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("1.1 gpu [3 jobs] pool 0, 2 workers: OMP_NUM_THREADS=1 CUDA_MPS")
    assert lines[2].endswith(f"taskset -c 4 {setting.programs['swan']}")
    assert not setting.results.exists()


def test_run_plan_refuses_other_inputs(tmp_path: Path, sys_root: Path) -> None:
    setting = setting_for(tmp_path, sys_root, Plan("ensemble", [Config("swan", (Pool("swan"),))]))
    with pytest.raises(Failure, match="holds tiny ensemble, the plan runs study ensemble"):
        bench.run_plan(setting, dry_run=True)


@needs_linux
def test_affinity_checks_each_worker_and_finds_a_breach(
    tmp_path: Path, one_cpu: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # libgomp's affinity display, and an mpirun that starts each rank.
    omp = stand_in(tmp_path / "omp", '#!/bin/sh\necho "affinity 0"\necho "affinity 0"\n')
    mpirun = stand_in(
        tmp_path / "mpibin" / "mpirun",
        '#!/bin/sh\nnp=$2\nwhile [ "$1" != /bin/sh ]; do shift; done\nr=0\n'
        'while [ "$r" -lt "$np" ]; do OMPI_COMM_WORLD_LOCAL_RANK=$r "$@"; r=$((r + 1)); done\n',
    )
    monkeypatch.setenv("PATH", f"{mpirun.parent}:{os.environ['PATH']}")
    plan = Plan(
        "ensemble",
        [
            Config("swan", (Pool("swan", 1, placement="physical"),)),
            Config("omp", (Pool("swan-omp", 1, threads=1, placement="physical", bind="close"),)),
            Config("mpi", (Pool("swan-mpi", 1, ranks=1, placement="physical", bind="core"),)),
            Config("free", (Pool("bcuda-cpu", 2),)),
        ],
        size="tiny",
    )
    setting = setting_for(tmp_path, one_cpu, plan, **{"swan-omp": str(omp)})
    report, breaches = bench.affinity(setting)
    assert report[:3] == [
        "swan pool 0 worker 0: expected [0], got [[0]]",
        "omp pool 0 worker 0: expected [0], got [[0], [0]]",
        "mpi pool 0 worker 0: expected [0], got [[0]]",
    ]
    assert report[3].startswith("free pool 0 worker 0: expected any, got [[") and breaches == []
    # An mpirun that starts both of its processes as the first rank.
    stand_in(mpirun, '#!/bin/sh\nwhile [ "$1" != /bin/sh ]; do shift; done\n"$@"\n"$@"\n')
    setting.plan = Plan("ensemble", [plan.configs[2]], size="tiny")
    line = "mpi pool 0 worker 0: expected [0], got [[0], [0]]"
    assert bench.affinity(setting)[1] == [
        f"{line}: exit status 0, 2 masks",
        f"{line}: two ranks share CPUs",
    ]
    # It runs the programs themselves, so never on study-size inputs.
    setting.manifest = {**setting.manifest, "size": "study"}
    with pytest.raises(Failure, match="tiny inputs only"):
        bench.affinity(setting)


def test_a_best_of_entry_needs_its_selection() -> None:
    plan = Plan("ensemble", [Config("swan", (Pool("swan"),)), Config("b", (), best_of="gpu")])
    with pytest.raises(Failure, match="b: best_of entries need --select-from"):
        bench.unresolved(plan)


# --- summary ------------------------------------------------------------------------


def test_mean_interval_and_shown() -> None:
    mean, half, cv = bench.mean_interval([10.0, 12.0])
    assert (mean, round(half or 0, 3), round(cv or 0, 4)) == (11.0, 12.706, 0.1286)
    assert bench.mean_interval([5.0]) == (5.0, None, None)
    assert bench.mean_interval([1.0] * 40)[1] == 0.0
    assert (
        bench.shown(1.234) == "1.2"
        and bench.shown(1.0, 0.25, 2) == "1.00 ± 0.25"
        and bench.shown(None) == "–"
    )


PRICES = {
    "host": {
        "price_usd": 26280.0,
        "life_years": 3,
        "watts_gpu_busy": 150.0,
        "watts_cpu_busy": 100.0,
    },
    "electricity": {"usd_per_kwh": 0.2},
    "cloud": [{"name": "big CPU server", "usd_per_hour": 10.0}],
}


def job_record(
    config: str, measurement: str, verdict: dict[str, Any] | None, **extra: Any
) -> dict[str, Any]:
    steps = [{"iterations": 3, "seconds": 10.0, "maxrss_kib": 2**20, "digests": {}}]
    return {
        "type": "job",
        "config": config,
        "job": "a",
        "measurement": measurement,
        "steps": steps,
        "ok": True,
        "seconds": 10.0,
        "verdict": verdict,
        **extra,
    }


AGREED = {"strict": True, "outputs": True, "numbers": True, "iterations": True, "steps": [{}]}


def test_throughput_table_with_costs_and_break_even_rates() -> None:
    gpu_host = {
        "anon_bytes": {"max": 2**31},
        "gpu": {"memory_mib_max": 5000.0, "power_capped": 0.25, "heat_slowed": 0.0},
    }
    records = [
        measurement_record("swan", 1, 100.0, [{"program": "swan"}]),
        measurement_record("swan", 2, 110.0, [{"program": "swan"}]),
        measurement_record("gpu", 1, 20.0, [{"program": "bcuda-cuda"}], host=gpu_host),
        measurement_record(
            "hot", 1, 20.0, [{"program": "swan"}], cooldown={"waited_s": 9, "passed": False}
        ),
        # The cheapest, but its outputs are not the reference's byte for byte.
        measurement_record("mpi", 1, 10.0, [{"program": "swan-mpi", "ranks": 2}]),
        job_record("swan", "run/swan/r1", {"strict": True, "iterations": True, "steps": []}),
        job_record("gpu", "run/gpu/r1", AGREED),
        job_record("gpu", "run/gpu/r1", AGREED, job="b"),
        job_record("mpi", "run/mpi/r1", {**AGREED, "strict": False, "outputs": False}),
        job_record("mpi", "run/mpi/r1", {**AGREED, "strict": False, "outputs": False}, job="b"),
    ]
    text = bench.summary(records, PRICES)
    assert "## ensemble, study inputs mmmmmmmmmmmm" in text and "Validation" not in text
    swan = next(line for line in text.splitlines() if line.startswith("| swan |"))
    assert "| 2 | 2 | 105.0 ± 63.5 | 6.7% |" in swan and "| 2.00 | – | – | 0 | – |" in swan
    gpu = next(line for line in text.splitlines() if line.startswith("| gpu |"))
    assert "| 5000.0 | 25%/0% | 0 | 2/2/2/2 of 2 |" in gpu
    # In the one window, over swan's mean of 72 and 65.45 jobs an hour.
    assert "| 1.00 |" in swan and "| 360.0 | 5.24 |" in gpu
    # $26,280 over three years is $1 an hour, plus 150 W at $0.20.
    assert bench.host_cost(PRICES, True) == pytest.approx(1.03)
    assert bench.host_cost(PRICES, False, use=0.5) == pytest.approx(2.02)
    # Two scenarios: no worker ever waits, and the measured batch repeated.
    hours = bench.STUDY_JOBS / round(2 / 20.0 * 3600 * 1.1, 2)
    repeated = bench.STUDY_JOBS / 360.0
    assert f"| {hours:.1f} / {repeated:.1f} | {hours * 1.03:.2f} / {repeated * 1.03:.2f} |" in gpu
    # A measurement that started hot counts as an attempt, not in the results.
    hot = next(line for line in text.splitlines() if line.startswith("| hot |"))
    assert hot == "| hot | 1 | 0 | – | – | – | – | – | – | – | – | 1 | – | – | – |"
    assert "cost what gpu, the cheapest configuration that agreed strictly" in text
    assert "| big CPU server | 10.00 |" in text and "- run/hot/r1: cool-down not reached" in text


def test_throughput_table_pairs_each_window_with_its_baseline() -> None:
    def rate(name: str, run: str, jobs_per_hour: float, **extra: Any) -> dict[str, Any]:
        record = measurement_record(name, 1, 1.0, [{"program": "swan"}], **extra)
        record.update(id=f"{run}/{name}/r1", run=run, jobs_per_hour=jobs_per_hour)
        return record

    # The second window runs everything 30% slower, and the GPU stays at 8
    # times swan; the third window's swan started hot, so it pairs nothing.
    records = [
        rate("swan", "a", 100.0),
        rate("gpu", "a", 800.0),
        rate("swan", "b", 70.0),
        rate("gpu", "b", 560.0),
        rate("swan", "c", 50.0, cooldown={"waited_s": 9, "passed": False}),
        rate("gpu", "c", 900.0),
    ]
    text = bench.summary(records, None)
    gpu = next(line for line in text.splitlines() if line.startswith("| gpu |"))
    assert "| 3 | 3 |" in gpu and "| 8.00 ± 0.00 |" in gpu


def test_summary_gives_stage_1s_noise_and_the_families_within_it() -> None:
    def rate(
        name: str, run: str, jobs_per_hour: float, workers: int, family: str = ""
    ) -> dict[str, Any]:
        record = measurement_record(
            name, 1, 1.0, [{"program": "swan", "workers": workers}], family=family
        )
        record.update(id=f"{run}/{name}/r1", run=run, jobs_per_hour=jobs_per_hour)
        return record

    # The baseline's configuration runs at both ends of each window, and in
    # window b also as swan-19, a serial candidate; window b is twice as slow
    # as window a, which no spread within a window shows.
    records = [
        rate("swan", "a", 100.0, 19),
        rate("omp-a", "a", 200.0, 10, "omp"),
        rate("omp-b", "a", 193.0, 5, "omp"),
        rate("swan-end", "a", 96.0, 19),
        rate("swan", "b", 50.0, 19),
        rate("swan-19", "b", 50.5, 19, "serial"),
        rate("swan-20", "b", 60.0, 20, "serial"),
        rate("swan-end", "b", 50.0, 19),
    ]
    text = bench.summary(records, None)
    assert "a: swan 100.0, swan-end 96.0, 4.1%; b: swan 50.0, swan-19 50.5, " in text
    assert "swan-end 50.0, 1.0%. The noise is the larger of 3%" in text
    assert "The noise is the larger of 3% and the largest spread: 4.1%;" in text
    assert "| omp | omp-a 200.0 | omp-b 193.0 | 3.5% | yes |" in text
    assert "| serial | swan-20 60.0 | swan-19 50.5 | 15.8% | no |" in text
    # A stage that measures the baseline once a window has no noise to give.
    assert "Noise within a window" not in bench.summary(records[:3], None)


def test_summary_lists_each_windows_state_and_flags_its_changes() -> None:
    power = {
        "ac": True,
        "batteries": {"BAT0": {"status": "Not charging", "capacity": "100"}},
        "profile": "balanced",
        "energy_performance_preference": ["balance_performance"],
    }
    machines = {
        "run": {
            "time": "2026-12-06T08:00:00-0800",
            "gpu": "name, driver_version\nRTX, 595.112.07\n",
            "power": power,
        }
    }
    steady = measurement_record(
        "swan", 1, 10.0, [{"program": "swan"}],
        before={"gpu_processes": None, "power": power}, after={"power": power},
    )  # fmt: skip
    unplugged = measurement_record(
        "gpu", 1, 10.0, [{"program": "bcuda-cuda"}],
        before={"gpu_processes": None, "power": power},
        after={"power": {**power, "ac": False, "energy_performance_preference": ["power"]}},
    )  # fmt: skip
    text = bench.summary([steady, unplugged], None, machines)
    assert (
        "| run | 2026-12-06T08:00:00-0800 | 2 | 595.112.07 | balanced | balance_performance "
        "| yes | BAT0 Not charging 100% |"
    ) in text
    assert "- run/gpu/r1: off AC power; the power profile or CPU energy preference changed" in text
    assert "- run/swan/r1" not in text
    assert bench.valid(steady) and not bench.valid(unplugged)
    # Without its machine record, a window's state is unknown, not assumed.
    unknown = bench.summary([steady, unplugged], None)
    assert "| run | – | 2 | – | – | – | – | – |" in unknown


def test_labels_number_a_name_that_ran_as_several_configurations() -> None:
    first = measurement_record("gpu", 1, 1.0, [{"program": "bcuda-cuda", "workers": 8}])
    second = measurement_record("gpu", 1, 1.0, [{"program": "bcuda-cuda", "workers": 16}])
    other = measurement_record("swan", 1, 1.0, [{"program": "swan"}])
    keys = [bench.effective(m) for m in (first, second, other)]
    assert list(bench.labels(keys).values()) == ["gpu (1)", "gpu (2)", "swan"]


def test_runs_table_pairs_each_run_with_its_run_without_iterations() -> None:
    def single(
        config: str, rep: int, steps: list[dict[str, Any]], job: str = "s01", **extra: Any
    ) -> list[dict[str, Any]]:
        label = f"run/{config}/r{rep}/{job}"
        measurement = measurement_record(
            config, rep, 1.0, [{"program": "swan"}], unit="job", workload="large", **extra
        )
        measurement.update(id=label, jobs=[job])
        for step in steps:
            step.setdefault("maxrss_kib", 2**20)
        return [job_record(config, label, AGREED, job=job, steps=steps), measurement]

    def pair(k0: float, k3: float) -> list[dict[str, Any]]:
        return [{"iterations": 0, "seconds": k0}, {"iterations": 3, "seconds": k3}]

    records = [
        *single("swan", 1, pair(2.0, 32.0)),
        *single("swan", 2, pair(2.0, 34.0)),
        *single("gpu", 1, pair(1.0, 4.0)),
        # Not exclusive: an attempt, not a result.
        *single("gpu", 2, pair(1.0, 9.0), exclusive=False),
        *single("swan", 1, [{"iterations": 50, "seconds": 9.0, "converged": False}], job="conv"),
    ]
    text = bench.summary(records, None)
    assert "## large, study inputs" in text
    assert (
        "| s01 | swan | 2 | 2 | 33.00 ± 12.71 | 4.3% | 0, 3 | 10.333 ± 4.235 | 1.00 | 2.00 | – | 2/2/2/2 of 2 |"
        in text
    )
    assert (
        "| s01 | gpu | 2 | 1 | 4.00 | – | 0, 3 | 1.000 | 1.00 | 2.00 | – | 2/2/2/2 of 2 |" in text
    )
    assert "| conv | swan | 1 | 1 | 9.00 | – | 50 (limit) | – |" in text
    assert "- run/swan/r1/conv: 1 runs stopped at the iteration limit" in text


def test_summary_keeps_a_plan_split_over_windows_together() -> None:
    first = measurement_record(
        "swan", 1, 1.0, [{"program": "swan"}], unit="job", jobs=["s01"], workload_manifest="w" * 64
    )
    second = measurement_record(
        "swan", 1, 1.0, [{"program": "swan"}], unit="job", jobs=["s02"], id="run/swan/r1/s02",
        manifest="x" * 64, workload_manifest="w" * 64,
    )  # fmt: skip
    text = bench.summary([first, second], None)
    assert text.count("## ") == 1 and "## ensemble, study inputs wwwwwwwwwwww" in text


def test_summary_flags_measurements_to_doubt() -> None:
    record = measurement_record(
        "swan", 1, 10.0, [{"program": "swan"}], exclusive=False, leftover_processes=2,
        before={"gpu_processes": "1, 2 MiB, x"}, parity_failures=["a"],
    )  # fmt: skip
    record["host"]["oom_kills"] = 1
    gpu = measurement_record(
        "gpu", 1, 10.0, [{"program": "bcuda-cuda"}], mps_attached=1, mps_expected=2
    )
    gpu["config"]["mps"] = True
    text = bench.summary([record, gpu], None)
    assert (
        "- run/swan/r1: not exclusive; 2 processes left over; 1 out-of-memory kills; "
        "other processes on the GPU; parity failures: a"
    ) in text
    assert "- run/gpu/r1: 1 of 2 GPU runs on MPS" in text
    boosted = measurement_record("gpu", 1, 10.0, [{"program": "bcuda-cuda"}])
    boosted["host"]["gpu"] = {"power_limit_w": [80.0, 95.0], "default_limit_w": 80.0}
    text = bench.summary([boosted], None)
    assert "- run/gpu/r1: GPU power limit 80 to 95 W, its default 80 W" in text
    assert not bench.valid(record) and not bench.valid(gpu)


# --- command line ----------------------------------------------------------------------


def test_parse_programs(tmp_path: Path) -> None:
    programs = bench.parse_programs(["swan=/x/swan"], tmp_path)
    assert programs["swan"] == "/x/swan" and programs["bcuda"].endswith("bcuda")
    for word in ("swan", "other=/x"):
        with pytest.raises(Failure, match="--program takes NAME=PATH"):
            bench.parse_programs([word])


@needs_linux
def test_main_writes_inputs_records_the_machine_and_compares(
    tmp_path: Path, sys_root: Path, no_gpu: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main(["inputs", "large", "--size", "tiny", "--out", str(tmp_path / "in")]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "in" / "large")
    assert bench.main(["machine"], sys_root) == 0
    assert json.loads(capsys.readouterr().out)["cpu"]["p_cpus"] == [0, 1, 2, 3]
    a = run_dir(tmp_path / "a", {"PRINT": PRINT})
    assert bench.main(["compare", str(a), str(a)]) == 0
    b = run_dir(tmp_path / "b", {"PRINT-001": PRINT})
    assert bench.main(["compare", str(a), str(b), "--mpi"]) == 0
    assert bench.main(["compare", str(a), str(b)]) == 1
    capsys.readouterr()


@needs_linux
def test_main_runs_checks_and_sums_up_a_plan(
    tmp_path: Path, sys_root: Path, no_gpu: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    program = stand_in(tmp_path / "swan", SWAN)
    inputs = tmp_path / "inputs"
    manifest_for(inputs, ["job-a"])
    plan = plan_file(
        tmp_path,
        {
            "workload": "ensemble",
            "size": "tiny",
            "reps": 3,
            "configs": [
                {"name": "swan", "pools": [{"program": "swan"}]},
                {"name": "b", "pools": [{"program": "swan"}], "family": "swan"},
            ],
        },
    )
    results = tmp_path / "results"
    common = [
        "--inputs",
        str(inputs),
        "--work",
        str(tmp_path / "work"),
        "--program",
        f"swan={program}",
    ]
    assert (
        bench.main(["run", str(plan), *common, "--results", str(results), "--reps", "1"], sys_root)
        == 0
    )
    assert [line.split("/")[1] for line in capsys.readouterr().out.splitlines()] == ["swan", "b"]
    best = plan_file(
        tmp_path / "second",
        {
            "workload": "ensemble",
            "size": "tiny",
            "configs": [SWAN_CONFIG, {"name": "best", "best_of": "swan"}],
        },
    )
    argv = [
        "run",
        str(best),
        *common,
        "--select-from",
        str(results / "records.jsonl"),
        "--dry-run",
        "--jobs",
        "job-*",
    ]
    assert bench.main(argv, sys_root) == 0
    assert "best [1 jobs]" in capsys.readouterr().out
    argv[argv.index("--select-from") + 1] = str(tmp_path / "none.jsonl")
    assert bench.main(argv, sys_root) == 2
    assert "no records at" in capsys.readouterr().err
    assert bench.main(["run", str(plan), *common, "--configs", "c"], sys_root) == 2
    assert "has no c" in capsys.readouterr().err
    assert bench.main(["affinity", str(plan), *common], sys_root) == 0
    assert "swan pool 0 worker 0: expected any" in capsys.readouterr().out
    assert (
        bench.main(
            [
                "summary",
                str(results / "records.jsonl"),
                "--prices",
                str(plan_file(tmp_path / "p", PRICES)),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    # The window's machine record, found beside its records.
    started = json.loads(next(results.glob("machine-*.json")).read_text())["time"]
    assert "| b | 1 | 1 |" in out and f"| {started} | 2 | – | – | – | – | – |" in out
    study = plan_file(tmp_path / "study", {"workload": "ensemble", "configs": [SWAN_CONFIG]})
    assert bench.main(["run", str(study), *common], sys_root) == 2
    assert "run in a BENCH=1 window" in capsys.readouterr().err


def test_the_tool_runs_as_a_script() -> None:
    completed = subprocess.run(
        [sys.executable, str(REPO / "tools" / "bench.py"), "--help"], capture_output=True, text=True
    )
    assert completed.returncode == 0 and "affinity" in completed.stdout
    assert os.access(REPO / "tools" / "bench.py", os.X_OK)
