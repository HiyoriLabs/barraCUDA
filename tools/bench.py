#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The CPU/GPU benchmark of issue #132: its inputs, its runs and their records.

docs/benchmarks.md is the protocol that this tool runs. It times BarraCUDA and
SWAN 41.51, built as the parity reference, serially, with OpenMP and with MPI,
on two workloads, checks every run against the serial reference, and records
everything in one JSON Lines file a result directory.

    python3 tools/bench.py inputs [WORKLOAD...] [--size study|tiny] [--out DIR]
    python3 tools/bench.py machine [--program NAME=PATH...]
    python3 tools/bench.py run PLAN [--inputs DIR] [--results DIR] [--configs NAME...]
        [--jobs PATTERN...] [--reps N] [--select-from RECORDS...] [--program NAME=PATH...]
        [--work DIR] [--keep] [--not-exclusive] [--dry-run]
    python3 tools/bench.py affinity PLAN [--inputs DIR] [--select-from RECORDS...]
    python3 tools/bench.py compare BASELINE OTHER [--mpi]
    python3 tools/bench.py summary RECORDS... [--prices FILE]

`inputs` writes each workload under --out (build/bench/inputs/SIZE): a
directory a job, holding a directory a step, and manifest.json. The ensemble
jobs are the study's nested runs, an outer run and the inner run that reads
its nest file; the large jobs are one grid at a scale:
- `ensemble`: six rows of the study's transfer table on each of its eight
  sites' grid shapes, drawn at random within each site, no wind;
- `wind`: five rows a shape with uniform wind of 5 to 20 m/s;
- `tune`: the ensemble's jobs stopped after two iterations of each run;
- `large`: the 214x111 outer grid refined s times, each job a run with no
  iterations then one with k (paired, so the difference is an iteration's
  cost), and s02-conv, run to SWAN's default stopping criteria.
The generator is tests/corpus/generate.py's, with a depth profile in metres
instead of one that scales with the grid. --size tiny writes every workload
on grids a tenth the size: the harness's checks, never a timing.

`run` runs PLAN, a JSON file in tools/bench/, whose configurations have pools
of workers that take jobs from one queue in the manifest's order. A
measurement runs the workload on a configuration, or with the unit `job` one
job. Each repetition measures every configuration once: in the plan's order,
reversed, then shuffled. Before each, the host must be cool and the GPU free;
study-size plans run only in a BENCH=1 window. After each, outside the clock,
every step is checked for a normal end, its products and its iterations, and
compared with the serial reference's run of the job: a parity configuration
(the reference itself, BarraCUDA on either backend) that fails a job or
differs stops the run. records.jsonl gets a record a job and a record a
measurement. A plan's `best_of` entries take the best configuration of a
family from the valid measurements of earlier stages (--select-from, in order
of precedence: each family from the first records that measured it).

`affinity` launches every worker of a plan with a probe instead of SWAN, on
the tiny inputs, and checks that each process, rank and thread runs on the
CPUs it should.

`compare` compares two runs of a step: their files byte for byte after the
one normalisation (the time in PRINT's "Execution started at" line), and the
numbers of the files that differ, spectra decoded.

`summary` sums the valid records up by workload, size and inputs: makespans,
throughput, single runs' times, memory, throttling and agreement, with their
spread over the repetitions; projections, labelled, only from valid
study-size ensemble measurements; with --prices, the cost of a study.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fnmatch
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "corpus"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import generate as corpus  # noqa: E402
import swan_variant  # noqa: E402

BUILD = REPO_ROOT / "build" / "bench"
SYS = Path("/sys")
NVIDIA_SMI = "nvidia-smi"
MPS_CONTROL = "nvidia-cuda-mps-control"
# Seconds allowed for the MPS daemon to start and stop.
MPS_TIMEOUT = 30.0
# incontainer.sh gives a BENCH=1 container this memory, and no other.
EXCLUSIVE_MEMORY = "20g"


class Failure(Exception):
    """A step that cannot go on, with the reason."""


# --- inputs ------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """A site's grids, in meshes: the outer at 250 m, the inner at 50 m."""

    name: str
    outer: tuple[int, int]
    inner: tuple[int, int]

    def nodes(self) -> int:
        return grid_nodes(*self.outer) + grid_nodes(*self.inner)

    def tiny(self) -> Shape:
        """About a tenth in each direction, the inner grid still big enough to
        hold the corpus generator's output points."""
        (a, b), (c, d) = self.outer, self.inner
        return Shape(
            self.name, (max(a // 10, 16), max(b // 10, 11)), (max(c // 10, 26), max(d // 10, 20))
        )


def grid_nodes(mx: int, my: int) -> int:
    return (mx + 1) * (my + 1)


# The grid shapes of the study's eight sites.
SHAPES = (
    Shape("s1", (232, 120), (200, 115)),
    Shape("s2", (214, 111), (216, 485)),
    Shape("s3", (194, 101), (313, 62)),
    Shape("s4", (214, 111), (200, 112)),
    Shape("s5", (150, 72), (200, 50)),
    Shape("s6", (224, 116), (200, 233)),
    Shape("s7", (223, 116), (200, 191)),
    Shape("s8", (283, 146), (200, 317)),
)
# The study's transfer table: the waves' direction from the shore normal,
# their peak period, the heights at each period, and three water levels.
DIRECTIONS = tuple(float(d) for d in range(-105, 106, 15))
PERIODS = (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0)
BASE_HEIGHTS = (0.25, 1.0, 2.5, 4.5, 7.0)
LEVELS = (-1.3, -0.1, 1.2)
STEEPNESS = 0.05
GRAVITY = 9.81
# The corpus generator's grids face waves from this nautical direction.
SHORE_NORMAL = corpus.SEAWARD_FROM
SCALES = (1, 2, 4, 8, 10)
WIND_SPEEDS = (5.0, 10.0, 15.0, 20.0)
# The tune workload's iterations of each run.
TUNE_ITERATIONS = 2
# SWAN's lowest depth of a wet point, m (DEPMIN).
WET = 0.05


def heights(period: float) -> list[float]:
    """The table's heights at a period: the base heights up to a steepness
    Hs/L0 of 0.05 at the next period on the axis (the last at its own), and
    that limit itself when it is more than a tenth above them."""
    following = PERIODS[min(PERIODS.index(period) + 1, len(PERIODS) - 1)]
    limit = math.floor(STEEPNESS * GRAVITY * following**2 / (2.0 * math.pi) * 1000.0) / 1000.0
    axis = [height for height in BASE_HEIGHTS if height <= limit]
    if BASE_HEIGHTS[-1] > limit > axis[-1] * 1.1:
        axis.append(limit)
    return axis


def table_rows() -> list[tuple[float, float, float, float]]:
    """Every row of a site's table: direction, period, height and level."""
    return [
        (direction, period, height, level)
        for direction in DIRECTIONS
        for period in PERIODS
        for height in heights(period)
        for level in LEVELS
    ]


STUDY_JOBS = len(table_rows()) * len(SHAPES)


def spread(period: float) -> int:
    """The exponent s of the cos^2s(dtheta/2) spreading that gives the study's
    directional spread, 20 degrees up to 8 s and 24 degrees from 10 s
    (s = 2/sigma^2 - 1, whole, so that the spreading stays symmetric)."""
    return 15 if period <= 8.0 else 10


@dataclass(frozen=True)
class Member:
    """One row of the table on one shape, with or without wind."""

    index: int
    shape: Shape
    direction: float
    period: float
    height: float
    level: float
    wind: float | None = None

    @property
    def name(self) -> str:
        wind = "" if self.wind is None else f"-w{self.wind:02.0f}"
        return (
            f"{self.index:02d}-{self.shape.name}-d{self.direction:+04.0f}-t{self.period:04.1f}"
            f"-h{self.height:.3f}-l{self.level:+.1f}{wind}"
        )

    @property
    def mean_direction(self) -> float:
        return (SHORE_NORMAL + self.direction) % 360.0


def sample(per_shape: int, seed: int, winds: Sequence[float] = ()) -> list[Member]:
    """per_shape rows of the table on each shape, drawn at random without
    replacement within the shape, each row as likely as any other, as a
    stratified sample of the study's runs. With winds, each shape's rows take
    the speeds in turn from a different start, so every shape gets them all."""
    rows = table_rows()
    members: list[Member] = []
    for number, shape in enumerate(SHAPES):
        chosen = random.Random(f"{seed}-{shape.name}").sample(rows, per_shape)
        for k, (direction, period, height, level) in enumerate(chosen):
            wind = winds[(k + number) % len(winds)] if winds else None
            members.append(Member(len(members), shape, direction, period, height, level, wind))
    return members


def depth(xg: float, yg: float) -> float:
    """Depth in metres at outer-grid coordinates, as the corpus generator's
    outer_depth but with a cross-shore profile in metres, which a grid's size
    does not stretch: an equilibrium beach (0.08 y^(2/3)) out to 2 km, then a
    shelf deepening 0.7 m a kilometre. The alongshore wave and the shoal stay
    where the generator puts them."""
    along = xg / (corpus.OUTER_DX * corpus.OUTER_MX)
    across = yg / (corpus.OUTER_DX * corpus.OUTER_MY)
    shoal = 4.0 * math.exp(-(((along - 0.55) / 0.12) ** 2) - ((across - 0.35) / 0.1) ** 2)
    profile = 0.08 * min(yg, 2000.0) ** (2.0 / 3.0) + 0.0007 * max(yg - 2000.0, 0.0)
    return -1.5 + profile + 1.2 * math.sin(2.0 * math.pi * 2.0 * along) - shoal


@contextlib.contextmanager
def corpus_grids(
    outer: tuple[int, int], dx: float, inner: tuple[int, int], root: Path
) -> Iterator[None]:
    """Gives the corpus generator these grids and the benchmark's depths, the
    inner grid centred along the coast 250 m from the outer's shore edge, and
    makes it write in root."""
    names = ("OUTER_MX", "OUTER_MY", "OUTER_DX", "INNER_MX", "INNER_MY", "INNER_ORIGIN")
    saved = {name: getattr(corpus, name) for name in (*names, "write_case", "outer_depth")}
    write = saved["write_case"]
    along = (outer[0] * dx - inner[0] * corpus.INNER_DX) / 2.0
    origin = (math.floor(along / corpus.INNER_DX) * corpus.INNER_DX, 250.0)
    if along < 0.0 or origin[1] + inner[1] * corpus.INNER_DX > outer[1] * dx:
        raise Failure(f"an inner grid of {inner} meshes does not fit in an outer one of {outer}")
    corpus.OUTER_MX, corpus.OUTER_MY = outer
    corpus.OUTER_DX = dx
    corpus.INNER_MX, corpus.INNER_MY = inner
    corpus.INNER_ORIGIN = origin
    corpus.outer_depth = depth
    # inner() writes where write_case's default root says.
    corpus.write_case = lambda name, commands, *_: write(name, commands, root)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(corpus, name, value)


def edit_input(path: Path, edits: Sequence[tuple[str, str]]) -> None:
    text = path.read_text()
    for old, new in edits:
        if old not in text:
            raise Failure(f"{path} has no {old!r}")
        text = text.replace(old, new, 1)
    path.write_text(text)


def boundary(directory: Path, member: Member) -> None:
    """The member's spectrum on every boundary segment, as the study writes it."""
    energy = corpus.jonswap(
        member.height, member.period, member.mean_direction, spread(member.period)
    )
    for path in sorted(directory.glob("bnd-*.sp2")):
        corpus.write_spectrum(path, energy)


def stop_after(iterations: int) -> tuple[str, str]:
    """An edit that stops a run after iterations, whatever the accuracy: no
    fraction of the points reaches 101%."""
    return ("COMPUTE", f"NUM STOPC npnts=101. STAT mxitst={iterations}\nCOMPUTE")


def write_nested(job: Path, member: Member, tiny: bool, iterations: int | None = None) -> None:
    """The outer and the inner run of a member, in job/outer and job/inner,
    stopped after iterations each if given."""
    shape = member.shape.tiny() if tiny else member.shape
    job.mkdir(parents=True)
    wind = None if member.wind is None else (member.wind, member.mean_direction)
    with corpus_grids(shape.outer, 250.0, shape.inner, job):
        corpus.outer("outer", wind, "FRICTION JONSWAP", root=job)
        corpus.inner("inner")
    level = ("SET LEVEL 0.500 NAUTICAL", f"SET LEVEL {member.level:.3f} NAUTICAL")
    stop = [stop_after(iterations)] if iterations is not None else []
    edit_input(job / "outer" / "INPUT", [level, *stop])
    inner = [level, *stop]
    if wind is not None:
        inner.append(("GEN3 WESTH\nOFF QUAD", f"WIND {wind[0]:.2f} {wind[1]:.2f}\nGEN3 WESTH"))
    edit_input(job / "inner" / "INPUT", inner)
    boundary(job / "outer", member)


# The large workload's row: normal waves of 10 s and 2.5 m at mid tide.
LARGE_ROW = Member(0, SHAPES[3], 0.0, 10.0, 2.5, -0.1)


def large_iterations(scale: int) -> int:
    """Few enough iterations that the serial reference's run fits a window."""
    return 3 if scale <= 4 else 2 if scale <= 8 else 1


def write_large(directory: Path, scale: int, iterations: int | None, tiny: bool) -> None:
    """The outer grid refined scale times in directory, stopped after
    iterations, or on SWAN's default criteria if None. Its east boundary
    starts 4 coarse meshes from the shore at every scale, and its bottom grid
    keeps every digit of the mesh, so that every scale solves one problem."""
    base = SHAPES[3].tiny() if tiny else SHAPES[3]
    mx, my = base.outer[0] * scale, base.outer[1] * scale
    dx = 250.0 / scale
    directory.parent.mkdir(parents=True, exist_ok=True)
    with corpus_grids((mx, my), dx, (corpus.INNER_MX, corpus.INNER_MY), directory.parent):
        corpus.outer(directory.name, None, "FRICTION JONSWAP", root=directory.parent)
    edits = [
        ("SET LEVEL 0.500 NAUTICAL", f"SET LEVEL {LARGE_ROW.level:.3f} NAUTICAL"),
        (f" {dx:.1f} {dx:.1f} EXCEPTION", f" {dx:.4f} {dx:.4f} EXCEPTION"),
    ]
    if iterations is not None:
        edits.append(stop_after(iterations))
    if scale > 1:
        edits.append((f" IJ {mx} 4 {mx} {my} ", f" IJ {mx} {4 * scale} {mx} {my} "))
    edit_input(directory / "INPUT", edits)
    boundary(directory, LARGE_ROW)


def products(input_text: str) -> list[str]:
    """The files a run's TABLE, SPEC, NESTOUT and BLOCK commands write."""
    names = []
    for line in input_text.splitlines():
        if line.split(" ", 1)[0] in ("TABLE", "SPEC", "NESTOUT", "BLOCK"):
            quoted = re.findall(r"'([^']*)'", line)
            if quoted:
                names.append(quoted[-1])
    return names


def wet_fraction(directory: Path, level: float) -> float:
    """The share of the bottom grid's nodes wet at this water level."""
    text = (directory / "INPUT").read_text()
    match = re.search(r"READINP BOTTOM \S+ '([^']+)'", text)
    if match is None:
        raise Failure(f"{directory / 'INPUT'} reads no bottom")
    values = [float(v) for v in (directory / match.group(1)).read_text().split()]
    return round(sum(1 for v in values if v + level > WET) / len(values), 3)


def ensemble_members(workload: str, tiny: bool) -> list[Member]:
    if workload in ("ensemble", "tune"):
        return sample(1 if tiny else 6, 132)
    return sample(1 if tiny else 5, 133, WIND_SPEEDS)


def step(name: str, iterations: int | None, **extra: Any) -> dict[str, Any]:
    return {"dir": name, "iterations": iterations, **extra}


def workload_jobs(workload: str, tiny: bool) -> list[dict[str, Any]]:
    """The jobs of a workload, largest first, so that a batch ends with short
    jobs and its workers finish close together. Each step names the
    iterations it must run, or None for SWAN's default criteria."""
    jobs: list[dict[str, Any]] = []
    if workload in ("ensemble", "wind", "tune"):
        stop = TUNE_ITERATIONS if workload == "tune" else None
        for member in ensemble_members(workload, tiny):
            shape = member.shape.tiny() if tiny else member.shape
            jobs.append(
                {
                    "name": member.name,
                    "steps": [
                        step("outer", stop),
                        step("inner", stop, uses={"inner.nst": "outer"}),
                    ],
                    "nodes": shape.nodes(),
                    "member": {
                        "shape": shape.name,
                        "outer": list(shape.outer),
                        "inner": list(shape.inner),
                        "direction": member.direction,
                        "mean_direction": member.mean_direction,
                        "period": member.period,
                        "height": member.height,
                        "level": member.level,
                        "wind": member.wind,
                    },
                }
            )
    elif workload == "large":
        base = SHAPES[3].tiny() if tiny else SHAPES[3]
        for scale in (1, 2) if tiny else SCALES:
            mx, my = base.outer[0] * scale, base.outer[1] * scale
            k = large_iterations(scale)
            jobs.append(
                {
                    "name": f"s{scale:02d}",
                    "steps": [step("k0", 0), step(f"k{k}", k)],
                    "nodes": grid_nodes(mx, my),
                    "member": {"scale": scale, "outer": [mx, my], "iterations": k},
                }
            )
        mx, my = base.outer[0] * 2, base.outer[1] * 2
        jobs.append(
            {
                "name": "s02-conv",
                "steps": [step("conv", None)],
                "nodes": grid_nodes(mx, my),
                "member": {"scale": 2, "outer": [mx, my], "iterations": None},
            }
        )
    else:
        raise Failure(f"no workload {workload!r}: ensemble, wind, tune or large")
    return sorted(jobs, key=lambda job: -job["nodes"])


def write_workload(workload: str, out: Path, tiny: bool) -> Path:
    directory = out / workload
    jobs = workload_jobs(workload, tiny)
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    members = {} if workload == "large" else {m.name: m for m in ensemble_members(workload, tiny)}
    for job in jobs:
        path = directory / job["name"]
        if workload == "large":
            for spec in job["steps"]:
                write_large(path / spec["dir"], job["member"]["scale"], spec["iterations"], tiny)
            level = LARGE_ROW.level
        else:
            stop = TUNE_ITERATIONS if workload == "tune" else None
            write_nested(path, members[job["name"]], tiny, stop)
            level = job["member"]["level"]
        for spec in job["steps"]:
            spec["products"] = products((path / spec["dir"] / "INPUT").read_text())
            spec["wet"] = wet_fraction(path / spec["dir"], level)
    manifest = {
        "workload": workload,
        "size": "tiny" if tiny else "study",
        "revision": revision(),
        "jobs": jobs,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return directory


def revision() -> str:
    output = command_output(["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty"])
    return output or "unknown"


# --- the machine --------------------------------------------------------------


def read(path: Path | str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_list(text: str | None) -> list[int]:
    """The CPUs of a list such as 0-3,8,10-11."""
    cpus: list[int] = []
    for part in (text or "").split(","):
        if "-" in part:
            first, last = part.split("-")
            cpus.extend(range(int(first), int(last) + 1))
        elif part.strip():
            cpus.append(int(part))
    return cpus


@dataclass
class Topology:
    """The logical CPUs of the performance cores (P), which run two threads
    each, and of the efficient cores (E), with each CPU's siblings."""

    p: list[int]
    e: list[int]
    siblings: dict[int, list[int]]

    def first(self, cpu: int) -> int:
        return min(self.siblings.get(cpu) or [cpu])

    def order(self, placement: str) -> list[int]:
        """The CPUs in the order a placement takes them: `physical` a thread of
        each P core, the E cores, then the P cores' second threads; `p-first`
        both threads of each P core, then the E cores; `e-first` the E cores,
        then the P cores' first threads and their second."""
        first = sorted({self.first(cpu) for cpu in self.p})
        second = [cpu for cpu in sorted(self.p) if cpu not in first]
        if placement == "physical":
            return [*first, *self.e, *second]
        if placement == "p-first":
            return [*sorted(self.p), *self.e]
        if placement == "e-first":
            return [*self.e, *first, *second]
        raise Failure(f"no placement {placement!r}: any, physical, p-first or e-first")


def topology(sys_root: Path = SYS) -> Topology:
    cpus = cpu_list(read(sys_root / "devices/system/cpu/online"))
    siblings = {
        cpu: cpu_list(read(sys_root / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
        for cpu in cpus
    }
    p = cpu_list(read(sys_root / "devices/cpu_core/cpus"))
    e = cpu_list(read(sys_root / "devices/cpu_atom/cpus"))
    return Topology(p or cpus, e, siblings)


def command_output(argv: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(list(argv), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digest(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


GPU_QUERY = (
    "name,compute_cap,driver_version,vbios_version,memory.total,pcie.link.gen.max,"
    "pcie.link.width.max,power.default_limit,power.limit,power.max_limit,clocks.max.sm,"
    "clocks.max.mem,persistence_mode,compute_mode"
)
# The build settings that a comparison's reader needs, from each tree's cache.
CACHE_KEYS = re.compile(
    r"^(CMAKE_BUILD_TYPE|CMAKE_\w+_FLAGS(_RELEASE)?|CMAKE_\w+_COMPILER|CMAKE_CUDA_ARCHITECTURES"
    r"|BARRACUDA_\w+):\w+=(.*)$",
    re.MULTILINE,
)


def csv_field(text: str | None, name: str) -> str | None:
    """A field, by name, of nvidia-smi's CSV: a header line and a line of values."""
    lines = (text or "").splitlines()
    if len(lines) < 2:
        return None
    header = [word.strip() for word in lines[0].split(",")]
    values = [word.strip() for word in lines[1].split(",")]
    return values[header.index(name)] if name in header and len(values) == len(header) else None


def power_state(sys_root: Path = SYS) -> dict[str, Any]:
    """Whether the host runs on AC power, each battery's state, and the power
    profile: its name, which the operator passes in BARRACUDA_POWER_PROFILE
    from `powerprofilesctl get`, since a container cannot ask the host's
    daemon, and what it sets on this host, the CPUs' energy preference."""
    mains: list[bool] = []
    batteries: dict[str, dict[str, str | None]] = {}
    supplies = sys_root / "class" / "power_supply"
    for supply in sorted(supplies.iterdir()) if supplies.is_dir() else []:
        kind = read(supply / "type")
        if kind == "Mains":
            mains.append(read(supply / "online") == "1")
        elif kind == "Battery":
            batteries[supply.name] = {
                "status": read(supply / "status"),
                "capacity": read(supply / "capacity"),
            }
    preferences = {
        read(path)
        for path in (sys_root / "devices" / "system" / "cpu").glob(
            "cpu[0-9]*/cpufreq/energy_performance_preference"
        )
    }
    return {
        "ac": any(mains) if mains else None,
        "batteries": batteries,
        "profile": os.environ.get("BARRACUDA_POWER_PROFILE"),
        "energy_performance_preference": sorted(p for p in preferences if p),
    }


def off_ac(measurement: Mapping[str, Any]) -> bool:
    """Whether the host ran on its batteries at a measurement's start or end."""
    return any(
        ((measurement.get(when) or {}).get("power") or {}).get("ac") is False
        for when in ("before", "after")
    )


def build_settings(root: Path = REPO_ROOT) -> dict[str, dict[str, str]]:
    settings = {}
    for tree in ("cpu/cpu-release", "cpu/ref-omp", "cuda/release-native"):
        cache = read(root / "build" / tree / "CMakeCache.txt") or ""
        settings[tree] = {m.group(1): m.group(3) for m in CACHE_KEYS.finditer(cache)}
    return settings


def machine(programs: Mapping[str, str], sys_root: Path = SYS) -> dict[str, Any]:
    """What the protocol records about the host, its settings and the builds."""
    cpu = sys_root / "devices/system/cpu"
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in (read("/proc/cpuinfo") or "").splitlines()
            if line.startswith("model name")
        ),
        None,
    )
    memory = {
        line.split(":")[0]: line.split(":")[1].strip()
        for line in (read("/proc/meminfo") or "").splitlines()
        if line.split(":")[0] in ("MemTotal", "SwapTotal")
    }
    tools = {
        "gfortran": ["gfortran-13", "--version"],
        "g++": ["g++-13", "--version"],
        "mpirun": ["mpirun", "--version"],
        "bcuda": [programs.get("bcuda", "bcuda"), "--version"],
    }
    top = topology(sys_root)
    shim = REPO_ROOT / "build" / "cpu" / "cpu-release" / "src" / "mathlib"
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "revision": revision(),
        "cpu": {
            "model": model,
            "p_cpus": top.p,
            "e_cpus": top.e,
            "siblings": {str(cpu): siblings for cpu, siblings in top.siblings.items()},
            "max_khz": {
                c: read(cpu / f"cpu{c}/cpufreq/cpuinfo_max_freq") for c in (*top.p, *top.e)
            },
            "governor": read(cpu / "cpu0/cpufreq/scaling_governor"),
            "energy_performance_preference": read(
                cpu / "cpu0/cpufreq/energy_performance_preference"
            ),
            "no_turbo": read(cpu / "intel_pstate/no_turbo"),
            "smt": read(cpu / "smt/control"),
            "affinity": sorted(os.sched_getaffinity(0)),
        },
        "memory": memory,
        "cgroup": {
            "memory_max": read(sys_root / "fs/cgroup/memory.max"),
            "cpu_max": read(sys_root / "fs/cgroup/cpu.max"),
            "cpus": read(sys_root / "fs/cgroup/cpuset.cpus.effective"),
        },
        "exclusive": os.environ.get("BARRACUDA_MEM") == EXCLUSIVE_MEMORY,
        "power": power_state(sys_root),
        "kernel": read("/proc/version"),
        "os": read("/etc/os-release"),
        "gpu": command_output([NVIDIA_SMI, f"--query-gpu={GPU_QUERY}", "--format=csv"]),
        "tools": {
            name: (command_output(argv) or "").splitlines()[:2] for name, argv in tools.items()
        },
        "programs": dict(programs),
        "sha256": {name: file_digest(Path(path)) for name, path in programs.items()},
        "shim_sha256": {
            name: file_digest(shim / f"libbarracuda_{name}.a") for name in ("libm", "mathlib")
        },
        "builds": build_settings(),
        "environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith(("OMP_", "OMPI_", "CUDA_", "BARRACUDA_"))
        },
    }


# --- configurations ------------------------------------------------------------

PROGRAMS = (
    "swan",
    "swan-omp",
    "swan-mpi",
    "swan-mpi-jac",
    "swan-mpi-omp",
    "bcuda-cpu",
    "bcuda-cuda",
)
MPI_PROGRAMS = ("swan-mpi", "swan-mpi-jac", "swan-mpi-omp")
THREADED = ("swan-omp", "swan-mpi-omp")
# The programs bound by the parity contract: the reference, and BarraCUDA.
PARITY = ("swan", "bcuda-cpu", "bcuda-cuda")
BINDS = ("none", "close", "spread", "core", "hwthread")


@dataclass(frozen=True)
class Pool:
    """Workers that run one program, each process with threads OpenMP
    threads and each MPI run with ranks processes. placement pins each worker
    to logical CPUs of its own, taken in the placement's order
    (Topology.order); `any` leaves the kernel to place them. bind is
    OMP_PROC_BIND (close or spread) for OpenMP, mpirun's --bind-to (core or
    hwthread) for MPI."""

    program: str
    workers: int = 1
    threads: int = 1
    ranks: int = 1
    placement: str = "any"
    bind: str = "none"

    def cpus(self) -> int:
        return self.workers * self.threads * self.ranks


@dataclass(frozen=True)
class Config:
    """A configuration: its pools, whether MPS runs, the jobs it runs as
    patterns of their names (all of them if none), its repetitions in all if
    fewer than the plan's, its family for choosing the best, and, in a plan of
    a later stage, the family and rank whose best it takes (best_of)."""

    name: str
    pools: tuple[Pool, ...]
    mps: bool = False
    jobs: tuple[str, ...] = ()
    note: str = ""
    reps: int | None = None
    family: str = ""
    best_of: str = ""
    rank: int = 1
    selected: str = ""

    def runs(self, job: Mapping[str, Any]) -> bool:
        return not self.jobs or any(fnmatch.fnmatch(job["name"], p) for p in self.jobs)

    def uses_gpu(self) -> bool:
        return any(pool.program == "bcuda-cuda" for pool in self.pools)

    def parity(self) -> bool:
        return all(pool.program in PARITY for pool in self.pools)

    def mpi(self) -> bool:
        return any(pool.program in MPI_PROGRAMS for pool in self.pools)

    def cpus(self) -> int:
        return sum(pool.cpus() for pool in self.pools if pool.program != "bcuda-cuda")


def parse_config(data: Mapping[str, Any]) -> Config:
    name = data["name"]
    pools = tuple(Pool(**pool) for pool in data.get("pools", ()))
    for pool in pools:
        if pool.program not in PROGRAMS:
            raise Failure(f"{name}: no program {pool.program!r}")
        if pool.ranks != 1 and pool.program not in MPI_PROGRAMS:
            raise Failure(f"{name}: {pool.program} runs one process, not {pool.ranks}")
        if pool.threads != 1 and pool.program not in THREADED:
            raise Failure(f"{name}: {pool.program} has no OpenMP threads")
        if pool.bind not in BINDS:
            raise Failure(f"{name}: no binding {pool.bind!r}")
    if not pools and not data.get("best_of"):
        raise Failure(f"{name}: no pools, and not the best of a family")
    return Config(
        name,
        pools,
        data.get("mps", False),
        tuple(data.get("jobs", ())),
        data.get("note", ""),
        data.get("reps"),
        data.get("family", ""),
        data.get("best_of", ""),
        data.get("rank", 1),
    )


@dataclass
class Plan:
    """A workload's configurations, the size of inputs they run, how often to
    measure each, whether a measurement runs the whole workload or one job,
    how cool the CPU and GPU must be first (cpu_c and gpu_c degrees, waiting
    max_wait s), and the configurations of the serial reference that every
    run is checked against, the first of which runs first."""

    workload: str
    configs: list[Config]
    size: str = "study"
    reps: int = 3
    unit: str = "workload"
    cooldown: dict[str, float] = field(default_factory=dict)
    timeout: float = 4 * 3600.0
    baseline: list[str] = field(default_factory=lambda: ["swan"])
    digest: str = ""


def load_plan(path: Path) -> Plan:
    text = path.read_text()
    data = json.loads(text)
    configs = [parse_config(config) for config in data["configs"]]
    names = [config.name for config in configs]
    if len(set(names)) != len(names):
        raise Failure(f"{path}: a configuration name repeats")
    plan = Plan(
        data["workload"],
        configs,
        data.get("size", "study"),
        data.get("reps", 3),
        data.get("unit", "workload"),
        data.get("cooldown", {}),
        data.get("timeout", 4 * 3600.0),
        data.get("baseline", ["swan"]),
        hashlib.sha256(text.encode()).hexdigest(),
    )
    if plan.unit not in ("workload", "job"):
        raise Failure(f"{path}: unit is workload or job")
    if plan.size not in ("study", "tiny"):
        raise Failure(f"{path}: size is study or tiny")
    if not configs or configs[0].name != plan.baseline[0]:
        raise Failure(f"{path}: the first configuration must be the baseline, {plan.baseline[0]}")
    for name in plan.baseline:
        config = configs[names.index(name)] if name in names else None
        if config is None or [pool.program for pool in config.pools] != ["swan"]:
            raise Failure(f"{path}: baseline {name} must be a configuration of the swan program")
    return plan


def valid(measurement: Mapping[str, Any]) -> bool:
    """Whether a measurement counts, for choosing the best and for the
    results: every job completed and agreed where it must, nothing was left
    running or killed for memory, every GPU run attached to MPS where it
    should, and at study size, the measurement ran alone and on AC power,
    started cool and ran the whole workload."""
    m = measurement
    counts = (
        m["failed"] == 0
        and not m.get("parity_failures")
        and not m.get("leftover_processes")
        and not m["host"].get("oom_kills")
        and (not m["config"].get("mps") or m.get("mps_attached") == m.get("mps_expected"))
    )
    if m["size"] == "study":
        counts = (
            counts
            and m["exclusive"]
            and not off_ac(m)
            and m["cooldown"]["passed"]
            and not m.get("subset")
        )
    return bool(counts)


def identity(
    name: str, pools: Any, mps: bool, programs: Mapping[str, Any] | None
) -> tuple[str, str, bool, str]:
    """A configuration as it ran: its name, its pools, MPS, and its programs'
    digests, so that a name resolved to other pools, or rebuilt, is apart."""
    return name, json.dumps(pools, sort_keys=True), mps, json.dumps(programs, sort_keys=True)


def effective(measurement: Mapping[str, Any]) -> tuple[str, str, bool, str]:
    config = measurement["config"]
    return identity(
        config["name"], config["pools"], config.get("mps", False), measurement.get("programs")
    )


def programs_of(config: Config, digests: Mapping[str, str | None]) -> dict[str, str | None]:
    """The digests of the programs a configuration runs."""
    return {
        pool.program: digests.get("bcuda" if pool.program.startswith("bcuda") else pool.program)
        for pool in config.pools
    }


def score(measurements: Sequence[Mapping[str, Any]], unit: str) -> float:
    """A configuration's score from its valid measurements: jobs an hour, or
    for single runs minus the mean time of the run with iterations, so that
    more is better."""
    if unit == "workload":
        return statistics.fmean(m["jobs_per_hour"] for m in measurements)
    return -statistics.fmean(m["run_s"] for m in measurements)


def resolve(plan: Plan, sources: Sequence[tuple[str, Sequence[Mapping[str, Any]]]]) -> Plan:
    """The plan with each best_of entry replaced by the configuration of that
    family that scored best, or the rank-th best: its pools and MPS under the
    entry's name, jobs and repetitions. sources are named sets of records in
    order of precedence, such as a later stage's and an earlier one's: a
    family's configurations are ranked within the first source that measured
    it, never across sources. Only valid measurements of the plan's size and
    unit count, each configuration as it ran. A score within 1% of a better
    one wins if it uses fewer CPUs."""
    configs = []
    for config in plan.configs:
        if not config.best_of:
            configs.append(config)
            continue
        by_key: dict[tuple[str, str, bool, str], list[Mapping[str, Any]]] = {}
        origin = ""
        for name, records in sources:
            for record in records:
                if (
                    record.get("type") == "measurement"
                    and record["config"].get("family") == config.best_of
                    and record["size"] == plan.size
                    and record["unit"] == plan.unit
                    and valid(record)
                ):
                    by_key.setdefault(effective(record), []).append(record)
            if by_key:
                origin = name
                break
        if not by_key:
            raise Failure(f"{config.name}: no valid measurement of family {config.best_of}")
        remaining = [
            (score(runs, plan.unit), key[0], runs[0]["config"]) for key, runs in by_key.items()
        ]
        ranked: list[tuple[float, str, Mapping[str, Any]]] = []
        while remaining:
            top = max(item[0] for item in remaining)
            # A near tie goes to the configuration with fewer CPUs.
            near = [item for item in remaining if top - item[0] <= 0.01 * abs(top)]
            pick = min(near, key=lambda item: (parse_config(item[2]).cpus(), -item[0]))
            ranked.append(pick)
            remaining.remove(pick)
        if config.rank > len(ranked):
            raise Failure(f"{config.name}: family {config.best_of} has {len(ranked)} candidates")
        best_score, best_name, best = ranked[config.rank - 1]
        chosen = parse_config(best)
        configs.append(
            Config(
                config.name,
                chosen.pools,
                chosen.mps,
                config.jobs,
                config.note,
                config.reps,
                config.best_of,
                selected=f"{best_name} ({best_score:.2f}, {origin})",
            )
        )
    return replace(plan, configs=configs)


def placements(config: Config, top: Topology) -> list[list[list[int]] | None]:
    """Each pool's workers' CPUs, or None for a pool the kernel places. The
    pinned pools take CPUs in turn in the first pinned pool's order. An MPI
    pool bound to cores needs a core a rank: no two of its CPUs may share one."""
    pinned = [pool for pool in config.pools if pool.placement != "any"]
    orders = [top.order(pool.placement) for pool in pinned]
    order = orders[0] if orders else []
    taken = 0
    result: list[list[list[int]] | None] = []
    for pool in config.pools:
        if pool.placement == "any":
            result.append(None)
            continue
        per = pool.threads * pool.ranks
        need = per * pool.workers
        if taken + need > len(order):
            raise Failure(
                f"{config.name}: {need} CPUs for {pool.program}, {len(order) - taken} left"
            )
        cpus = [order[taken + w * per : taken + (w + 1) * per] for w in range(pool.workers)]
        if pool.program in MPI_PROGRAMS and pool.bind == "core":
            cores = [top.first(cpu) for worker in cpus for cpu in worker]
            if len(set(cores)) != len(cores):
                raise Failure(f"{config.name}: binding to cores needs one CPU a core; use hwthread")
        result.append(cpus)
        taken += need
    return result


def default_programs(root: Path = REPO_ROOT) -> dict[str, str]:
    build = root / "build"
    feasibility = build / "feasibility"
    return {
        "swan": str(build / "cpu" / "cpu-release" / "bin" / "swan-ref"),
        "swan-omp": str(build / "cpu" / "ref-omp" / "bin" / "swan-ref"),
        "swan-mpi": str(feasibility / "mpi" / "swan.exe"),
        "swan-mpi-jac": str(feasibility / "mpi-jac" / "swan.exe"),
        "swan-mpi-omp": str(feasibility / "mpi-openmp" / "swan.exe"),
        "bcuda": str(build / "cuda" / "release-native" / "bin" / "bcuda"),
    }


MPS = {
    "CUDA_MPS_PIPE_DIRECTORY": "/tmp/bench-mps-pipe",
    "CUDA_MPS_LOG_DIRECTORY": "/tmp/bench-mps-log",
}
# Pins an MPI process to its rank's CPUs, the rank-th word of
# BENCH_RANK_CPUS, and runs the program.
PIN_RANK = (
    'cpus=$(echo "$BENCH_RANK_CPUS" | cut -d" " -f"$((OMPI_COMM_WORLD_LOCAL_RANK + 1))"); '
    'exec taskset -c "$cpus" "$@"'
)


def executable(pool: Pool, programs: Mapping[str, str]) -> str:
    return programs["bcuda" if pool.program.startswith("bcuda") else pool.program]


def command(
    pool: Pool,
    programs: Mapping[str, str],
    cpus: Sequence[int] | None,
    mps: bool,
    top: Topology,
    program: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """The command line and environment of one run of a pool's program, or
    of program instead (the affinity probe) with the same placement."""
    env = {"OMP_NUM_THREADS": str(pool.threads)}
    run = list(program) if program else [executable(pool, programs)]
    if pool.program in MPI_PROGRAMS:
        # Shared memory only: one host, and no network transport to probe.
        # Each process pins itself to its rank's CPUs: Open MPI 4.1.6 binds
        # no process to a core of its own within --cpu-set, and cannot bind
        # memory in a container.
        argv = [
            "mpirun",
            "-np",
            str(pool.ranks),
            "--mca",
            "pml",
            "ob1",
            "--mca",
            "btl",
            "self,vader",
            "--use-hwthread-cpus",
            "--bind-to",
            "none",
        ]
        if cpus and pool.bind in ("core", "hwthread"):
            ranks = []
            for rank in range(pool.ranks):
                own = cpus[rank * pool.threads : (rank + 1) * pool.threads]
                if pool.bind == "core":
                    own = sorted({s for c in own for s in top.siblings.get(c) or [c]})
                ranks.append(",".join(str(c) for c in own))
            env["BENCH_RANK_CPUS"] = " ".join(ranks)
            return [*argv, "-x", "BENCH_RANK_CPUS", "/bin/sh", "-c", PIN_RANK, "sh", *run], env
        run = [*argv, *run]
    elif pool.program in ("bcuda-cpu", "bcuda-cuda") and not program:
        run += ["--backend", pool.program.removeprefix("bcuda-")]
    if pool.program == "swan-omp" and pool.bind in ("close", "spread"):
        env |= {"OMP_PROC_BIND": pool.bind, "OMP_PLACES": "threads"}
    if pool.program == "bcuda-cuda" and mps:
        env |= MPS
    if cpus:
        run = ["taskset", "-c", ",".join(str(cpu) for cpu in cpus), *run]
    return run, env


def preflight(config: Config, programs: Mapping[str, str]) -> None:
    """Fails at once if a program, or a tool the configuration needs, is missing."""
    needed = [executable(pool, programs) for pool in config.pools]
    needed += ["mpirun"] if config.mpi() else []
    needed += ["taskset"] if any(pool.placement != "any" for pool in config.pools) else []
    needed += [MPS_CONTROL] if config.mps else []
    for tool in needed:
        if shutil.which(tool) is None:
            raise Failure(f"{config.name}: {tool} is not an executable program")


# --- the host's state ----------------------------------------------------------------

# The power limit that the driver enforces, beside its default: on this
# laptop GPU nvidia-smi cannot set the limit (power.limit reads [N/A]).
GPU_SAMPLE = (
    "timestamp,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw.average,"
    "clocks_event_reasons.active,pstate,enforced.power.limit,power.default_limit"
)
# NVML's clock event reasons: the power cap and power brake, heat (software
# and hardware), and the hardware slowdown that may be either.
POWER_REASONS, HEAT_REASONS, HW_SLOWDOWN = 0x4 | 0x80, 0x20 | 0x40, 0x8


def cpu_temperature(sys_root: Path = SYS) -> float | None:
    """The CPU package's temperature, degrees C."""
    for zone in sorted(sys_root.glob("class/thermal/thermal_zone*")):
        if read(zone / "type") == "x86_pkg_temp":
            value = read(zone / "temp")
            return int(value) / 1000.0 if value else None
    return None


def gpu_temperature(gpu_id: str | None = None) -> float | None:
    """The temperature of GPU gpu_id, as nvidia-smi numbers it, or of the
    first GPU."""
    query = [NVIDIA_SMI, "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    output = command_output(query + ([f"--id={gpu_id}"] if gpu_id is not None else []))
    return float(output.splitlines()[0]) if output else None


def gpu_processes() -> str | None:
    """Processes on the GPU, as nvidia-smi lists them (empty if none), or
    None if nvidia-smi cannot say."""
    return command_output(
        [NVIDIA_SMI, "--query-compute-apps=pid,used_memory,name", "--format=csv,noheader"]
    )


def cgroup_stat(sys_root: Path, name: str) -> dict[str, int]:
    return {
        line.split()[0]: int(line.split()[1])
        for line in (read(sys_root / "fs/cgroup" / name) or "").splitlines()
        if len(line.split()) == 2 and line.split()[1].isdigit()
    }


class Sampler:
    """Samples the host while a measurement runs, each interval: the
    container's memory, anonymous (programs' own) and in all (with the file
    cache), the CPU package's temperature and the cores' clocks here; the
    GPU's memory, temperature, clocks, power and throttling through
    nvidia-smi, which samples in a process of its own. It also reads the
    container's out-of-memory kills, and the CPU package's energy counter
    where it can. Sampled peaks are lower bounds of the true ones."""

    def __init__(self, gpu_log: Path, interval: float = 1.0, sys_root: Path = SYS) -> None:
        self.gpu_log, self.interval, self.sys_root = gpu_log, interval, sys_root
        self.samples: list[dict[str, Any]] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.gpu: subprocess.Popen[bytes] | None = None
        self.top = topology(sys_root)
        self.edges: list[dict[str, Any]] = []

    def sample(self) -> dict[str, Any]:
        cpu = self.sys_root / "devices/system/cpu"

        def mhz(cpus: Sequence[int]) -> float | None:
            values = [read(cpu / f"cpu{c}/cpufreq/scaling_cur_freq") for c in cpus]
            numbers = [int(value) for value in values if value]
            return round(sum(numbers) / len(numbers) / 1000.0) if numbers else None

        current = read(self.sys_root / "fs/cgroup/memory.current")
        stat = cgroup_stat(self.sys_root, "memory.stat")
        return {
            "t": time.monotonic(),
            "memory": int(current) if current else None,
            "anon": stat.get("anon"),
            "cpu_c": cpu_temperature(self.sys_root),
            "p_mhz": mhz(self.top.p),
            "e_mhz": mhz(self.top.e),
        }

    def counters(self) -> dict[str, Any]:
        rapl = self.sys_root / "class/powercap/intel-rapl:0"
        energy, limit = read(rapl / "energy_uj"), read(rapl / "max_energy_range_uj")
        return {
            "t": time.monotonic(),
            "energy_uj": int(energy) if energy else None,
            "energy_range_uj": int(limit) if limit else None,
            "oom_kills": cgroup_stat(self.sys_root, "memory.events").get("oom_kill"),
        }

    def loop(self) -> None:
        while not self.done.wait(self.interval):
            self.samples.append(self.sample())

    def __enter__(self) -> Sampler:
        self.edges.append(self.counters())
        self.samples.append(self.sample())
        if shutil.which(NVIDIA_SMI):
            with self.gpu_log.open("wb") as log:
                self.gpu = subprocess.Popen(
                    [
                        NVIDIA_SMI,
                        f"--query-gpu={GPU_SAMPLE}",
                        "--format=csv,noheader,nounits",
                        f"--loop-ms={int(self.interval * 1000)}",
                    ],
                    stdout=log,
                    stderr=subprocess.DEVNULL,
                )
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.done.set()
        self.thread.join()
        self.samples.append(self.sample())
        self.edges.append(self.counters())
        if self.gpu is not None:
            self.gpu.terminate()
            try:
                self.gpu.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.gpu.kill()
                self.gpu.wait()

    def summary(self) -> dict[str, Any]:
        def stats(key: str) -> dict[str, float] | None:
            values = [s[key] for s in self.samples if s.get(key) is not None]
            return (
                {"mean": round(statistics.fmean(values), 2), "max": max(values)} if values else None
            )

        start, end = self.edges[0], self.edges[-1]
        joules = None
        if start["energy_uj"] is not None and end["energy_uj"] is not None:
            delta = end["energy_uj"] - start["energy_uj"]
            if delta < 0 and start["energy_range_uj"]:
                delta += start["energy_range_uj"]
            joules = delta / 1e6
        ooms = None
        if start["oom_kills"] is not None and end["oom_kills"] is not None:
            ooms = end["oom_kills"] - start["oom_kills"]
        text = self.gpu_log.read_text() if self.gpu_log.is_file() else ""
        peak = read(self.sys_root / "fs/cgroup/memory.peak")
        return {
            "samples": len(self.samples),
            "memory_bytes": stats("memory"),
            "anon_bytes": stats("anon"),
            "cpu_package_c": stats("cpu_c"),
            "p_core_mhz": stats("p_mhz"),
            "e_core_mhz": stats("e_mhz"),
            "cpu_package_joules": joules,
            "oom_kills": ooms,
            # Kernel 6.8 cannot reset memory.peak: it is the container's
            # peak since it started, a bound on every measurement so far.
            "container_peak_since_start_bytes": int(peak) if peak and peak.isdigit() else None,
            "gpu": gpu_summary(text, end["t"] - start["t"], self.interval),
        }


def gpu_time(text: str) -> float | None:
    try:
        return datetime.datetime.strptime(text, "%Y/%m/%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def gpu_summary(text: str, duration: float, interval: float) -> dict[str, Any] | None:
    """nvidia-smi's samples summed up, each field from the samples that have
    it: peak memory in MiB, temperature, clocks, the share of samples slowed
    by the power cap or brake, by heat, or by a hardware slowdown, and the
    energy integrated over the samples' own times, given only if they cover
    nine tenths of the measurement. No hardware counter gives the energy on
    this GPU."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 10:
            continue
        reasons = fields[6]
        rows.append(
            {
                "t": gpu_time(fields[0]),
                "memory": number(fields[1]),
                "temp": number(fields[2]),
                "sm": number(fields[3]),
                "power": number(fields[5]),
                "reasons": int(reasons, 16) if re.fullmatch(r"0x[0-9a-fA-F]+", reasons) else None,
                "limit": number(fields[8]),
                "default": number(fields[9]),
            }
        )
    if not rows:
        return None

    def values(key: str) -> list[float]:
        return [row[key] for row in rows if row[key] is not None]

    def share(mask: int) -> float | None:
        reasons = [int(r) for r in values("reasons")]
        return round(sum(1 for r in reasons if r & mask) / len(reasons), 3) if reasons else None

    energy, covered = 0.0, 0.0
    # A reading counts until the next sample if that came on time: a missing
    # reading, or a late sample, leaves a gap in the coverage.
    for row, following in zip(rows, rows[1:], strict=False):
        if row["t"] is None or following["t"] is None or row["power"] is None:
            continue
        step = following["t"] - row["t"]
        if 0.0 < step <= 1.5 * interval:
            energy += row["power"] * step
            covered += step
    memory, temp, sm = values("memory"), values("temp"), values("sm")
    limits, defaults = values("limit"), values("default")
    return {
        "samples": len(rows),
        "power_limit_w": [min(limits), max(limits)] if limits else None,
        "default_limit_w": max(defaults) if defaults else None,
        "memory_mib_max": max(memory) if memory else None,
        "temp_c_max": max(temp) if temp else None,
        "temp_c_mean": round(statistics.fmean(temp), 1) if temp else None,
        "sm_mhz_mean": round(statistics.fmean(sm)) if sm else None,
        "power_w_mean": round(statistics.fmean(values("power")), 1) if values("power") else None,
        "energy_j": round(energy, 1) if duration > 0 and covered >= 0.9 * duration else None,
        "covered_s": round(covered, 1),
        "power_capped": share(POWER_REASONS),
        "heat_slowed": share(HEAT_REASONS),
        "hw_slowdown": share(HW_SLOWDOWN),
    }


def cool_down(
    limits: Mapping[str, float],
    sys_root: Path = SYS,
    poll: float = 5.0,
    stable: int = 3,
    gpu_id: str | None = None,
) -> dict[str, Any]:
    """Waits until the CPU package is at most cpu_c and the GPU (gpu_id, or
    the first) at most gpu_c degrees for stable readings in a row, or
    max_wait seconds pass. A sensor that a limit needs and that cannot be
    read never passes."""
    start = time.monotonic()
    wait = limits.get("max_wait", 0.0)
    cpu = gpu = None
    calm = 0
    while True:
        cpu = cpu_temperature(sys_root)
        gpu = gpu_temperature(gpu_id) if "gpu_c" in limits else None
        ok = all(
            value is not None and value <= limits[key]
            for key, value in (("cpu_c", cpu), ("gpu_c", gpu))
            if key in limits
        )
        calm = calm + 1 if ok else 0
        if calm >= stable or not limits or time.monotonic() - start >= wait:
            break
        time.sleep(poll)
    return {
        "waited_s": round(time.monotonic() - start, 1),
        "passed": calm >= stable or not limits,
        "cpu_c": cpu,
        "gpu_c": gpu,
    }


# --- running jobs -------------------------------------------------------------------


@dataclass
class Task:
    """A job, the directory it runs in, the files staged in each step, and
    what its run recorded."""

    job: dict[str, Any]
    directory: Path
    inputs: dict[str, list[str]] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)


def descendants(pid: int) -> list[int]:
    """Every live process below pid, from /proc."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        text = read(stat)
        if text:
            # The command name, in parentheses, may hold spaces: split after it.
            fields = text.rsplit(")", 1)[-1].split()
            children.setdefault(int(fields[1]), []).append(int(stat.parent.name))
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def kill_tree(pid: int) -> None:
    """Kills a process and every process below it, an MPI run's ranks too,
    whichever process group they joined."""
    for process in [*descendants(pid), pid]:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def run_step(
    argv: Sequence[str], env: Mapping[str, str], cwd: Path, timeout: float
) -> dict[str, Any]:
    """Runs one step in cwd, its streams in .stdout and .stderr there, and
    returns its times, exit status, whether its time ran out, and the peak
    resident size of its largest process, KiB (wait4)."""
    with (cwd / ".stdout").open("wb") as out, (cwd / ".stderr").open("wb") as err:
        started, wall = time.monotonic(), time.time()
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env={**os.environ, **env},
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            kill_tree(process.pid)

        timer = threading.Timer(timeout, expire)
        timer.start()
        _, status, usage = os.wait4(process.pid, 0)
        ended = time.monotonic()
        timer.cancel()
        process.returncode = os.waitstatus_to_exitcode(status)
    return {
        "pid": process.pid,
        "start": started,
        "wall_start": wall,
        "seconds": round(ended - started, 4),
        "status": process.returncode,
        "timed_out": expired.is_set(),
        "maxrss_kib": usage.ru_maxrss,
    }


FAILED = ("Severe error", "** Error", "No start of computation")
# SWAN's last word on convergence: the share of wet points that met the
# criteria, and the share required.
ACCURACY = re.compile(r"accuracy OK in\s+([\d.]+) % of wet grid points \(\s*([\d.]+) % required\)")


def check_step(cwd: Path, spec: Mapping[str, Any], result: Mapping[str, Any]) -> list[str]:
    """Why a step did not complete, or nothing: it must exit with status 0,
    end normally (norm_end), print none of the study's failure markers in
    any process's PRINT, write every product it asks for, and run the
    iterations it should."""
    problems = []
    if result["timed_out"]:
        problems.append("timed out")
    if result["status"] != 0:
        problems.append(f"exit status {result['status']}")
    if not (cwd / "norm_end").is_file():
        problems.append("no norm_end")
    for printed in sorted(cwd.glob("PRINT*")):
        text = printed.read_text(errors="replace")
        problems += [f"{printed.name} says {marker!r}" for marker in FAILED if marker in text]
    for name in spec.get("products", ()):
        path = cwd / name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"no {name}")
    expected, counted = spec.get("iterations"), iterations(cwd)
    if expected is not None and counted != expected:
        problems.append(f"{counted} iterations, not {expected}")
    if expected is None and not counted:
        problems.append("no iterations")
    return problems


def accuracy(cwd: Path) -> list[float] | None:
    """The share of wet points that met SWAN's criteria at the last
    iteration, and the share required: a run to convergence that stopped
    short of it ran into the iteration limit."""
    printed = cwd / "PRINT" if (cwd / "PRINT").is_file() else cwd / "PRINT-001"
    found = ACCURACY.findall(printed.read_text(errors="replace")) if printed.is_file() else []
    return [float(found[-1][0]), float(found[-1][1])] if found else None


def run_job(task: Task, argv: Sequence[str], env: Mapping[str, str], timeout: float) -> None:
    """Runs a job's steps in turn, each in its own directory, linking the
    files a step reads from an earlier one, as the study does. A step that
    fails or runs out of time ends the job; checking comes after the clock."""
    steps = []
    started = time.monotonic()
    for spec in task.job["steps"]:
        cwd = task.directory / spec["dir"]
        for name, source in spec.get("uses", {}).items():
            os.symlink(Path("..") / source / name, cwd / name)
        result = run_step(argv, env, cwd, timeout)
        steps.append({"dir": spec["dir"], **result})
        if result["status"] != 0 or result["timed_out"]:
            break
    ended = time.monotonic()
    task.record |= {
        "start": started,
        "end": ended,
        "seconds": round(ended - started, 4),
        "steps": steps,
    }


def check_job(task: Task) -> None:
    """Checks a job that ran: each step's problems, iterations and accuracy,
    whether a run to convergence met SWAN's criteria or stopped at its
    iteration limit, and whether every step completed."""
    for spec, step in zip(task.job["steps"], task.record["steps"], strict=False):
        cwd = task.directory / spec["dir"]
        reached = accuracy(cwd)
        step |= {
            "problems": check_step(cwd, spec, step),
            "iterations": iterations(cwd),
            "accuracy": reached,
            "converged": None
            if spec.get("iterations") is not None or reached is None
            else reached[0] >= reached[1],
        }
    steps = task.record["steps"]
    task.record["ok"] = len(steps) == len(task.job["steps"]) and not any(
        s["problems"] for s in steps
    )


def run_pools(
    tasks: Sequence[Task],
    config: Config,
    cpus: Sequence[list[list[int]] | None],
    programs: Mapping[str, str],
    timeout: float,
    top: Topology,
) -> None:
    """Every pool's workers take the tasks in turn from one queue. A worker's
    exception stops the others taking more, and is raised here."""
    queue = list(reversed(tasks))
    lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(index: int, pool: Pool, number: int) -> None:
        try:
            placed = cpus[index]
            argv, env = command(pool, programs, placed[number] if placed else None, config.mps, top)
            while True:
                with lock:
                    if not queue or errors:
                        return
                    task = queue.pop()
                task.record |= {"pool": index, "worker": number, "argv": argv, "env": env}
                run_job(task, argv, env, timeout)
        except BaseException as error:  # noqa: BLE001  raised after the join
            with lock:
                errors.append(error)

    threads = [
        threading.Thread(target=worker, args=(index, pool, number))
        for index, pool in enumerate(config.pools)
        for number in range(pool.workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise Failure(f"{config.name}: a worker failed: {errors[0]!r}") from errors[0]


def mps_clients() -> set[int]:
    """The client processes the MPS control daemon has logged since its log
    was cleared; it logs each process's connections apart."""
    log = Path(MPS["CUDA_MPS_LOG_DIRECTORY"]) / "control.log"
    text = read(log) or ""
    return {int(pid) for pid in re.findall(r"new client (\d+)", text, re.IGNORECASE)}


@contextlib.contextmanager
def mps_daemon(enabled: bool) -> Iterator[None]:
    """Runs the CUDA MPS control daemon while a measurement needs it, with a
    fresh log, which counts the clients that came."""
    if not enabled:
        yield
        return
    env = {**os.environ, **MPS}
    for directory in MPS.values():
        shutil.rmtree(directory, ignore_errors=True)
        Path(directory).mkdir(parents=True)
    subprocess.run(
        [MPS_CONTROL, "-d"], env=env, stdin=subprocess.DEVNULL, check=True, timeout=MPS_TIMEOUT
    )
    try:
        yield
    finally:
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run([MPS_CONTROL], input=b"quit\n", env=env, timeout=MPS_TIMEOUT)
        deadline = time.monotonic() + MPS_TIMEOUT
        while time.monotonic() < deadline and any(
            "nvidia-cuda-mps" in (read(f"/proc/{pid}/comm") or "")
            for pid in (p.name for p in Path("/proc").glob("[0-9]*"))
        ):
            time.sleep(0.2)


def tail_free_rate(tasks: Sequence[Task], config: Config) -> float | None:
    """Jobs an hour if no worker ever waited, as when a long queue of the
    same mix keeps them all busy: each pool's workers over the mean time of
    its completed jobs. Jobs at a batch's end run with fewer beside them, a
    little faster, so this leans high."""
    rate = 0.0
    for index, pool in enumerate(config.pools):
        times = [
            t.record["seconds"]
            for t in tasks
            if t.record.get("pool") == index and t.record.get("ok")
        ]
        if not times:
            return None
        rate += pool.workers / statistics.fmean(times)
    return round(rate * 3600.0, 2)


# --- outputs ----------------------------------------------------------------------

# The one field that differs between two runs of the same program and inputs:
# the wall-clock time in PRINT's first line.
STARTED = re.compile(rb"(Execution started at )\d{8}\.\d{6}")
# An MPI run's processes' own print and error files.
RANK_FILE = re.compile(r"^(PRINT|Errfile|ERRPTS)-(\d{3})$")
LOGS = {"PRINT", "Errfile", "ERRPTS", "norm_end"}
STREAMS = {".stdout", ".stderr"}


def normalised(name: str, data: bytes) -> bytes:
    """The bytes compared: PRINT and standard output with the time of the
    run's start masked; everything else, every byte as written."""
    if name in ("PRINT", ".stdout"):
        return STARTED.sub(rb"\1YYYYMMDD.HHMMSS", data)
    return data


def outputs(directory: Path, mpi: bool = False) -> tuple[dict[str, Path], list[str]]:
    """A run's files by name, its streams as .stdout and .stderr, and of an
    MPI run the other processes' print and error files apart, the first
    process's standing for the serial run's. Linked inputs are left out."""
    files: dict[str, Path] = {}
    ranks: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        name = str(path.relative_to(directory))
        rank = RANK_FILE.match(name) if mpi else None
        if rank and rank.group(2) != "001":
            ranks.append(name)
            continue
        files[rank.group(1) if rank else name] = path
    return files, ranks


def digests(directory: Path, mpi: bool = False) -> dict[str, str]:
    files, _ = outputs(directory, mpi)
    return {
        name: hashlib.sha256(normalised(name, path.read_bytes())).hexdigest()
        for name, path in files.items()
    }


def category(name: str, inputs: Sequence[str], made: Sequence[str]) -> str:
    """input, output (the products), log, config (swaninit), stream or other."""
    if name in made:
        return "output"
    if name in inputs:
        return "input"
    if name in LOGS:
        return "log"
    if name in STREAMS:
        return "stream"
    if name == "swaninit":
        return "config"
    return "other"


NUMBER = re.compile(rb"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")


def numbers(data: bytes) -> list[float]:
    return [float(token.replace(b"D", b"E").replace(b"d", b"e")) for token in NUMBER.findall(data)]


def spectra(data: bytes) -> tuple[list[str], list[list[float] | str]] | None:
    """A SWAN spectral file's header, word by word (its locations,
    frequencies, directions and their conventions, quantities and units),
    and its spectra location by location: densities decoded with each
    location's FACTOR, ZERO, NODATA, or TRUNCATED for a block cut short or
    broken. None if it is not one."""
    lines = data.decode(errors="replace").splitlines()
    if not lines or not lines[0].startswith("SWAN"):
        return None
    counts: dict[str, int] = {}
    body = 0
    for i, line in enumerate(lines):
        key = line.split()[0] if line.split() else ""
        if key in ("AFREQ", "RFREQ", "NDIR", "CDIR") and i + 1 < len(lines):
            counts["freq" if key.endswith("FREQ") else "dir"] = int(lines[i + 1].split()[0])
        if "exception value" in line:
            body = i + 1
            break
    values = " ".join(lines[body:]).split()
    size = counts.get("freq", 0) * counts.get("dir", 0)
    result: list[list[float] | str] = []
    i = 0
    while i < len(values):
        if values[i] == "FACTOR":
            factor = number(values[i + 1]) if i + 1 < len(values) else None
            block = values[i + 2 : i + 2 + size]
            if (
                factor is None
                or len(block) < size
                or not all(v.lstrip("-").isdigit() for v in block)
            ):
                result.append("TRUNCATED")
                break
            result.append([factor * int(v) for v in block])
            i += 2 + size
        elif values[i] in ("ZERO", "NODATA"):
            result.append(values[i])
            i += 1
        else:
            i += 1
    return " ".join(lines[:body]).split(), result


def table(data: bytes) -> list[list[float]] | None:
    """A NOHEAD table's rows of numbers, or None if it is not all numbers."""
    rows = []
    for line in data.decode(errors="replace").splitlines():
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:
            return None
    return rows


def differences(name: str, a: bytes, b: bytes) -> dict[str, Any]:
    """How two versions of a file differ: a spectral file location by
    location, its densities decoded; a table quantity by quantity, counting
    SWAN's exception values (-9 and below); anything else by its first
    differing line and its numbers taken in order."""
    sa, sb = spectra(a), spectra(b)
    if sa is not None and sb is not None:
        (head_a, spec_a), (head_b, spec_b) = sa, sb
        differ, largest, relative, markers = 0, 0.0, 0.0, 0
        for x, y in zip(spec_a, spec_b, strict=False):
            if isinstance(x, str) or isinstance(y, str):
                # A truncated location never matches, not even another.
                markers += x != y or x == "TRUNCATED"
                continue
            for p, q in zip(x, y, strict=False):
                if p != q:
                    differ += 1
                    largest = max(largest, abs(p - q))
                    relative = max(relative, abs(p - q) / max(abs(p), abs(q)))
        return {
            "kind": "spectra",
            "header_differs": head_a != head_b,
            "locations": [len(spec_a), len(spec_b)],
            "values_differ": differ,
            "max_abs": largest,
            "max_rel": relative,
            "zero_or_nodata_differ": markers,
        }
    ta, tb = table(a), table(b)
    if ta is not None and tb is not None:
        columns: dict[int, dict[str, float]] = {}
        for row_a, row_b in zip(ta, tb, strict=False):
            for c, (p, q) in enumerate(zip(row_a, row_b, strict=False)):
                entry = columns.setdefault(c, {"differ": 0, "max_abs": 0.0, "exceptions": 0})
                if (p <= -9.0) != (q <= -9.0):
                    entry["exceptions"] += 1
                elif p != q:
                    entry["differ"] += 1
                    entry["max_abs"] = max(entry["max_abs"], abs(p - q))
        ragged = sum(1 for row_a, row_b in zip(ta, tb, strict=False) if len(row_a) != len(row_b))
        return {"kind": "table", "rows": [len(ta), len(tb)], "ragged": ragged, "columns": columns}
    la, lb = a.splitlines(), b.splitlines()
    first = next(
        (i for i, (x, y) in enumerate(zip(la, lb, strict=False)) if x != y), min(len(la), len(lb))
    )
    x, y = numbers(a), numbers(b)
    pairs = [(p, q) for p, q in zip(x, y, strict=False) if p != q]
    return {
        "kind": "text",
        "first_line": first + 1,
        "lines": [len(la), len(lb)],
        "numbers": [len(x), len(y)],
        "numbers_differ": len(pairs),
        "max_rel": max((abs(p - q) / max(abs(p), abs(q)) for p, q in pairs), default=0.0),
    }


def numerically_equal(detail: Mapping[str, Any]) -> bool:
    if detail["kind"] == "spectra":
        return (
            not detail["header_differs"]
            and detail["values_differ"] == 0
            and detail["zero_or_nodata_differ"] == 0
            and detail["locations"][0] == detail["locations"][1]
        )
    if detail["kind"] == "table":
        return (
            detail["rows"][0] == detail["rows"][1]
            and detail["ragged"] == 0
            and all(c["differ"] == 0 and c["exceptions"] == 0 for c in detail["columns"].values())
        )
    return detail["numbers"][0] == detail["numbers"][1] and detail["numbers_differ"] == 0


def compare_runs(
    baseline: Path,
    other: Path,
    mpi: bool = False,
    made: Sequence[str] = (),
    inputs: Sequence[str] = (),
) -> dict[str, Any]:
    """Two runs of a step compared: each differing file with its category and
    how it differs, the files only one run has, an MPI run's other processes'
    files, the iterations, and three verdicts: strict (every file and both
    streams byte for byte after the one normalisation), outputs (the products
    byte for byte) and numbers (the products' numbers, spectra decoded)."""
    for directory in (baseline, other):
        if not directory.is_dir():
            raise Failure(f"no run in {directory}")
    a, _ = outputs(baseline)
    b, ranks = outputs(other, mpi)
    made = list(made) or [n for n in a if n.endswith((".tbl", ".sp2", ".nst", ".mat"))]
    differ = {}
    for name in sorted(set(a) & set(b)):
        x, y = normalised(name, a[name].read_bytes()), normalised(name, b[name].read_bytes())
        if x != y:
            differ[name] = {"category": category(name, inputs, made), **differences(name, x, y)}
    only_baseline, only_other = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    missing = [name for name in made if name not in b]
    return {
        "strict": not differ and not only_baseline and not only_other,
        "outputs": not missing and all(d["category"] != "output" for d in differ.values()),
        "numbers": not missing
        and all(d["category"] != "output" or numerically_equal(d) for d in differ.values()),
        "differ": differ,
        "only_baseline": only_baseline,
        "only_other": only_other,
        "rank_files": ranks,
        "iterations": [iterations(baseline), iterations(other)],
    }


def iterations(directory: Path) -> int | None:
    """The iterations PRINT reports; for an MPI run, its first process's."""
    first = directory / "PRINT-001"
    if not (directory / "PRINT").is_file() and first.is_file():
        text = first.read_text(errors="replace")
        return max((int(n) for n in swan_variant.ITERATION.findall(text)), default=0)
    return swan_variant.iterations(directory)


# --- measurements -------------------------------------------------------------------


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def load_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in paths
        if path.is_file()
        for line in path.read_text().splitlines()
        if line.strip()
    ]


@dataclass
class Setting:
    """What every measurement of a run of a plan shares: the inputs, each
    job's fingerprint and the programs' digests, whether the jobs are a
    subset of the workload, and the references found so far."""

    plan: Plan
    manifest: Mapping[str, Any]
    inputs: Path
    results: Path
    programs: Mapping[str, str]
    work: Path
    keep: bool = False
    sys_root: Path = SYS
    run_id: str = ""
    exclusive: bool = False
    subset: bool = False
    workload_digest: str = ""
    references: dict[str, str] = field(default_factory=dict)
    fingerprints: dict[str, str] = field(default_factory=dict)
    digests: dict[str, str | None] = field(default_factory=dict)

    @property
    def manifest_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()


def fingerprint(job: Mapping[str, Any], directory: Path, program: str) -> str:
    """A job's identity for its reference run: its manifest entry, its input
    files and the reference program."""
    digest = hashlib.sha256(json.dumps(job, sort_keys=True).encode())
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(f"{path.relative_to(directory)} {sha256(path)}\n".encode())
    digest.update((file_digest(Path(program)) or "").encode())
    return digest.hexdigest()


def reference_run(setting: Setting, job: str) -> Path:
    return setting.results / "reference" / f"{job}-{setting.fingerprints[job][:16]}"


def find_references(setting: Setting) -> None:
    """The reference run of each job: the first complete run of a baseline
    configuration of the same job, inputs and reference program in the
    records, its files kept."""
    for record in load_records([setting.results / "records.jsonl"]):
        if (
            record["type"] == "job"
            and record["config"] in setting.plan.baseline
            and record.get("ok")
            and record["job"] in setting.fingerprints
            and record.get("fingerprint") == setting.fingerprints[record["job"]]
            and reference_run(setting, record["job"]).is_dir()
        ):
            setting.references.setdefault(record["job"], record["measurement"])


def verify(setting: Setting, task: Task, config: Config, label: str) -> dict[str, Any] | None:
    """Compares a completed job with its reference run, outside the clock,
    step by step; keeps the first run of each configuration and job that
    differs. Returns the verdicts, or None if there is no reference yet."""
    reference = reference_run(setting, task.job["name"])
    if task.job["name"] not in setting.references:
        if config.name in setting.plan.baseline and task.record["ok"]:
            # A directory no record names is left from an interrupted run.
            shutil.rmtree(reference, ignore_errors=True)
            shutil.copytree(task.directory, reference, symlinks=True)
            setting.references[task.job["name"]] = label
            return {
                "strict": True,
                "outputs": True,
                "numbers": True,
                "iterations": True,
                "steps": [],
                "reference": label,
            }
        return None
    steps = []
    for spec in task.job["steps"]:
        steps.append(
            {
                "dir": spec["dir"],
                **compare_runs(
                    reference / spec["dir"],
                    task.directory / spec["dir"],
                    config.mpi(),
                    spec.get("products", ()),
                    task.inputs.get(spec["dir"], ()),
                ),
            }
        )
    verdict: dict[str, Any] = {
        key: all(s[key] for s in steps) and len(steps) == len(task.record["steps"])
        for key in ("strict", "outputs", "numbers")
    }
    verdict["iterations"] = all(s["iterations"][0] == s["iterations"][1] for s in steps)
    verdict |= {"steps": steps, "reference": setting.references[task.job["name"]]}
    if not verdict["strict"]:
        kept = setting.results / "differences" / config.name / task.job["name"]
        if not kept.exists():
            shutil.copytree(task.directory, kept, symlinks=True)
    return verdict


def measure(
    setting: Setting, config: Config, rep: int, position: int, jobs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """One measurement: jobs on one configuration, then their checks."""
    plan = setting.plan
    single = plan.unit == "job"
    label = f"{setting.run_id}/{config.name}/r{rep}" + (f"/{jobs[0]['name']}" if single else "")
    missing = [job["name"] for job in jobs if job["name"] not in setting.references]
    if missing and config.name not in plan.baseline:
        raise Failure(
            f"{label}: no reference run of {', '.join(missing)}; measure {plan.baseline[0]} first"
        )
    top = topology(setting.sys_root)
    cpus = placements(config, top)
    preflight(config, setting.programs)
    work = setting.work / label.replace("/", "-")
    tasks = []
    for job in jobs:
        task = Task(dict(job), work / job["name"])
        shutil.rmtree(task.directory, ignore_errors=True)
        shutil.copytree(setting.inputs / job["name"], task.directory)
        task.inputs = {
            spec["dir"]: sorted(p.name for p in (task.directory / spec["dir"]).iterdir())
            for spec in job["steps"]
        }
        tasks.append(task)
    gate = cool_down(plan.cooldown, setting.sys_root)
    others = gpu_processes()
    if setting.exclusive and (others or (others is None and config.uses_gpu())):
        raise Failure(f"the GPU is not free before {label}: {others or 'nvidia-smi failed'}")
    before = {
        "load": os.getloadavg(),
        "gpu_processes": others,
        "power": power_state(setting.sys_root),
    }
    gpu_log = setting.results / "gpu" / f"{label.replace('/', '-')}.csv"
    gpu_log.parent.mkdir(parents=True, exist_ok=True)
    with mps_daemon(config.mps), Sampler(gpu_log, sys_root=setting.sys_root) as sampler:
        started, wall = time.monotonic(), time.time()
        run_pools(tasks, config, cpus, setting.programs, plan.timeout, top)
        makespan = time.monotonic() - started
        clients = mps_clients() if config.mps else None
    after = {"power": power_state(setting.sys_root)}
    leftovers = descendants(os.getpid())
    for pid in leftovers:
        kill_tree(pid)
    for task in tasks:
        check_job(task)
    done = [task for task in tasks if task.record["ok"]]
    # Every GPU run under MPS must have attached to its daemon as a client.
    gpu_runs = {
        step["pid"]
        for task in tasks
        if config.pools[task.record["pool"]].program == "bcuda-cuda"
        for step in task.record["steps"]
    }
    measurement: dict[str, Any] = {
        "type": "measurement",
        "id": label,
        "run": setting.run_id,
        "workload": plan.workload,
        "size": setting.manifest["size"],
        "manifest": setting.manifest_digest,
        # The whole workload's manifest, which windows of a split plan share.
        "workload_manifest": setting.workload_digest or setting.manifest_digest,
        "subset": not single and (setting.subset or len(tasks) < len(setting.manifest["jobs"])),
        "fingerprints": [setting.fingerprints.get(task.job["name"]) for task in tasks],
        "plan": plan.digest,
        "baseline": plan.baseline[0],
        "unit": plan.unit,
        "config": asdict(config),
        "programs": programs_of(config, setting.digests),
        "rep": rep,
        "position": position,
        "wall_start": wall,
        "exclusive": setting.exclusive,
        "cooldown": gate,
        "before": before,
        "after": after,
        "makespan_s": round(makespan, 3),
        "run_s": tasks[0].record["steps"][-1]["seconds"] if single and done else None,
        "jobs": [task.job["name"] for task in tasks],
        "failed": len(tasks) - len(done),
        "jobs_per_hour": round(len(done) / makespan * 3600.0, 2),
        "tail_free_jobs_per_hour": tail_free_rate(tasks, config),
        "mps_clients": len(clients) if clients is not None else None,
        "mps_attached": len(gpu_runs & clients) if clients is not None else None,
        "mps_expected": len(gpu_runs) if config.mps else None,
        "leftover_processes": len(leftovers),
        "host": sampler.summary(),
    }
    parity_failures = []
    for task in tasks:
        for spec in task.record["steps"]:
            cwd = task.directory / spec["dir"]
            spec["digests"] = digests(cwd, config.mpi())
            spec["rank_files"] = outputs(cwd, config.mpi())[1]
            spec["start"] = round(spec["start"] - started, 4)
        task.record["start"] = round(task.record["start"] - started, 4)
        task.record["end"] = round(task.record["end"] - started, 4)
        verdict = verify(setting, task, config, label) if task.record["ok"] else None
        # The reference completes every job, so BarraCUDA and the reference
        # itself must too, and agree.
        if config.parity() and (
            verdict is None or not (verdict["strict"] and verdict["iterations"])
        ):
            parity_failures.append(task.job["name"])
        if not task.record["ok"]:
            kept = setting.results / "failures" / config.name / task.job["name"]
            if not kept.exists():
                shutil.copytree(task.directory, kept, symlinks=True)
        record = {
            "type": "job",
            "measurement": label,
            "run": setting.run_id,
            "manifest": setting.manifest_digest,
            "fingerprint": setting.fingerprints.get(task.job["name"]),
            "config": config.name,
            "rep": rep,
            "job": task.job["name"],
            "verdict": verdict,
            **task.record,
        }
        write_record(setting.results / "records.jsonl", record)
        if (
            setting.keep
            and not (setting.results / "kept" / config.name / task.job["name"]).exists()
        ):
            shutil.copytree(
                task.directory,
                setting.results / "kept" / config.name / task.job["name"],
                symlinks=True,
            )
    measurement["parity_failures"] = parity_failures
    shutil.rmtree(work, ignore_errors=True)
    write_record(setting.results / "records.jsonl", measurement)
    if parity_failures:
        raise Failure(
            f"{label}: {config.name} failed or differs from the serial reference in "
            f"{', '.join(parity_failures)}; its files are in {setting.results}"
            f"/differences or /failures, {config.name}"
        )
    return measurement


def orders(configs: Sequence[Config], rep: int) -> list[Config]:
    """The order of a repetition: the plan's, then reversed, then shuffled,
    so that no configuration keeps one neighbour; the first stays first in
    the first repetition, which makes the reference runs."""
    if rep == 1:
        return list(configs)
    if rep == 2:
        return list(reversed(configs))
    shuffled = list(configs)
    random.Random(rep).shuffle(shuffled)
    return shuffled


def schedule(
    plan: Plan, jobs: Sequence[Mapping[str, Any]], done: Mapping[tuple[str, str], int] | None = None
) -> list[tuple[int, int, Config, list[Mapping[str, Any]]]]:
    """(repetition, position, configuration, jobs) in the order to measure
    them; with the unit `job`, each job's repetitions together. A plan split
    over windows goes on where it stopped: each configuration's repetitions
    number on from those in done, by configuration and job, up to its own
    reps in all, and each round of the plan is ordered by its number in all
    the rounds, so that the order keeps alternating."""
    done = done or {}
    batches = [list(jobs)] if plan.unit == "workload" else [[job] for job in jobs]
    order = []
    for batch in batches:
        key = "" if plan.unit == "workload" else batch[0]["name"]
        runs = [config for config in plan.configs if any(config.runs(job) for job in batch)]
        rounds = max((done.get((config.name, key), 0) for config in runs), default=0)
        for rep in range(1, plan.reps + 1):
            eligible = [
                config
                for config in runs
                if config.reps is None or done.get((config.name, key), 0) + rep <= config.reps
            ]
            for position, config in enumerate(orders(eligible, rounds + rep)):
                order.append(
                    (
                        done.get((config.name, key), 0) + rep,
                        position,
                        config,
                        [job for job in batch if config.runs(job)],
                    )
                )
    return order


def done_reps(records: Sequence[Mapping[str, Any]], setting: Setting) -> dict[tuple[str, str], int]:
    """The valid repetitions already recorded of each configuration as the
    plan has it, with the programs as they are, on the same inputs, by job:
    anything else is measured again."""
    plan = setting.plan
    current = {
        config.name: identity(
            config.name,
            [asdict(pool) for pool in config.pools],
            config.mps,
            programs_of(config, setting.digests),
        )
        for config in plan.configs
    }
    done: dict[tuple[str, str], int] = {}
    for record in records:
        if (
            record.get("type") == "measurement"
            and valid(record)
            and effective(record) == current.get(record["config"]["name"])
            and record.get("fingerprints")
            == [setting.fingerprints.get(job) for job in record["jobs"]]
        ):
            key = (record["config"]["name"], record["jobs"][0] if plan.unit == "job" else "")
            done[key] = done.get(key, 0) + 1
    return done


def unresolved(plan: Plan) -> None:
    """Fails if a best_of entry has not taken a configuration yet."""
    names = [config.name for config in plan.configs if config.best_of and not config.pools]
    if names:
        raise Failure(f"{', '.join(names)}: best_of entries need --select-from")


def run_plan(setting: Setting, dry_run: bool) -> None:
    plan = setting.plan
    if setting.manifest["workload"] != plan.workload or setting.manifest["size"] != plan.size:
        raise Failure(
            f"{setting.inputs} holds {setting.manifest['size']} {setting.manifest['workload']}, "
            f"the plan runs {plan.size} {plan.workload}"
        )
    unresolved(plan)
    top = topology(setting.sys_root)
    records = load_records([setting.results / "records.jsonl"])
    setting.digests = {name: file_digest(Path(path)) for name, path in setting.programs.items()}
    setting.fingerprints = {
        job["name"]: fingerprint(job, setting.inputs / job["name"], setting.programs["swan"])
        for job in setting.manifest["jobs"]
    }
    if not dry_run:
        setting.results.mkdir(parents=True, exist_ok=True)
        (setting.results / f"machine-{setting.run_id}.json").write_text(
            json.dumps(machine(setting.programs, setting.sys_root), indent=1) + "\n"
        )
        find_references(setting)
    for rep, position, config, jobs in schedule(
        plan, setting.manifest["jobs"], done_reps(records, setting)
    ):
        cpus = placements(config, top)
        if dry_run:
            for index, pool in enumerate(config.pools):
                placed = cpus[index]
                argv, env = command(
                    pool, setting.programs, placed[0] if placed else None, config.mps, top
                )
                settings = " ".join(f"{name}={value}" for name, value in env.items())
                print(
                    f"{rep}.{position} {config.name} [{len(jobs)} jobs] pool {index}, "
                    f"{pool.workers} workers: {settings} {shlex.join(argv)}"
                )
            continue
        record = measure(setting, config, rep, position, jobs)
        print(
            f"{record['id']}: {record['makespan_s']:.1f} s, {record['failed']} failed, "
            f"cool-down {record['cooldown']['waited_s']} s"
            + ("" if record["cooldown"]["passed"] else " (not reached)"),
            flush=True,
        )


# --- the affinity check ----------------------------------------------------------------

PROBE = ["/bin/sh", "-c", "grep Cpus_allowed_list /proc/self/status"]


def affinity(setting: Setting) -> tuple[list[str], list[str]]:
    """Launches every worker of each configuration at once, with a probe
    that prints the CPUs it may run on in place of the program (for OpenMP,
    the program itself with OMP_DISPLAY_AFFINITY, which is why it takes
    tiny inputs only), and checks that each process, MPI process and thread
    reports, keeps to its worker's CPUs, and that no two MPI processes of a
    run share one. Returns the report and the breaches."""
    if setting.manifest["size"] != "tiny":
        raise Failure(f"affinity runs the programs on tiny inputs only, not {setting.inputs}")
    unresolved(setting.plan)
    top = topology(setting.sys_root)
    report, breaches = [], []
    first = setting.manifest["jobs"][0]
    for config in setting.plan.configs:
        cpus = placements(config, top)
        for index, pool in enumerate(config.pools):
            launched = []
            placed = cpus[index]
            omp = pool.program == "swan-omp"
            for number in range(pool.workers):
                own = placed[number] if placed else None
                directory = setting.work / "affinity" / f"{config.name}-{index}-{number}"
                shutil.rmtree(directory, ignore_errors=True)
                shutil.copytree(
                    setting.inputs / first["name"] / first["steps"][0]["dir"], directory
                )
                argv, env = command(pool, setting.programs, own, False, top, None if omp else PROBE)
                if omp:
                    env |= {"OMP_DISPLAY_AFFINITY": "TRUE", "OMP_AFFINITY_FORMAT": "affinity %A"}
                process = subprocess.Popen(
                    argv, cwd=directory, env={**os.environ, **env}, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True,
                )  # fmt: skip
                launched.append((own, process))
            for number, (own, process) in enumerate(launched):
                try:
                    out, _ = process.communicate(timeout=600)
                except subprocess.TimeoutExpired:
                    kill_tree(process.pid)
                    out, _ = process.communicate()
                masks = [
                    cpu_list(m)
                    for m in re.findall(r"(?:Cpus_allowed_list:|affinity)\s+([0-9,\-]+)", out)
                ]
                expected = (
                    sorted({s for c in own for s in (top.siblings.get(c) or [c])})
                    if own and pool.program in MPI_PROGRAMS and pool.bind == "core"
                    else sorted(own or [])
                )
                line = f"{config.name} pool {index} worker {number}: expected {expected or 'any'}, got {masks}"
                report.append(line)
                # A process prints its mask once, an MPI run once a process,
                # and OpenMP once a thread at least.
                reported = len(masks) >= pool.threads if omp else len(masks) == pool.ranks
                if process.returncode != 0 or not reported:
                    breaches.append(f"{line}: exit status {process.returncode}, {len(masks)} masks")
                elif own and any(not set(m) <= set(expected) for m in masks):
                    breaches.append(line)
                if (
                    own
                    and pool.program in MPI_PROGRAMS
                    and sum(len(m) for m in masks) != len({c for m in masks for c in m})
                ):
                    breaches.append(f"{line}: two ranks share CPUs")
    return report, breaches


# --- summary ------------------------------------------------------------------------

# Student's t at 97.5% by degrees of freedom; past 30, the normal 1.96 is
# within 2%.
STUDENT = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]  # fmt: skip


def mean_interval(values: Sequence[float]) -> tuple[float, float | None, float | None]:
    """The mean, half the width of its 95% confidence interval, and the
    coefficient of variation; no interval or variation from one value."""
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None, None
    sd = statistics.stdev(values)
    t = STUDENT[len(values) - 2] if len(values) - 1 <= len(STUDENT) else 1.96
    return mean, t * sd / math.sqrt(len(values)), sd / mean if mean else None


def shown(mean: float | None, half: float | None = None, digits: int = 1) -> str:
    if mean is None:
        return "–"
    return f"{mean:.{digits}f}" + (f" ± {half:.{digits}f}" if half is not None else "")


def host_cost(prices: Mapping[str, Any], gpu: bool, use: float = 1.0) -> float:
    """This host's cost an hour: its price over its life at a share of full
    use, and the electricity of its assumed draw."""
    host = prices["host"]
    hourly = host["price_usd"] / (host["life_years"] * 8760.0 * use)
    watts = host["watts_gpu_busy"] if gpu else host["watts_cpu_busy"]
    return hourly + watts / 1000.0 * prices["electricity"]["usd_per_kwh"]


def peak(runs: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [(m["host"].get(key) or {}).get("max") for m in runs]
    found = [v for v in values if v is not None]
    return max(found) / 2**30 if found else None


def verdicts(jobs: Sequence[Mapping[str, Any]]) -> str:
    """strict/outputs/numbers/iterations agreement over the runs that had a
    reference to compare with."""
    checked = [j["verdict"] for j in jobs if j.get("verdict") and j["verdict"].get("steps")]
    if not checked:
        return "–"
    counts = [
        sum(1 for v in checked if v.get(key))
        for key in ("strict", "outputs", "numbers", "iterations")
    ]
    return "/".join(str(c) for c in counts) + f" of {len(checked)}"


def labels(keys: Sequence[tuple[str, str, bool, str]]) -> dict[tuple[str, str, bool, str], str]:
    """Each configuration's name, numbered where one name ran as several."""
    names = [key[0] for key in keys]
    seen: dict[str, int] = {}
    result = {}
    for key in keys:
        seen[key[0]] = seen.get(key[0], 0) + 1
        result[key] = key[0] if names.count(key[0]) == 1 else f"{key[0]} ({seen[key[0]]})"
    return result


def throughput_table(
    measurements: Sequence[Mapping[str, Any]],
    jobs: Sequence[Mapping[str, Any]],
    prices: Mapping[str, Any] | None,
) -> list[str]:
    lines = [
        "| Configuration | Attempts | Valid | Makespan s | CV | Jobs/h | × swan, by window "
        "| Tail-free jobs/h | Peak anon GiB | GPU MiB | GPU capped power/heat | Hot starts "
        "| Agreement | Study h, tail-free/repeated | Study $, tail-free/repeated |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    keys = list(dict.fromkeys(effective(m) for m in measurements))
    names = labels(keys)
    costs = []
    for key in keys:
        runs = [m for m in measurements if effective(m) == key]
        good = [m for m in runs if valid(m)]
        ids = {m["id"] for m in runs}
        mine = [j for j in jobs if j["measurement"] in ids]
        hot = sum(1 for m in runs if not m["cooldown"]["passed"])
        makespan = makespan_ci = cv = rate = rate_ci = tail = None
        if good:
            makespan, makespan_ci, cv = mean_interval([m["makespan_s"] for m in good])
            rate, rate_ci, _ = mean_interval([m["jobs_per_hour"] for m in good])
            tails = [m["tail_free_jobs_per_hour"] for m in good if m["tail_free_jobs_per_hour"]]
            tail = statistics.fmean(tails) if tails else None
        # Each window's rate over its baseline's in the same window, where what
        # a window does to all its configurations cancels.
        ratios: list[float] = []
        for run in dict.fromkeys(m["run"] for m in good):
            base = [
                b["jobs_per_hour"]
                for b in measurements
                if b["run"] == run and b["config"]["name"] == b.get("baseline", "swan") and valid(b)
            ]
            if base:
                rates = [m["jobs_per_hour"] for m in good if m["run"] == run]
                ratios.append(statistics.fmean(rates) / statistics.fmean(base))
        paired, paired_ci, _ = mean_interval(ratios) if ratios else (None, None, None)
        gpus = [m["host"]["gpu"] for m in good if m["host"].get("gpu")]
        gpu_memory = max(
            (g["memory_mib_max"] for g in gpus if g.get("memory_mib_max") is not None), default=None
        )
        power = max(
            (g["power_capped"] for g in gpus if g.get("power_capped") is not None), default=None
        )
        heat = max(
            (g["heat_slowed"] for g in gpus if g.get("heat_slowed") is not None), default=None
        )
        hours: list[float] = []
        dollars: list[float] = []
        if runs[0]["workload"] == "ensemble" and runs[0]["size"] == "study" and tail and good:
            # The batch repeated: all the valid jobs over all their time.
            pooled = sum(len(m["jobs"]) for m in good) / sum(m["makespan_s"] for m in good) * 3600
            hours = [STUDY_JOBS / tail, STUDY_JOBS / pooled]
            if prices:
                gpu = any(pool["program"] == "bcuda-cuda" for pool in runs[0]["config"]["pools"])
                dollars = [h * host_cost(prices, gpu) for h in hours]
                # Every job of every attempt compared, and strict.
                agreed = len(mine) == sum(len(m["jobs"]) for m in runs) and all(
                    j.get("verdict") and j["verdict"]["strict"] and j["verdict"]["iterations"]
                    for j in mine
                )
                if agreed:
                    costs.append((dollars[1] / STUDY_JOBS, names[key]))
        lines.append(
            f"| {names[key]} | {len(runs)} | {len(good)} | {shown(makespan, makespan_ci)} | "
            f"{f'{cv:.1%}' if cv is not None else '–'} | {shown(rate, rate_ci)} | "
            f"{shown(paired, paired_ci, 2)} | "
            f"{shown(tail)} | {shown(peak(good, 'anon_bytes'), digits=2)} | "
            f"{gpu_memory if gpu_memory is not None else '–'} | "
            f"{f'{power:.0%}/{heat:.0%}' if power is not None and heat is not None else '–'} | "
            f"{hot} | {verdicts(mine)} | "
            f"{' / '.join(f'{h:.1f}' for h in hours) or '–'} | "
            f"{' / '.join(f'{d:.2f}' for d in dollars) or '–'} |"
        )
    lines += [
        "",
        "Attempts: every measurement. Valid: complete, agreeing where they must, every GPU run "
        "on MPS where it should be, and at study size exclusive, on AC power, cool-started and "
        "on the whole workload; the times, rates, memory and GPU columns are over the valid "
        "ones. Jobs/h: "
        "completed jobs over the makespan (measured). × swan, by window: in each window, the "
        "mean jobs/h over that of swan, the baseline, in the same window, then the mean over "
        "the windows (derived), so that a change a window brings to all its configurations "
        "cancels. Tail-free jobs/h: each pool's workers "
        "over the mean time of its completed jobs (derived). Agreement: runs strict, outputs, "
        "numbers and iterations equal to the reference, of the runs compared, all attempts. "
        f"Study h and $: the study's {STUDY_JOBS} jobs, in two scenarios, not bounds: at the "
        "tail-free rate, and as the measured batch repeated (projected, from valid study-size "
        "ensemble measurements only).",
    ]
    if prices and costs and prices.get("cloud"):
        best, name = min(costs)
        lines += [
            "",
            "Break-even rates, not measurements: the jobs an hour each instance must complete to "
            f"cost what {name}, the cheapest configuration that agreed strictly, does here as "
            f"its measured batch repeated (${best * 1000:.3f} a thousand jobs, projected).",
            "",
            "| Instance | $/h | Jobs/h to break even |",
            "|---|---|---|",
        ]
        for instance in prices["cloud"]:
            lines.append(
                f"| {instance['name']} | {instance['usd_per_hour']:.2f} | "
                f"{instance['usd_per_hour'] / best:.0f} |"
            )
    return lines


def runs_table(
    jobs: Sequence[Mapping[str, Any]], measurements: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Single runs: each job's end-to-end time on each configuration (its
    last step), and, for paired jobs, its incremental time an iteration:
    the last step's time less the first's (no iterations), over the
    iterations counted, measurement by measurement, valid ones only."""
    by_id = {m["id"]: m for m in measurements}
    names = labels(list(dict.fromkeys(effective(m) for m in measurements)))
    lines = [
        "| Job | Configuration | Attempts | Valid | End-to-end s | CV | Iterations "
        "| Incremental s an iteration | Largest process GiB | Peak anon GiB | GPU MiB | Agreement |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = dict.fromkeys((j["job"], effective(by_id[j["measurement"]])) for j in jobs)
    for job, key in rows:
        runs = [j for j in jobs if j["job"] == job and effective(by_id[j["measurement"]]) == key]
        good = [j for j in runs if j["ok"] and valid(by_id[j["measurement"]])]
        times = [j["steps"][-1]["seconds"] for j in good]
        mean, half, cv = mean_interval(times) if times else (None, None, None)
        increments = []
        for j in good:
            first, last = j["steps"][0], j["steps"][-1]
            if len(j["steps"]) == 2 and first["iterations"] == 0 and last["iterations"]:
                increments.append((last["seconds"] - first["seconds"]) / last["iterations"])
        inc, inc_half, _ = mean_interval(increments) if increments else (None, None, None)
        hosts = [by_id[j["measurement"]] for j in good]
        gpu = max(
            (
                m["host"]["gpu"]["memory_mib_max"]
                for m in hosts
                if (m["host"].get("gpu") or {}).get("memory_mib_max") is not None
            ),
            default=None,
        )
        rss = max((s["maxrss_kib"] for j in good for s in j["steps"]), default=0) / 2**20
        counts = sorted(
            {
                f"{s['iterations']}" + (" (limit)" if s.get("converged") is False else "")
                for j in runs
                for s in j["steps"]
            }
        )
        lines.append(
            f"| {job} | {names[key]} | {len(runs)} | {len(good)} | {shown(mean, half, 2)} | "
            f"{f'{cv:.1%}' if cv is not None else '–'} | {', '.join(counts)} | "
            f"{shown(inc, inc_half, 3)} | {rss:.2f} | {shown(peak(hosts, 'anon_bytes'), digits=2)} | "
            f"{gpu if gpu is not None else '–'} | {verdicts(runs)} |"
        )
    lines += [
        "",
        "End-to-end s: the run with the job's iterations (measured). Incremental s an iteration: "
        "less the paired run without iterations, which also skips work an iteration's first "
        "sweep sets up, over the iterations counted (derived). (limit): a run to convergence "
        "that stopped at SWAN's iteration limit.",
    ]
    return lines


NOISE_FLOOR = 0.03


def stage_noise(measurements: Sequence[Mapping[str, Any]]) -> list[str]:
    """Stage 1's noise and the families it leaves undecided (docs/benchmarks.md,
    Stage 1). In each window, the spread of the baseline's configuration (its
    pools, MPS and programs, under any name) over its valid measurements there:
    (max - min) / mean of their jobs an hour. The noise is the larger of
    NOISE_FLOOR and the largest spread; a family whose second-best
    configuration is within it of its best goes to stage 1b. Nothing if no
    window measured the baseline's configuration twice."""
    good = [m for m in measurements if valid(m)]
    spreads = []
    for run in dict.fromkeys(m["run"] for m in good):
        here = [m for m in good if m["run"] == run]
        bases = [m for m in here if m["config"]["name"] == m.get("baseline", "swan")]
        if not bases:
            continue
        same = [m for m in here if effective(m)[1:] == effective(bases[0])[1:]]
        if len(same) > 1:
            rates = [m["jobs_per_hour"] for m in same]
            spread = (max(rates) - min(rates)) / statistics.fmean(rates)
            spreads.append(
                (
                    spread,
                    f"{run}: "
                    + ", ".join(f"{m['config']['name']} {m['jobs_per_hour']:.1f}" for m in same)
                    + f", {spread:.1%}",
                )
            )
    if not spreads:
        return []
    noise = max(NOISE_FLOOR, *(spread for spread, _ in spreads))
    lines = [
        "Noise within a window (derived): the spread of the baseline's configuration over its "
        "measurements in each window, (max − min) / mean of their jobs/h: "
        + "; ".join(text for _, text in spreads)
        + f". The noise is the larger of {NOISE_FLOOR:.0%} and the largest spread: {noise:.1%}; "
        "stage 1 sends a family whose second is within it to stage 1b.",
        "",
        "| Family | Best, jobs/h | Second, jobs/h | Second's shortfall | Within the noise |",
        "|---|---|---|---|---|",
    ]
    families: dict[str, dict[tuple[str, str, bool, str], list[float]]] = {}
    for m in good:
        if m["config"].get("family"):
            families.setdefault(m["config"]["family"], {}).setdefault(effective(m), []).append(
                m["jobs_per_hour"]
            )
    for family, configs in families.items():
        ranked = sorted(
            ((statistics.fmean(rates), key[0]) for key, rates in configs.items()), reverse=True
        )
        (best, name), second = ranked[0], ranked[1] if len(ranked) > 1 else None
        shortfall = (best - second[0]) / best if second else None
        lines.append(
            f"| {family} | {name} {best:.1f} | "
            f"{f'{second[1]} {second[0]:.1f}' if second else '–'} | "
            f"{f'{shortfall:.1%}' if shortfall is not None else '–'} | "
            f"{'yes' if shortfall is not None and shortfall <= noise else 'no'} |"
        )
    return lines


def windows_table(
    measurements: Sequence[Mapping[str, Any]], machines: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Each window's driver and power at its start, from its machine record."""
    lines = [
        "| Window | Started | Measurements | Driver | Power profile | CPU energy preference "
        "| AC | Batteries |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in dict.fromkeys(m["run"] for m in measurements):
        machine = machines.get(run) or {}
        power = machine.get("power") or {}
        ac = power.get("ac")
        batteries = ", ".join(
            f"{name} {state.get('status')} {state.get('capacity')}%"
            for name, state in (power.get("batteries") or {}).items()
        )
        lines.append(
            f"| {run} | {machine.get('time') or '–'} | "
            f"{sum(1 for m in measurements if m['run'] == run)} | "
            f"{csv_field(machine.get('gpu'), 'driver_version') or '–'} | "
            f"{power.get('profile') or '–'} | "
            f"{', '.join(power.get('energy_performance_preference') or []) or '–'} | "
            f"{'–' if ac is None else 'yes' if ac else 'no'} | {batteries or '–'} |"
        )
    return lines + [
        "",
        "Each window's state at its start (machine-<window>.json); a note below flags a "
        "measurement that started or ended in another. Power profile: `powerprofilesctl get` on "
        "the host, which the operator passes to the window; the CPU energy preference is what "
        "that profile sets on this host.",
    ]


def summary(
    records: Sequence[Mapping[str, Any]],
    prices: Mapping[str, Any] | None,
    machines: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    measurements = [r for r in records if r["type"] == "measurement"]
    lines = []

    def group(m: Mapping[str, Any]) -> tuple[str, str, str]:
        return m["workload"], m["size"], m.get("workload_manifest", m["manifest"])

    for workload, size, manifest in dict.fromkeys(group(m) for m in measurements):
        chosen = [m for m in measurements if group(m) == (workload, size, manifest)]
        ids = {m["id"] for m in chosen}
        jobs = [r for r in records if r["type"] == "job" and r["measurement"] in ids]
        lines += [f"## {workload}, {size} inputs {manifest[:12]}", ""]
        if size != "study":
            lines += ["Validation on small inputs: these times are not benchmark results.", ""]
        if chosen[0]["unit"] == "job":
            lines += runs_table(jobs, chosen)
        else:
            lines += throughput_table(chosen, jobs, prices)
            noise = stage_noise(chosen)
            if noise:
                lines += ["", *noise]
        lines += ["", *windows_table(chosen, machines or {})]
        notes = []
        for m in chosen:
            limited = sum(
                1
                for j in jobs
                if j["measurement"] == m["id"]
                for s in j["steps"]
                if s.get("converged") is False
            )
            gpu = m["host"].get("gpu") or {}
            limit, default = gpu.get("power_limit_w"), gpu.get("default_limit_w")
            limit_note = ""
            if limit and default is not None and limit != [default, default]:
                limit_note = (
                    f"GPU power limit {limit[0]:g} to {limit[1]:g} W, its default {default:g} W"
                )
            # The power profile and energy preference at the window's start, and
            # at the measurement's start and end.
            profiles = {
                json.dumps([power.get("profile"), power.get("energy_performance_preference")])
                for power in (
                    ((machines or {}).get(m["run"]) or {}).get("power"),
                    (m.get("before") or {}).get("power"),
                    (m.get("after") or {}).get("power"),
                )
                if power
            }
            flags = [
                flag
                for flag, on in (
                    ("not exclusive", not m["exclusive"]),
                    ("off AC power", off_ac(m)),
                    ("the power profile or CPU energy preference changed", len(profiles) > 1),
                    ("cool-down not reached", not m["cooldown"]["passed"]),
                    ("a subset of the workload", m.get("subset")),
                    (f"{m['failed']} jobs failed", m["failed"]),
                    (
                        f"{m.get('mps_attached')} of {m.get('mps_expected')} GPU runs on MPS",
                        m["config"].get("mps") and m.get("mps_attached") != m.get("mps_expected"),
                    ),
                    (f"{m['leftover_processes']} processes left over", m["leftover_processes"]),
                    (
                        f"{m['host'].get('oom_kills')} out-of-memory kills",
                        m["host"].get("oom_kills"),
                    ),
                    ("other processes on the GPU", m["before"].get("gpu_processes")),
                    (
                        f"parity failures: {', '.join(m.get('parity_failures') or [])}",
                        m.get("parity_failures"),
                    ),
                    (f"{limited} runs stopped at the iteration limit", limited),
                    (limit_note, limit_note),
                )
                if on
            ]
            if flags:
                notes.append(f"- {m['id']}: {'; '.join(flags)}")
        lines += ["", *notes] if notes else []
        lines.append("")
    return "\n".join(lines) + "\n"


# --- command line ----------------------------------------------------------------------


def parse_programs(words: Sequence[str], root: Path = REPO_ROOT) -> dict[str, str]:
    programs = default_programs(root)
    for word in words:
        name, equals, path = word.partition("=")
        if not equals or name not in programs:
            raise Failure(f"--program takes NAME=PATH, NAME one of {', '.join(programs)}: {word!r}")
        programs[name] = path
    return programs


def setting_from(args: argparse.Namespace, sys_root: Path) -> Setting:
    plan = load_plan(args.plan)
    if args.select_from:
        # load_records skips a missing file, which would silently hand each
        # family on to the next records.
        absent = [str(path) for path in args.select_from if not path.is_file()]
        if absent:
            raise Failure(f"no records at {', '.join(absent)}")
        plan = resolve(plan, [(str(path), load_records([path])) for path in args.select_from])
    if getattr(args, "configs", None):
        missing = set(args.configs) - {config.name for config in plan.configs}
        if missing:
            raise Failure(f"{args.plan} has no {', '.join(sorted(missing))}")
        plan.configs = [config for config in plan.configs if config.name in args.configs]
    if getattr(args, "reps", None):
        plan.reps = args.reps
    # The affinity check runs the programs, so on tiny inputs unless told.
    size = "tiny" if args.command == "affinity" else plan.size
    inputs = args.inputs or BUILD / "inputs" / size / plan.workload
    manifest = json.loads((inputs / "manifest.json").read_text())
    whole = len(manifest["jobs"])
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if getattr(args, "jobs", None):
        manifest["jobs"] = [
            job
            for job in manifest["jobs"]
            if any(fnmatch.fnmatch(job["name"], p) for p in args.jobs)
        ]
    return Setting(
        plan,
        manifest,
        inputs,
        getattr(args, "results", None) or BUILD / "results" / f"{plan.size}-{args.plan.stem}",
        parse_programs(args.program),
        args.work,
        getattr(args, "keep", False),
        sys_root,
        time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
        os.environ.get("BARRACUDA_MEM") == EXCLUSIVE_MEMORY,
        len(manifest["jobs"]) < whole,
        digest,
    )


def main(argv: Sequence[str], sys_root: Path = SYS) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inputs_parser = commands.add_parser("inputs", help="write the workloads' inputs")
    inputs_parser.add_argument(
        "workloads", nargs="*", default=["ensemble", "wind", "tune", "large"]
    )
    inputs_parser.add_argument("--size", choices=("study", "tiny"), default="study")
    inputs_parser.add_argument("--out", type=Path)
    machine_parser = commands.add_parser("machine", help="record the host")
    machine_parser.add_argument("--program", nargs="+", default=[], metavar="NAME=PATH")
    for name in ("run", "affinity"):
        sub = commands.add_parser(name, help=f"{name} a plan")
        sub.add_argument("plan", type=Path)
        sub.add_argument("--inputs", type=Path, help="the workload's directory")
        sub.add_argument(
            "--select-from",
            nargs="+",
            type=Path,
            default=[],
            metavar="RECORDS",
            help="earlier stages' records, in order of precedence, for best_of entries",
        )
        sub.add_argument("--program", nargs="+", default=[], metavar="NAME=PATH")
        sub.add_argument("--work", type=Path, default=BUILD / "work")
        if name == "run":
            sub.add_argument("--results", type=Path)
            sub.add_argument("--configs", nargs="+", help="only these configurations")
            sub.add_argument("--jobs", nargs="+", help="only the jobs these patterns name")
            sub.add_argument("--reps", type=int, help="repetitions instead of the plan's")
            sub.add_argument("--keep", action="store_true", help="keep each job's first run")
            sub.add_argument("--not-exclusive", action="store_true", help="run outside a window")
            sub.add_argument("--dry-run", action="store_true", help="print the commands only")
    compare_parser = commands.add_parser("compare", help="compare two runs of a step")
    compare_parser.add_argument("baseline", type=Path)
    compare_parser.add_argument("other", type=Path)
    compare_parser.add_argument("--mpi", action="store_true", help="OTHER is an MPI run")
    summary_parser = commands.add_parser("summary", help="sum records up")
    summary_parser.add_argument("records", type=Path, nargs="+")
    summary_parser.add_argument("--prices", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "inputs":
            out = args.out or BUILD / "inputs" / args.size
            for workload in args.workloads:
                print(write_workload(workload, out, args.size == "tiny"))
        elif args.command == "machine":
            print(json.dumps(machine(parse_programs(args.program), sys_root), indent=1))
        elif args.command == "run":
            setting = setting_from(args, sys_root)
            if (
                setting.plan.size == "study"
                and not setting.exclusive
                and not args.not_exclusive
                and not args.dry_run
            ):
                raise Failure(
                    "study-size plans run in a BENCH=1 window, where incontainer.sh sets "
                    f"BARRACUDA_MEM={EXCLUSIVE_MEMORY}; --not-exclusive runs one anyway, flagged"
                )
            run_plan(setting, args.dry_run)
        elif args.command == "affinity":
            report, breaches = affinity(setting_from(args, sys_root))
            print("\n".join(report))
            if breaches:
                raise Failure("CPU placement breached:\n" + "\n".join(breaches))
        elif args.command == "compare":
            result = compare_runs(args.baseline, args.other, args.mpi)
            print(json.dumps(result, indent=1))
            return 0 if result["strict"] else 1
        else:
            prices = json.loads(args.prices.read_text()) if args.prices else None
            # Each window's machine record, beside its records.
            machines = {
                path.stem.removeprefix("machine-"): json.loads(path.read_text())
                for source in args.records
                for path in sorted(source.parent.glob("machine-*.json"))
            }
            print(summary(load_records(args.records), prices, machines), end="")
    except Failure as failure:
        print(f"bench: {failure}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
