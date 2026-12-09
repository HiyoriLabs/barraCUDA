#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The community GPU benchmark, as it runs in the toolchain container.

tools/community_bench.sh (Linux) and tools/community_bench.ps1 (Windows)
check the machine, then run this in the toolchain container, in a checkout of
their clone's commit in a Docker volume:

    python3 tools/community_bench.py run [--out DIR]

`run` measures, on this machine, what the README's Performance section
measured:

- it builds the reference SWAN (the `cpu-release` preset's `swan-ref`), the
  same with OpenMP, and bcuda for this machine's GPU (the `release` preset
  with CMAKE_CUDA_ARCHITECTURES native), from SWAN's sources checked against
  the SHA-256 that third_party/sources.json pins;
- it writes the README's study-size cases, `calm` and `wind`: the corpus
  generator's outer grid at 214 x 111 meshes, without wind and with an 8 m/s
  wind, each stopped after 5 iterations;
- on each case it times, end to end in fresh copies: `bcuda --backend cuda`
  three times; as many bcuda simulations in parallel as the memory holds at
  the peak that those runs measured (ensemble_size), under NVIDIA's
  Multi-Process Service, or time-sliced where MPS is missing, as on WSL 2;
  serial SWAN; SWAN with OpenMP on every hardware thread; and a serial SWAN
  simulation on each hardware thread, in parallel;
- then, outside the clock, it compares every bcuda run's files with the
  serial reference's, as tools/bench.py does: byte for byte, but for the start
  time in PRINT.

It writes to --out: completion.txt, the terminal's short verdict and speed-ups;
submit.html, a browser page linking the pre-filled issue form; results.json;
summary.md, which also says if the README's
by-GPU chart can't take the result (perf_chart.check, which a submitted result
must pass too); issue.md and issue-title.txt, an issue in the shape of the
benchmark issue form (.github/ISSUE_TEMPLATE/benchmark.yml) for
`gh issue create --body-file`; issue-url.txt, a link that opens the form
filled in; and build.log. A run
whose files differ from the reference's is a bug: its files and the
reference's go to differences/. The results hold the machine's hardware and
software and BarraCUDA's commit, but no host name, user name or path. The host
scripts pass what the container cannot see: in BARRACUDA_BENCH_* variables the
GPU to use, the operating system, and on Windows the processor's cores, the
memory and whether the PC runs on AC power; in BARRACUDA_POWER_PROFILE, as for
tools/bench.py, the power profile.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import html
import json
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import bench  # noqa: E402
import perf_chart  # noqa: E402
import upstream_sources  # noqa: E402

corpus = bench.corpus

REPOSITORY = "HiyoriLabs/barraCUDA"
FORM = "benchmark.yml"
WORK = REPO_ROOT / "build" / "community"
PROC = Path("/proc")
# The README's study-size cases: the corpus generator's outer grid, without
# wind and with an 8 m/s wind from 75 degrees, as its outer and outer-wind.
GRID = (214, 111)
CASES: dict[str, tuple[tuple[float, float] | None, str]] = {
    "calm": (None, "FRICTION JONSWAP"),
    "wind": ((8.0, 75.0), "FRICTION JONSWAP CONSTANT 0.067"),
}
ITERATIONS = 5
GPU_RUNS = 3
# The share of the free memory, on the GPU and on the host, that the GPU's
# parallel simulations may take at one simulation's measured peak; the rest
# is a margin.
MEMORY_SHARE = 0.85
# The clients that one MPS server takes on Volta and later GPUs
# (nvidia-cuda-mps-control(1)).
MPS_CLIENTS = 48
# How often nvidia-smi samples the GPU during a measurement, s: often enough to
# catch the peak memory of a run of a few seconds.
SAMPLE_S = 0.2
# The memory that a build job may take: where memory is short, the builds run
# fewer jobs at a time than there are CPUs.
GIB_PER_BUILD_JOB = 2.0
# A build process that dies, rather than reporting an error in the code:
# killed (signal 9, often for memory), out of memory, or crashed. Such a build
# step runs again, one job at a time; Ninja keeps what it already built.
KILLED = re.compile(
    r"Killed signal|Kill signal|signal 9\b|^Killed$|Memory allocation failure", re.MULTILINE
)
CRASHED = re.compile(
    r"internal compiler error|Segmentation fault|Illegal instruction|Bus error"
    r"|died due to signal|terminated by signal|core dumped"
)
DIED = {
    "killed": (
        "A build process was killed or ran out of memory, also one job at a time; lack of "
        "memory is the common cause. Give Docker more memory (Windows: memory=12GB under "
        "[wsl2] in %USERPROFILE%\\.wslconfig, then wsl --shutdown and start Docker Desktop "
        "again), close other programs, and run the benchmark again."
    ),
    "crashed": (
        "A build process crashed, also one job at a time. Run the benchmark again: it keeps "
        "what it built. If the same command crashes again, report it with build.log. If the "
        "crashes move between files, also check the machine's stability: CPU and memory "
        "overclocks (XMP, EXPO), and on an Intel Core 13th or 14th generation desktop CPU, "
        "BIOS microcode 0x12B or later."
    ),
}
RUN_TIMEOUT = 3600.0
# Before the measurements, the host cools from the builds to the protocol's
# limits (docs/benchmarks.md), for three minutes at most.
COOL = {"cpu_c": 65.0, "gpu_c": 60.0}
COOL_WAIT = 180.0
# GitHub answers a longer link with 414 Request-URI Too Large (about 8 kB).
URL_LIMIT = 8000
# The issue form's fields: their ids and labels, and the parity dropdown's
# options, as .github/ISSUE_TEMPLATE/benchmark.yml has them.
FIELDS = (
    ("gpu", "GPU"),
    ("platform", "Platform"),
    ("parity", "Parity"),
    ("results", "Results"),
    ("json", "Results JSON"),
    ("notes", "Notes"),
)
PLATFORMS = {"linux": "Linux", "windows": "Windows (WSL 2)"}
PARITY = {
    True: "Identical to the reference",
    False: "Differs from the reference",
    None: "Not checked",
}
# What the samples of the GPU during a measurement keep (bench.gpu_summary).
GPU_SAMPLED = (
    "memory_mib_max",
    "sm_mhz_mean",
    "power_w_mean",
    "temp_c_max",
    "power_capped",
    "heat_slowed",
)
NINJA = re.compile(r"^\[(\d+)/(\d+)\]")


class Failure(Exception):
    """A step that cannot go on, with the reason."""


# --- the machine ----------------------------------------------------------------


def value(text: str) -> str | None:
    """An nvidia-smi field, or None for [N/A], [Not Supported] and the like."""
    text = text.strip()
    return None if not text or text.startswith("[") else text


def number(text: str | None) -> float | None:
    return None if text is None else bench.number(text)


def integer(text: str | None) -> int | None:
    return int(text) if text and text.isdigit() else None


def meminfo(proc: Path = PROC) -> dict[str, int]:
    """/proc/meminfo's lines in bytes."""
    found = {}
    for line in (bench.read(proc / "meminfo") or "").splitlines():
        name, _, rest = line.partition(":")
        words = rest.split()
        if words and words[0].isdigit():
            found[name] = int(words[0]) * (1024 if words[1:] == ["kB"] else 1)
    return found


def cpu_model(proc: Path = PROC) -> str | None:
    for line in (bench.read(proc / "cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return None


# The power limit that the driver enforces: a laptop's power.limit reads
# [N/A], and laptops' GPUs of one name run at very different limits.
GPU_FIELDS = (
    "index",
    "name",
    "memory.total",
    "driver_version",
    "compute_cap",
    "enforced.power.limit",
    "power.default_limit",
    "pcie.link.gen.max",
    "pcie.link.width.max",
)


def gpu_facts(
    index: str, run: Callable[[Sequence[str]], str | None] = bench.command_output
) -> dict[str, Any] | None:
    """The GPU of nvidia-smi's index, which bcuda runs on, or None if
    nvidia-smi does not list it."""
    query = [
        bench.NVIDIA_SMI,
        f"--query-gpu={','.join(GPU_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    gpus = [
        dict(zip(GPU_FIELDS, (value(part) for part in line.split(",")), strict=False))
        for line in (run(query) or "").splitlines()
        if line.strip()
    ]
    gpu = next((gpu for gpu in gpus if gpu.get("index") == index), None)
    if gpu is None:
        return None
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", run([bench.NVIDIA_SMI]) or "")
    generation, width = gpu.get("pcie.link.gen.max"), gpu.get("pcie.link.width.max")
    return {
        "name": gpu.get("name"),
        "count": len(gpus),
        "vram_mib": number(gpu.get("memory.total")),
        "driver": gpu.get("driver_version"),
        "cuda": cuda.group(1) if cuda else None,
        "compute_capability": gpu.get("compute_cap"),
        "power_limit_w": number(gpu.get("enforced.power.limit")),
        "default_power_limit_w": number(gpu.get("power.default_limit")),
        "pcie": f"gen {generation} x{width}" if generation and width else None,
    }


def machine(
    env: Mapping[str, str],
    sys_root: Path = bench.SYS,
    proc: Path = PROC,
    run: Callable[[Sequence[str]], str | None] = bench.command_output,
    release: str | None = None,
) -> dict[str, Any]:
    """The hardware and software, without the host's or the user's name or
    any path. A Linux kernel built for WSL 2 means Windows. The host scripts'
    BARRACUDA_BENCH_* variables give what a container cannot see, and on
    Windows the PC's processor and memory rather than WSL's virtual
    machine's."""
    release = release or platform.release()
    siblings = bench.topology(sys_root).siblings.values()
    power = bench.power_state(sys_root)
    ac = env.get("BARRACUDA_BENCH_AC")
    memory = integer(env.get("BARRACUDA_BENCH_RAM_BYTES")) or meminfo(proc).get("MemTotal")
    return {
        "platform": "windows" if "microsoft" in release.lower() else "linux",
        "os": env.get("BARRACUDA_BENCH_OS") or None,
        "kernel": release,
        "cpu": {
            "model": cpu_model(proc),
            "cores": integer(env.get("BARRACUDA_BENCH_CPU_CORES"))
            or len({tuple(cpus) for cpus in siblings if cpus})
            or None,
            "threads": integer(env.get("BARRACUDA_BENCH_CPU_THREADS")) or os.cpu_count(),
        },
        "ram_gib": round(memory / 2**30, 1) if memory else None,
        "power": {
            "ac": (ac == "1") if ac in ("0", "1") else power["ac"],
            "profile": env.get("BARRACUDA_POWER_PROFILE") or None,
            "energy_preference": power["energy_performance_preference"] or None,
            "governor": bench.read(sys_root / "devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        },
        "gpu": gpu_facts(env.get("BARRACUDA_BENCH_GPU", "0"), run),
        "barracuda": run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
    }


def toolkit(run: Callable[[Sequence[str]], str | None] = bench.command_output) -> str | None:
    """The CUDA toolkit's version, from the nvcc that bootstrap.py installs."""
    bootstrap = str(REPO_ROOT / "tools" / "bootstrap.py")
    found = run(
        [sys.executable, bootstrap, "run", "--component", "cuda", "--", "nvcc", "--version"]
    )
    match = re.search(r"release ([\d.]+)", found or "")
    return match.group(1) if match else None


# --- sources, builds and inputs ---------------------------------------------------


class Missing(Exception):
    """A download that the server says is not there: no use retrying."""


def urlopen_once(request: urllib.request.Request, timeout: float) -> Any:
    """urlopen, but a 4xx answer is Missing, which upstream_sources.download
    does not retry."""
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        if 400 <= error.code < 500:
            raise Missing(f"{request.full_url}: HTTP {error.code}") from error
        raise


def fetch_swan(
    dest: Path,
    pin: Mapping[str, str] | None = None,
    urlopen: Callable[..., Any] = urlopen_once,
) -> Path:
    """SWAN's sources, extracted in dest once: from the upstream-sources
    release, or from SWAN's own site, checked against the pinned SHA-256."""
    pin = pin or json.loads((REPO_ROOT / "third_party" / "sources.json").read_text())["swan"]
    marker = dest / ".sha256"
    if bench.read(marker) == pin["sha256"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tarball = dest.parent / pin["name"]
    release = (
        f"https://github.com/HiyoriLabs/barraCUDA/releases/download/upstream-sources/{pin['name']}"
    )
    errors = []
    for url in (release, pin["url"]):
        try:
            got = upstream_sources.download(url, tarball, urlopen=urlopen)
            upstream_sources.check(url, "SHA-256", got.sha256, pin["sha256"])
            break
        except (Missing, upstream_sources.SourceError) as error:
            errors.append(str(error))
    else:
        raise Failure("could not fetch SWAN's sources:\n" + "\n".join(errors))
    staging = dest.with_name(dest.name + ".part")
    for directory in (dest, staging):
        shutil.rmtree(directory, ignore_errors=True)
    with tarfile.open(tarball) as archive:
        archive.extractall(staging, filter="data")
    top = list(staging.iterdir())
    (top[0] if len(top) == 1 and top[0].is_dir() else staging).rename(dest)
    shutil.rmtree(staging, ignore_errors=True)
    tarball.unlink()
    marker.write_text(pin["sha256"])
    return dest


def build_steps(swan: Path) -> list[tuple[str, str, list[str]]]:
    """(label, bootstrap component, command): the builds that the README's
    measurements ran, but for the GPU's architecture, and without the tests."""
    reference = [f"-DBARRACUDA_SWAN_SOURCE_DIR={swan}", "-DBUILD_TESTING=OFF"]
    return [
        (
            "Configuring the reference SWAN",
            "reference",
            ["cmake", "--preset", "cpu-release", *reference],
        ),
        (
            "Building the reference SWAN",
            "reference",
            ["cmake", "--build", "build/cpu/cpu-release", "--target", "swan-ref"],
        ),
        (
            "Configuring the reference SWAN with OpenMP",
            "reference",
            [
                "cmake",
                "--preset",
                "cpu-release",
                "-B",
                "build/cpu/ref-omp",
                *reference,
                "-DBARRACUDA_SWAN_OPT=-O2;-fopenmp",
                "-DCMAKE_EXE_LINKER_FLAGS=-fopenmp",
            ],
        ),  # fmt: skip
        (
            "Building the reference SWAN with OpenMP",
            "reference",
            ["cmake", "--build", "build/cpu/ref-omp", "--target", "swan-ref"],
        ),
        (
            "Configuring bcuda for this GPU",
            "cuda",
            [
                "cmake",
                "--preset",
                "release",
                "-B",
                "build/cuda/release-native",
                "-DCMAKE_CUDA_ARCHITECTURES=native",
                "-DBUILD_TESTING=OFF",
            ],
        ),  # fmt: skip
        (
            "Building bcuda",
            "cuda",
            ["cmake", "--build", "build/cuda/release-native", "--target", "bcuda"],
        ),
    ]


def free_memory(proc: Path = PROC, sys_root: Path = bench.SYS) -> int | None:
    """The memory free to this container, bytes: the machine's available
    memory, or the container's limit where that is lower."""
    free = meminfo(proc).get("MemAvailable")
    limit = bench.read(sys_root / "fs/cgroup/memory.max")
    if limit and limit.isdigit():
        free = min(free or int(limit), int(limit))
    return free


def build_jobs(proc: Path = PROC, sys_root: Path = bench.SYS) -> int:
    """The builds' jobs: one a CPU, but no more than the memory free to this
    container holds, GIB_PER_BUILD_JOB each."""
    cpus = len(os.sched_getaffinity(0))
    free = free_memory(proc, sys_root)
    if not free:
        return cpus
    return max(1, min(cpus, int(free / 2**30 / GIB_PER_BUILD_JOB)))


def logged(argv: Sequence[str], env: Mapping[str, str], log: Path) -> int:
    """Runs a build step with its output appended to log, showing Ninja's
    progress a tenth at a time, a line each, so that the progress shows
    through a pipe too, as from PowerShell."""
    shown = 0
    with log.open("a") as out:
        out.write(f"$ {shlex.join(argv)}\n")
        out.flush()
        with subprocess.Popen(
            list(argv),
            cwd=REPO_ROOT,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                out.write(line)
                match = NINJA.match(line)
                if match and int(match[2]) and 10 * int(match[1]) // int(match[2]) > shown:
                    shown = 10 * int(match[1]) // int(match[2])
                    print(f"  {10 * shown}%", flush=True)
            return process.wait()


def oom_kills(sys_root: Path = bench.SYS) -> int:
    """The processes that this container's memory limit has killed."""
    events = bench.read(sys_root / "fs/cgroup/memory.events") or ""
    match = re.search(r"^oom_kill (\d+)$", events, re.MULTILINE)
    return int(match[1]) if match else 0


def died(output: str, killed: bool) -> str | None:
    """How a build step's process died, from its output and whether
    the container's memory limit killed a process: a key of DIED, or None
    where it reported an error."""
    if killed or KILLED.search(output):
        return "killed"
    return "crashed" if CRASHED.search(output) else None


def build(
    swan: Path,
    log: Path,
    jobs: int,
    step: Callable[[Sequence[str], Mapping[str, str], Path], int] = logged,
    sys_root: Path = bench.SYS,
) -> dict[str, Path]:
    """Builds each program through tools/bootstrap.py, at a low priority, and
    returns their paths. A step whose build process died runs again, one
    job at a time. A failed step ends the run with its output's end."""
    env = {**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": str(jobs), "FC": "gfortran-13"}
    bootstrap = str(REPO_ROOT / "tools" / "bootstrap.py")
    for label, component, argv in build_steps(swan):
        print(f"{label}...", flush=True)
        started = time.monotonic()
        command = ["nice", "-n", "10", sys.executable, bootstrap, "run", "--component", component]
        for attempt in (env, {**env, "CMAKE_BUILD_PARALLEL_LEVEL": "1"}):
            before = len(bench.read(log) or "")
            kills = oom_kills(sys_root)
            status = step([*command, "--", *argv], attempt, log)
            output = (bench.read(log) or "")[before:]
            how = died(output, oom_kills(sys_root) > kills) if status else None
            if how is None:
                break
            if attempt is env:
                print(
                    f"  A build process died ({how}); building again one job at a time.",
                    flush=True,
                )
        if status != 0:
            last = (bench.read(log) or "").splitlines()[-30:]
            advice = f"\n{DIED[how]}" if how else ""
            raise Failure(
                f"{label} failed (status {status}). The end of build.log:\n"
                + "\n".join(last)
                + advice
            )
        print(f"  done in {elapsed(time.monotonic() - started)}", flush=True)
    found = bench.default_programs(REPO_ROOT)
    return {name: Path(found[name]) for name in ("swan", "swan-omp", "bcuda")}


def write_cases(out: Path) -> dict[str, Path]:
    """The README's cases in out, each stopped after ITERATIONS iterations
    whatever its accuracy, as tools/bench.py stops a run."""
    shutil.rmtree(out, ignore_errors=True)
    saved = corpus.OUTER_MX, corpus.OUTER_MY
    corpus.OUTER_MX, corpus.OUTER_MY = GRID
    try:
        cases = {}
        for name, (wind, friction) in CASES.items():
            cases[name] = corpus.outer(name, wind, friction, root=out)
            bench.edit_input(cases[name] / "INPUT", [bench.stop_after(ITERATIONS)])
        return cases
    finally:
        corpus.OUTER_MX, corpus.OUTER_MY = saved


# --- measurements -------------------------------------------------------------------


def elapsed(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{seconds:.1f} s"


def run_batch(
    argv: Sequence[str],
    env: Mapping[str, str],
    case: Path,
    spec: Mapping[str, Any],
    directories: Sequence[Path],
    timeout: float = RUN_TIMEOUT,
) -> dict[str, Any]:
    """Runs the program on a fresh copy of the case in each directory, all at
    once, and checks each run as tools/bench.py does: its exit, PRINT, its
    products and its iterations. The makespan runs from the first start to
    the last end."""
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)
        shutil.copytree(case, directory)
    results: list[dict[str, Any]] = [{} for _ in directories]
    errors: list[BaseException] = []

    def one(index: int) -> None:
        try:
            results[index] = bench.run_step(argv, env, directories[index], timeout)
        except BaseException as error:  # noqa: BLE001  raised after the join
            errors.append(error)

    threads = [threading.Thread(target=one, args=(index,)) for index in range(len(directories))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise Failure(f"{shlex.join(argv)} did not start: {errors[0]}") from errors[0]
    problems = {
        directory.name: bench.check_step(directory, spec, result)
        for directory, result in zip(directories, results, strict=True)
    }
    start = min(result["start"] for result in results)
    return {
        "seconds": [round(result["seconds"], 2) for result in results],
        "makespan_s": round(max(r["start"] + r["seconds"] for r in results) - start, 2),
        "pids": [result["pid"] for result in results],
        "maxrss_kib": [result["maxrss_kib"] for result in results],
        "ok": [not problems[directory.name] for directory in directories],
        "problems": [f"{name}: {', '.join(found)}" for name, found in problems.items() if found],
    }


@contextlib.contextmanager
def gpu_samples(log: Path, gpu: str) -> Iterator[dict[str, Any]]:
    """The GPU's state while the block runs, from nvidia-smi's samples of it,
    and of no other GPU, every SAMPLE_S, which bench.gpu_summary sums up: its
    peak memory in use, mean SM clock and power, highest temperature, and the
    share of samples throttled by power or heat."""
    found: dict[str, Any] = {}
    argv = [
        bench.NVIDIA_SMI,
        f"--query-gpu={bench.GPU_SAMPLE}",
        "--format=csv,noheader,nounits",
        f"--loop-ms={round(SAMPLE_S * 1000)}",
        f"--id={gpu}",
    ]
    started = time.monotonic()
    with (
        log.open("wb") as out,
        subprocess.Popen(argv, stdout=out, stderr=subprocess.DEVNULL) as sampler,
    ):
        try:
            yield found
        finally:
            sampler.terminate()
    summary = bench.gpu_summary(log.read_text(), time.monotonic() - started, SAMPLE_S) or {}
    found.update({key: summary.get(key) for key in GPU_SAMPLED})


def gpu_memory(gpu: str) -> tuple[float | None, float | None]:
    """The GPU's memory in use and free, MiB, or None where nvidia-smi cannot say."""
    output = bench.command_output(
        [bench.NVIDIA_SMI, "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits",
         f"--id={gpu}"]
    )  # fmt: skip
    parts = [number(value(part)) for part in (output or "").split(",")]
    return (parts[0], parts[1]) if len(parts) == 2 else (None, None)


def ensemble_size(
    gpu_free: float | None,
    run_gpu: float | None,
    host_free: float | None,
    run_host: float | None,
    mps: bool,
) -> dict[str, Any]:
    """How many bcuda simulations the GPU runs in parallel, and what limits
    them: as many as MEMORY_SHARE of the GPU's free memory holds at one
    simulation's measured peak there, and as many as that share of the host's
    free memory holds at one simulation's peak resident size, all in MiB;
    under MPS, no more than its clients. A simulation that did not fit would
    fail, and the measurement with it. One where nvidia-smi could not tell
    the GPU's memory."""
    limits = {}
    if gpu_free and run_gpu and run_gpu > 0:
        limits["GPU memory"] = int(MEMORY_SHARE * gpu_free / run_gpu)
        if host_free and run_host:
            limits["host memory"] = int(MEMORY_SHARE * host_free / run_host)
        if mps:
            limits["MPS clients"] = MPS_CLIENTS
    limited_by = min(limits, key=lambda key: limits[key]) if limits else None
    return {
        "runs": max(1, limits[limited_by]) if limited_by else 1,
        "limited_by": limited_by,
        "memory_share": MEMORY_SHARE,
        "gpu_free_mib": gpu_free,
        "run_gpu_mib": None if run_gpu is None else round(run_gpu, 1),
        "host_free_mib": None if host_free is None else round(host_free),
        "run_host_mib": None if run_host is None else round(run_host, 1),
    }


def cool_down(gpu: str, sys_root: Path = bench.SYS) -> dict[str, Any]:
    """Waits until the CPU and the benchmark's GPU have cooled from the
    builds to COOL's limits, as bench.cool_down does, for COOL_WAIT seconds at
    most. A sensor that cannot be read, such as an AMD processor's here, sets
    no limit."""
    readings = {"cpu_c": bench.cpu_temperature(sys_root), "gpu_c": bench.gpu_temperature(gpu)}
    limits = {key: COOL[key] for key, reading in readings.items() if reading is not None}
    print("Letting the machine cool down from the builds...", flush=True)
    return bench.cool_down({**limits, "max_wait": COOL_WAIT}, sys_root, gpu_id=gpu)


def measure(
    programs: Mapping[str, Path],
    cases: Mapping[str, Path],
    runs: Path,
    logs: Path,
    threads: int,
    gpu: str,
    host_free: int | None,
) -> dict[str, Any]:
    """Every measurement: the GPU's first and the heaviest on the CPU last, so
    that heat from one slows the next as little as can be. The single bcuda
    runs measure one simulation's peak memory, on the GPU and on the host,
    which sizes the parallel simulations (ensemble_size, in `sizing`). Keeps
    the bcuda runs and the serial reference's for the parity check, and lists
    in `completed` those of them that completed."""
    bcuda = [str(programs["bcuda"]), "--backend", "cuda"]
    swan = [str(programs["swan"])]
    shutil.rmtree(runs, ignore_errors=True)
    logs.mkdir(parents=True, exist_ok=True)
    specs = {
        name: {"products": bench.products((case / "INPUT").read_text()), "iterations": ITERATIONS}
        for name, case in cases.items()
    }
    results: dict[str, dict[str, Any]] = {name: {} for name in cases}
    problems: list[str] = []
    notes: list[str] = []
    completed: set[Path] = set()
    started = time.monotonic()

    def batch(
        name: str, label: str, argv: Sequence[str], env: Mapping[str, str], dirs: list[Path]
    ) -> dict[str, Any]:
        outcome = run_batch(argv, env, cases[name], specs[name], dirs)
        problems.extend(f"{name}, {label}: {problem}" for problem in outcome["problems"])
        completed.update(d for d, ok in zip(dirs, outcome["ok"], strict=True) if ok)
        failed = outcome["ok"].count(False)
        time_taken = outcome["seconds"][0] if len(dirs) == 1 else outcome["makespan_s"]
        print(
            f"{name}: {label}: {time_taken:.2f} s" + (f", {failed} failed" if failed else ""),
            flush=True,
        )
        return outcome

    def gpu_batch(
        name: str, label: str, env: Mapping[str, str], dirs: list[Path]
    ) -> dict[str, Any]:
        with gpu_samples(logs / f"{name}-{dirs[0].name}.csv", gpu) as sampled:
            outcome = batch(name, label, bcuda, env, dirs)
        return {**outcome, "gpu": sampled}

    def single(outcome: Mapping[str, Any]) -> float | None:
        return outcome["seconds"][0] if outcome["ok"][0] else None

    def ensemble(outcome: Mapping[str, Any], size: int) -> dict[str, Any]:
        return {
            "runs": size,
            "makespan_s": outcome["makespan_s"] if all(outcome["ok"]) else None,
            "failed": outcome["ok"].count(False),
        }

    used, _ = gpu_memory(gpu)
    singles = []
    for name in cases:
        outcomes = [
            gpu_batch(name, f"bcuda --backend cuda, run {k} of {GPU_RUNS}", {},
                      [runs / name / f"gpu-{k}"])
            for k in range(1, GPU_RUNS + 1)
        ]  # fmt: skip
        results[name]["bcuda_cuda_s"] = [single(outcome) for outcome in outcomes]
        singles += outcomes
    peaks = [o["gpu"]["memory_mib_max"] for o in singles if o["gpu"]["memory_mib_max"] is not None]
    mps = shutil.which(bench.MPS_CONTROL) is not None
    sizing = ensemble_size(
        gpu_memory(gpu)[1],
        max(peaks) - used if peaks and used is not None else None,
        host_free / 2**20 if host_free else None,
        max(kib for outcome in singles for kib in outcome["maxrss_kib"]) / 1024,
        mps,
    )
    size = sizing["runs"]
    print(sizing_line(sizing), flush=True)
    if not mps:
        notes.append(
            "NVIDIA's Multi-Process Service isn't available here, as on WSL 2, so the GPU's "
            "parallel simulations shared it by time-slicing, unlike the README's."
        )
    for name in cases:
        dirs = [runs / name / f"gpu-ensemble-{i:02d}" for i in range(1, size + 1)]
        with contextlib.ExitStack() as daemon:
            if mps:
                try:
                    daemon.enter_context(bench.mps_daemon(True))
                except (OSError, subprocess.SubprocessError) as error:
                    mps = False
                    notes.append(
                        f"NVIDIA's Multi-Process Service did not start ({error}), so the GPU's "
                        "parallel simulations shared it by time-slicing, unlike the "
                        "README's."
                    )
            sharing = "under MPS" if mps else "time-sliced"
            outcome = gpu_batch(
                name,
                f"{size} bcuda simulations in parallel, {sharing}",
                bench.MPS if mps else {},
                dirs,
            )
            attached = len(set(outcome["pids"]) & bench.mps_clients()) if mps else None
        results[name]["gpu_ensemble"] = {
            **ensemble(outcome, size),
            "mps": mps,
            "mps_attached": attached,
            "gpu": outcome["gpu"],
        }
    for name in cases:
        outcome = batch(name, "serial SWAN", swan, {}, [runs / name / "reference"])
        results[name]["swan_serial_s"] = single(outcome)
    for name in cases:
        outcome = batch(
            name,
            f"SWAN with OpenMP, {threads} threads",
            [str(programs["swan-omp"])],
            {"OMP_NUM_THREADS": str(threads)},
            [runs / name / "openmp"],
        )
        results[name]["swan_openmp_s"] = single(outcome)
        results[name]["openmp_threads"] = threads
        shutil.rmtree(runs / name / "openmp")
        completed.discard(runs / name / "openmp")
    for name in cases:
        dirs = [runs / name / f"cpu-ensemble-{i:03d}" for i in range(1, threads + 1)]
        outcome = batch(name, f"{threads} SWAN simulations in parallel", swan, {}, dirs)
        results[name]["cpu_ensemble"] = ensemble(outcome, threads)
        for directory in dirs:
            shutil.rmtree(directory)
        completed.difference_update(dirs)
    print(f"The measurements took {elapsed(time.monotonic() - started)}.", flush=True)
    return {
        "results": results,
        "sizing": sizing,
        "problems": problems,
        "notes": notes,
        "completed": completed,
    }


def parity(
    cases: Mapping[str, Path], runs: Path, completed: set[Path], out: Path
) -> dict[str, Any]:
    """Each bcuda run that completed against the serial reference's run of
    its case: every file and both streams byte for byte, but for the start
    time in PRINT (bench.compare_runs). Both ran the same iterations, or they
    would not have completed. The first differing run of each case goes to
    out/differences with the reference's. A case whose reference run failed
    is left unchecked."""
    compared = 0
    differences = []
    unchecked = []
    for name, case in cases.items():
        reference = runs / name / "reference"
        if reference not in completed:
            unchecked.append(name)
            continue
        products = bench.products((case / "INPUT").read_text())
        inputs = sorted(path.name for path in case.iterdir())
        kept = False
        for directory in sorted(d for d in completed if d.parent == runs / name):
            if not directory.name.startswith("gpu-"):
                continue
            verdict = bench.compare_runs(reference, directory, False, products, inputs)
            compared += 1
            if verdict["strict"]:
                continue
            files = sorted(verdict["differ"])
            files += [f"{n} (only in the reference's run)" for n in verdict["only_baseline"]]
            files += [f"{n} (only in bcuda's run)" for n in verdict["only_other"]]
            differences.append({"case": name, "run": directory.name, "files": files})
            if not kept:
                kept = True
                for source in (reference, directory):
                    shutil.copytree(source, out / "differences" / name / source.name)
    # A difference is a bug whatever else went unchecked.
    identical = False if differences else (None if unchecked or not compared else True)
    return {
        "identical": identical,
        "runs_compared": compared,
        "differences": differences,
        "unchecked": unchecked,
    }


# --- the report ---------------------------------------------------------------------


def shown(seconds: float | None) -> str:
    return "failed" if seconds is None else f"{seconds:.2f}"


def ratio(slow: float | None, fast: float | None) -> str:
    return "-" if not slow or not fast else f"{slow / fast:.1f}x"


def per_hour(ensemble: Mapping[str, Any]) -> float | None:
    seconds = ensemble.get("makespan_s")
    return ensemble["runs"] / seconds * 3600.0 if seconds else None


def mean(times: Sequence[float | None]) -> float | None:
    done = [t for t in times if t is not None]
    return statistics.fmean(done) if done and len(done) == len(times) else None


def system_line(report: Mapping[str, Any]) -> str:
    """The machine in a sentence, its unknowns left out."""
    gpu, cpu, power = report.get("gpu") or {}, report["cpu"], report["power"]
    parts = []
    if gpu:
        memory = f", {gpu['vram_mib'] / 1024:.0f} GiB" if gpu.get("vram_mib") else ""
        cuda = f" (CUDA {gpu['cuda']})" if gpu.get("cuda") else ""
        capability = gpu.get("compute_capability")
        limit = gpu.get("power_limit_w")
        parts.append(
            f"GPU: {gpu.get('name')}{memory}, driver {gpu.get('driver')}{cuda}"
            + (f", compute capability {capability}" if capability else "")
            + (f", power limit {limit:.0f} W" if limit else "")
            + "."
        )
    counts = ", ".join(
        f"{cpu[key]} {key}" for key in ("cores", "threads") if cpu.get(key) is not None
    )
    parts.append(f"CPU: {cpu.get('model') or 'unknown'}" + (f", {counts}" if counts else "") + ".")
    if report.get("ram_gib"):
        parts.append(f"Memory: {report['ram_gib']} GiB.")
    system = ", ".join(
        str(part) for part in (report.get("os"), f"kernel {report['kernel']}") if part
    )
    parts.append(f"{PLATFORMS[report['platform']]}: {system}.")
    state = [
        {True: "on AC power", False: "on battery"}.get(power.get("ac"), ""),
        f"power profile {power['profile']}" if power.get("profile") else "",
        f"CPU energy preference {', '.join(power['energy_preference'])}"
        if power.get("energy_preference")
        else "",
        f"CPU governor {power['governor']}" if power.get("governor") else "",
    ]
    if any(state):
        parts.append("Power: " + ", ".join(s for s in state if s) + ".")
    commit = (report.get("barracuda") or "unknown")[:12]
    toolkit_version = report.get("cuda_toolkit") or "unknown"
    parts.append(f"BarraCUDA {commit}, built with CUDA {toolkit_version}.")
    return " ".join(parts)


def sizing_line(sizing: Mapping[str, Any]) -> str:
    """How many simulations the GPU ran in parallel, and what limited them."""
    lead = f"BarraCUDA's parallel simulations: {sizing['runs']}"
    share = f"{sizing['memory_share']:.0%}"
    if sizing["limited_by"] == "GPU memory":
        return (
            f"{lead}, as many as {share} of the GPU's free memory, {sizing['gpu_free_mib']:.0f} "
            f"MiB, holds at {sizing['run_gpu_mib']:.0f} MiB each, one simulation's measured "
            "peak."
        )
    if sizing["limited_by"] == "host memory":
        return (
            f"{lead}, as many as {share} of the memory free to the container, "
            f"{sizing['host_free_mib']:.0f} MiB, holds at {sizing['run_host_mib']:.0f} MiB each, "
            "one simulation's peak resident size."
        )
    if sizing["limited_by"] == "MPS clients":
        return f"{lead}, the most that MPS takes, fewer than the GPU's memory holds."
    return f"{lead}, since nvidia-smi could not tell the GPU's memory."


def summary(report: Mapping[str, Any]) -> str:
    """The results as the README's Performance section shows them."""
    results = report["results"]
    names = list(results)
    gpu = (report.get("gpu") or {}).get("name") or "an NVIDIA GPU"

    def row(label: str, cells: Sequence[str]) -> str:
        return f"| {label} | " + " | ".join(cells) + " |"

    serial = [results[n]["swan_serial_s"] for n in names]
    openmp = [results[n]["swan_openmp_s"] for n in names]
    cuda = [mean(results[n]["bcuda_cuda_s"]) for n in names]
    threads = results[names[0]]["openmp_threads"]
    lines = [
        f"**BarraCUDA on {gpu}, {PLATFORMS[report['platform']]}**",
        "",
        "End-to-end times of the README's study-size cases (214 x 111 meshes, stopped after "
        f"{ITERATIONS} iterations), startup and I/O included.",
        "",
        row("One simulation", [f"`{n}` (s)" for n in names]),
        row("---", ["---" for _ in names]),
        row("Fortran SWAN, serial", [shown(t) for t in serial]),
        row(f"Fortran SWAN, OpenMP, {threads} threads", [shown(t) for t in openmp]),
        row(f"BarraCUDA, GPU (`--backend cuda`), mean of {GPU_RUNS}", [shown(t) for t in cuda]),
        row("BarraCUDA's speed-up over serial", [ratio(s, c) for s, c in zip(serial, cuda, strict=True)]),
        row("BarraCUDA's speed-up over OpenMP", [ratio(o, c) for o, c in zip(openmp, cuda, strict=True)]),
        "",
    ]  # fmt: skip
    gpu_ensemble = results[names[0]]["gpu_ensemble"]
    cpu_ensemble = results[names[0]]["cpu_ensemble"]
    gpu_rates = [per_hour(results[n]["gpu_ensemble"]) for n in names]
    cpu_rates = [per_hour(results[n]["cpu_ensemble"]) for n in names]
    lines += [
        row("Parallel simulations", [f"`{n}` (simulations an hour)" for n in names]),
        row("---", ["---" for _ in names]),
        row(
            f"BarraCUDA, GPU, {perf_chart.in_parallel(gpu_ensemble['runs'], gpu_ensemble['mps'])}",
            ["failed" if r is None else f"{r:.0f}" for r in gpu_rates],
        ),
        row(
            f"Fortran SWAN, {cpu_ensemble['runs']} in parallel",
            ["failed" if r is None else f"{r:.0f}" for r in cpu_rates],
        ),
        row(
            "BarraCUDA's speed-up",
            [ratio(g, c) for g, c in zip(gpu_rates, cpu_rates, strict=True)],
        ),
        "",
        sizing_line(report["ensemble_sizing"]),
        "",
    ]
    check = report["parity"]
    if check["identical"]:
        lines.append(
            "**Parity:** BarraCUDA wrote the same files as the reference SWAN, but for the start "
            f"time in PRINT, in all {check['runs_compared']} of its runs."
        )
    elif check["identical"] is False:
        lines.append(
            f"**Parity: BarraCUDA's files differ from the reference SWAN's in "
            f"{len(check['differences'])} of its {check['runs_compared']} runs. That is a bug in "
            "BarraCUDA: please submit this result.**"
        )
        lines += [
            f"- `{d['case']}`, {d['run']}: {', '.join(d['files'])}" for d in check["differences"]
        ]
    else:
        lines.append("**Parity: not checked**, since a reference run or every bcuda run failed.")
    lines += ["", system_line(report)]
    for note in report["notes"]:
        lines += ["", note]
    if report["problems"]:
        lines += ["", "Runs that failed:", *(f"- {p}" for p in report["problems"])]
    unfit = perf_chart.check(report)
    if unfit:
        lines += [
            "",
            "**The README's chart can't take this result**, since in its results.json:",
            *(f"- {error}" for error in unfit),
            "",
            "Please submit it anyway, so that the benchmark can be fixed.",
        ]
    return "\n".join(lines) + "\n"


def form_fields(report: Mapping[str, Any], text: str, pretty: bool) -> dict[str, str]:
    """The issue form's answers, by field id."""
    gpu = (report.get("gpu") or {}).get("name") or "unknown"
    data = json.dumps(report, indent=1) if pretty else json.dumps(report, separators=(",", ":"))
    return {
        "gpu": gpu,
        "platform": PLATFORMS[report["platform"]],
        "parity": PARITY[report["parity"]["identical"]],
        "results": text,
        "json": data,
    }


def issue_title(report: Mapping[str, Any]) -> str:
    gpu = (report.get("gpu") or {}).get("name") or "an NVIDIA GPU"
    return f"Benchmark: {gpu}, {PLATFORMS[report['platform']]}"


def issue_body(fields: Mapping[str, str]) -> str:
    """The issue as the form writes it: a heading a field, and a JSON field
    in a code block."""
    sections = []
    for key, label in FIELDS:
        answer = fields.get(key) or "_No response_"
        if key == "json" and fields.get(key):
            answer = f"```json\n{answer}\n```"
        sections.append(f"### {label}\n\n{answer.rstrip()}")
    return "\n\n".join(sections) + "\n"


def issue_url(report: Mapping[str, Any], text: str) -> str:
    """A link that opens the form filled in. If the link would be too long,
    the summary goes first, then the JSON, which the form then asks to be
    pasted: the JSON is what makes the result a row in the README."""
    fields = form_fields(report, text, pretty=False)
    url = ""
    for left_out in ((), ("results",), ("results", "json")):
        query = {"template": FORM, "title": issue_title(report)}
        query |= {key: answer for key, answer in fields.items() if key not in left_out}
        url = f"https://github.com/{REPOSITORY}/issues/new?" + urllib.parse.urlencode(
            query, quote_via=urllib.parse.quote
        )
        if len(url) <= URL_LIMIT:
            break
    return url


def succeeded(report: Mapping[str, Any]) -> bool:
    return not report["problems"] and report["parity"]["identical"] is True


def completion(report: Mapping[str, Any]) -> str:
    """A terminal-sized verdict, with every speed-up's baseline named."""
    lines = [
        "BENCHMARK SUCCEEDED" if succeeded(report) else "BENCHMARK COMPLETED WITH ERRORS",
    ]
    check = report["parity"]
    if check["identical"] is True:
        lines.append(f"Parity: PASS ({check['runs_compared']} GPU runs match reference SWAN).")
    elif check["identical"] is False:
        lines.append("Parity: FAIL (output differs from reference SWAN; please submit this bug).")
    else:
        lines.append("Parity: NOT CHECKED (failed runs prevented comparison).")
    minutes = report["minutes"]
    lines += [
        f"Build: {minutes['build']:.1f} min. Measure and check: {minutes['measure']:.1f} min.",
        "",
        "GPU speedup: higher is better; below 1.0x means slower; '-' means unavailable.",
    ]
    for name, case in report["results"].items():
        cuda = mean(case["bcuda_cuda_s"])
        lines += [
            f"  {name}: {ratio(case['swan_serial_s'], cuda)} vs serial SWAN; "
            f"{ratio(case['swan_openmp_s'], cuda)} vs OpenMP SWAN.",
            f"  {name} parallel throughput: "
            f"{ratio(per_hour(case['gpu_ensemble']), per_hour(case['cpu_ensemble']))} "
            "vs parallel serial SWAN.",
        ]
    if any(not case["gpu_ensemble"]["mps"] for case in report["results"].values()):
        lines += ["", "GPU parallel runs were time-sliced, not under MPS (as on Windows/WSL 2)."]
    for problem in [*report["problems"], *perf_chart.check(report)]:
        lines.append(f"ERROR: {problem}")
    if report["notes"]:
        lines.append("Notes and full details: summary.md.")
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], out: Path) -> str:
    text = summary(report)
    url = issue_url(report, text)
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "summary.md").write_text(text)
    (out / "completion.txt").write_text(completion(report))
    (out / "issue-title.txt").write_text(issue_title(report) + "\n")
    (out / "issue.md").write_text(issue_body(form_fields(report, text, pretty=True)))
    (out / "issue-url.txt").write_text(url + "\n")
    (out / "submit.html").write_text(
        '<!doctype html>\n<html lang="en"><meta charset="utf-8">\n'
        "<title>Submit BarraCUDA benchmark</title>\n"
        "<h1>Next step: submit your benchmark</h1>\n"
        "<p>Nothing has been sent. Sign in to GitHub, open the form below, "
        "check its fields, then click <strong>Submit new issue</strong>.</p>\n"
        f'<p><a href="{html.escape(url, quote=True)}">Open pre-filled GitHub issue</a></p>\n'
        f"<p>Platform: <strong>{html.escape(PLATFORMS[report['platform']])}</strong>. "
        f"Parity: <strong>{html.escape(PARITY[report['parity']['identical']])}</strong>.</p>\n"
        '<p>If Results JSON is empty, copy and paste <a href="results.json">results.json</a>. '
        'If Results is empty, copy and paste <a href="summary.md">summary.md</a>.</p>\n'
        f"<pre>{html.escape(completion(report))}</pre>\n</html>\n"
    )
    return text


# --- the run ------------------------------------------------------------------------


def run(out: Path, env: Mapping[str, str] = os.environ) -> dict[str, Any]:
    started = time.monotonic()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    facts = machine(env)
    gpu = env.get("BARRACUDA_BENCH_GPU", "0")
    if facts["gpu"] is None:
        raise Failure(f"nvidia-smi lists no GPU {gpu} in the container")
    print("[1/4] Fetching and building SWAN and BarraCUDA (details: build.log).", flush=True)
    swan = fetch_swan(WORK / "swan4151")
    programs = build(swan, out / "build.log", build_jobs())
    built = time.monotonic()
    cases = write_cases(WORK / "cases")
    threads = len(os.sched_getaffinity(0))
    print("[2/4] Cooling down before measurements (up to 3 minutes).", flush=True)
    cooled = cool_down(gpu)
    print("[3/4] Measuring calm and wind cases.", flush=True)
    measured = measure(programs, cases, WORK / "runs", WORK / "gpu", threads, gpu, free_memory())
    if not cooled["passed"]:
        measured["notes"].insert(
            0,
            f"The CPU was still above {COOL['cpu_c']:.0f} C or the GPU above {COOL['gpu_c']:.0f} C "
            f"{COOL_WAIT / 60:.0f} minutes after the builds, so the measurements started warm.",
        )
    print("[4/4] Checking every completed GPU run against reference SWAN.", flush=True)
    report = {
        "schema": 1,
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        **facts,
        "cuda_toolkit": toolkit(),
        "workload": {"cases": list(cases), "grid": list(GRID), "iterations": ITERATIONS},
        "cooldown": cooled,
        "ensemble_sizing": measured["sizing"],
        "results": measured["results"],
        "parity": parity(cases, WORK / "runs", measured["completed"], out),
        "notes": measured["notes"],
        "problems": measured["problems"],
        "minutes": {
            "build": round((built - started) / 60.0, 1),
            "measure": round((time.monotonic() - built) / 60.0, 1),
        },
    }
    write_report(report, out)
    shutil.rmtree(WORK / "runs", ignore_errors=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="build, measure, check and report")
    run_parser.add_argument("--out", type=Path, default=WORK / "results")
    args = parser.parse_args(argv)
    try:
        report = run(args.out)
    except Failure as failure:
        print(f"community_bench: {failure}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ncommunity_bench: interrupted", file=sys.stderr)
        return 130
    return 0 if succeeded(report) else 1


if __name__ == "__main__":
    sys.exit(main())
