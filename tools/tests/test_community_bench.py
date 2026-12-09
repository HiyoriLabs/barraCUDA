# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the community GPU benchmark: tools/community_bench.py, which runs
in the toolchain container, and the scripts that check a machine and start it
there, tools/community_bench.sh on Linux and tools/community_bench.ps1 on
Windows.

A benchmark that people run on their own machines and submit must time what
the README's table timed, report a mismatch with the reference as the bug it
is, carry no host name, user name or path, and stop early with what to fix.
The tests stand in for SWAN, bcuda, nvidia-smi, the MPS control daemon, Docker
and gh, so they need no GPU, no Docker and no network. The PowerShell
script's tests run where pwsh is installed, and are skipped elsewhere.
"""

from __future__ import annotations

import contextlib
import email.message
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import bench  # noqa: E402
import community_bench as cb  # noqa: E402
from community_bench import Failure  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
SMI_QUERY = "0, NVIDIA GeForce RTX 4090, 24564, 580.95.05, 8.9, 450.00, 450.00, 4, 16\n"
SMI_PLAIN = "| NVIDIA-SMI 580.95.05    Driver Version: 580.95.05    CUDA Version: 13.0     |\n"
needs_linux = pytest.mark.skipif(sys.platform != "linux", reason="runs Linux benchmark programs")


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def stand_in(path: Path, text: str) -> Path:
    write(path, text).chmod(0o755)
    return path


# --- the machine ----------------------------------------------------------------


def nvidia_smi(
    query: str | None = SMI_QUERY, plain: str | None = SMI_PLAIN
) -> Callable[[Sequence[str]], str | None]:
    """A stand-in for bench.command_output: nvidia-smi's query and its plain
    output, and git's commit."""

    def run(argv: Sequence[str]) -> str | None:
        if argv[0] == "git":
            return COMMIT
        return query if any(arg.startswith("--query-gpu") for arg in argv) else plain

    return run


@pytest.fixture
def host(tmp_path: Path) -> tuple[Path, Path]:
    """A /sys with two cores of two threads each, on mains power with the
    balanced profile's energy preference, and a /proc with the processor's
    model and 16 GiB of memory, 8 of them free."""
    sys_root, proc = tmp_path / "sys", tmp_path / "proc"
    cpu = sys_root / "devices" / "system" / "cpu"
    write(cpu / "online", "0-3\n")
    for n, siblings in enumerate(["0-1", "0-1", "2-3", "2-3"]):
        write(cpu / f"cpu{n}" / "topology" / "thread_siblings_list", siblings)
        write(
            cpu / f"cpu{n}" / "cpufreq" / "energy_performance_preference", "balance_performance\n"
        )
    write(cpu / "cpu0" / "cpufreq" / "scaling_governor", "powersave\n")
    supplies = sys_root / "class" / "power_supply"
    write(supplies / "AC" / "type", "Mains\n")
    write(supplies / "AC" / "online", "1\n")
    write(supplies / "BAT0" / "type", "Battery\n")
    write(proc / "cpuinfo", "processor\t: 0\nmodel name\t: Test CPU @ 3.00GHz\n")
    write(
        proc / "meminfo",
        "MemTotal:       16777216 kB\nMemAvailable:    8388608 kB\nHugePages_Total:       0\n",
    )
    return sys_root, proc


def test_machine_gives_the_hardware_and_software(host: tuple[Path, Path]) -> None:
    sys_root, proc = host
    env = {"BARRACUDA_BENCH_OS": "Ubuntu 24.04.1 LTS", "BARRACUDA_POWER_PROFILE": "balanced"}
    assert cb.machine(env, sys_root, proc, nvidia_smi(), release="6.8.0-49-generic") == {
        "platform": "linux",
        "os": "Ubuntu 24.04.1 LTS",
        "kernel": "6.8.0-49-generic",
        "cpu": {"model": "Test CPU @ 3.00GHz", "cores": 2, "threads": os.cpu_count()},
        "ram_gib": 16.0,
        "power": {
            "ac": True,
            "profile": "balanced",
            "energy_preference": ["balance_performance"],
            "governor": "powersave",
        },
        "gpu": {
            "name": "NVIDIA GeForce RTX 4090",
            "count": 1,
            "vram_mib": 24564.0,
            "driver": "580.95.05",
            "cuda": "13.0",
            "compute_capability": "8.9",
            "power_limit_w": 450.0,
            "default_power_limit_w": 450.0,
            "pcie": "gen 4 x16",
        },
        "barracuda": COMMIT,
    }


def test_on_windows_the_pc_counts_rather_than_wsls_virtual_machine(
    host: tuple[Path, Path],
) -> None:
    sys_root, proc = host
    env = {
        "BARRACUDA_BENCH_OS": "Microsoft Windows 11 Pro 23H2 (build 22631)",
        "BARRACUDA_BENCH_AC": "0",
        "BARRACUDA_BENCH_CPU_CORES": "8",
        "BARRACUDA_BENCH_CPU_THREADS": "16",
        "BARRACUDA_BENCH_RAM_BYTES": str(32 * 2**30),
    }
    facts = cb.machine(env, sys_root, proc, nvidia_smi(), "5.15.167.4-microsoft-standard-WSL2")
    assert facts["platform"] == "windows" and facts["kernel"].endswith("-WSL2")
    assert facts["cpu"] == {"model": "Test CPU @ 3.00GHz", "cores": 8, "threads": 16}
    assert facts["ram_gib"] == 32.0 and facts["power"]["ac"] is False


def test_what_cannot_be_read_is_unknown(tmp_path: Path) -> None:
    query = "0, NVIDIA RTX A2000, 6138, 580.95.05, 8.6, [N/A], [Not Supported], [N/A], [N/A]\n"
    facts = cb.machine({}, tmp_path / "sys", tmp_path / "proc", nvidia_smi(query, None), "6.8.0")
    assert facts["gpu"] == {
        "name": "NVIDIA RTX A2000",
        "count": 1,
        "vram_mib": 6138.0,
        "driver": "580.95.05",
        "cuda": None,
        "compute_capability": "8.6",
        "power_limit_w": None,
        "default_power_limit_w": None,
        "pcie": None,
    }
    assert facts["cpu"] == {"model": None, "cores": None, "threads": os.cpu_count()}
    assert facts["os"] is None and facts["ram_gib"] is None
    assert facts["power"] == {
        "ac": None, "profile": None, "energy_preference": None, "governor": None
    }  # fmt: skip


def test_the_gpu_is_the_one_the_host_script_chose() -> None:
    two = (
        SMI_QUERY
        + "1, NVIDIA RTX 6000 Ada Generation, 49140, 580.95.05, 8.9, 300.00, 300.00, 4, 16\n"
    )
    asked: list[Sequence[str]] = []
    smi = nvidia_smi(two)

    def run(argv: Sequence[str]) -> str | None:
        asked.append(argv)
        return smi(argv)

    gpu = cb.gpu_facts("1", run)
    # The limit that the driver enforces: on a laptop, power.limit reads [N/A].
    assert asked[0][1] == (
        "--query-gpu=index,name,memory.total,driver_version,compute_cap,enforced.power.limit,"
        "power.default_limit,pcie.link.gen.max,pcie.link.width.max"
    )
    assert gpu is not None and gpu["name"] == "NVIDIA RTX 6000 Ada Generation"
    assert gpu["count"] == 2
    assert cb.gpu_facts("2", nvidia_smi(two)) is None
    assert cb.gpu_facts("0", nvidia_smi(None)) is None


def test_the_toolkit_is_the_nvcc_that_bootstrap_installs() -> None:
    asked: list[Sequence[str]] = []

    def run(argv: Sequence[str]) -> str | None:
        asked.append(argv)
        return (
            "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.5, V13.5.37"
        )

    assert cb.toolkit(run) == "13.5"
    assert asked[0][1:] == [
        str(REPO / "tools" / "bootstrap.py"), "run", "--component", "cuda", "--", "nvcc", "--version"
    ]  # fmt: skip
    assert cb.toolkit(lambda argv: None) is None


def test_the_machine_cools_down_where_its_sensors_say(
    host: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sys_root, _ = host
    asked: list[Any] = []
    monkeypatch.setattr(
        bench, "cool_down", lambda limits, root, gpu_id: asked.append((limits, root, gpu_id))
    )
    # The GPU that the benchmark measures, not the first.
    monkeypatch.setattr(bench, "gpu_temperature", lambda gpu_id: 45.0 if gpu_id == "1" else None)
    cb.cool_down("1", sys_root)
    # No x86_pkg_temp here, as on an AMD processor: no limit on the CPU.
    write(sys_root / "class" / "thermal" / "thermal_zone0" / "type", "x86_pkg_temp\n")
    write(sys_root / "class" / "thermal" / "thermal_zone0" / "temp", "70000\n")
    cb.cool_down("0", sys_root)
    assert asked == [
        ({"gpu_c": 60.0, "max_wait": 180.0}, sys_root, "1"),
        ({"cpu_c": 65.0, "max_wait": 180.0}, sys_root, "0"),
    ]


# --- sources, builds and inputs ---------------------------------------------------


def tarball(*members: str) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name in members:
            payload = f"{name}\n".encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return data.getvalue()


class Response(io.BytesIO):
    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def test_swan_comes_from_the_release_else_from_swans_site(tmp_path: Path) -> None:
    data = tarball("swan4151/swanmain.ftn", "swan4151/switch.pl")
    pin = {
        "name": "swan4151.tar.gz",
        "url": "https://swan.example/swan4151.tar.gz",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    asked = []

    def urlopen(request: urllib.request.Request, timeout: float) -> Response:
        asked.append(request.full_url)
        if "github.com" in request.full_url:
            raise cb.Missing("HTTP 404")
        return Response(data)

    dest = tmp_path / "swan4151"
    assert cb.fetch_swan(dest, pin, urlopen) == dest
    assert (dest / "swanmain.ftn").read_text() == "swan4151/swanmain.ftn\n"
    assert asked == [
        "https://github.com/HiyoriLabs/barraCUDA/releases/download/upstream-sources/"
        "swan4151.tar.gz",
        pin["url"],
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["swan4151"]
    # Once extracted, the sources stay for the next run.
    assert cb.fetch_swan(dest, pin, urlopen) == dest and len(asked) == 2


def test_a_tarball_without_a_top_directory_is_the_sources_itself(tmp_path: Path) -> None:
    data = tarball("swanmain.ftn", "switch.pl")
    pin = {
        "name": "s.tar.gz",
        "url": "https://x.example/s",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    cb.fetch_swan(tmp_path / "swan", pin, lambda request, timeout: Response(data))
    assert sorted(path.name for path in (tmp_path / "swan").iterdir()) == [
        ".sha256", "swanmain.ftn", "switch.pl"
    ]  # fmt: skip


def test_sources_that_do_not_match_the_pin_are_refused(tmp_path: Path) -> None:
    data = tarball("swan4151/swanmain.ftn")
    pin = {"name": "swan4151.tar.gz", "url": "https://swan.example/s", "sha256": "0" * 64}
    with pytest.raises(
        Failure, match=r"(?s)could not fetch.*github.*expected 0{64}\n.*swan\.example"
    ):
        cb.fetch_swan(tmp_path / "swan4151", pin, lambda request, timeout: Response(data))
    assert not (tmp_path / "swan4151").exists()


def test_a_download_that_is_missing_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    request = urllib.request.Request("https://x.example/swan4151.tar.gz")

    def answer(code: int) -> Callable[..., Any]:
        def urlopen(req: urllib.request.Request, timeout: float) -> Any:
            raise urllib.error.HTTPError(req.full_url, code, "no", email.message.Message(), None)

        return urlopen

    monkeypatch.setattr(urllib.request, "urlopen", answer(404))
    with pytest.raises(cb.Missing, match="swan4151.tar.gz: HTTP 404"):
        cb.urlopen_once(request, 1.0)
    monkeypatch.setattr(urllib.request, "urlopen", answer(503))
    with pytest.raises(urllib.error.HTTPError):
        cb.urlopen_once(request, 1.0)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: "the response")
    assert cb.urlopen_once(request, 1.0) == "the response"


@needs_linux
def test_the_builds_take_as_many_jobs_as_memory_holds(host: tuple[Path, Path]) -> None:
    sys_root, proc = host
    cpus = len(os.sched_getaffinity(0))
    assert cb.build_jobs(proc, sys_root) == max(1, min(cpus, 4))
    # A container's own limit counts too.
    write(sys_root / "fs" / "cgroup" / "memory.max", f"{3 * 2**30}\n")
    assert cb.build_jobs(proc, sys_root) == 1
    write(sys_root / "fs" / "cgroup" / "memory.max", "max\n")
    assert cb.build_jobs(proc / "none", sys_root) == cpus


def test_the_builds_are_the_readmes_for_this_gpu(tmp_path: Path) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def step(argv: Sequence[str], env: Any, log: Path) -> int:
        calls.append((list(argv), dict(env)))
        return 0

    programs = cb.build(Path("/src/swan4151"), tmp_path / "build.log", 3, step)
    assert programs == {
        "swan": REPO / "build" / "cpu" / "cpu-release" / "bin" / "swan-ref",
        "swan-omp": REPO / "build" / "cpu" / "ref-omp" / "bin" / "swan-ref",
        "bcuda": REPO / "build" / "cuda" / "release-native" / "bin" / "bcuda",
    }
    bootstrap = [sys.executable, str(REPO / "tools" / "bootstrap.py"), "run", "--component"]
    assert [argv[:7] for argv, _ in calls] == [["nice", "-n", "10", *bootstrap]] * 6
    swan = ["-DBARRACUDA_SWAN_SOURCE_DIR=/src/swan4151", "-DBUILD_TESTING=OFF"]
    assert [argv[7:] for argv, _ in calls] == [
        ["reference", "--", "cmake", "--preset", "cpu-release", *swan],
        ["reference", "--", "cmake", "--build", "build/cpu/cpu-release", "--target", "swan-ref"],
        ["reference", "--", "cmake", "--preset", "cpu-release", "-B", "build/cpu/ref-omp", *swan,
         "-DBARRACUDA_SWAN_OPT=-O2;-fopenmp", "-DCMAKE_EXE_LINKER_FLAGS=-fopenmp"],
        ["reference", "--", "cmake", "--build", "build/cpu/ref-omp", "--target", "swan-ref"],
        ["cuda", "--", "cmake", "--preset", "release", "-B", "build/cuda/release-native",
         "-DCMAKE_CUDA_ARCHITECTURES=native", "-DBUILD_TESTING=OFF"],
        ["cuda", "--", "cmake", "--build", "build/cuda/release-native", "--target", "bcuda"],
    ]  # fmt: skip
    assert {(env["CMAKE_BUILD_PARALLEL_LEVEL"], env["FC"]) for _, env in calls} == {
        ("3", "gfortran-13")
    }


def test_a_failed_build_ends_the_run_with_the_end_of_its_output(tmp_path: Path) -> None:
    def step(argv: Sequence[str], env: Any, log: Path) -> int:
        with log.open("a") as out:
            out.write("".join(f"line {n}\n" for n in range(40)))
        return 2 if argv[-1] == "bcuda" else 0

    lines = "\n".join(f"line {n}" for n in range(10, 40))
    with pytest.raises(Failure) as failure:
        cb.build(Path("/swan"), tmp_path / "build.log", 1, step)
    assert str(failure.value) == f"Building bcuda failed (status 2). The end of build.log:\n{lines}"


def test_a_step_whose_compiler_was_killed_runs_again_one_job_at_a_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    levels: list[str] = []

    def step(argv: Sequence[str], env: Any, log: Path) -> int:
        if argv[-1] != "bcuda":
            return 0
        levels.append(env["CMAKE_BUILD_PARALLEL_LEVEL"])
        if len(levels) == 1:
            with log.open("a") as out:
                out.write("g++-13: fatal error: Killed signal terminated program cc1plus\n")
            return 1
        return 0

    cb.build(Path("/swan"), tmp_path / "build.log", 4, step, tmp_path)
    assert levels == ["4", "1"]
    assert (
        "A build process died (killed); building again one job at a time" in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("said", "oom", "how"),
    [
        ("nvlink fatal   : Segmentation fault (core dumped)\n", False, "crashed"),
        ("internal compiler error: in emit_move_insn\n", False, "crashed"),
        ("ninja: build stopped: subcommand failed.\n", True, "killed"),
        ("ptxas fatal   : Memory allocation failure\n", False, "killed"),
    ],
)
def test_a_step_that_dies_again_ends_the_run_with_what_to_fix(
    tmp_path: Path, said: str, oom: bool, how: str
) -> None:
    calls = []

    def step(argv: Sequence[str], env: Any, log: Path) -> int:
        calls.append(argv)
        with log.open("a") as out:
            out.write(said)
        if oom:
            # The container's memory limit kills a process on each attempt.
            write(tmp_path / "fs" / "cgroup" / "memory.events", f"oom_kill {len(calls)}\n")
        return 1

    with pytest.raises(Failure) as failure:
        cb.build(Path("/swan"), tmp_path / "build.log", 4, step, tmp_path)
    assert len(calls) == 2
    assert str(failure.value).endswith(cb.DIED[how])


def test_an_error_in_the_code_is_not_built_again(tmp_path: Path) -> None:
    calls = []

    def step(argv: Sequence[str], env: Any, log: Path) -> int:
        calls.append(argv)
        with log.open("a") as out:
            out.write("swan.cpp:1:1: error: expected unqualified-id\n")
        return 1

    with pytest.raises(Failure) as failure:
        cb.build(Path("/swan"), tmp_path / "build.log", 4, step, tmp_path)
    assert len(calls) == 1
    assert str(failure.value).endswith("expected unqualified-id")


def test_a_build_step_shows_ninjas_progress_a_tenth_at_a_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ninja = stand_in(
        tmp_path / "ninja",
        '#!/bin/sh\nfor n in 1 2 3 4 5 6 7 8 9 10; do echo "[$n/10] Building $n"; done\n'
        "echo linked >&2\nexit 3\n",
    )
    log = write(tmp_path / "build.log", "before\n")
    assert cb.logged([str(ninja)], dict(os.environ), log) == 3
    assert capsys.readouterr().out == "".join(f"  {10 * n}%\n" for n in range(1, 11))
    steps = "".join(f"[{n}/10] Building {n}\n" for n in range(1, 11))
    assert log.read_text() == f"before\n$ {ninja}\n{steps}linked\n"


def test_the_cases_are_the_readmes(tmp_path: Path) -> None:
    cases = cb.write_cases(tmp_path / "cases")
    assert sorted(cases) == ["calm", "wind"]
    # The cases that the README's chart takes, in the same order.
    assert tuple(cases) == cb.perf_chart.CASES
    for case in cases.values():
        text = (case / "INPUT").read_text()
        assert " 214 111 CIRCLE 36 0.035 1.0 34\n" in text
        assert text.endswith("NUM STOPC npnts=101. STAT mxitst=5\nCOMPUTE\nSTOP\n")
        assert len((case / "outer.bot").read_text().splitlines()) == 112
    calm, wind = ((cases[name] / "INPUT").read_text() for name in ("calm", "wind"))
    assert "WIND" not in calm and "\nFRICTION JONSWAP\n" in calm
    assert "\nWIND 8.00 75.00\n" in wind and "\nFRICTION JONSWAP CONSTANT 0.067\n" in wind
    # The corpus generator's own grid is as it was.
    assert (bench.corpus.OUTER_MX, bench.corpus.OUTER_MY) == (20, 12)


# --- measurements -------------------------------------------------------------------


GPU_FREE = {"value": 2000.0}


@pytest.fixture
def gpu_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory for stand-ins of nvidia-smi and the MPS control daemon,
    found only if a test puts them there; a GPU on which a run peaks at
    1000 MiB, with 300 MiB in use before the runs and GPU_FREE MiB free, so
    that two simulations fit in parallel; and small cases."""
    bin_dir = tmp_path / "gpu-tools"
    bin_dir.mkdir()
    monkeypatch.setattr(bench, "NVIDIA_SMI", str(bin_dir / "nvidia-smi"))
    monkeypatch.setattr(bench, "MPS_CONTROL", str(bin_dir / "nvidia-cuda-mps-control"))
    monkeypatch.setattr(
        bench,
        "MPS",
        {
            "CUDA_MPS_PIPE_DIRECTORY": str(tmp_path / "mps-pipe"),
            "CUDA_MPS_LOG_DIRECTORY": str(tmp_path / "mps-log"),
        },
    )
    monkeypatch.setattr(bench, "MPS_TIMEOUT", 5.0)
    monkeypatch.setattr(cb, "GRID", (20, 12))
    monkeypatch.setitem(GPU_FREE, "value", 2000.0)
    monkeypatch.setattr(cb, "gpu_memory", lambda gpu: (300.0, GPU_FREE["value"]))

    @contextlib.contextmanager
    def samples(log: Path, gpu: str) -> Iterator[dict[str, Any]]:
        assert gpu == "0"
        found: dict[str, Any] = {}
        yield found
        found.update(dict.fromkeys(cb.GPU_SAMPLED) | {"memory_mib_max": 1000.0})

    monkeypatch.setattr(cb, "gpu_samples", samples)
    return bin_dir


def measure(
    tmp_path: Path, extra: str = "", threads: int = 1
) -> tuple[dict[str, Path], dict[str, Any], Path]:
    """The cases, and measure() on them with stand-in programs, on GPU 0 and
    with 16 GiB of host memory free."""
    cases = cb.write_cases(tmp_path / "cases")
    runs = tmp_path / "runs"
    measured = cb.measure(
        programs(tmp_path, extra), cases, runs, tmp_path / "gpu", threads, "0", 16 * 2**30
    )
    return cases, measured, runs


def programs(tmp_path: Path, extra: str = "") -> dict[str, Path]:
    """Stand-ins for the reference, its OpenMP build and bcuda: each leaves
    what a run of five iterations leaves, but for its start time, attaches to
    MPS where it runs, logs how it ran, then runs extra."""
    log = tmp_path / "runs.log"
    text = (
        "#!/bin/sh\n"
        f'echo "$(basename "$0") $* omp=$OMP_NUM_THREADS mps=$CUDA_MPS_PIPE_DIRECTORY '
        f'$(basename "$PWD")" >> {log}\n'
        'printf "\\n   Execution started at 20261206.%06d   \\n" $(($$ % 1000000)) > PRINT\n'
        'for i in 1 2 3 4 5; do printf " iteration    %d; sweep 1\\n" "$i" >> PRINT; done\n'
        "echo '  1.0  2.0' > OP.tbl\necho 'SWAN   1' > OP.sp2\necho nest > inner.nst\n"
        "echo 'SWAN is processing'\ntouch norm_end\n"
        '[ -z "$CUDA_MPS_LOG_DIRECTORY" ] || '
        'echo "[x] New client $$ from user 0" >> "$CUDA_MPS_LOG_DIRECTORY/control.log"\n'
        f"{extra}"
    )
    return {name: stand_in(tmp_path / "bin" / name, text) for name in ("swan", "swan-omp", "bcuda")}


def runs_log(tmp_path: Path) -> list[list[str]]:
    return [line.split() for line in (tmp_path / "runs.log").read_text().splitlines()]


KEPT = {"reference", "gpu-1", "gpu-2", "gpu-3", "gpu-ensemble-01", "gpu-ensemble-02"}


@needs_linux
def test_measure_times_every_configuration_on_each_case(
    tmp_path: Path, gpu_tools: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases, measured, runs = measure(tmp_path, threads=3)
    sizing = measured["sizing"]
    assert sizing == {
        "runs": 2,
        "limited_by": "GPU memory",
        "memory_share": 0.85,
        "gpu_free_mib": 2000.0,
        "run_gpu_mib": 700.0,
        "host_free_mib": 16384,
        "run_host_mib": sizing["run_host_mib"],
    }
    assert 0 < sizing["run_host_mib"] < 100
    for name in ("calm", "wind"):
        result = measured["results"][name]
        assert [type(t) for t in result["bcuda_cuda_s"]] == [float] * 3
        assert result["gpu_ensemble"] == {
            "runs": 2,
            "makespan_s": result["gpu_ensemble"]["makespan_s"],
            "failed": 0,
            "mps": False,
            "mps_attached": None,
            "gpu": dict.fromkeys(cb.GPU_SAMPLED) | {"memory_mib_max": 1000.0},
        }
        assert result["gpu_ensemble"]["makespan_s"] >= 0.0
        assert type(result["swan_serial_s"]) is float and type(result["swan_openmp_s"]) is float
        assert result["openmp_threads"] == 3
        assert result["cpu_ensemble"]["runs"] == 3 and result["cpu_ensemble"]["failed"] == 0
        assert result["cpu_ensemble"]["makespan_s"] >= 0.0
        assert {path.name for path in (runs / name).iterdir()} == KEPT
    assert measured["problems"] == []
    assert measured["notes"] == [
        "NVIDIA's Multi-Process Service isn't available here, as on WSL 2, so the GPU's "
        "parallel simulations shared it by time-slicing, unlike the README's."
    ]
    assert measured["completed"] == {runs / name / kept for name in cases for kept in KEPT}
    # The GPU first, and the heaviest on the CPU last.
    log = runs_log(tmp_path)
    assert [line[0] for line in log] == ["bcuda"] * 10 + ["swan"] * 2 + ["swan-omp"] * 2 + [
        "swan"
    ] * 6
    assert all(line[1:3] == ["--backend", "cuda"] for line in log[:10])
    assert all("omp=3" in line for line in log if line[0] == "swan-omp")
    assert not any(word.startswith("mps=/") for line in log for word in line)
    out = capsys.readouterr().out
    assert re.search(r"^calm: bcuda --backend cuda, run 1 of 3: \d+\.\d\d s$", out, re.MULTILINE)
    assert re.search(r"^wind: 3 SWAN simulations in parallel: \d+\.\d\d s$", out, re.MULTILINE)
    check = cb.parity(cases, runs, measured["completed"], tmp_path / "out")
    assert check == {"identical": True, "runs_compared": 10, "differences": [], "unchecked": []}


def test_the_gpus_parallel_simulations_share_it_through_mps(
    tmp_path: Path, gpu_tools: Path
) -> None:
    log = tmp_path / "mps.log"
    stand_in(gpu_tools / "nvidia-cuda-mps-control", f'#!/bin/sh\necho "$@ $(cat)" >> {log}\n')
    cases, measured, _ = measure(tmp_path)
    assert measured["sizing"]["runs"] == 2 and measured["sizing"]["limited_by"] == "GPU memory"
    for name in cases:
        assert measured["results"][name]["gpu_ensemble"]["mps"] is True
        assert measured["results"][name]["gpu_ensemble"]["mps_attached"] == 2
    assert measured["notes"] == []
    assert log.read_text().splitlines() == ["-d ", " quit"] * 2
    # Only the parallel simulations run under MPS.
    under = sorted(line[-1] for line in runs_log(tmp_path) if line[-2].startswith("mps=/"))
    assert under == ["gpu-ensemble-01", "gpu-ensemble-01", "gpu-ensemble-02", "gpu-ensemble-02"]


def test_where_mps_does_not_start_the_runs_are_time_sliced(tmp_path: Path, gpu_tools: Path) -> None:
    stand_in(gpu_tools / "nvidia-cuda-mps-control", "#!/bin/sh\nexit 1\n")
    cases, measured, _ = measure(tmp_path)
    assert [measured["results"][n]["gpu_ensemble"]["mps"] for n in cases] == [False, False]
    assert len(measured["notes"]) == 1
    assert measured["notes"][0].startswith("NVIDIA's Multi-Process Service did not start (Command")
    assert measured["results"]["calm"]["gpu_ensemble"]["failed"] == 0


def test_a_gpu_with_little_free_memory_runs_fewer_in_parallel(
    tmp_path: Path, gpu_tools: Path
) -> None:
    GPU_FREE["value"] = 900.0
    _, measured, runs = measure(tmp_path)
    assert measured["sizing"]["runs"] == 1
    assert [measured["results"][n]["gpu_ensemble"]["runs"] for n in ("calm", "wind")] == [1, 1]
    assert sorted(p.name for p in (runs / "calm").iterdir() if "ensemble" in p.name) == [
        "gpu-ensemble-01"
    ]


@pytest.mark.parametrize(
    ("free", "run", "host", "rss", "mps", "runs", "limited_by"),
    [
        # This host: a 16 GiB GPU, about 700 MiB a run.
        (15800.0, 700.0, 23000.0, 300.0, True, 19, "GPU memory"),
        # An 80 GB GPU: as many as MPS takes, or with time-slicing, as its memory holds.
        (80000.0, 700.0, 500000.0, 300.0, True, 48, "MPS clients"),
        (80000.0, 700.0, 500000.0, 300.0, False, 97, "GPU memory"),
        # A big GPU in a small machine.
        (46000.0, 700.0, 12000.0, 400.0, False, 25, "host memory"),
        # Too little free for even one: one.
        (500.0, 700.0, 12000.0, 300.0, True, 1, "GPU memory"),
        # Unknown host memory leaves the GPU's limit.
        (15800.0, 700.0, None, 300.0, False, 19, "GPU memory"),
        # Unmeasured: one, alone.
        (None, 700.0, 12000.0, 300.0, True, 1, None),
        (15800.0, None, 12000.0, 300.0, True, 1, None),
        (15800.0, -5.0, 12000.0, 300.0, True, 1, None),
    ],
)  # fmt: skip
def test_the_runs_at_a_time_are_as_many_as_the_memory_holds(
    free: float | None,
    run: float | None,
    host: float | None,
    rss: float,
    mps: bool,
    runs: int,
    limited_by: str | None,
) -> None:
    sizing = cb.ensemble_size(free, run, host, rss, mps)
    assert (sizing["runs"], sizing["limited_by"]) == (runs, limited_by)
    assert (sizing["gpu_free_mib"], sizing["run_gpu_mib"], sizing["run_host_mib"]) == (
        free,
        run,
        rss,
    )


def test_the_gpus_samples_and_memory_are_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = tmp_path / "smi.log"
    smi = tmp_path / "bin" / "nvidia-smi"
    monkeypatch.setattr(bench, "NVIDIA_SMI", str(smi))
    stand_in(
        smi,
        f'#!/bin/sh\necho "$*" >> {calls}\n'
        'case "$*" in\n'
        "  *--loop-ms=*) for used in 300 1500 1200; do\n"
        '      echo "2026/12/06 06:00:00.000, $used, 51, 2505, 9001, 61.5, 0x0000000000000004, P2, 80.00, 80.00"\n'
        "    done\n"
        "    exec sleep 60 ;;\n"
        '  *memory.used,memory.free*) echo "${SMI_MEMORY:-310, 15800}" ;;\n'
        "esac\n",
    )
    log = tmp_path / "gpu.csv"
    with cb.gpu_samples(log, "1") as found:
        deadline = time.monotonic() + 30
        while log.read_text().count("\n") < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert found == {
        "memory_mib_max": 1500.0,
        "sm_mhz_mean": 2505,
        "power_w_mean": 61.5,
        "temp_c_max": 51.0,
        "power_capped": 1.0,
        "heat_slowed": 0.0,
    }
    (loop,) = calls.read_text().splitlines()
    assert loop.split() == [
        f"--query-gpu={bench.GPU_SAMPLE}", "--format=csv,noheader,nounits", "--loop-ms=200", "--id=1"
    ]  # fmt: skip
    assert cb.gpu_memory("1") == (310.0, 15800.0)
    assert calls.read_text().splitlines()[-1] == (
        "--query-gpu=memory.used,memory.free --format=csv,noheader,nounits --id=1"
    )
    for answer in ("[N/A], [N/A]", "nothing"):
        monkeypatch.setenv("SMI_MEMORY", answer)
        assert cb.gpu_memory("1") == (None, None)


def test_failed_runs_are_reported_rather_than_timed(tmp_path: Path, gpu_tools: Path) -> None:
    fail = (
        'case "$(basename "$0") $(basename "$PWD")" in\n'
        '  "bcuda gpu-2"|"bcuda gpu-ensemble-01"|"swan-omp openmp"|"swan cpu-ensemble-002") exit 1 ;;\n'
        "esac\n"
    )
    cases, measured, runs = measure(tmp_path, fail, threads=2)
    calm = measured["results"]["calm"]
    assert calm["bcuda_cuda_s"][1] is None and calm["swan_openmp_s"] is None
    assert calm["gpu_ensemble"]["makespan_s"] is None and calm["gpu_ensemble"]["failed"] == 1
    assert calm["cpu_ensemble"]["makespan_s"] is None and calm["cpu_ensemble"]["failed"] == 1
    assert "calm, bcuda --backend cuda, run 2 of 3: gpu-2: exit status 1" in measured["problems"]
    assert len(measured["problems"]) == 8
    # The runs that completed are still compared.
    check = cb.parity(cases, runs, measured["completed"], tmp_path / "out")
    assert check["identical"] is True and check["runs_compared"] == 6


def test_a_program_that_does_not_start_ends_the_run(tmp_path: Path) -> None:
    case = write(tmp_path / "case" / "INPUT", "STOP\n").parent
    with pytest.raises(Failure, match="did not start"):
        cb.run_batch([str(tmp_path / "missing")], {}, case, {}, [tmp_path / "a", tmp_path / "b"])


def test_a_bcuda_run_that_differs_is_a_bug_kept_with_the_reference(
    tmp_path: Path, gpu_tools: Path
) -> None:
    differ = '[ "$(basename "$0") $(basename "$PWD")" != "bcuda gpu-2" ] || echo 9 > OP.tbl\n'
    cases, measured, runs = measure(tmp_path, differ)
    out = tmp_path / "out"
    check = cb.parity(cases, runs, measured["completed"], out)
    assert check == {
        "identical": False,
        "runs_compared": 10,
        "differences": [
            {"case": "calm", "run": "gpu-2", "files": ["OP.tbl"]},
            {"case": "wind", "run": "gpu-2", "files": ["OP.tbl"]},
        ],
        "unchecked": [],
    }
    assert sorted(p.name for p in (out / "differences" / "calm").iterdir()) == [
        "gpu-2", "reference"
    ]  # fmt: skip
    assert (out / "differences" / "calm" / "gpu-2" / "OP.tbl").read_text() == "9\n"


def test_files_that_only_one_run_writes_differ_too(tmp_path: Path, gpu_tools: Path) -> None:
    only = (
        'if [ "$(basename "$0")" = bcuda ]; then\n'
        '  [ "$(basename "$PWD")" != gpu-3 ] || echo x > extra.txt\n'
        "else\n  echo y > own.txt\nfi\n"
    )
    cases, measured, runs = measure(tmp_path, only)
    check = cb.parity(cases, runs, measured["completed"], tmp_path / "out")
    files = {(d["case"], d["run"]): d["files"] for d in check["differences"]}
    assert len(files) == 10
    assert files[("calm", "gpu-3")] == [
        "own.txt (only in the reference's run)", "extra.txt (only in bcuda's run)"
    ]  # fmt: skip
    assert files[("wind", "gpu-ensemble-01")] == ["own.txt (only in the reference's run)"]


def test_without_a_reference_run_parity_is_unchecked(tmp_path: Path, gpu_tools: Path) -> None:
    fail = '[ "$(basename "$0") $(basename "$PWD")" != "swan reference" ] || exit 1\n'
    cases, measured, runs = measure(tmp_path, fail)
    assert cb.parity(cases, runs, measured["completed"], tmp_path / "out") == {
        "identical": None,
        "runs_compared": 0,
        "differences": [],
        "unchecked": ["calm", "wind"],
    }


def test_a_difference_is_a_bug_though_another_case_went_unchecked(
    tmp_path: Path, gpu_tools: Path
) -> None:
    both = (
        'case "$(basename "$(dirname "$PWD")") $(basename "$0") $(basename "$PWD")" in\n'
        '  "wind swan reference") exit 1 ;;\n'
        '  "calm bcuda gpu-2") echo 9 > OP.tbl ;;\n'
        "esac\n"
    )
    cases, measured, runs = measure(tmp_path, both)
    check = cb.parity(cases, runs, measured["completed"], tmp_path / "out")
    assert check == {
        "identical": False,
        "runs_compared": 5,
        "differences": [{"case": "calm", "run": "gpu-2", "files": ["OP.tbl"]}],
        "unchecked": ["wind"],
    }
    text = cb.summary(report(parity=check))
    assert (
        "**Parity: BarraCUDA's files differ from the reference SWAN's in 1 of its 5 runs." in text
    )
    assert "\n- `calm`, gpu-2: OP.tbl\n" in text
    assert cb.form_fields(report(parity=check), text, False)["parity"] == (
        "Differs from the reference"
    )


# --- the report ---------------------------------------------------------------------


def report(**changes: Any) -> dict[str, Any]:
    """A run's report as run() writes it, on this host's numbers."""

    def case(cuda: list[float | None], gpu: float, serial: float, omp: float, cpu: float) -> dict:
        return {
            "bcuda_cuda_s": cuda,
            "gpu_ensemble": {
                "runs": 12,
                "makespan_s": gpu,
                "failed": 0,
                "mps": True,
                "mps_attached": 12,
                "gpu": dict.fromkeys(cb.GPU_SAMPLED),
            },
            "swan_serial_s": serial,
            "swan_openmp_s": omp,
            "openmp_threads": 20,
            "cpu_ensemble": {"runs": 20, "makespan_s": cpu, "failed": 0},
        }

    found: dict[str, Any] = {
        "schema": 1,
        "date": "2026-12-06",
        "platform": "linux",
        "os": "Ubuntu 22.04.5 LTS",
        "kernel": "6.8.0-49-generic",
        "cpu": {"model": "13th Gen Intel(R) Core(TM) i9-13900H", "cores": 14, "threads": 20},
        "ram_gib": 31.0,
        "power": {
            "ac": True,
            "profile": "performance",
            "energy_preference": ["performance"],
            "governor": "powersave",
        },
        "gpu": {
            "name": "NVIDIA RTX 5000 Ada Generation Laptop GPU",
            "count": 1,
            "vram_mib": 16376.0,
            "driver": "595.112.07",
            "cuda": "13.2",
            "compute_capability": "8.9",
            "power_limit_w": 80.0,
            "default_power_limit_w": 80.0,
            "pcie": "gen 4 x16",
        },
        "barracuda": COMMIT,
        "cuda_toolkit": "13.5",
        "workload": {"cases": ["calm", "wind"], "grid": [214, 111], "iterations": 5},
        "cooldown": {"waited_s": 35.2, "passed": True, "cpu_c": 61.0, "gpu_c": 48.0},
        "ensemble_sizing": {
            "runs": 12,
            "limited_by": "GPU memory",
            "memory_share": 0.85,
            "gpu_free_mib": 15886.0,
            "run_gpu_mib": 1050.0,
            "host_free_mib": 23000,
            "run_host_mib": 310.2,
        },
        "results": {
            "calm": case([3.3, 3.4, 3.35], 7.2, 29.88, 9.11, 68.71),
            "wind": case([4.6, 4.6, 4.6], 9.9, 36.94, 11.81, 89.38),
        },
        "parity": {"identical": True, "runs_compared": 30, "differences": [], "unchecked": []},
        "notes": [],
        "problems": [],
        "minutes": {"build": 14.2, "measure": 5.3},
    }
    return found | changes


def test_the_summary_is_the_readmes_table() -> None:
    text = cb.summary(report())
    assert text.startswith("**BarraCUDA on NVIDIA RTX 5000 Ada Generation Laptop GPU, Linux**\n")
    for row in (
        "| One simulation | `calm` (s) | `wind` (s) |",
        "| Fortran SWAN, serial | 29.88 | 36.94 |",
        "| Fortran SWAN, OpenMP, 20 threads | 9.11 | 11.81 |",
        "| BarraCUDA, GPU (`--backend cuda`), mean of 3 | 3.35 | 4.60 |",
        "| BarraCUDA's speed-up over serial | 8.9x | 8.0x |",
        "| BarraCUDA's speed-up over OpenMP | 2.7x | 2.6x |",
        "| Parallel simulations | `calm` (simulations an hour) | `wind` (simulations an hour) |",
        "| BarraCUDA, GPU, 12 in parallel under MPS | 6000 | 4364 |",
        "| Fortran SWAN, 20 in parallel | 1048 | 806 |",
        "| BarraCUDA's speed-up | 5.7x | 5.4x |",
    ):
        assert f"\n{row}\n" in text
    assert (
        "\n\nBarraCUDA's parallel simulations: 12, as many as 85% of the GPU's free memory, "
        "15886 MiB, holds at 1050 MiB each, one simulation's measured peak.\n\n"
    ) in text
    assert (
        "**Parity:** BarraCUDA wrote the same files as the reference SWAN, but for the start "
        "time in PRINT, in all 30 of its runs." in text
    )
    assert text.endswith(
        "\nGPU: NVIDIA RTX 5000 Ada Generation Laptop GPU, 16 GiB, driver 595.112.07 (CUDA 13.2), "
        "compute capability 8.9, power limit 80 W. CPU: 13th Gen Intel(R) Core(TM) i9-13900H, "
        "14 cores, 20 threads. Memory: 31.0 GiB. Linux: Ubuntu 22.04.5 LTS, kernel "
        "6.8.0-49-generic. Power: on AC power, power profile performance, CPU energy preference "
        "performance, CPU governor powersave. BarraCUDA 0123456789ab, built with CUDA 13.5.\n"
    )


def test_completion_names_the_status_and_each_speedup_baseline() -> None:
    text = cb.completion(report())
    assert text.startswith(
        "BENCHMARK SUCCEEDED\nParity: PASS (30 GPU runs match reference SWAN).\n"
    )
    assert "Build: 14.2 min. Measure and check: 5.3 min." in text
    assert "calm: 8.9x vs serial SWAN; 2.7x vs OpenMP SWAN." in text
    assert "wind: 8.0x vs serial SWAN; 2.6x vs OpenMP SWAN." in text
    assert "calm parallel throughput: 5.7x vs parallel serial SWAN." in text
    assert "wind parallel throughput: 5.4x vs parallel serial SWAN." in text
    assert "below 1.0x means slower" in text

    found = report()
    found["results"]["calm"]["swan_openmp_s"] = 1.0
    found["results"]["calm"]["gpu_ensemble"]["mps"] = False
    text = cb.completion(found)
    assert "calm: 8.9x vs serial SWAN; 0.3x vs OpenMP SWAN." in text
    assert "time-sliced, not under MPS" in text


@pytest.mark.parametrize("failure", ["mismatch", "unchecked", "run"])
def test_completion_and_exit_status_do_not_claim_failed_benchmarks_succeeded(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = report()
    if failure == "mismatch":
        found["parity"]["identical"] = False
    elif failure == "unchecked":
        found["parity"]["identical"] = None
    elif failure == "run":
        found["problems"] = ["calm, serial SWAN: reference: exit status 1"]
        found["results"]["calm"]["swan_serial_s"] = None
    text = cb.completion(found)
    assert text.startswith("BENCHMARK COMPLETED WITH ERRORS\n")
    assert "BENCHMARK SUCCEEDED" not in text
    if failure == "mismatch":
        assert "Parity: FAIL" in text and "please submit this bug" in text
    elif failure == "unchecked":
        assert "Parity: NOT CHECKED" in text
    elif failure == "run":
        assert "ERROR: calm, serial SWAN: reference: exit status 1" in text
        assert "calm: - vs serial SWAN;" in text
    monkeypatch.setattr(cb, "run", lambda out: found)
    assert cb.main(["run"]) == 1


def test_chart_eligibility_does_not_change_benchmark_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = report()
    found["gpu"]["name"] = "invalid <name>"
    text = cb.completion(found)
    assert text.startswith("BENCHMARK SUCCEEDED\n")
    assert "ERROR: gpu.name should be" in text
    monkeypatch.setattr(cb, "run", lambda out: found)
    assert cb.main(["run"]) == 0


def test_submission_page_keeps_the_long_url_out_of_terminal_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = report(platform="windows")
    text = cb.write_report(found, tmp_path)
    page = (tmp_path / "submit.html").read_text()
    (link,) = re.findall(r'<a href="(https:[^"]+)">', page)
    assert html.unescape(link) == cb.issue_url(found, text)
    assert "Open pre-filled GitHub issue" in page and "Submit new issue" in page
    assert "Platform: <strong>Windows (WSL 2)</strong>" in page
    assert "Parity: <strong>Identical to the reference</strong>" in page
    assert "Nothing has been sent." in page
    assert (tmp_path / "completion.txt").read_text() == cb.completion(found)
    monkeypatch.setattr(cb, "URL_LIMIT", 100)
    cb.write_report(found, tmp_path)
    page = (tmp_path / "submit.html").read_text()
    assert "If Results JSON is empty, copy and paste" in page
    assert 'href="results.json"' in page and 'href="summary.md"' in page


def test_a_mismatch_is_reported_as_a_bug(tmp_path: Path) -> None:
    check = {
        "identical": False,
        "runs_compared": 30,
        "differences": [{"case": "calm", "run": "gpu-2", "files": ["OP.tbl", "PRINT"]}],
        "unchecked": [],
    }
    problems = ["calm, serial SWAN: reference: exit status 1"]
    text = cb.summary(report(parity=check, notes=["A note."], problems=problems))
    assert (
        "\n**Parity: BarraCUDA's files differ from the reference SWAN's in 1 of its 30 runs. That "
        "is a bug in BarraCUDA: please submit this result.**\n- `calm`, gpu-2: OP.tbl, PRINT\n"
    ) in text
    assert "\n\nA note.\n" in text
    assert text.endswith("\nRuns that failed:\n- calm, serial SWAN: reference: exit status 1\n")


def test_failures_and_unknowns_show_as_such() -> None:
    found = report(
        platform="windows",
        os=None,
        gpu=None,
        ram_gib=None,
        cuda_toolkit=None,
        barracuda=None,
        cpu={"model": None, "cores": None, "threads": 16},
        power={"ac": None, "profile": None, "energy_preference": None, "governor": None},
        parity={"identical": None, "runs_compared": 0, "differences": [], "unchecked": ["calm"]},
    )
    calm = found["results"]["calm"]
    calm["swan_serial_s"] = None
    calm["bcuda_cuda_s"][0] = None
    calm["gpu_ensemble"] |= {"makespan_s": None, "mps": False}
    text = cb.summary(found)
    assert text.startswith("**BarraCUDA on an NVIDIA GPU, Windows (WSL 2)**\n")
    for row in (
        "| Fortran SWAN, serial | failed | 36.94 |",
        "| BarraCUDA, GPU (`--backend cuda`), mean of 3 | failed | 4.60 |",
        "| BarraCUDA's speed-up over serial | - | 8.0x |",
        "| BarraCUDA, GPU, 12 in parallel, time-sliced | failed | 4364 |",
        "| BarraCUDA's speed-up | - | 5.4x |",
    ):
        assert f"\n{row}\n" in text
    assert "\n**Parity: not checked**, since a reference run or every bcuda run failed.\n" in text
    assert (
        "\nCPU: unknown, 16 threads. Windows (WSL 2): kernel 6.8.0-49-generic. BarraCUDA "
        "unknown, built with CUDA unknown.\n"
    ) in text
    # Failed runs and unknowns are a row in the README's chart, but not a
    # report without its GPU.
    assert text.endswith(
        "\n**The README's chart can't take this result**, since in its results.json:\n"
        "- gpu.name should be the GPU's name, as the README's table shows it, at most 96 "
        "letters, digits, spaces and ( ) . + / -, without www.\n"
        "- gpu.vram_mib should be the GPU's memory in MiB, or null\n\n"
        "Please submit it anyway, so that the benchmark can be fixed.\n"
    )
    assert cb.issue_title(found) == "Benchmark: an NVIDIA GPU, Windows (WSL 2)"
    assert cb.form_fields(found, text, False)["gpu"] == "unknown"


@pytest.mark.parametrize(
    ("limited_by", "runs", "sentence"),
    [
        ("host memory", 12, "12, as many as 85% of the memory free to the container, 23000 MiB, "
         "holds at 310 MiB each, one simulation's peak resident size."),
        ("MPS clients", 48, "48, the most that MPS takes, fewer than the GPU's memory holds."),
        (None, 1, "1, since nvidia-smi could not tell the GPU's memory."),
    ],
)  # fmt: skip
def test_the_summary_says_what_limited_the_parallel_simulations(
    limited_by: str | None, runs: int, sentence: str
) -> None:
    sizing = report()["ensemble_sizing"] | {"limited_by": limited_by, "runs": runs}
    assert cb.sizing_line(sizing) == f"BarraCUDA's parallel simulations: {sentence}"


def test_the_issue_has_the_forms_shape() -> None:
    found = report()
    body = cb.issue_body(cb.form_fields(found, "SUMMARY\n", pretty=True))
    assert body == (
        "### GPU\n\nNVIDIA RTX 5000 Ada Generation Laptop GPU\n\n"
        "### Platform\n\nLinux\n\n"
        "### Parity\n\nIdentical to the reference\n\n"
        "### Results\n\nSUMMARY\n\n"
        f"### Results JSON\n\n```json\n{json.dumps(found, indent=1)}\n```\n\n"
        "### Notes\n\n_No response_\n"
    )
    assert cb.issue_title(found) == "Benchmark: NVIDIA RTX 5000 Ada Generation Laptop GPU, Linux"


def query(url: str) -> dict[str, str]:
    parts = urllib.parse.urlsplit(url)
    assert (parts.scheme, parts.netloc) == ("https", "github.com")
    assert parts.path == "/HiyoriLabs/barraCUDA/issues/new"
    return dict(urllib.parse.parse_qsl(parts.query))


def test_the_link_fills_the_form_in_within_githubs_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    found = report()
    text = cb.summary(found)
    url = cb.issue_url(found, text)
    assert len(url) <= cb.URL_LIMIT
    assert query(url) == {
        "template": "benchmark.yml",
        "title": "Benchmark: NVIDIA RTX 5000 Ada Generation Laptop GPU, Linux",
        "gpu": "NVIDIA RTX 5000 Ada Generation Laptop GPU",
        "platform": "Linux",
        "parity": "Identical to the reference",
        "results": text,
        "json": json.dumps(found, separators=(",", ":")),
    }
    # Too long a link leaves the summary out first, then the JSON, which
    # makes the result a row in the README.
    monkeypatch.setattr(cb, "URL_LIMIT", len(url) - 1)
    shorter = cb.issue_url(found, text)
    assert "results" not in query(shorter) and query(shorter)["json"] == json.dumps(
        found, separators=(",", ":")
    )
    monkeypatch.setattr(cb, "URL_LIMIT", len(shorter) - 1)
    assert set(query(cb.issue_url(found, text))) == {
        "template",
        "title",
        "gpu",
        "platform",
        "parity",
    }


def test_the_issue_form_has_the_fields_and_options_that_the_report_fills_in() -> None:
    form = (REPO / ".github" / "ISSUE_TEMPLATE" / "benchmark.yml").read_text()
    fields = re.findall(r"^    id: (\S+)\n    attributes:\n      label: (.+)$", form, re.MULTILINE)
    assert fields == list(cb.FIELDS)

    def options(field: str) -> list[str]:
        found = re.search(rf"id: {field}\n(?:.*\n)*?      options:\n((?:        - .+\n)+)", form)
        assert found is not None
        return [line.removeprefix("        - ") for line in found.group(1).splitlines()]

    assert options("platform") == list(cb.PLATFORMS.values())
    assert options("parity") == list(cb.PARITY.values())
    assert re.search(r"^      render: json$", form.split("id: json")[1], re.MULTILINE)


def strings(data: Any) -> Iterator[str]:
    if isinstance(data, dict):
        for key, item in data.items():
            yield key
            yield from strings(item)
    elif isinstance(data, list):
        for item in data:
            yield from strings(item)
    elif isinstance(data, str):
        yield data


@needs_linux
def test_run_builds_measures_checks_and_reports_without_paths(
    tmp_path: Path, gpu_tools: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = programs(tmp_path)
    facts = report()
    machine = {key: facts[key] for key in ("platform", "os", "kernel", "cpu", "ram_gib", "power")}
    machine |= {"gpu": facts["gpu"], "barracuda": COMMIT}
    monkeypatch.setattr(cb, "WORK", tmp_path / "work")
    monkeypatch.setattr(cb, "machine", lambda env: dict(machine))
    monkeypatch.setattr(cb, "fetch_swan", lambda dest: dest)
    monkeypatch.setattr(cb, "build", lambda swan, log, jobs: found)
    monkeypatch.setattr(cb, "toolkit", lambda: "13.5")
    monkeypatch.delenv("BARRACUDA_BENCH_GPU", raising=False)
    warm = {"waited_s": 180.0, "passed": False, "cpu_c": 71.0, "gpu_c": 50.0}
    monkeypatch.setattr(cb, "cool_down", lambda gpu: dict(warm))
    out = tmp_path / "results"
    write(out / "stale", "from an earlier run")
    assert cb.main(["run", "--out", str(out)]) == 0
    assert sorted(path.name for path in out.iterdir()) == [
        "completion.txt", "issue-title.txt", "issue-url.txt", "issue.md", "results.json",
        "submit.html", "summary.md"
    ]  # fmt: skip
    results = json.loads((out / "results.json").read_text())
    assert results["parity"] == {
        "identical": True, "runs_compared": 10, "differences": [], "unchecked": []
    }  # fmt: skip
    assert results["results"]["calm"]["cpu_ensemble"]["runs"] == len(os.sched_getaffinity(0))
    assert results["cuda_toolkit"] == "13.5" and set(results["minutes"]) == {"build", "measure"}
    assert results["cooldown"] == warm
    assert results["ensemble_sizing"]["runs"] == 2
    assert results["results"]["wind"]["gpu_ensemble"]["runs"] == 2
    assert results["notes"][0] == (
        "The CPU was still above 65 C or the GPU above 60 C 3 minutes after the builds, so the "
        "measurements started warm."
    )
    assert not [text for text in strings(results) if "/" in text and "://" not in text]
    assert not (tmp_path / "work" / "runs").exists()
    assert (out / "summary.md").read_text() == cb.summary(results)


def test_main_stops_with_a_message_or_on_an_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cb, "machine", lambda env: {"gpu": None})
    monkeypatch.delenv("BARRACUDA_BENCH_GPU", raising=False)
    assert cb.main(["run", "--out", str(tmp_path / "out")]) == 1
    assert (
        capsys.readouterr().err == "community_bench: nvidia-smi lists no GPU 0 in the container\n"
    )

    def interrupted(env: Any) -> dict[str, Any]:
        raise KeyboardInterrupt

    monkeypatch.setattr(cb, "machine", interrupted)
    assert cb.main(["run", "--out", str(tmp_path / "out")]) == 130
    assert capsys.readouterr().err == "\ncommunity_bench: interrupted\n"


def test_the_tool_runs_as_a_program() -> None:
    done = subprocess.run(
        [sys.executable, str(REPO / "tools" / "community_bench.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "run" in done.stdout


# --- the host scripts -------------------------------------------------------------

# The programs the scripts need from the host, besides the stand-ins.
HOST_TOOLS = ("bash", "git", "cat", "cp", "date", "dirname", "mkdir", "sed", "awk", "grep")
DOCKER = r"""#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case $1 in
  info)
    case ${STUB_DOCKER:-} in
      down) echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock." >&2; exit 1 ;;
      denied) echo "permission denied while trying to connect to the Docker daemon socket" >&2; exit 1 ;;
    esac
    case $3 in
      *OSType*) echo "${STUB_DOCKER_OS:-linux|5.15.167.4-microsoft-standard-WSL2|17179869184}" ;;
      *DockerRootDir*) echo /var/lib/docker ;;
      *) echo 29.1.3 ;;
    esac ;;
  volume) [ "$2" != inspect ] || [ -n "${STUB_VOLUME:-}" ] ;;
  pull) [ -z "${STUB_NO_PULL:-}" ] ;;
  build)
    context=${!#}
    if grep -q $'\r' "$3" "$context/.gcc-version" "$context/.python-version"; then
      echo "a CR in the image's files" >&2; exit 1
    fi
    echo "verbose Docker build output"
    if [ -n "${STUB_BUILD_FAIL:-}" ]; then echo "build failed" >&2; exit 2; fi ;;
  container) [ -z "${STUB_RUNNING:-}" ] || echo true ;;
  run)
    case " $* " in
      *" nvidia-smi -L "*)
        if [ -n "${STUB_NO_TOOLKIT:-}" ]; then
          echo 'docker: could not select device driver "" with capabilities: [[gpu]].' >&2; exit 125
        fi
        echo "GPU 0: Test GPU" ;;
      *" tools/community_bench.py run "*) echo "measuring"; exit "${STUB_STATUS:-0}" ;;
    esac ;;
  cp)
    if [ -n "${STUB_NO_COPY:-}" ]; then echo "copy failed" >&2; exit 1; fi
    [ -z "${STUB_RESULTS:-}" ] || cp -r "$STUB_RESULTS/." "$3" ;;
esac
"""
NVIDIA_SMI = """#!/bin/sh
if [ -n "${STUB_NO_DRIVER:-}" ]; then
  echo "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
  exit 9
fi
printf '%s\\n' "${STUB_GPUS:-0, Test GPU, 8.9, 580.95.05}"
"""
UNAME = """#!/bin/sh
case $1 in -s) echo "${STUB_KERNEL:-Linux}" ;; -m) echo "${STUB_MACHINE:-x86_64}" ;; esac
"""
# 16 GiB of memory, and 100 GiB free.
GETCONF = """#!/bin/sh
case $1 in _PHYS_PAGES) echo "${STUB_PAGES:-4194304}" ;; PAGE_SIZE) echo 4096 ;; esac
"""
DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "/dev/test 1 1 ${STUB_FREE_KIB:-104857600} 1% /"
"""
GH = """#!/bin/sh
echo "gh $*" >> "$STUB_LOG"
case $1 in
  auth) [ -z "${STUB_GH_LOGGED_OUT:-}" ] ;;
  issue)
    if [ -n "${STUB_GH_FAIL:-}" ]; then echo "submission failed" >&2; exit 1; fi
    echo "https://github.com/HiyoriLabs/barraCUDA/issues/250" ;;
esac
"""


@dataclass
class Host:
    clone: Path
    bin_dir: Path
    log: Path
    env: dict[str, str]

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def machine_host(tmp_path: Path) -> Host:
    """A clone holding the scripts and the toolchain's files, and a PATH of
    stand-ins for Docker, nvidia-smi and the rest, beside the host's git and
    shell tools, and nothing else: no gh unless a test adds it."""
    clone = tmp_path / "clone"
    for name in (
        "tools/community_bench.sh",
        "tools/community_bench.ps1",
        ".devcontainer/Dockerfile",
        ".devcontainer/Dockerfile.dockerignore",
        ".python-version",
        ".gcc-version",
    ):
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, clone / name)
    git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-C", str(clone)]
    subprocess.run(["git", "init", "-q", str(clone)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "Add the scripts"], check=True)
    bin_dir, real = tmp_path / "stubs", tmp_path / "host"
    real.mkdir()
    for tool in HOST_TOOLS:
        found = shutil.which(tool)
        assert found is not None, tool
        (real / tool).symlink_to(found)
    for name, text in (
        ("docker", DOCKER),
        ("nvidia-smi", NVIDIA_SMI),
        ("uname", UNAME),
        ("getconf", GETCONF),
        ("df", DF),
    ):
        stand_in(bin_dir / name, text)
    results = tmp_path / "results"
    write(results / "summary.md", "SUMMARY\n")
    write(results / "completion.txt", cb.completion(report()))
    write(results / "submit.html", "<html>Submit your benchmark</html>\n")
    write(results / "issue-url.txt", "https://github.com/HiyoriLabs/barraCUDA/issues/new?x=1\n")
    write(results / "issue-title.txt", "Benchmark: Test GPU, Linux\n")
    write(results / "issue.md", "BODY\n")
    log = tmp_path / "calls.log"
    env = {
        "PATH": f"{bin_dir}:{real}",
        "HOME": str(tmp_path / "home"),
        "LANG": "C.UTF-8",
        "STUB_LOG": str(log),
        "STUB_RESULTS": str(results),
        "POWERSHELL_TELEMETRY_OPTOUT": "1",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    }
    (tmp_path / "home").mkdir()
    return Host(clone, bin_dir, log, env)


def run_sh(host: Host, answer: str = "", **stubs: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(host.bin_dir.parent / "host" / "bash"),
            str(host.clone / "tools" / "community_bench.sh"),
        ],
        env=host.env | stubs,
        input=answer,
        capture_output=True,
        text=True,
        cwd=host.clone.parent,
    )


def results_dir(host: Host) -> Path:
    (found,) = (host.clone / "benchmark-results").iterdir()
    return found


def test_the_linux_script_runs_the_benchmark_in_the_toolchain_container(
    machine_host: Host,
) -> None:
    done = run_sh(machine_host)
    assert done.returncode == 0, done.stderr
    out = results_dir(machine_host)
    assert re.fullmatch(r"\d{8}T\d{6}Z", out.name)
    assert (out / "summary.md").read_text() == "SUMMARY\n"
    assert done.stdout.startswith("Benchmarking GPU 0, Test GPU.\n")
    assert "\nBENCHMARK SUCCEEDED\n" in done.stdout
    assert "8.9x vs serial SWAN; 2.7x vs OpenMP SWAN" in done.stdout
    assert "SUMMARY" not in done.stdout and "issues/new?" not in done.stdout
    assert f"NEXT STEP: Open {out}/submit.html in your browser." in done.stdout
    assert "Nothing was sent" in done.stdout
    assert done.stdout.rstrip().endswith(
        "FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed.\n"
        "================================================================"
    )
    assert "verbose Docker build output" not in done.stdout
    assert "verbose Docker build output" in (out / "setup.log").read_text()
    gitdir = machine_host.clone / ".git"
    commit = subprocess.run(
        ["git", "-C", str(machine_host.clone), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    base = re.search(r"^FROM (\S+)$", (REPO / ".devcontainer" / "Dockerfile").read_text(), re.M)
    assert base is not None
    volume = f"docker run --rm --user 0:0 --volume {gitdir}:/src.git:ro --volume barracuda-benchmark:/work barracuda-toolchain"
    assert machine_host.calls() == [
        "docker info --format {{.ServerVersion}}",
        "docker volume inspect barracuda-benchmark",
        "docker info --format {{.DockerRootDir}}",
        f"docker pull --quiet {base.group(1)}",
        f"docker run --rm --gpus all {base.group(1)} nvidia-smi -L",
        "docker build --file .devcontainer/Dockerfile --tag barracuda-toolchain .",
        "docker container inspect --format {{.State.Running}} barracuda-benchmark",
        "docker rm --force barracuda-benchmark",
        "docker volume create barracuda-benchmark",
        f"{volume} git init --quiet /work/barraCUDA",
        f"{volume} git -C /work/barraCUDA fetch --quiet --depth 1 --upload-pack git -c "
        f"safe.directory=/src.git upload-pack /src.git {commit}",
        f"{volume} git -C /work/barraCUDA checkout --quiet --force --detach FETCH_HEAD",
        'docker run --name barracuda-benchmark --init --gpus "device=0" --user 0:0 '
        "--memory 12288m --memory-swap 12288m --env PYTHONUNBUFFERED=1 --env BARRACUDA_BENCH_GPU=0 "
        f"--env BARRACUDA_BENCH_OS={os_name()} --env BARRACUDA_POWER_PROFILE={profile()} "
        "--volume barracuda-benchmark:/work --workdir /work/barraCUDA barracuda-toolchain "
        "python3 tools/community_bench.py run --out /results",
        f"docker cp barracuda-benchmark:/results/. benchmark-results/{out.name}",
        "docker rm --force barracuda-benchmark",
    ]  # fmt: skip


def os_name() -> str:
    found = subprocess.run(
        ["sh", "-c", '. /etc/os-release && printf %s "$PRETTY_NAME"'],
        capture_output=True,
        text=True,
    )
    return found.stdout


def profile() -> str:
    try:
        return Path("/sys/firmware/acpi/platform_profile").read_text().strip()
    except OSError:
        return ""


def test_the_linux_script_files_the_issue_with_gh_only_if_asked(machine_host: Host) -> None:
    stand_in(machine_host.bin_dir / "gh", GH)
    done = run_sh(machine_host, answer="n\n")
    assert done.returncode == 0 and "Nothing was sent." in done.stdout
    assert [call for call in machine_host.calls() if call.startswith("gh")] == ["gh auth status"]
    done = run_sh(machine_host, answer="y\n")
    assert done.returncode == 0, done.stderr
    out = sorted((machine_host.clone / "benchmark-results").iterdir())[-1]
    assert [call for call in machine_host.calls() if call.startswith("gh")][-1] == (
        "gh issue create --repo HiyoriLabs/barraCUDA --label benchmark --title Benchmark: "
        f"Test GPU, Linux --body-file benchmark-results/{out.name}/issue.md"
    )
    assert "SUBMITTED: https://github.com/HiyoriLabs/barraCUDA/issues/250" in done.stdout
    assert "Next step: none." in done.stdout and "NEXT STEP: Open" not in done.stdout
    assert done.stdout.rstrip().endswith(
        "FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed.\n"
        "================================================================"
    )
    # Signed out, gh is not offered.
    done = run_sh(machine_host, STUB_GH_LOGGED_OUT="1")
    assert done.returncode == 0 and "Submit this benchmark now with gh" not in done.stdout


@pytest.mark.parametrize("runner", ["linux", "windows"])
def test_host_scripts_accept_reports_from_the_previous_runner(
    machine_host: Host, runner: str
) -> None:
    if runner == "windows" and PWSH is None:
        pytest.skip("needs PowerShell (pwsh)")
    results = Path(machine_host.env["STUB_RESULTS"])
    (results / "completion.txt").unlink()
    (results / "submit.html").unlink()
    run = run_sh if runner == "linux" else run_ps1
    done = run(machine_host)
    assert done.returncode == 0, done.stderr
    assert "SUMMARY" in done.stdout
    assert "NEXT STEP: Open the GitHub link saved in" in done.stdout
    assert "issue-url.txt" in done.stdout
    assert "FINAL STATUS: BENCHMARK SUCCEEDED" in done.stdout


@pytest.mark.parametrize("runner", ["linux", "windows"])
def test_host_scripts_preserve_interrupt_status_without_a_report(
    machine_host: Host, runner: str
) -> None:
    if runner == "windows" and PWSH is None:
        pytest.skip("needs PowerShell (pwsh)")
    run = run_sh if runner == "linux" else run_ps1
    done = run(machine_host, STUB_STATUS="130", STUB_RESULTS="")
    assert done.returncode == 130
    assert "stopped (status 130) before its results" in done.stderr


@pytest.mark.parametrize("runner", ["linux", "windows"])
def test_host_scripts_preserve_failure_status_after_showing_results(
    machine_host: Host, runner: str
) -> None:
    if runner == "windows" and PWSH is None:
        pytest.skip("needs PowerShell (pwsh)")
    found = report(problems=["wind: GPU run failed"])
    write(Path(machine_host.env["STUB_RESULTS"]) / "completion.txt", cb.completion(found))
    run = run_sh if runner == "linux" else run_ps1
    done = run(machine_host, STUB_STATUS="1")
    assert done.returncode == 1, done.stderr
    assert "BENCHMARK COMPLETED WITH ERRORS" in done.stdout
    assert "Benchmark process exited with status 1" in done.stdout
    assert "NEXT STEP: Open" in done.stdout and "Nothing was sent" in done.stdout
    out = results_dir(machine_host)
    summary = (
        out / "summary.md"
        if runner == "windows"
        else out.relative_to(machine_host.clone) / "summary.md"
    )
    assert done.stdout.rstrip().endswith(
        f"FINAL STATUS: BENCHMARK FAILED. See {summary} for details.\n"
        "================================================================"
    )


@pytest.mark.parametrize("runner", ["linux", "windows"])
@pytest.mark.parametrize("failure", ["build", "copy", "submission"])
def test_host_scripts_surface_setup_copy_and_submission_failures(
    machine_host: Host, runner: str, failure: str
) -> None:
    if runner == "windows" and PWSH is None:
        pytest.skip("needs PowerShell (pwsh)")
    run = run_sh if runner == "linux" else run_ps1
    if failure == "build":
        done = run(machine_host, STUB_BUILD_FAIL="1")
        assert "The toolchain image didn't build. See" in done.stderr
        assert "build failed" in (results_dir(machine_host) / "setup.log").read_text()
    elif failure == "copy":
        done = run(machine_host, STUB_NO_COPY="1")
        assert "Couldn't copy benchmark results (status 1)" in done.stderr
        assert "stopped container was kept" in done.stderr
        assert "Retry: docker cp barracuda-benchmark:/results/." in done.stderr
        assert machine_host.calls()[-1].startswith("docker cp ")
        assert "BENCHMARK SUCCEEDED" not in done.stdout
    else:
        stand_in(machine_host.bin_dir / "gh", GH)
        done = run(machine_host, answer="y\n", STUB_GH_FAIL="1")
        assert "gh couldn't file the issue. Use" in done.stderr
        assert "issue-url.txt" in done.stderr and "SUBMITTED:" not in done.stdout
    assert done.returncode == 1


def test_the_linux_script_picks_the_first_gpu_that_cuda_13_runs_on(machine_host: Host) -> None:
    gpus = "0, NVIDIA GeForce GTX 1080, 6.1, 580.95.05\n1, NVIDIA GeForce RTX 3060, 8.6, 580.95.05"
    done = run_sh(machine_host, STUB_GPUS=gpus)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("Benchmarking GPU 1, NVIDIA GeForce RTX 3060.\n")
    # The container sees only that GPU, as its GPU 0.
    run = machine_host.calls()[-3]
    assert '--gpus "device=1"' in run and "--env BARRACUDA_BENCH_GPU=0" in run
    assert "CUDA_VISIBLE_DEVICES" not in run


def test_on_a_second_run_the_linux_script_does_not_need_the_space_again(
    machine_host: Host,
) -> None:
    done = run_sh(machine_host, STUB_VOLUME="1", STUB_FREE_KIB=str(2**20))
    assert done.returncode == 0, done.stderr
    assert "docker info --format {{.DockerRootDir}}" not in machine_host.calls()


@pytest.mark.parametrize(
    ("stubs", "missing", "message"),
    [
        ({"STUB_KERNEL": "Darwin"}, "", "This script runs on Linux. On Windows, run tools\\community_bench.ps1"),
        ({"STUB_MACHINE": "aarch64"}, "", "needs an x86-64 machine; this one is aarch64."),
        ({}, "nvidia-smi", "nvidia-smi is missing: install NVIDIA's driver, R580 or newer."),
        ({"STUB_NO_DRIVER": "1"}, "", "nvidia-smi finds no NVIDIA GPU. It said:\n  NVIDIA-SMI has failed"),
        ({"STUB_GPUS": "0, Test GPU, 8.9, 570.86.15"}, "", "driver here is 570.86.15; the benchmark needs R580"),
        ({"STUB_GPUS": "0, NVIDIA GeForce GTX 1080, 6.1, 580.95.05"}, "", "No GPU here has compute capability 7.5"),
        ({}, "docker", "Docker is missing. Install Docker Engine"),
        ({"STUB_DOCKER": "down"}, "", "Docker isn't running. Start it: sudo systemctl start docker."),
        ({"STUB_DOCKER": "denied"}, "", "Add it to the docker group, then log out and in again:\n  sudo usermod"),
        ({"STUB_PAGES": "1048576"}, "", "needs 8 GB of memory; this machine has 4 GiB."),
        ({"STUB_FREE_KIB": "1048576"}, "", "The first run needs 10 GB of disk space where Docker keeps"),
        ({"STUB_NO_PULL": "1"}, "", "Docker can't pull ubuntu:24.04@sha256:"),
        ({"STUB_NO_TOOLKIT": "1"}, "", "Install the NVIDIA Container Toolkit, then restart Docker:"),
        ({"STUB_RUNNING": "1"}, "", "A benchmark is already running, in the container barracuda-benchmark."),
        ({"STUB_STATUS": "1", "STUB_RESULTS": ""}, "", "The benchmark stopped (status 1) before its results."),
    ],
)  # fmt: skip
def test_the_linux_script_stops_with_what_to_fix(
    machine_host: Host, stubs: dict[str, str], missing: str, message: str
) -> None:
    if missing:
        (machine_host.bin_dir / missing).unlink()
    done = run_sh(machine_host, **stubs)
    assert done.returncode == 1
    assert done.stderr.startswith("community_bench: "), done.stderr
    assert message in done.stderr


def test_the_linux_script_needs_a_clone(machine_host: Host) -> None:
    shutil.rmtree(machine_host.clone / ".git")
    done = run_sh(machine_host)
    assert done.returncode == 1 and "Run this in a clone of the repository" in done.stderr


# --- the Windows script ---------------------------------------------------------------

PWSH = shutil.which("pwsh")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason="needs PowerShell (pwsh)")
# What Get-WindowsFacts reads from Windows, from the stand-ins' variables.
WINDOWS = """function Get-WindowsFacts {
    @{ Architecture = $env:STUB_ARCH; Build = [int]$env:STUB_BUILD
       Os = 'Microsoft Windows 11 Pro 23H2 (build 22631)'; Cores = 8; Threads = 16
       Memory = [int64]34359738368; Ac = '1'; Profile = 'Balanced'; Drive = 'C:'
       DiskFree = [int64]$env:STUB_DISK }
}
function Read-Host { param($Prompt) [Console]::In.ReadLine() }
"""


def run_ps1(host: Host, answer: str = "", **stubs: str) -> subprocess.CompletedProcess[str]:
    """Dot-sources the script, which runs nothing then, stands in for what it
    reads from Windows, and runs its Main on the clone."""
    assert PWSH is not None
    script = host.clone / "tools" / "community_bench.ps1"
    command = (
        f". '{script}'\n{WINDOWS}"
        f"try {{ exit (Main -Root '{host.clone}') }} catch "
        '{ [Console]::Error.WriteLine("community_bench: $($_.Exception.Message)"); exit 1 }\n'
    )
    defaults = {"STUB_ARCH": "AMD64", "STUB_BUILD": "22631", "STUB_DISK": str(100 * 2**30)}
    return subprocess.run(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", command],
        env=host.env | defaults | stubs,
        input=answer,
        capture_output=True,
        text=True,
        cwd=host.clone.parent,
    )


def crlf(path: Path) -> None:
    """The file as Git for Windows checks it out by default."""
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


@needs_pwsh
def test_the_windows_script_runs_the_benchmark_from_a_crlf_checkout(machine_host: Host) -> None:
    for name in (".gcc-version", ".python-version", ".devcontainer/Dockerfile"):
        crlf(machine_host.clone / name)
    done = run_ps1(machine_host)
    assert done.returncode == 0, done.stderr
    out = results_dir(machine_host)
    assert "Benchmarking GPU 0, Test GPU." in done.stdout
    assert "BENCHMARK SUCCEEDED" in done.stdout and "SUMMARY" not in done.stdout
    assert "issues/new?" not in done.stdout
    assert f"NEXT STEP: Open {out / 'submit.html'} in your browser." in done.stdout
    assert done.stdout.rstrip().endswith(
        "FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed.\n"
        "================================================================"
    )
    assert "verbose Docker build output" not in done.stdout
    assert "verbose Docker build output" in (out / "setup.log").read_text()
    calls = machine_host.calls()
    assert calls[0] == "docker info --format {{.OSType}}|{{.KernelVersion}}|{{.MemTotal}}"
    (build,) = [call for call in calls if call.startswith("docker build")]
    assert re.fullmatch(r"docker build --file (\S+)/Dockerfile --tag barracuda-toolchain \1", build)
    gitdir = machine_host.clone / ".git"
    volume = (
        f"docker run --rm --user 0:0 --volume {gitdir}:/src.git:ro --volume "
        "barracuda-benchmark:/work barracuda-toolchain git"
    )
    commit = subprocess.run(
        ["git", "-C", str(machine_host.clone), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    checkout = [call for call in calls if call.startswith(volume)]
    assert checkout == [
        f"{volume} init --quiet /work/barraCUDA",
        f"{volume} -C /work/barraCUDA fetch --quiet --depth 1 --upload-pack git -c "
        f"safe.directory=/src.git upload-pack /src.git {commit}",
        f"{volume} -C /work/barraCUDA checkout --quiet --force --detach FETCH_HEAD",
    ]
    (run,) = [call for call in calls if call.endswith("run --out /results")]
    assert run == (
        "docker run --name barracuda-benchmark --init --gpus all --user 0:0 "
        "--env PYTHONUNBUFFERED=1 --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES=0 "
        "--env BARRACUDA_BENCH_GPU=0 "
        "--env BARRACUDA_BENCH_OS=Microsoft Windows 11 Pro 23H2 (build 22631) "
        "--env BARRACUDA_POWER_PROFILE=Balanced --env BARRACUDA_BENCH_AC=1 "
        "--env BARRACUDA_BENCH_CPU_CORES=8 --env BARRACUDA_BENCH_CPU_THREADS=16 "
        "--env BARRACUDA_BENCH_RAM_BYTES=34359738368 --volume barracuda-benchmark:/work "
        "--workdir /work/barraCUDA barracuda-toolchain python3 tools/community_bench.py run "
        "--out /results"
    )
    assert calls[-2:] == [
        f"docker cp barracuda-benchmark:/results/. {out}",
        "docker rm --force barracuda-benchmark",
    ]


@needs_pwsh
def test_the_windows_script_files_the_issue_with_gh_only_if_asked(machine_host: Host) -> None:
    stand_in(machine_host.bin_dir / "gh", GH)
    done = run_ps1(machine_host, answer="n\n")
    assert done.returncode == 0 and "Nothing was sent." in done.stdout, done.stderr
    done = run_ps1(machine_host, answer="y\n")
    assert done.returncode == 0, done.stderr
    out = sorted((machine_host.clone / "benchmark-results").iterdir())[-1]
    assert [call for call in machine_host.calls() if call.startswith("gh")][-1] == (
        "gh issue create --repo HiyoriLabs/barraCUDA --label benchmark --title Benchmark: "
        f"Test GPU, Linux --body-file {out / 'issue.md'}"
    )
    assert "SUBMITTED: https://github.com/HiyoriLabs/barraCUDA/issues/250" in done.stdout
    assert "Next step: none." in done.stdout and "NEXT STEP: Open" not in done.stdout
    assert done.stdout.rstrip().endswith(
        "FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed.\n"
        "================================================================"
    )


@needs_pwsh
@pytest.mark.parametrize(
    ("stubs", "missing", "message"),
    [
        ({"STUB_ARCH": "ARM64"}, "", "needs an x86-64 PC; this one is ARM64."),
        ({"STUB_BUILD": "19041"}, "", "Windows 11; this is build 19041. Update Windows."),
        ({}, "nvidia-smi", "nvidia-smi is missing: install NVIDIA's Windows driver, R580 or newer."),
        ({"STUB_GPUS": "0, Test GPU, 8.9, 573.24"}, "", "driver here is 573.24; the benchmark needs R580"),
        ({"STUB_GPUS": "0, NVIDIA GeForce GTX 1080, 6.1, 581.57"}, "", "No GPU here has compute capability 7.5"),
        ({}, "docker", "Docker is missing. Install Docker Desktop, with its WSL 2 engine:"),
        ({"STUB_DOCKER": "down"}, "", "Docker isn't running: start Docker Desktop."),
        ({"STUB_DOCKER_OS": "windows|10.0 22631|17179869184"}, "", "switch it to Linux containers"),
        ({"STUB_DOCKER_OS": "linux|6.10.14-linuxkit|17179869184"}, "", "must use its WSL 2 engine"),
        ({"STUB_DOCKER_OS": "linux|5.15.167.4-microsoft-standard-WSL2|4294967296"}, "", "WSL 2 gives Docker 4 GiB of memory"),
        ({"STUB_DISK": str(2**30)}, "", "The first run needs 10 GB of disk space on C:"),
        ({"STUB_NO_TOOLKIT": "1"}, "", "Docker Desktop can't give containers the GPU."),
        ({"STUB_RUNNING": "1"}, "", "A benchmark is already running"),
        ({"STUB_STATUS": "1", "STUB_RESULTS": ""}, "", "The benchmark stopped (status 1) before its results."),
    ],
)  # fmt: skip
def test_the_windows_script_stops_with_what_to_fix(
    machine_host: Host, stubs: dict[str, str], missing: str, message: str
) -> None:
    if missing:
        (machine_host.bin_dir / missing).unlink()
    done = run_ps1(machine_host, **stubs)
    assert done.returncode == 1
    assert done.stderr.startswith("community_bench: "), done.stderr
    assert message in done.stderr
