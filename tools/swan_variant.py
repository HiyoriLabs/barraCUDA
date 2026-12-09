#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build variants of the reference SWAN, run the corpus with them, and compare.

The parity experiments in docs/parity-evidence.md ask whether running SWAN
another way changes any output: another sweep order on a regular grid or on an
unstructured mesh, OpenMP, other initial values. A variant is the reference
with patches to its switched sources and flags added to its compile commands.
Both come from the debug build tree, build/cpu/debug, configured with the
reference SWAN, so a variant differs from the reference in nothing else. Every
executable, the reference's included, links tools/feasibility/pinned_clock.c,
so runs compare byte for byte with nothing normalised.

    python3 tools/swan_variant.py build VARIANT [--tree TREE] [--jobs N] [--dry-run]
    python3 tools/swan_variant.py run VARIANT [--label LABEL] [--cases CASE...]
        [--testcases DIR] [--env NAME=VALUE...] [--valgrind] [--timeout SECONDS]
        [--ranks N]
    python3 tools/swan_variant.py compare BASE OTHER [--cases CASE...]

`build` writes build/feasibility/VARIANT/swan.exe. `reference` relinks the
tests' reference, libswan_ref.a, as it is; every other variant compiles the
switched sources again, in the order of SWAN's Makefile, with the reference's
own compile commands from compile_commands.json. --tree takes them from another
build tree configured with the reference, such as build/cpu/cpu-release. Like the reference, each
links the math shim's libraries ahead of libm, except `glibc`, which is the
reference with libm's math functions. A variant with switch.pl options of its
own, such as SWAN's MPI build, switches SWAN's sources afresh with them and
splits PROGRAM SWAN out as the reference build does. The MPI variants compile
and link with the options of Open MPI's mpifort, which wraps the same gfortran,
so they need an image with Open MPI (tools/bench/Dockerfile.mpi).

`run` runs each case in a fresh build/feasibility/runs/LABEL/CASE/, which keeps
SWAN's output files and the run's .stdout, .stderr and .status. The upstream
cases come from SWAN's test-case archives in --testcases, checked against the
SHA-256s that third_party/sources.json pins. `inner` reads inner.nst from the
reference's run of `outer`, so run the reference first. --valgrind runs SWAN
under Memcheck, whose log goes to runs/LABEL/CASE.memcheck. An MPI variant runs
under mpirun with --ranks processes, one by default.

`compare` compares every file of each case's run byte for byte, and reports the
iteration counts from PRINT and the first difference in each file that differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TREE = REPO_ROOT / "build" / "cpu" / "debug"
OUT = REPO_ROOT / "build" / "feasibility"
DATA = REPO_ROOT / "tools" / "feasibility"
SYNTHETIC_DIR = REPO_ROOT / "tests" / "corpus" / "synthetic"
UNSTRUCTURED_DIR = REPO_ROOT / "tests" / "corpus" / "unstructured"

# Routes SWAN's DATE_AND_TIME through pinned_clock.c.
WRAP_CLOCK = "-Wl,--wrap=_gfortran_date_and_time"
# The math shim's libraries, which the reference links after libswan_ref.a so
# that they serve its math-library calls instead of libm.
SHIM = ("src/mathlib/libbarracuda_libm.a", "src/mathlib/libbarracuda_mathlib.a")
# The unit that holds PROGRAM SWAN: cmake/SplitSwanProgram.cmake moves it out
# of swanmain.f, and it is linked last, as in the reference.
PROGRAM = "swanprog"


@dataclass(frozen=True)
class Variant:
    # Files in tools/feasibility/, applied to the switched sources with patch -p1.
    patches: tuple[str, ...] = ()
    # Added after the reference's options in every compile command.
    flags: tuple[str, ...] = ()
    link_flags: tuple[str, ...] = ()
    # Set in the environment of each run.
    env: tuple[tuple[str, str], ...] = ()
    # False for the reference itself, which links the tests' libswan_ref.a.
    rebuild: bool = True
    # False to take the math functions from libm instead of the shim.
    shim: bool = True
    # switch.pl's options besides -unix, such as -mpi.
    switches: tuple[str, ...] = ()
    # Whether to compile and link with Open MPI's options, and run under mpirun.
    mpi: bool = False


VARIANTS = {
    "reference": Variant(rebuild=False),
    # The reference with libm's math functions instead of the correctly
    # rounded shim's: what the shim changes in SWAN's results.
    "glibc": Variant(rebuild=False, shim=False),
    # The switched sources compiled again as they are: shows that this tool's
    # build matches the reference's.
    "rebuilt": Variant(),
    "antidiagonal-forward": Variant(patches=("antidiagonal-forward.patch",)),
    "antidiagonal-backward": Variant(patches=("antidiagonal-backward.patch",)),
    # Each sweep order again, writing ITER, SWPDIR, IX and IY to stderr as each
    # point is visited, which shows the order the patches give.
    "trace-serial": Variant(patches=("trace-points.patch",)),
    "trace-antidiagonal-forward": Variant(
        patches=("antidiagonal-forward.patch", "trace-points.patch")
    ),
    "trace-antidiagonal-backward": Variant(
        patches=("antidiagonal-backward.patch", "trace-points.patch")
    ),
    # Unstructured meshes: SwanCompUnstruc visits a sweep's vertices one graph
    # level after the next, each level in the order of the vertex list. These
    # visit each level in reverse, or shuffled from SWAN_VERTEX_SEED.
    "vertex-reversed": Variant(patches=("vertex-reversed.patch",)),
    "vertex-shuffled": Variant(patches=("vertex-shuffled.patch",)),
    # A random order, from SWAN_VERTEX_SEED, that keeps SWAN's order of every
    # two vertices of a cell, and only that.
    "vertex-topological": Variant(patches=("vertex-topological.patch",)),
    # The levels that keep that order, each shuffled from SWAN_VERTEX_SEED: a
    # vertex goes one level above its highest neighbour that SWAN visits first.
    "vertex-refined": Variant(patches=("vertex-refined.patch",)),
    # The order of the vertex list, without the levels, which SWAN's
    # -fixfront build runs on one thread.
    "vertex-vlist": Variant(patches=("vertex-vlist.patch",)),
    # Each vertex order again, writing the mesh and the vertex lists once, then
    # ITER, SWPDIR, the level and the vertex as each vertex is visited, to
    # stderr, for tools/vertex_orders.py.
    "trace-vertices": Variant(patches=("trace-vertices.patch",)),
    **{
        f"trace-{order}": Variant(patches=(f"{order}.patch", "trace-vertices.patch"))
        for order in (
            "vertex-reversed",
            "vertex-shuffled",
            "vertex-topological",
            "vertex-refined",
            "vertex-vlist",
        )
    },
    # SWAN's own OpenMP build: the same switched sources, whose !$ lines
    # -fopenmp turns on, run with two threads.
    "openmp": Variant(
        flags=("-fopenmp",), link_flags=("-fopenmp",), env=(("OMP_NUM_THREADS", "2"),)
    ),
    # SWAN's MPI build, `make mpi`: the !MPI lines on, so that each process
    # sweeps a strip of the grid in SWAN's block wavefront.
    "mpi": Variant(switches=("-mpi",), mpi=True),
    # SWAN's other MPI build, `make jac`: each strip sweeps on its own and the
    # strips exchange their edges once an iteration, after the four sweeps: a
    # block Jacobi iteration.
    "mpi-jac": Variant(switches=("-jac", "-mpi"), mpi=True),
    # The MPI build with SWAN's OpenMP directives on too, which SWAN documents
    # neither as a build nor as a run: an experiment, two threads a process.
    "mpi-openmp": Variant(
        switches=("-mpi",),
        mpi=True,
        flags=("-fopenmp",),
        link_flags=("-fopenmp",),
        env=(("OMP_NUM_THREADS", "2"),),
    ),
    # Traps on invalid operations alone, to tell SWAN's own invalid operations
    # from those on the signalling NaNs of init-snan-trap.
    "fpe-trap": Variant(flags=("-ffpe-trap=invalid",)),
    "init-snan-trap": Variant(
        flags=("-finit-real=snan", "-finit-integer=-999999", "-ffpe-trap=invalid")
    ),
    # Local variables start as these values instead of what memory held, and
    # nothing traps: an output that changes depends on an unset variable.
    "init-snan": Variant(flags=("-finit-real=snan", "-finit-integer=-999999")),
    "init-inf": Variant(
        flags=(
            "-finit-real=inf",
            "-finit-integer=999999",
            "-finit-logical=true",
            "-finit-character=120",
        )
    ),
    # Zero for every local variable: a candidate deterministic initialisation
    # for the reference, as the plan's risk table proposes.
    "init-zero": Variant(flags=("-finit-local-zero",)),
    "O0": Variant(flags=("-O0",)),
    # The reference instrumented for gcov, which tools/inventory.py runs: the
    # same code, so the same paths, with counters added.
    "gcov": Variant(flags=("--coverage",), link_flags=("--coverage",)),
}

SYNTHETIC = ("transect", "transect-breaking-constant", "outer", "outer-wind", "inner")
# The small meshes of tests/corpus/unstructured/.
UNSTRUCTURED = ("wind", "current", "island", "crest", "nonstationary", "obstacle")

# SWAN's upstream test cases: the archive, and the input files that the
# command file, <case>.swn, reads. a21sho02, a21sho04 and f32har01 run on
# unstructured meshes, the others on regular grids.
UPSTREAM: dict[str, tuple[str, tuple[str, ...]]] = {
    "a11refr": ("refrac", ("a11refr.bot", "a11refr.loc")),
    "a21sho01": ("shoal", ("a21shoa.bot", "a21shoa.loc")),
    "a21sho03": ("shoal", ("step.bot", "a21shoa.loc")),
    "a33curs": ("slancur", ("a33curs.bot", "a33curs.cur", "a33curs.loc")),
    "ring": ("ring", ("ring.bot", "ring.cur", "ring.spc")),
    "f31har01": ("haringvliet", ("f31hari.bot", "f31har01.bnd", "f31hari.loc")),
    "f31har02": ("haringvliet", ("f31hari.bot", "f31har02.bnd", "f31hari.loc")),
    "f31har03": ("haringvliet", ("f31hari.bot", "f31har03.bnd", "f31hari.loc")),
    "f31har04": ("haringvliet", ("f31hari.bot", "f31har04.bnd", "f31hari.loc")),
    "a21sho02": ("shoal", ("a21shoa.node", "a21shoa.ele", "a21shoa.bot", "a21shoa.loc")),
    "a21sho04": ("shoal", ("a21shoa.node", "a21shoa.ele", "step.bot", "a21shoa.loc")),
    "f32har01": (
        "f32harin",
        ("f32hari.node", "f32hari.ele", "f31hari.bot", "f31har01.bnd", "f31hari.loc"),
    ),
}

# The archives' SHA-256s, as third_party/sources.json pins them: SWAN publishes
# none, so these are the ones recorded on their first download.
SOURCES = json.loads((REPO_ROOT / "third_party" / "sources.json").read_text("utf-8"))
ARCHIVE_SHA256 = {
    name.removesuffix(".tar.gz"): digest for name, digest in SOURCES["testcases"]["sha256"].items()
}

CASES = (*SYNTHETIC, *UPSTREAM, *UNSTRUCTURED)

MODULE = re.compile(
    r"^[ \t]*module[ \t]+(?!procedure\b)\w+[ \t]*(?:!.*)?$", re.IGNORECASE | re.MULTILINE
)
ITERATION = re.compile(r"^ iteration +(\d+); sweep \d", re.MULTILINE)
# SwanCompUnstruc's lines: in PRINT for a stationary run, else on the screen.
VERTEX_ITERATION = re.compile(r"^ iteration +\d+[ \t]*$", re.MULTILINE)
TIME_STEP_ITERATION = re.compile(r"^\+time .*; iteration +\d+[ \t]*$", re.MULTILINE)


class Failure(Exception):
    """A build or run that cannot go on, with the reason."""


# --- build -------------------------------------------------------------------


def makefile_order(makefile: str) -> list[str]:
    """The stems of SWAN_OBJS in SWAN's Makefile, in its order, which follows
    the modules' dependencies."""
    match = re.search(r"^SWAN_OBJS\s*=((?:.*\\\n)*.*)$", makefile, re.MULTILINE)
    if match is None:
        raise Failure("SWAN's Makefile defines no SWAN_OBJS")
    words = match.group(1).replace("\\\n", " ").split()
    return [word.removesuffix(".$(EXTO)") for word in words if not word.startswith("$(")]


def stem(source: str) -> str:
    return Path(source).name.rsplit(".", 1)[0]


def ordered_sources(sources: Iterable[str], order: Sequence[str]) -> list[str]:
    """The sources in the Makefile's order, with PROGRAM SWAN's unit last."""
    rank = {name: index for index, name in enumerate([*order, PROGRAM])}
    unknown = sorted(source for source in sources if stem(source) not in rank)
    if unknown:
        raise Failure(f"not in SWAN's Makefile: {', '.join(unknown)}")
    return sorted(sources, key=lambda source: rank[stem(source)])


def compile_commands(entries: list[dict[str, object]], swan_dir: Path) -> dict[str, list[str]]:
    """The reference's compile command for each switched source, by file name."""
    commands = {}
    for entry in entries:
        source = Path(str(entry["file"]))
        if source.parent != swan_dir:
            continue
        arguments = entry.get("arguments")
        argv = [str(a) for a in arguments] if isinstance(arguments, list) else None
        commands[source.name] = argv or shlex.split(str(entry["command"]))
    return commands


def rewrite(
    argv: Sequence[str], source: Path, obj: Path, modules: Path, flags: Sequence[str]
) -> list[str]:
    """The compile command argv for source instead of its switched original:
    the same options, then flags, with module files in modules."""
    kept = []
    skip = False
    for word in argv:
        if skip:
            skip = False
        elif word in ("-c", "-o"):
            skip = True
        elif word.startswith("-J"):
            kept.append(f"-J{modules}")
        elif not word.startswith("-") and kept:
            raise Failure(f"unexpected operand {word!r} in {shlex.join(argv)}")
        else:
            kept.append(word)
    return [*kept, *flags, "-c", str(source), "-o", str(obj)]


def defines_module(text: str) -> bool:
    return MODULE.search(text) is not None


@dataclass
class Plan:
    # Run one at a time, in order: the sources that define modules, and all
    # those before them in the Makefile.
    first: list[list[str]] = field(default_factory=list)
    # Run in any order once `first` is done.
    rest: list[list[str]] = field(default_factory=list)
    # The archive and the link, in order.
    last: list[list[str]] = field(default_factory=list)


def plan_build(
    variant: Variant,
    out: Path,
    commands: dict[str, list[str]],
    order: Sequence[str],
    texts: dict[str, str],
    tree: Path = TREE,
    mpi: tuple[Sequence[str], Sequence[str]] = ((), ()),
) -> Plan:
    """The commands that build variant in out, from the reference's compile
    commands and the text of each (patched) source. mpi holds the compile
    options and the libraries of an MPI variant, which follow the objects."""
    exe, clock = out / "swan.exe", out / "pinned_clock.o"
    fortran = next(iter(commands.values()))[0]
    shim = [str(tree / library) for library in SHIM] if variant.shim else []
    compile_mpi, link_mpi = mpi
    plan = Plan(first=[["gcc", "-O2", "-c", str(DATA / "pinned_clock.c"), "-o", str(clock)]])
    if not variant.rebuild:
        program = tree / "CMakeFiles" / "swan-ref.dir" / "swan" / f"{PROGRAM}.f.o"
        plan.last = [
            [
                fortran,
                "-g",
                str(program),
                "-o",
                str(exe),
                str(tree / "libswan_ref.a"),
                *shim,
                str(clock),
                WRAP_CLOCK,
            ]
        ]
        return plan
    sources = ordered_sources(commands, order)
    with_module = [index for index, name in enumerate(sources) if defines_module(texts[name])]
    split = with_module[-1] + 1 if with_module else 0
    objects = []
    flags = [*variant.flags, *compile_mpi]
    for index, name in enumerate(sources):
        obj = out / "obj" / f"{name}.o"
        objects.append(obj)
        argv = rewrite(commands[name], out / "swan" / name, obj, out / "modules", flags)
        (plan.first if index < split else plan.rest).append(argv)
    library = out / "libswan.a"
    plan.last = [
        ["ar", "qc", str(library), *(str(obj) for obj in objects[:-1])],
        ["ranlib", str(library)],
        [
            fortran,
            "-g",
            *variant.link_flags,
            str(objects[-1]),
            "-o",
            str(exe),
            str(library),
            *shim,
            str(clock),
            *link_mpi,
            WRAP_CLOCK,
        ],
    ]
    return plan


def switch_commands(
    source_dir: Path, out: Path, switches: Sequence[str]
) -> list[tuple[list[str], Path]]:
    """The commands, each with its directory, that switch SWAN's sources in
    source_dir into out with -unix and switches, and move PROGRAM SWAN into
    swanprog.f, as cmake/SwanReference.cmake does."""
    names = sorted(path.name for path in source_dir.iterdir() if path.suffix in (".ftn", ".ftn90"))
    split = REPO_ROOT / "cmake" / "SplitSwanProgram.cmake"
    return [
        (["perl", "switch.pl", "-unix", *switches, "-outdir", str(out), *names], source_dir),
        (
            [
                "cmake",
                f"-DSWANMAIN={out / 'swanmain.f'}",
                f"-DSWANPROG={out / f'{PROGRAM}.f'}",
                "-P",
                str(split),
            ],
            out,
        ),
    ]


def mpi_options() -> tuple[list[str], list[str]]:
    """Open MPI's compile options and libraries for Fortran, as mpifort shows them."""
    options = []
    for part in ("compile", "link"):
        try:
            completed = subprocess.run(
                ["mpifort", f"--showme:{part}"], capture_output=True, text=True
            )
        except FileNotFoundError:
            raise Failure(
                "an MPI variant needs Open MPI's mpifort: build in barracuda-mpi"
            ) from None
        if completed.returncode != 0:
            raise Failure(f"mpifort --showme:{part} failed:\n{completed.stderr}")
        options.append(shlex.split(completed.stdout))
    return options[0], options[1]


def call(argv: Sequence[str], cwd: Path | None = None) -> None:
    completed = subprocess.run(list(argv), cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise Failure(f"{shlex.join(argv)} failed:\n{completed.stdout}{completed.stderr}")


def swan_source_dir(tree: Path) -> Path:
    match = re.search(
        r"^BARRACUDA_SWAN_SOURCE_DIR:PATH=(.+)$",
        (tree / "CMakeCache.txt").read_text(),
        re.MULTILINE,
    )
    if match is None or not match.group(1):
        raise Failure(f"{tree} is not configured with the reference SWAN")
    return Path(match.group(1))


def build(name: str, jobs: int, dry_run: bool, tree: Path = TREE, out_root: Path = OUT) -> Path:
    """Builds the named variant; returns its executable."""
    variant = VARIANTS[name]
    out = out_root / name
    entries = json.loads((tree / "compile_commands.json").read_text())
    commands = compile_commands(entries, tree / "swan")
    if not commands:
        raise Failure(
            f"{tree} has no compile commands for the switched sources: build swan-ref first"
        )
    order = makefile_order((swan_source_dir(tree) / "Makefile").read_text())
    if not dry_run:
        shutil.rmtree(out, ignore_errors=True)
        (out / "obj").mkdir(parents=True)
        (out / "modules").mkdir()
    texts: dict[str, str] = {}
    if variant.rebuild:
        sources = out / "swan" if not dry_run else tree / "swan"
        switching = (
            switch_commands(swan_source_dir(tree), out / "swan", variant.switches)
            if variant.switches
            else []
        )
        if dry_run:
            for argv, cwd in switching:
                print(f"cd {shlex.quote(str(cwd))} && {shlex.join(argv)}")
        else:
            if switching:
                sources.mkdir()
                for argv, cwd in switching:
                    call(argv, cwd=cwd)
            else:
                shutil.copytree(tree / "swan", sources)
            for patch in variant.patches:
                call(
                    [
                        "patch",
                        "-p1",
                        "--batch",
                        "--forward",
                        "--no-backup-if-mismatch",
                        "-d",
                        str(sources),
                        "-i",
                        str(DATA / patch),
                    ]
                )
        texts = {name: (sources / name).read_text(errors="replace") for name in commands}
    mpi = mpi_options() if variant.mpi else ((), ())
    plan = plan_build(variant, out, commands, order, texts, tree, mpi)
    if dry_run:
        for argv in [*plan.first, *plan.rest, *plan.last]:
            print(shlex.join(argv))
        return out / "swan.exe"
    for argv in plan.first:
        call(argv, cwd=out)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda argv: call(argv, cwd=out), plan.rest))
    for argv in plan.last:
        call(argv, cwd=out)
    return out / "swan.exe"


# --- run ---------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_files(testcases: Path, name: str, members: Iterable[str]) -> dict[str, bytes]:
    """The bytes of each member of SWAN's test-case archive name.tar.gz in
    testcases, once the archive matches its pinned SHA-256."""
    archive = testcases / f"{name}.tar.gz"
    if sha256(archive) != ARCHIVE_SHA256[name]:
        raise Failure(f"{archive} does not match its recorded SHA-256")
    files = {}
    with tarfile.open(archive) as tar:
        for member in members:
            try:
                stream = tar.extractfile(f"{name}/{member}")
            except KeyError:
                stream = None
            if stream is None:
                raise Failure(f"{archive} holds no file {name}/{member}")
            files[member] = stream.read()
    return files


def stage(case: str, directory: Path, testcases: Path | None, nest: Path) -> None:
    """Creates directory afresh with the input files of case. nest is the
    reference's run of `outer`, whose inner.nst `inner` reads."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    if case in SYNTHETIC or case in UNSTRUCTURED:
        source = (SYNTHETIC_DIR if case in SYNTHETIC else UNSTRUCTURED_DIR) / case
        for path in sorted(source.iterdir()):
            shutil.copyfile(path, directory / path.name)
        if case == "inner":
            if not (nest / "inner.nst").is_file():
                raise Failure(f"inner needs {nest / 'inner.nst'}: run the reference on outer first")
            shutil.copyfile(nest / "inner.nst", directory / "inner.nst")
        return
    if testcases is None:
        raise Failure(f"{case} is an upstream case: give --testcases")
    archive_name, inputs = UPSTREAM[case]
    command_file = f"{case}.swn"
    for member, data in archive_files(testcases, archive_name, [command_file, *inputs]).items():
        (directory / ("INPUT" if member == command_file else member)).write_bytes(data)


def memcheck(log: Path) -> list[str]:
    return [
        "valgrind",
        "--tool=memcheck",
        "--track-origins=yes",
        "--leak-check=no",
        "--error-exitcode=99",
        f"--log-file={log}",
    ]


def run_case(
    exe: Path, directory: Path, env: dict[str, str], wrapper: Sequence[str], timeout: float
) -> str:
    """Runs exe in directory and records its streams and status there."""
    try:
        completed = subprocess.run(
            [*wrapper, str(exe)],
            cwd=directory,
            env={**os.environ, **env},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as expired:
        stdout, stderr, status = expired.stdout or b"", expired.stderr or b"", "timeout"
    else:
        stdout, stderr, status = completed.stdout, completed.stderr, str(completed.returncode)
    (directory / ".stdout").write_bytes(stdout)
    (directory / ".stderr").write_bytes(stderr)
    (directory / ".status").write_text(f"{status}\n")
    return status


def run(
    name: str,
    label: str,
    cases: Sequence[str],
    testcases: Path | None,
    env: dict[str, str],
    valgrind: bool,
    timeout: float,
    out_root: Path = OUT,
    ranks: int = 1,
) -> None:
    exe = out_root / name / "swan.exe"
    if not exe.is_file():
        raise Failure(f"no {exe}: build {name} first")
    if ranks != 1 and not VARIANTS[name].mpi:
        raise Failure(f"{name} is not an MPI variant: it runs one process")
    runs = out_root / "runs" / label
    nest = out_root / "runs" / "reference" / "outer"
    for case in cases:
        directory = runs / case
        stage(case, directory, testcases, nest)
        log = runs / f"{case}.memcheck"
        wrapper = memcheck(log) if valgrind else []
        if VARIANTS[name].mpi:
            wrapper = ["mpirun", "-np", str(ranks), *wrapper]
        start = time.monotonic()
        status = run_case(exe, directory, {**dict(VARIANTS[name].env), **env}, wrapper, timeout)
        seconds = time.monotonic() - start
        (runs / f"{case}.seconds").write_text(f"{seconds:.1f}\n")
        summary = ""
        if valgrind:
            errors = re.findall(r"ERROR SUMMARY: .*", log.read_text(errors="replace"))
            summary = f", {errors[-1] if errors else 'no Memcheck summary'}"
        print(f"{label} {case}: status {status}, {seconds:.1f} s{summary}", flush=True)


# --- compare -----------------------------------------------------------------


def iterations(directory: Path) -> int | None:
    """The number of iterations of the run: the last that PRINT reports on a
    regular grid; on a mesh, every iteration that PRINT, or else the screen,
    reports, over every time step."""
    path = directory / "PRINT"
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    counts = [int(count) for count in ITERATION.findall(text)]
    if counts:
        return max(counts)
    lines = VERTEX_ITERATION.findall(text)
    if not lines and (directory / ".stdout").is_file():
        lines = TIME_STEP_ITERATION.findall((directory / ".stdout").read_text(errors="replace"))
    return len(lines)


def first_difference(a: bytes, b: bytes) -> str:
    """Where a and b first differ: the line, for text, or the byte."""
    if b"\0" not in a and b"\0" not in b:
        lines_a, lines_b = a.splitlines(), b.splitlines()
        for number, (line_a, line_b) in enumerate(zip(lines_a, lines_b, strict=False), start=1):
            if line_a != line_b:
                return f"line {number}: {line_a.decode(errors='replace')!r} != {line_b.decode(errors='replace')!r}"
        if len(lines_a) != len(lines_b):
            return f"{len(lines_a)} lines != {len(lines_b)} lines"
    offset = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    return f"byte {offset} ({len(a)} != {len(b)} bytes)" if len(a) != len(b) else f"byte {offset}"


def files(directory: Path) -> dict[str, Path]:
    return {
        str(path.relative_to(directory)): path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def compare_case(base: Path, other: Path) -> list[str]:
    """Each difference between two runs of a case, or none."""
    files_base, files_other = files(base), files(other)
    differences = [f"{name}: only in {base}" for name in files_base if name not in files_other]
    differences += [f"{name}: only in {other}" for name in files_other if name not in files_base]
    for name, path in files_base.items():
        if name in files_other:
            a, b = path.read_bytes(), files_other[name].read_bytes()
            if a != b:
                differences.append(f"{name}: {first_difference(a, b)}")
    return differences


def compare(base: str, other: str, cases: Sequence[str], out_root: Path = OUT) -> bool:
    """Prints how each case's runs compare; returns whether all are identical."""
    identical = True
    for case in cases:
        a, b = out_root / "runs" / base / case, out_root / "runs" / other / case
        if not a.is_dir() or not b.is_dir():
            print(f"{case}: not run by both")
            identical = False
            continue
        differences = compare_case(a, b)
        counts = f"iterations {iterations(a)} and {iterations(b)}"
        if differences:
            identical = False
            print(f"{case}: DIFFERS ({counts})")
            for difference in differences:
                print(f"    {difference}")
        else:
            print(f"{case}: identical, {len(files(a))} files ({counts})")
    return identical


# --- command line --------------------------------------------------------------


def parse_env(words: Sequence[str]) -> dict[str, str]:
    env = {}
    for word in words:
        name, equals, value = word.partition("=")
        if not equals or not name:
            raise Failure(f"--env takes NAME=VALUE, not {word!r}")
        env[name] = value
    return env


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="build a variant")
    build_parser.add_argument("variant", choices=VARIANTS)
    build_parser.add_argument(
        "--tree", type=Path, default=TREE, help="build tree with the reference"
    )
    build_parser.add_argument("--jobs", type=int, default=2)
    build_parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    run_parser = commands.add_parser("run", help="run cases with a variant")
    run_parser.add_argument("variant", choices=VARIANTS)
    run_parser.add_argument("--label", help="name of the runs (default: the variant)")
    run_parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    run_parser.add_argument("--testcases", type=Path, help="directory of SWAN's test-case archives")
    run_parser.add_argument("--env", nargs="+", default=[], metavar="NAME=VALUE")
    run_parser.add_argument("--valgrind", action="store_true", help="run under Memcheck")
    run_parser.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per case")
    run_parser.add_argument("--ranks", type=int, default=1, help="MPI processes (MPI variants)")
    compare_parser = commands.add_parser("compare", help="compare two labels' runs")
    compare_parser.add_argument("base")
    compare_parser.add_argument("other")
    compare_parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print(build(args.variant, args.jobs, args.dry_run, args.tree.resolve()))
        elif args.command == "run":
            cases = [case for case in CASES if case in args.cases]
            run(
                args.variant,
                args.label or args.variant,
                cases,
                args.testcases,
                parse_env(args.env),
                args.valgrind,
                args.timeout,
                ranks=args.ranks,
            )
        else:
            return (
                0
                if compare(args.base, args.other, [case for case in CASES if case in args.cases])
                else 1
            )
    except Failure as failure:
        print(f"swan_variant: {failure}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
