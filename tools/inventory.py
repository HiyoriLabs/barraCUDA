#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The coverage-driven feature inventory: the reference lines each case runs, by feature.

tests/corpus/features.toml has a row for each command and option of SWAN's
command language, naming the reference code it owns: whole routines, or
ranges of lines in a routine that several features share. This tool runs
cases with a gcov build of the reference, maps each line that build compiled
to the rows that own it, and works out for each row the cases that run its
code, whether the port has that code, and whether those cases pass parity on
each backend. The port is done when every compiled line outside the rows
marked `excluded` runs in a case that passes parity on both.

    python3 tools/swan_variant.py build gcov --tree build/cpu/cpu-release
    python3 tools/inventory.py run [CASE...] [--testcases DIR] [--jobs N] [--timeout SECONDS]
    python3 tools/inventory.py run-tests [EXECUTABLE:FILTER...] [--tree TREE] [--jobs N]
    python3 tools/inventory.py report [--tree TREE] [--slice SLICE] [--unmapped N]
    python3 tools/inventory.py update [--tree TREE]

`run` runs each case, by default every case of every set under tests/corpus/,
named <set>/<case>, with the gcov build, in build/inventory/runs/<set>/<case>/.
Each run keeps its counts in a directory of its own (GCOV_PREFIX), so cases
can run at once, and gcov turns them into build/inventory/lines/<set>/<case>.json:
the lines the case ran and how often, by file and line of SWAN's own sources,
such as swanpre1.ftn:2381. It also writes build/inventory/compiled.json, every line
the build compiled, by routine. upstream/<case> also names SWAN's test cases
that tests/corpus/ leaves out, such as upstream/ring, from the archives in
--testcases (tools/swan_variant.py).

A line belongs to the rows with the narrowest range of lines that holds it,
or, outside every range, to the rows that list its routine. A branch that
gcov compiles no line of, such as `FAC = 60.` after `ELSE IF (KEYWIS('MI'))
THEN`, is a row's test instead, `taken = ["FILE:TEST>NEXT"]`: a case takes it
when it runs line TEST, the test, more often than line NEXT, the first line
compiled on the path the test's failure takes, which nothing else reaches.

A row also names the routine-level differential tests that settle lines no
case reaches, `tests = ["EXECUTABLE:FILTER"]`: the gtest FILTER of the test
EXECUTABLE in the port's build tree. `run-tests` links each EXECUTABLE again
against the gcov build's reference library, runs the tests FILTER selects
with gcov counting, and records the reference lines they run in
build/inventory/tests/<EXECUTABLE>/<FILTER>.json. A test compares the port
with the reference bit for bit, so the lines it runs count as run at parity,
on the backend it tests: the CPU for the differential tests, the GPU for the
device tests of gpu_tests.
`update` writes these fields of each row into features.toml, and `report`
prints them with the lines each row runs and the tests it takes, then each
case, the routines whose lines belong to no row, the stubs for a branch whose
command no row has, and the totals:

- `cases`: the cases that run any of the row's lines or take any of its tests;
- `port`: whether the port has the routines that hold the row's lines and
  tests: the
  functions in namespace barracuda::swan of its libraries in --tree, and
  the functions src/ defines, file-local ones included, by SWAN's names, with
  no caller stopping at a fortran::unported stub for them; [aliases] in
  features.toml names the routines it has under another name. A stub for a
  branch, fortran::unported("SWREPS: NGRID UNSTRUCTURED"), names the command
  it stops: the rows of that command and its options lack the routine;
- `cpu`: `parity` if a corpus case or a CPU test runs it on the CPU backend, because the port
  has every routine the case runs and the case runs no call or command that
  the port stubs, so the program tests compare it with the reference rather
  than skip it; `skipped` if every corpus case reaches a stub or a routine the
  port lacks; `outside corpus` if only cases outside tests/corpus/ run it; or
  `no case`; `device tests only` if only device tests run it;
- `gpu`: `parity` if such a case runs on the CUDA backend, as it does unless
  it holds cuda-refuses, or a device test runs it; `refused: <reasons>` if
  the CUDA backend refuses each case; `CPU tests only` if only CPU tests run
  it; otherwise as `cpu`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import swan_variant
from swan_variant import Failure

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "tests" / "corpus"
FEATURES = CORPUS / "features.toml"
OUT = REPO_ROOT / "build" / "inventory"
GCOV_BUILD = swan_variant.OUT / "gcov"
TREE = REPO_ROOT / "build" / "cpu" / "cpu-release"
SRC = REPO_ROOT / "src"
REFUSAL = "cuda-refuses"
# The cases that read a file another case's run writes: that case, and the file.
NEEDS = {"synthetic/inner": ("synthetic/outer", "inner.nst")}
# The unit that cmake/SplitSwanProgram.cmake moves out of the start of swanmain.f.
PROGRAM = "swanprog.f"
SPAN = re.compile(r"^(?P<file>[^:]+):(?P<first>\d+)(?:-(?P<last>\d+))?$")
TAKEN = re.compile(r"^(?P<file>[^:]+):(?P<test>\d+)>(?P<next>\d+)$")
TEST = re.compile(r"^(?P<executable>\w+):(?P<filter>\S+)$")
# The test executables that run the port's device code: their tests count on
# the GPU, and every other one's on the CPU.
DEVICE_TESTS = frozenset({"gpu_tests"})
PORTED = re.compile(r"\bbarracuda::swan::(?:\(anonymous namespace\)::)?(\w+)(?:<[^()]*>)?\(")
# A function definition: its return type and qualifiers, its name in lower
# case, its parameters and what follows them up to its body's brace, with no
# semicolon between, which rules out declarations and statements.
DEFINITION = re.compile(
    r"^[ \t]*(?:[\w:<>*&,\[\]]+[ \t]+)+([a-z_][a-z0-9_]*)[ \t]*\([^;{}]*\)[^;{}]*\{",
    re.MULTILINE,
)
STUB = re.compile(r'fortran::unported\("([^"]+)"\)')

# A line of SWAN's sources: the file, such as "swanpre1.ftn", and its number.
Line = tuple[str, int]


# --- cases -------------------------------------------------------------------


def corpus_cases(corpus: Path = CORPUS) -> list[str]:
    """Every case of every set, as the tests list them: <set>/<case>."""
    return sorted(
        f"{group.name}/{case.name}"
        for group in corpus.iterdir()
        if group.is_dir()
        for case in group.iterdir()
        if case.is_dir()
    )


def known(case: str, corpus: Path = CORPUS) -> bool:
    """Whether case is in the corpus, or is one of SWAN's test cases."""
    group, _, name = case.partition("/")
    return (corpus / case).is_dir() or (group == "upstream" and name in swan_variant.UPSTREAM)


def stage(case: str, directory: Path, runs: Path, testcases: Path | None, corpus: Path) -> None:
    """Creates directory afresh with the files case reads."""
    source = corpus / case
    if source.is_dir():
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
        for path in sorted(source.iterdir()):
            shutil.copyfile(path, directory / path.name)
        if case in NEEDS:
            other, name = NEEDS[case]
            made = runs / other / name
            if not made.is_file():
                raise Failure(f"{case} reads {made}: run {other} first")
            shutil.copyfile(made, directory / name)
        return
    if not known(case, corpus):
        raise Failure(f"no case {case} in {corpus}, nor among SWAN's test cases")
    swan_variant.stage(case.partition("/")[2], directory, testcases, runs)


def refusal(case: str, corpus: Path = CORPUS) -> str | None:
    """Why the CUDA backend refuses case, from its cuda-refuses, if it has one."""
    marker = corpus / case / REFUSAL
    return marker.read_text("utf-8").strip() if marker.is_file() else None


# --- gcov --------------------------------------------------------------------


def routine_name(symbol: str) -> str:
    """SWAN's name of a function gfortran compiled: swcomp_ is SWCOMP, the
    module procedure __m_xnl_MOD_init is INIT, and MAIN__ and main, which hold
    PROGRAM SWAN, are SWAN."""
    if symbol in ("MAIN__", "main"):
        return "SWAN"
    return symbol.split("_MOD_")[-1].split(".")[0].removesuffix("_").upper()


def locate(path: str, line: int, program_lines: int) -> Line:
    """The line of SWAN's own sources for a line of a switched source, which
    keeps its lines; but swanmain.f starts where PROGRAM SWAN, program_lines
    long, ends."""
    name = Path(path).name
    if name == PROGRAM:
        return "swanmain.ftn", line
    if name == "swanmain.f":
        return "swanmain.ftn", line + program_lines
    stem, suffix = name.rsplit(".", 1)
    return f"{stem}.ftn{suffix.removeprefix('f')}", line


def read_gcov(
    documents: Iterable[Mapping[str, Any]], program_lines: int
) -> tuple[dict[Line, str], dict[Line, int]]:
    """From gcov's JSON documents: the routine of each line compiled, and how
    often each line that ran did. gcov names the function of almost every
    line; the others belong to the function that starts last before them, as
    Fortran's routines follow one another."""
    compiled: dict[Line, str] = {}
    ran: dict[Line, int] = {}
    for document in documents:
        for entry in document["files"]:
            starts = sorted((f["start_line"], f["name"]) for f in entry.get("functions", []))
            for item in entry["lines"]:
                number = item["line_number"]
                name = item.get("function_name") or next(
                    (name for start, name in reversed(starts) if start <= number), "?"
                )
                key = locate(entry["file"], number, program_lines)
                compiled.setdefault(key, routine_name(name))
                if item["count"] > 0:
                    ran[key] = ran.get(key, 0) + item["count"]
    return compiled, ran


def run_gcov(counts: Path, notes: Path, gcov: str) -> list[dict[str, Any]]:
    """gcov's JSON documents for each object whose notes (.gcno) are in notes,
    with its counts (.gcda) from counts: an object without counts has every
    line unrun."""
    names = sorted(path.name for path in notes.glob("*.gcno"))
    if not names:
        raise Failure(f"no gcov notes in {notes}: build the gcov variant")
    for name in names:
        link = counts / name
        if not link.exists():
            link.symlink_to(notes / name)
    completed = subprocess.run(
        [gcov, "--json-format", "--stdout", *names], cwd=counts, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise Failure(f"{gcov} failed in {counts}:\n{completed.stderr}")
    return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]


def spans(lines: Iterable[int]) -> list[list[int]]:
    """Lines as runs of consecutive numbers, [first, last], in order."""
    found: list[list[int]] = []
    for line in sorted(lines):
        if found and found[-1][1] == line - 1:
            found[-1][1] = line
        else:
            found.append([line, line])
    return found


def unspan(runs: Iterable[Sequence[int]]) -> set[int]:
    return {line for first, last in runs for line in range(first, last + 1)}


def counted_spans(counts: Mapping[int, int]) -> list[list[int]]:
    """Lines and how often each ran, as runs of consecutive lines that ran as
    often, [first, last, count], in order."""
    found: list[list[int]] = []
    for line in sorted(counts):
        if found and found[-1][1] == line - 1 and found[-1][2] == counts[line]:
            found[-1][1] = line
        else:
            found.append([line, line, counts[line]])
    return found


def by_file(counts: Mapping[Line, int]) -> dict[str, list[list[int]]]:
    files: dict[str, dict[int, int]] = {}
    for (file, line), count in counts.items():
        files.setdefault(file, {})[line] = count
    return {file: counted_spans(lines) for file, lines in sorted(files.items())}


def write_json(path: Path, data: object) -> None:
    """Writes data to path whole, so that a reader never sees part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True) + "\n", "utf-8")
    temporary.replace(path)


def run_case(
    case: str,
    out: Path,
    testcases: Path | None,
    timeout: float,
    build: Path,
    gcov: str,
    corpus: Path,
) -> tuple[str, dict[Line, str]]:
    """Runs case with the gcov build and records the lines it ran. Returns a
    line to print, and the lines the build compiled."""
    runs = out / "runs"
    directory = runs / case
    stage(case, directory, runs, testcases, corpus)
    counts = runs / f"{case}.gcda"
    shutil.rmtree(counts, ignore_errors=True)
    counts.mkdir(parents=True)
    obj = build / "obj"
    env = {"GCOV_PREFIX": str(counts), "GCOV_PREFIX_STRIP": str(len(obj.parts) - 1)}
    start = time.monotonic()
    status = swan_variant.run_case(build / "swan.exe", directory, env, [], timeout)
    seconds = time.monotonic() - start
    program_lines = len((build / "swan" / PROGRAM).read_text(errors="replace").splitlines())
    compiled, ran = read_gcov(run_gcov(counts, obj, gcov), program_lines)
    record = {"case": case, "status": status, "seconds": round(seconds, 1), "counts": by_file(ran)}
    write_json(out / "lines" / f"{case}.json", record)
    return f"{case}: status {status}, {seconds:.1f} s, {len(ran)} lines run", compiled


def run(
    cases: Sequence[str],
    testcases: Path | None,
    jobs: int,
    timeout: float,
    out: Path = OUT,
    build: Path = GCOV_BUILD,
    gcov: str = "gcov",
    corpus: Path = CORPUS,
) -> None:
    """Runs the cases, those that read another's files last, and writes every
    line compiled."""
    if not (build / "swan.exe").is_file():
        raise Failure(f"no {build / 'swan.exe'}: build the gcov variant with tools/swan_variant.py")

    def one(case: str) -> dict[Line, str]:
        printed, compiled = run_case(case, out, testcases, timeout, build, gcov, corpus)
        print(printed, flush=True)
        return compiled

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one, [case for case in cases if case not in NEEDS]))
    results += [one(case) for case in cases if case in NEEDS]
    if results:
        routines: dict[str, dict[str, list[int]]] = {}
        for (file, line), routine in results[-1].items():
            routines.setdefault(file, {}).setdefault(routine, []).append(line)
        write_json(
            out / "compiled.json",
            {
                file: {routine: spans(lines) for routine, lines in found.items()}
                for file, found in routines.items()
            },
        )


# --- tests -------------------------------------------------------------------

# The reference library on a link command of the port's build tree.
REFERENCE_LIBRARY = re.compile(r"\S*\blibswan_ref\.a\b")


def parse_test(text: str) -> tuple[str, str]:
    """EXECUTABLE:FILTER as a test executable of the port's build tree and a
    gtest filter of its tests."""
    match = TEST.match(text)
    if match is None:
        raise Failure(f"{text!r} is not EXECUTABLE:FILTER")
    return match["executable"], match["filter"]


def record_path(out: Path, entry: str) -> Path:
    """Where run-tests records the lines that the tests of entry ran."""
    executable, filter_ = parse_test(entry)
    name = re.sub(r"[^\w.-]", "_", filter_)
    return out / "tests" / executable / f"{name}.json"


def relinked(command: str, executable: str, library: Path, target: Path) -> str:
    """A link of bin/EXECUTABLE that ninja prints, made to link library in
    place of the reference's libswan_ref.a, with gcov's runtime, to target."""
    output = f" -o bin/{executable} "
    if REFERENCE_LIBRARY.search(command) is None or output not in command:
        raise Failure(f"not a link of bin/{executable} with libswan_ref.a: {command}")
    command = REFERENCE_LIBRARY.sub(lambda _: str(library), command)
    return command.replace(output, f" --coverage -o {target} ")


def link_tests(tree: Path, executable: str, library: Path, target: Path, ninja: str) -> None:
    """Links the test executable of tree again, against library, to target."""
    listed = subprocess.run(
        [ninja, "-C", str(tree), "-t", "commands", f"bin/{executable}"],
        capture_output=True,
        text=True,
    )
    commands = listed.stdout.splitlines()
    if listed.returncode != 0 or not commands:
        raise Failure(f"ninja has no bin/{executable} in {tree}:\n{listed.stderr}")
    target.parent.mkdir(parents=True, exist_ok=True)
    command = relinked(commands[-1], executable, library, target)
    linked = subprocess.run(["sh", "-c", command], cwd=tree, capture_output=True, text=True)
    if linked.returncode != 0:
        raise Failure(f"linking {target} failed:\n{linked.stderr}")


def tests_directory(tree: Path, executable: str) -> Path:
    """Where ctest runs the tests of executable: the build directory of the
    CMakeLists.txt that discovers them, which holds their include file."""
    found = sorted(tree.rglob(glob.escape(f"{executable}[1]_include.cmake")))
    if not found:
        raise Failure(f"no tests of {executable} in {tree}: build it")
    return found[0].parent


def run_test(
    entry: str, executable: Path, directory: Path, out: Path, build: Path, gcov: str, timeout: float
) -> str:
    """Runs the tests of entry with executable in directory, with gcov
    counting, and records the reference lines they ran. Returns a line to
    print."""
    _, filter_ = parse_test(entry)
    record = record_path(out, entry)
    counts = record.with_suffix(".gcda")
    shutil.rmtree(counts, ignore_errors=True)
    counts.mkdir(parents=True)
    obj = build / "obj"
    env = {**os.environ, "GCOV_PREFIX": str(counts), "GCOV_PREFIX_STRIP": str(len(obj.parts) - 1)}
    start = time.monotonic()
    try:
        completed = subprocess.run(
            [str(executable), f"--gtest_filter={filter_}"],
            cwd=directory,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        status = "timeout"
    else:
        # gtest passes a filter that matches nothing.
        none = b"[==========] 0 tests from 0 test suites ran." in completed.stdout
        status = "no test" if none else str(completed.returncode)
    seconds = time.monotonic() - start
    program_lines = len((build / "swan" / PROGRAM).read_text(errors="replace").splitlines())
    _, ran = read_gcov(run_gcov(counts, obj, gcov), program_lines)
    data = {"test": entry, "status": status, "seconds": round(seconds, 1), "counts": by_file(ran)}
    write_json(record, data)
    return f"{entry}: status {status}, {seconds:.1f} s, {len(ran)} lines run"


def run_tests(
    entries: Sequence[str],
    tree: Path = TREE,
    jobs: int = 1,
    timeout: float = 3600,
    out: Path = OUT,
    build: Path = GCOV_BUILD,
    gcov: str = "gcov",
    ninja: str = "ninja",
) -> None:
    """Runs the tests that each entry names, with the executables of tree
    linked against the gcov build's reference library."""
    library = build / "libswan.a"
    if not library.is_file():
        raise Failure(f"no {library}: build the gcov variant with tools/swan_variant.py")
    executables: dict[str, Path] = {}
    directories: dict[str, Path] = {}
    for name in sorted({parse_test(entry)[0] for entry in entries}):
        executables[name] = (out / "tests" / "bin" / name).resolve()
        link_tests(tree, name, library.resolve(), executables[name], ninja)
        directories[name] = tests_directory(tree, name)

    def one(entry: str) -> str:
        name = parse_test(entry)[0]
        return run_test(entry, executables[name], directories[name], out, build, gcov, timeout)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for printed in pool.map(one, entries):
            print(printed, flush=True)


# --- features ----------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A row of features.toml. `update` writes the fields after `note`."""

    id: str
    command: str
    slice: str
    routines: tuple[str, ...] = ()
    lines: tuple[str, ...] = ()
    taken: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    excluded: str = ""
    note: str = ""
    cases: tuple[str, ...] = ()
    port: str = ""
    cpu: str = ""
    gpu: str = ""


NAMES = tuple(entry.name for entry in fields(Row))
REQUIRED = ("id", "command", "slice")


@dataclass
class Features:
    # The text before the first row, which `update` keeps as it is.
    header: str
    # The port's name for each routine it has under another, by SWAN's name.
    aliases: dict[str, str]
    rows: list[Row]


def parse_span(text: str) -> tuple[str, int, int]:
    """FILE:FIRST-LAST, or FILE:LINE, as the file and its first and last lines."""
    match = SPAN.match(text)
    if match is None:
        raise Failure(f"{text!r} is not FILE:FIRST-LAST")
    first = int(match["first"])
    last = int(match["last"] or first)
    if last < first:
        raise Failure(f"{text!r} ends before it starts")
    return match["file"], first, last


def parse_taken(text: str) -> tuple[Line, Line]:
    """FILE:TEST>NEXT as the line of a test and the first line compiled on
    the path its failure takes."""
    match = TAKEN.match(text)
    if match is None:
        raise Failure(f"{text!r} is not FILE:TEST>NEXT")
    return (match["file"], int(match["test"])), (match["file"], int(match["next"]))


def load_features(path: Path) -> Features:
    if not path.is_file():
        raise Failure(f"no {path}")
    text = path.read_text("utf-8")
    data = tomllib.loads(text)
    unknown = set(data) - {"aliases", "feature"}
    if unknown:
        raise Failure(f"{path}: unknown tables {', '.join(sorted(unknown))}")
    rows = []
    for number, entry in enumerate(data.get("feature", []), start=1):
        extra = sorted(set(entry) - set(NAMES))
        missing = sorted(set(REQUIRED) - set(entry))
        if extra or missing:
            raise Failure(f"{path}: row {number} has unknown fields {extra} or lacks {missing}")
        values: dict[str, Any] = {
            key: tuple(value) if isinstance(value, list) else value for key, value in entry.items()
        }
        row = Row(**values)
        for span in row.lines:
            parse_span(span)
        for test in row.taken:
            parse_taken(test)
        for entry in row.tests:
            parse_test(entry)
        rows.append(row)
    ids = [row.id for row in rows]
    repeated = sorted({name for name in ids if ids.count(name) > 1})
    if repeated:
        raise Failure(f"{path}: repeated ids {', '.join(repeated)}")
    start = text.find("[[feature]]")
    header = text if start < 0 else text[:start]
    aliases = {name.upper(): str(value) for name, value in data.get("aliases", {}).items()}
    return Features(header, aliases, rows)


def toml_value(value: str | tuple[str, ...]) -> str:
    # JSON's strings are TOML's basic strings.
    if isinstance(value, tuple):
        return "[" + ", ".join(json.dumps(item) for item in value) + "]"
    return json.dumps(value)


def dump_features(features: Features) -> str:
    """The text of features.toml: the header as it was, then each row with
    the fields it sets, in Row's order."""
    blocks = [features.header.rstrip("\n")] if features.header.strip() else []
    for row in features.rows:
        lines = ["[[feature]]"]
        for name in NAMES:
            value = getattr(row, name)
            if value or name in REQUIRED:
                lines.append(f"{name} = {toml_value(value)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


# --- evaluation --------------------------------------------------------------


@dataclass
class Case:
    name: str
    status: str
    # How often it ran each line it ran.
    counts: dict[Line, int]
    # Whether the program tests and the conformance test run it.
    in_corpus: bool
    refusal: str | None
    # The routines it runs that the port lacks.
    missing: tuple[str, ...] = ()
    # The backend a routine-level test runs on, "cpu" or "gpu"; a corpus case
    # runs on both.
    backend: str = "both"
    # The lines it ran.
    ran: set[Line] = field(init=False)

    def __post_init__(self) -> None:
        self.ran = set(self.counts)

    def took(self, test: tuple[Line, Line]) -> bool:
        """Whether it ran a test's line more often than the first line its
        failure runs, so that the test held at least once."""
        line, failed = test
        return self.counts.get(line, 0) > self.counts.get(failed, 0)

    @property
    def cpu(self) -> bool:
        return self.in_corpus and not self.missing and self.backend != "gpu"

    @property
    def gpu(self) -> bool:
        return (
            self.in_corpus and not self.missing and self.backend != "cpu" and self.refusal is None
        )


@dataclass
class Inventory:
    rows: list[Row]
    # The lines each row owns, by row.
    owned: list[set[Line]]
    compiled: dict[Line, str]
    cases: list[Case]
    # The routines each row's lines are in that the port lacks, by row: a
    # stub for a branch of one stands for it, as "NAME: COMMAND".
    unported: list[list[str]]
    # The stubs for a branch whose command no row has.
    unclaimed: list[str] = field(default_factory=list)


def load_compiled(path: Path) -> dict[Line, str]:
    if not path.is_file():
        raise Failure(f"no {path}: run the cases first")
    data = json.loads(path.read_text("utf-8"))
    return {
        (file, line): routine
        for file, routines in data.items()
        for routine, runs in routines.items()
        for line in unspan(runs)
    }


def load_cases(lines: Path, corpus: Path = CORPUS) -> list[Case]:
    """The cases `run` recorded in lines that are still in the corpus or
    among SWAN's test cases."""
    cases = []
    for path in sorted(lines.rglob("*.json")):
        data = json.loads(path.read_text("utf-8"))
        name = data["case"]
        if not known(name, corpus):
            continue
        in_corpus = (corpus / name).is_dir()
        cases.append(Case(name, data["status"], counts_of(data), in_corpus, refusal(name, corpus)))
    return cases


def counts_of(data: Mapping[str, Any]) -> dict[Line, int]:
    """How often a case or test that run or run-tests recorded ran each line."""
    return {
        (file, line): count
        for file, runs in data["counts"].items()
        for first, last, count in runs
        for line in range(first, last + 1)
    }


def load_tests(out: Path, entries: Iterable[str]) -> list[Case]:
    """The tests that rows name, as cases on the backend each tests, from what
    run-tests recorded in out. Each must have passed."""
    tests = []
    for entry in sorted(set(entries)):
        record = record_path(out, entry)
        if not record.is_file():
            raise Failure(f"no record of {entry}: run-tests first")
        data = json.loads(record.read_text("utf-8"))
        if data["status"] != "0":
            raise Failure(f"{entry} ended with status {data['status']}: fix it, then run-tests")
        backend = "gpu" if parse_test(entry)[0] in DEVICE_TESTS else "cpu"
        tests.append(Case(f"test {entry}", "0", counts_of(data), True, None, backend=backend))
    return tests


def assign(rows: Sequence[Row], compiled: Mapping[Line, str]) -> list[set[Line]]:
    """The lines each row owns: a line belongs to the rows with the narrowest
    range that holds it, or else to the rows that list its routine."""
    by_file: dict[str, list[int]] = {}
    for file, line in compiled:
        by_file.setdefault(file, []).append(line)
    narrowest: dict[Line, tuple[int, list[int]]] = {}
    for index, row in enumerate(rows):
        for text in row.lines:
            file, first, last = parse_span(text)
            width = last - first
            for line in by_file.get(file, ()):
                if first <= line <= last:
                    best, holders = narrowest.get((file, line), (width, []))
                    if width < best:
                        narrowest[(file, line)] = (width, [index])
                    elif width == best:
                        narrowest[(file, line)] = (width, [*holders, index])
    listing: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        for routine in row.routines:
            listing.setdefault(routine.upper(), []).append(index)
    owned: list[set[Line]] = [set() for _ in rows]
    for key, routine in compiled.items():
        for index in narrowest[key][1] if key in narrowest else listing.get(routine, ()):
            owned[index].add(key)
    return owned


@dataclass
class Port:
    """What the port has of the reference, by SWAN's names."""

    # The routines it defines.
    defined: set[str]
    # Routines it defines that some callers still reach through a
    # fortran::unported stub: the callers, by routine.
    unwired: dict[str, set[str]]
    # Commands whose branch of a routine stops at a stub,
    # fortran::unported("NAME: COMMAND"): the commands, by routine.
    branches: dict[str, set[str]] = field(default_factory=dict)


def sources_of(src: Path) -> list[Path]:
    return [
        path for path in sorted(src.rglob("*")) if path.suffix in (".cpp", ".hpp", ".cu", ".cuh")
    ]


def port_of(tree: Path, nm: str = "nm", src: Path = SRC) -> Port:
    """The routines the port defines: the functions in namespace
    barracuda::swan of its libraries in tree, and the functions src defines,
    which covers the file-local ones the compiler inlines away, but none whose
    body is a fortran::unported stub: a stub in a file that defines the
    routine it names, or in no routine's own file. A stub in a routine's own
    file for another routine leaves that routine unwired from its caller; one
    for a branch, "NAME: COMMAND", stops the rows of COMMAND, in the manual's
    words. The trailing underscore of a name that is a C++ keyword goes."""
    libraries = sorted(str(path) for path in (tree / "src").rglob("*.a"))
    if not libraries:
        raise Failure(f"{tree} holds no libraries of the port: build it first")
    listed = subprocess.run(
        [nm, "--demangle", "--defined-only", *libraries], capture_output=True, text=True
    )
    if listed.returncode != 0:
        raise Failure(f"{nm} failed:\n{listed.stderr}")
    defined = {name.removesuffix("_").upper() for name in PORTED.findall(listed.stdout)}
    stubs: list[tuple[str, str]] = []
    branches: dict[str, set[str]] = {}
    for path in sources_of(src):
        text = path.read_text("utf-8", errors="replace")
        here = {name.removesuffix("_").upper() for name in DEFINITION.findall(text)}
        defined |= here
        for name in STUB.findall(text):
            routine, colon, command = (part.strip().upper() for part in name.partition(":"))
            if colon:
                branches.setdefault(routine, set()).add(command)
            else:
                # A stub in a file that defines the routine is that routine's body.
                stubs.append((routine, "" if routine in here else path.stem.upper()))
    unwired: dict[str, set[str]] = {}
    for name, caller in stubs:
        if caller in ("", name) or caller not in defined:
            defined.discard(name)
        else:
            unwired.setdefault(name, set()).add(caller)
    return Port(
        defined, {name: callers for name, callers in unwired.items() if name in defined}, branches
    )


def code(text: str, file: str) -> str:
    """A line of SWAN's sources without its comment: a whole line in fixed
    form starting C, c, * or !, and anything after a !."""
    if file.endswith(".ftn") and text[:1] in ("C", "c", "*", "!"):
        return ""
    return text.split("!", 1)[0]


def call_lines(port: Port, compiled: Mapping[Line, str], sources: Path) -> dict[str, set[Line]]:
    """For each unwired routine, the lines that run when one of its stubbed
    callers, in SWAN's sources in sources, calls it: a case that runs one
    reaches the stub. A call's code is on the first line compiled at or after
    the statement naming the routine, since gcov gives a statement's code to
    the line after it when -O2 merges them."""
    texts: dict[str, list[str]] = {}

    def text(file: str, line: int) -> str:
        if file not in texts:
            path = sources / file
            texts[file] = path.read_text(errors="replace").splitlines() if path.is_file() else []
        lines = texts[file]
        return code(lines[line - 1], file) if line <= len(lines) else ""

    found: dict[str, set[Line]] = {}
    for name, callers in port.unwired.items():
        pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
        lines: set[Line] = set()
        for caller in callers:
            spans: dict[str, list[int]] = {}
            for (file, line), routine in compiled.items():
                if routine == caller:
                    spans.setdefault(file, []).append(line)
            for file, numbers in spans.items():
                numbers.sort()
                for line in range(numbers[0], numbers[-1] + 1):
                    if pattern.search(text(file, line)):
                        lines.add((file, next(n for n in numbers if n >= line)))
        found[name] = lines
    return found


def evaluate(
    features: Features,
    compiled: dict[Line, str],
    cases: list[Case],
    port: Port,
    calls: Mapping[str, set[Line]],
) -> Inventory:
    """The rows with the fields `update` writes."""

    def defined(routine: str) -> bool:
        alias = features.aliases.get(routine, "").upper()
        return routine in port.defined or alias in port.defined

    owned = assign(features.rows, compiled)
    # Each row's cases, its routines, and the stubs at which those stop for
    # its command or an option of it, "NAME: COMMAND", by routine.
    scanned: list[tuple[list[Case], list[str], dict[str, str]]] = []
    reached: dict[str, set[str]] = {}
    for row, lines in zip(features.rows, owned, strict=True):
        tests = [parse_taken(text) for text in row.taken]
        running = [case for case in cases if case.ran & lines or any(map(case.took, tests))]
        held = {test for test, _ in tests if test in compiled}
        routines = sorted({compiled[key] for key in lines | held})
        command = row.command.upper()
        stops = {
            routine: f"{routine}: {branch}"
            for routine in routines
            for branch in sorted(port.branches.get(routine, ()))
            if command == branch or command.startswith(branch + " ")
        }
        for case in running if stops else ():
            reached.setdefault(case.name, set()).update(stops.values())
        scanned.append((running, routines, stops))
    for case in cases:
        runs = {compiled[key] for key in case.ran if key in compiled}
        missing = {routine for routine in runs if not defined(routine)}
        missing |= {name for name, lines in calls.items() if case.ran & lines}
        missing |= reached.get(case.name, set())
        case.missing = tuple(sorted(missing))
    rows = []
    unported = []
    for row, (running, routines, stops) in zip(features.rows, scanned, strict=True):
        lacking = [
            r if not defined(r) or r in port.unwired else stops[r]
            for r in routines
            if not defined(r) or r in port.unwired or r in stops
        ]
        if not routines:
            port_ = "no code"
        elif not lacking:
            port_ = "ported"
        elif len(lacking) < len(routines):
            port_ = f"partly ({len(routines) - len(lacking)} of {len(routines)} routines)"
        else:
            port_ = "not ported"
        corpus = [case for case in running if case.in_corpus]
        if any(case.cpu for case in corpus):
            cpu = "parity"
        elif any(case.backend == "gpu" for case in corpus):
            cpu = "device tests only"
        elif corpus:
            cpu = "skipped"
        else:
            cpu = "outside corpus" if running else "no case"
        if any(case.gpu for case in corpus):
            gpu = "parity"
        elif cpu == "parity":
            reasons = sorted(
                {str(case.refusal) for case in corpus if case.cpu and case.refusal is not None}
            )
            gpu = "refused: " + "; ".join(reasons) if reasons else "CPU tests only"
        else:
            gpu = cpu
        cases_ = tuple(case.name for case in running)
        rows.append(replace(row, cases=cases_, port=port_, cpu=cpu, gpu=gpu))
        unported.append(lacking)
    claimed = {stub for _, _, stops in scanned for stub in stops.values()}
    unclaimed = sorted(
        f"{routine}: {branch}"
        for routine, branches in port.branches.items()
        for branch in branches
        if f"{routine}: {branch}" not in claimed
    )
    return Inventory(rows, owned, compiled, cases, unported, unclaimed)


# --- report ------------------------------------------------------------------


def report(inventory: Inventory, slice_: str | None = None, unmapped: int = 30) -> str:
    """Each row, each case, the routines with lines in no row, the stubs for a
    branch whose command no row has, and the totals."""
    ran: set[Line] = set()
    on_cpu: set[Line] = set()
    on_gpu: set[Line] = set()
    for case in inventory.cases:
        ran |= case.ran
        on_cpu |= case.ran if case.cpu else set()
        on_gpu |= case.ran if case.gpu else set()
    out = ["Rows"]
    for row, lines, lacking in zip(
        inventory.rows, inventory.owned, inventory.unported, strict=True
    ):
        if slice_ is not None and row.slice != slice_:
            continue
        why = f", excluded: {row.excluded}" if row.excluded else ""
        tests = [parse_taken(text) for text in row.taken]
        if tests:
            taken = sum(any(case.took(test) for case in inventory.cases) for test in tests)
            why = f", {taken} of {len(tests)} tests taken{why}"
        out.append(
            f"  {row.id} [{row.slice}] {row.command}: "
            f"{len(lines & ran)} of {len(lines)} lines run{why}"
        )
        port = row.port + (f": not {', '.join(lacking)}" if lacking else "")
        out.append(f"      port {port}; cpu {row.cpu}; gpu {row.gpu}")
        if row.cases:
            out.append(f"      cases: {', '.join(row.cases)}")
    out.append("Cases")
    for case in inventory.cases:
        if case.backend != "both":
            where = f"a {case.backend.upper()} test"
        elif not case.in_corpus:
            where = "outside the corpus"
        elif case.missing:
            where = f"skipped: reaches {', '.join(case.missing)}"
        elif case.refusal is not None:
            where = f"cpu parity, gpu refused: {case.refusal}"
        else:
            where = "cpu and gpu parity"
        out.append(f"  {case.name}: status {case.status}, {len(case.ran)} lines run, {where}")
    mapped: set[Line] = set()
    excluded: set[Line] = set()
    for row, lines in zip(inventory.rows, inventory.owned, strict=True):
        mapped |= lines
        excluded |= lines if row.excluded else set()
    loose: dict[tuple[str, str], list[int]] = {}
    for key, routine in inventory.compiled.items():
        if key not in mapped:
            counts = loose.setdefault((routine, key[0]), [0, 0])
            counts[0] += key in ran
            counts[1] += 1
    ordered = sorted(loose.items(), key=lambda item: (-item[1][0], -item[1][1], item[0]))
    out.append(f"Routines with lines in no row: {len(ordered)}, lines run of compiled")
    out.extend(
        f"  {routine} ({file}): {run_} of {total}"
        for (routine, file), (run_, total) in ordered[:unmapped]
    )
    if len(ordered) > unmapped:
        out.append(f"  and {len(ordered) - unmapped} more")
    out.append(f"Stubs for a branch whose command no row has: {len(inventory.unclaimed)}")
    out.extend(f"  {stub}" for stub in inventory.unclaimed)
    counted = set(inventory.compiled) - excluded
    out.append(
        f"Totals: {len(counted)} lines compiled outside excluded rows; "
        f"{len(counted & ran)} run, {len(counted & on_cpu)} at parity on the CPU, "
        f"{len(counted & on_gpu)} on the GPU"
    )
    return "\n".join(out)


def inventory(
    features: Path, out: Path, tree: Path, corpus: Path = CORPUS, nm: str = "nm"
) -> tuple[Features, Inventory]:
    """The rows of features and what the runs in out and the port in tree
    say of them. SWAN's sources are those tree was configured with."""
    loaded = load_features(features)
    compiled = load_compiled(out / "compiled.json")
    port = port_of(tree, nm, SRC)
    calls = call_lines(port, compiled, swan_variant.swan_source_dir(tree))
    named = (entry for row in loaded.rows for entry in row.tests)
    cases = load_cases(out / "lines", corpus) + load_tests(out, named)
    found = evaluate(loaded, compiled, cases, port, calls)
    return loaded, found


# --- command line --------------------------------------------------------------


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run cases with the gcov build")
    run_parser.add_argument("cases", nargs="*", help="<set>/<case> (default: the whole corpus)")
    run_parser.add_argument("--testcases", type=Path, help="directory of SWAN's test-case archives")
    run_parser.add_argument("--jobs", type=int, default=1)
    run_parser.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per case")
    tests_parser = commands.add_parser("run-tests", help="run the rows' tests with the gcov build")
    tests_parser.add_argument("tests", nargs="*", help="EXECUTABLE:FILTER (default: every row's)")
    tests_parser.add_argument("--features", type=Path, default=FEATURES)
    tests_parser.add_argument("--tree", type=Path, default=TREE, help="the port's build tree")
    tests_parser.add_argument("--jobs", type=int, default=1)
    tests_parser.add_argument("--timeout", type=float, default=3600, help="seconds per test")
    for name, text in (("report", "print the inventory"), ("update", "write features.toml")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--features", type=Path, default=FEATURES)
        sub.add_argument("--tree", type=Path, default=TREE, help="the port's build tree")
        if name == "report":
            sub.add_argument("--slice", help="only the rows of this slice")
            sub.add_argument("--unmapped", type=int, default=30, help="routines to list")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run(args.cases or corpus_cases(), args.testcases, args.jobs, args.timeout)
            return 0
        if args.command == "run-tests":
            rows = [] if args.tests else load_features(args.features).rows
            entries = args.tests or sorted({entry for row in rows for entry in row.tests})
            run_tests(entries, args.tree, args.jobs, args.timeout)
            return 0
        loaded, found = inventory(args.features, OUT, args.tree)
        if args.command == "report":
            print(report(found, args.slice, args.unmapped))
        else:
            loaded.rows = found.rows
            args.features.write_text(dump_features(loaded), "utf-8")
    except Failure as failure:
        print(f"inventory: {failure}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
