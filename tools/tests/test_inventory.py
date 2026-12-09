# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/inventory.py, the coverage-driven feature inventory.

The inventory says which feature rows a corpus case runs and whether the port
has them and passes parity on them. A line given to the wrong row, a case
counted as running on a backend that skips or refuses it, or a row file that
loses what it held, would misreport what the port still lacks. The tests use
stand-ins for the gcov build, gcov, nm and the corpus, so they need neither
SWAN nor a compiler.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import inventory  # noqa: E402
import swan_variant  # noqa: E402
from inventory import Case, Features, Failure, Row  # noqa: E402

# Each line a stand-in object compiles, by the stem of its notes: its number,
# function, and how often it runs.
LINES = {
    "swancom1.f": [[10, "swcomp_", 2], [11, "swcomp_", 2], [20, "__m_x_MOD_helper", 1]],
    "swanprog.f": [[3, "MAIN__", 1]],
    "swanmain.f": [[2, "swmain_", 1]],
}

# Prints a JSON document for each object named, as gcov --json-format --stdout
# does: its lines ran as often as LINES says if the object's counts are in the
# directory, and never if not.
GCOV = f"""#!/usr/bin/env python3
import json, os, sys
LINES = {json.dumps(LINES)}
assert sys.argv[1:3] == ["--json-format", "--stdout"], sys.argv
for note in sys.argv[3:]:
    stem = note.removesuffix(".gcno")
    assert os.path.islink(note), note
    ran = os.path.exists(stem + ".gcda")
    lines = [
        {{"line_number": n, "function_name": f, "count": c if ran else 0, "branches": []}}
        for n, f, c in LINES[stem]
    ]
    print(json.dumps({{"format_version": "1", "files": [{{"file": "/b/swan/" + stem, "lines": lines}}]}}))
"""

# Writes counts for swancom1.f only, where GCOV_PREFIX says, and the
# variables it ran with; the outer case also writes inner.nst.
SWAN = """#!/bin/sh
echo "$GCOV_PREFIX_STRIP" > strip.txt
touch "$GCOV_PREFIX/swancom1.f.gcda"
[ -f outer.marker ] && echo nest > inner.nst
echo done
"""


def stand_in(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A corpus of three sets: synthetic's inner reads outer's nest file, and
    options/setup is refused by the CUDA backend."""
    corpus = tmp_path / "corpus"
    write(corpus / "generate.py")
    write(corpus / "synthetic" / "outer" / "INPUT", "outer\n")
    write(corpus / "synthetic" / "outer" / "outer.marker")
    write(corpus / "synthetic" / "inner" / "INPUT", "inner\n")
    write(corpus / "options" / "setup" / "INPUT", "setup\n")
    write(corpus / "options" / "setup" / "cuda-refuses", "wave-induced set-up\n")
    (corpus / "empty").mkdir()
    return corpus


@pytest.fixture
def build(tmp_path: Path) -> Path:
    """A gcov build: its executable, switched program unit and notes."""
    build = tmp_path / "gcov"
    stand_in(build / "swan.exe", SWAN)
    write(build / "swan" / "swanprog.f", "      PROGRAM SWAN\n      X\n      END\n")
    for stem in LINES:
        write(build / "obj" / f"{stem}.gcno")
    return build


@pytest.fixture
def gcov(tmp_path: Path) -> str:
    return str(stand_in(tmp_path / "bin" / "gcov", GCOV))


# --- cases -------------------------------------------------------------------


def test_corpus_cases_lists_every_case_of_every_set(corpus: Path) -> None:
    assert inventory.corpus_cases(corpus) == [
        "options/setup",
        "synthetic/inner",
        "synthetic/outer",
    ]


def test_known_cases_are_in_the_corpus_or_among_swans_test_cases(corpus: Path) -> None:
    assert inventory.known("options/setup", corpus)
    assert inventory.known("upstream/ring", corpus)
    assert not inventory.known("upstream/nothing", corpus)
    assert not inventory.known("options/ring", corpus)


def test_stage_copies_a_case_and_gives_inner_the_outer_runs_nest(
    corpus: Path, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    with pytest.raises(Failure, match="run synthetic/outer first"):
        inventory.stage("synthetic/inner", runs / "synthetic" / "inner", runs, None, corpus)
    write(runs / "synthetic" / "outer" / "inner.nst", "nest\n")
    directory = runs / "synthetic" / "inner"
    write(directory / "stale")
    inventory.stage("synthetic/inner", directory, runs, None, corpus)
    assert sorted(path.name for path in directory.iterdir()) == ["INPUT", "inner.nst"]
    assert (directory / "inner.nst").read_text() == "nest\n"


def test_stage_extracts_one_of_swans_test_cases(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    testcases = tmp_path / "testcases"
    testcases.mkdir()
    archive = testcases / "refrac.tar.gz"
    files = {"a11refr.swn": b"PROJ\n", "a11refr.bot": b"1.\n", "a11refr.loc": b"0. 0.\n"}
    with tarfile.open(archive, "w:gz") as tar:
        for member, data in files.items():
            info = tarfile.TarInfo(f"refrac/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "refrac", digest)
    directory = tmp_path / "run"
    inventory.stage("upstream/a11refr", directory, tmp_path, testcases, corpus)
    assert (directory / "INPUT").read_bytes() == b"PROJ\n"
    with pytest.raises(Failure, match="no case options/none"):
        inventory.stage("options/none", directory, tmp_path, testcases, corpus)


def test_refusal_reads_cuda_refuses(corpus: Path) -> None:
    assert inventory.refusal("options/setup", corpus) == "wave-induced set-up"
    assert inventory.refusal("synthetic/outer", corpus) is None


# --- gcov --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        ("swcomp_", "SWCOMP"),
        ("__m_xnldata_MOD_xnl_init", "XNL_INIT"),
        ("MAIN__", "SWAN"),
        ("main", "SWAN"),
        ("calc.0", "CALC"),
    ],
)
def test_routine_name(symbol: str, name: str) -> None:
    assert inventory.routine_name(symbol) == name


@pytest.mark.parametrize(
    ("path", "line", "located"),
    [
        ("/b/swan/swanprog.f", 3, ("swanmain.ftn", 3)),
        ("/b/swan/swanmain.f", 2, ("swanmain.ftn", 141)),
        ("/b/swan/swancom1.f", 7, ("swancom1.ftn", 7)),
        ("/b/swan/SwanReadGrid.f90", 5, ("SwanReadGrid.ftn90", 5)),
    ],
)
def test_locate_gives_the_line_of_swans_own_sources(
    path: str, line: int, located: tuple[str, int]
) -> None:
    assert inventory.locate(path, line, 139) == located


def test_read_gcov_names_each_lines_routine_and_how_often_it_ran() -> None:
    lines = [
        {"line_number": 10, "function_name": "swcomp_", "count": 2},
        {"line_number": 11, "function_name": "swcomp_", "count": 0},
        {"line_number": 10, "function_name": "inlined_", "count": 3},
        # gcov names no function for a few lines, and its end lines can be early.
        {"line_number": 15, "count": 1},
        {"line_number": 40, "count": 0},
        {"line_number": 3, "count": 0},
    ]
    functions = [
        {"name": "inner.0", "start_line": 12, "end_line": 13},
        {"name": "swcomp_", "start_line": 5, "end_line": 30},
    ]
    documents = [
        {"files": [{"file": "/b/swan/swancom1.f", "functions": functions, "lines": lines}]}
    ]
    compiled, ran = inventory.read_gcov(documents, 0)
    assert compiled == {
        ("swancom1.ftn", 10): "SWCOMP",
        ("swancom1.ftn", 11): "SWCOMP",
        ("swancom1.ftn", 15): "INNER",
        ("swancom1.ftn", 40): "INNER",
        ("swancom1.ftn", 3): "?",
    }
    assert ran == {("swancom1.ftn", 10): 5, ("swancom1.ftn", 15): 1}


def test_run_gcov_reads_each_objects_counts(build: Path, gcov: str, tmp_path: Path) -> None:
    counts = tmp_path / "counts"
    counts.mkdir()
    write(counts / "swancom1.f.gcda")
    documents = inventory.run_gcov(counts, build / "obj", gcov)
    counted = {
        Path(document["files"][0]["file"]).name: document["files"][0]["lines"][0]["count"]
        for document in documents
    }
    assert counted == {"swancom1.f": 2, "swanmain.f": 0, "swanprog.f": 0}
    # The links stay, and a second reading makes none again.
    assert len(inventory.run_gcov(counts, build / "obj", gcov)) == 3


def test_run_gcov_needs_notes_and_a_working_gcov(tmp_path: Path, build: Path) -> None:
    with pytest.raises(Failure, match="no gcov notes"):
        inventory.run_gcov(tmp_path, tmp_path, "gcov")
    failing = stand_in(tmp_path / "bin" / "gcov", "#!/bin/sh\necho broken >&2\nexit 1\n")
    counts = tmp_path / "counts"
    counts.mkdir()
    with pytest.raises(Failure, match="broken"):
        inventory.run_gcov(counts, build / "obj", str(failing))


def test_spans_unspan_and_by_file() -> None:
    assert inventory.spans([5, 1, 2, 3, 7, 8]) == [[1, 3], [5, 5], [7, 8]]
    assert inventory.unspan([[1, 3], [5, 5]]) == {1, 2, 3, 5}
    counts = {("b.ftn", 2): 1, ("a.ftn", 1): 4, ("b.ftn", 1): 1, ("b.ftn", 3): 2, ("b.ftn", 5): 2}
    assert inventory.by_file(counts) == {
        "a.ftn": [[1, 1, 4]],
        "b.ftn": [[1, 2, 1], [3, 3, 2], [5, 5, 2]],
    }


def test_write_json_replaces_a_file_whole(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "x.json"
    inventory.write_json(path, {"b": 1, "a": [1]})
    assert path.read_text() == '{"a": [1], "b": 1}\n'
    assert [p.name for p in path.parent.iterdir()] == ["x.json"]


def test_run_runs_each_case_with_its_own_counts_and_inner_last(
    corpus: Path, build: Path, gcov: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "inventory"
    cases = ["synthetic/inner", "options/setup", "synthetic/outer"]
    inventory.run(cases, None, 2, 60, out, build, gcov, corpus)
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1].startswith("synthetic/inner: status 0, ")
    assert printed[-1].endswith(", 3 lines run")
    runs = out / "runs"
    strip = len((build / "obj").parts) - 1
    assert (runs / "options" / "setup" / "strip.txt").read_text() == f"{strip}\n"
    assert (runs / "options" / "setup.gcda" / "swancom1.f.gcda").is_file()
    record = json.loads((out / "lines" / "synthetic" / "inner.json").read_text())
    assert record["case"] == "synthetic/inner"
    assert record["status"] == "0"
    assert record["counts"] == {"swancom1.ftn": [[10, 11, 2], [20, 20, 1]]}
    compiled = json.loads((out / "compiled.json").read_text())
    assert compiled == {
        "swancom1.ftn": {"SWCOMP": [[10, 11]], "HELPER": [[20, 20]]},
        "swanmain.ftn": {"SWAN": [[3, 3]], "SWMAIN": [[5, 5]]},
    }


def test_run_needs_the_gcov_build(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="build the gcov variant"):
        inventory.run(["options/setup"], None, 1, 60, tmp_path, tmp_path / "gcov")


def test_run_of_no_cases_writes_nothing(build: Path, gcov: str, tmp_path: Path) -> None:
    inventory.run([], None, 1, 60, tmp_path / "out", build, gcov)
    assert not (tmp_path / "out").exists()


# --- tests ---------------------------------------------------------------------

# Prints the commands that build differential_tests, as ninja -t commands
# does: the last one links it, here with a stand-in for the linker.
NINJA = """#!/bin/sh
[ "$1 $3 $4 $5" = "-C -t commands bin/differential_tests" ] || exit 1
echo 'g++ -c a.cpp -o a.o'
echo ': && ./link.sh a.o -o bin/differential_tests lib/libswan_ref.a -lm && :'
"""

# Links a stand-in test executable: copies it to the output, recording the
# arguments it had.
LINK = """#!/bin/sh
echo "$@" > link.args
while [ "$1" != -o ]; do shift; done
cp test.sh "$2"
"""

# A test executable: writes counts for swancom1.f only, where GCOV_PREFIX
# says, and its directory; gtest's line for a filter that matches nothing; or
# takes too long.
TEST_EXE = """#!/bin/sh
pwd > "$GCOV_PREFIX/../cwd.txt"
case "$1" in
  --gtest_filter=None.*) echo '[==========] 0 tests from 0 test suites ran.' ;;
  --gtest_filter=Slow.*) sleep 5 ;;
  *) touch "$GCOV_PREFIX/swancom1.f.gcda" ;;
esac
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """The port's build tree: a test executable's linker and the directory
    of its tests."""
    tree = tmp_path / "tree"
    stand_in(tree / "link.sh", LINK)
    stand_in(tree / "test.sh", TEST_EXE)
    write(tree / "tests" / "differential" / "differential_tests[1]_include.cmake")
    return tree


@pytest.fixture
def ninja(tmp_path: Path) -> str:
    return str(stand_in(tmp_path / "bin" / "ninja", NINJA))


def test_parse_test_takes_an_executable_and_a_filter() -> None:
    assert inventory.parse_test("differential_tests:Cfft2.*:Cmf*") == (
        "differential_tests",
        "Cfft2.*:Cmf*",
    )
    assert inventory.record_path(Path("o"), "gpu_tests:A/B.*") == Path(
        "o/tests/gpu_tests/A_B._.json"
    )


def test_run_tests_links_each_executable_and_records_what_each_test_ran(
    tree: Path,
    build: Path,
    gcov: str,
    ninja: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write(build / "libswan.a")
    out = tmp_path / "inventory"
    entries = ["differential_tests:Cfft2.*", "differential_tests:None.*"]
    inventory.run_tests(entries, tree, 2, 60, out, build, gcov, ninja)
    inventory.run_tests(["differential_tests:Slow.*"], tree, 1, 0.2, out, build, gcov, ninja)
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("differential_tests:Cfft2.*: status 0, ")
    assert printed[0].endswith(", 3 lines run")
    assert printed[1].startswith("differential_tests:None.*: status no test, ")
    assert printed[2].startswith("differential_tests:Slow.*: status timeout, ")
    target = (out / "tests" / "bin" / "differential_tests").resolve()
    library = (build / "libswan.a").resolve()
    assert (tree / "link.args").read_text() == f"a.o --coverage -o {target} {library} -lm\n"
    tests = out / "tests" / "differential_tests"
    assert (tests / "cwd.txt").read_text() == f"{tree / 'tests' / 'differential'}\n"
    record = json.loads((tests / "Cfft2._.json").read_text())
    assert record["test"] == "differential_tests:Cfft2.*"
    assert record["status"] == "0"
    assert record["counts"] == {"swancom1.ftn": [[10, 11, 2], [20, 20, 1]]}


def test_run_tests_needs_the_gcov_build(tmp_path: Path, build: Path) -> None:
    with pytest.raises(Failure, match="build the gcov variant"):
        inventory.run_tests(["differential_tests:A.*"], tmp_path, out=tmp_path / "o", build=build)


def test_link_tests_needs_a_link_of_the_executable_that_works(
    tree: Path, ninja: str, tmp_path: Path
) -> None:
    target = tmp_path / "out" / "x"
    with pytest.raises(Failure, match="ninja has no bin/other_tests"):
        inventory.link_tests(tree, "other_tests", tmp_path / "l.a", target, ninja)
    stand_in(tree / "link.sh", "#!/bin/sh\necho refused >&2\nexit 1\n")
    with pytest.raises(Failure, match="failed:\nrefused"):
        inventory.link_tests(tree, "differential_tests", tmp_path / "l.a", target, ninja)
    with pytest.raises(Failure, match="not a link of bin/x with libswan_ref.a"):
        inventory.relinked("g++ a.o -o bin/x -lm", "x", tmp_path / "l.a", target)


def test_tests_directory_needs_the_executables_tests(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="no tests of x_tests"):
        inventory.tests_directory(tmp_path, "x_tests")


def test_load_tests_makes_a_case_of_each_test_on_its_backend(tmp_path: Path) -> None:
    for entry, status in (
        ("differential_tests:Cfft2.*", "0"),
        ("gpu_tests:Kernel.*", "0"),
        ("differential_tests:Fail.*", "1"),
    ):
        record = {"test": entry, "status": status, "seconds": 1.0, "counts": {"a.ftn": [[1, 2, 3]]}}
        inventory.write_json(inventory.record_path(tmp_path, entry), record)
    named = ["gpu_tests:Kernel.*", "differential_tests:Cfft2.*", "differential_tests:Cfft2.*"]
    cpu, gpu = inventory.load_tests(tmp_path, named)
    assert (cpu.name, cpu.backend, cpu.counts) == (
        "test differential_tests:Cfft2.*",
        "cpu",
        {("a.ftn", 1): 3, ("a.ftn", 2): 3},
    )
    assert (gpu.name, gpu.backend) == ("test gpu_tests:Kernel.*", "gpu")
    assert (cpu.cpu, cpu.gpu, gpu.cpu, gpu.gpu) == (True, False, False, True)
    with pytest.raises(Failure, match="ended with status 1"):
        inventory.load_tests(tmp_path, ["differential_tests:Fail.*"])
    with pytest.raises(Failure, match="no record of differential_tests:Other"):
        inventory.load_tests(tmp_path, ["differential_tests:Other.*"])


# --- features ----------------------------------------------------------------

FEATURES = """\
# The inventory.

[aliases]
swan = "program"

[[feature]]
id = "setup"
command = "SETUP"
slice = "C"
routines = ["SETUPP"]
lines = ["swanpre1.ftn:2087-2116"]
note = "1-D and 2-D"

[[feature]]
id = "core"
command = "COMPUTE"
slice = "A"
cases = ["synthetic/outer"]
port = "ported"

[[feature]]
id = "unit-day"
command = "(time step unit) DAY"
slice = "D"
taken = ["ocpcre.ftn:1353>1355"]
tests = ["differential_tests:Inintv.*"]
"""


def test_load_features_reads_the_rows_aliases_and_header(tmp_path: Path) -> None:
    features = inventory.load_features(write(tmp_path / "features.toml", FEATURES))
    assert features.header == '# The inventory.\n\n[aliases]\nswan = "program"\n\n'
    assert features.aliases == {"SWAN": "program"}
    assert features.rows == [
        Row(
            "setup",
            "SETUP",
            "C",
            routines=("SETUPP",),
            lines=("swanpre1.ftn:2087-2116",),
            note="1-D and 2-D",
        ),
        Row("core", "COMPUTE", "A", cases=("synthetic/outer",), port="ported"),
        Row(
            "unit-day",
            "(time step unit) DAY",
            "D",
            taken=("ocpcre.ftn:1353>1355",),
            tests=("differential_tests:Inintv.*",),
        ),
    ]


def test_dump_features_writes_back_what_it_read(tmp_path: Path) -> None:
    path = write(tmp_path / "features.toml", FEATURES)
    features = inventory.load_features(path)
    assert inventory.dump_features(features) == FEATURES
    assert inventory.dump_features(Features("", {}, [Row('a "b"', "X", "B")])) == (
        '[[feature]]\nid = "a \\"b\\""\ncommand = "X"\nslice = "B"\n'
    )


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("[other]\n", "unknown tables other"),
        ('[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\nroutine = []\n', "unknown fields"),
        ('[[feature]]\nid = "a"\ncommand = "X"\n', r"lacks \['slice'\]"),
        (
            '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\nlines = ["x.ftn:5-4"]\n',
            "ends before",
        ),
        (
            '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\nlines = ["x.ftn"]\n',
            "FILE:FIRST-LAST",
        ),
        (
            '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\ntaken = ["x.ftn:5-6"]\n',
            "FILE:TEST>NEXT",
        ),
        (
            '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\ntests = ["Cfft2.*"]\n',
            "EXECUTABLE:FILTER",
        ),
        (
            '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\n'
            '[[feature]]\nid = "a"\ncommand = "Y"\nslice = "B"\n',
            "repeated ids a",
        ),
    ],
)
def test_load_features_rejects_a_mistake(tmp_path: Path, text: str, error: str) -> None:
    with pytest.raises(Failure, match=error):
        inventory.load_features(write(tmp_path / "features.toml", text))


def test_parse_span_takes_one_line_or_a_range() -> None:
    assert inventory.parse_span("swanpre1.ftn:12") == ("swanpre1.ftn", 12, 12)
    assert inventory.parse_span("swanpre1.ftn:12-20") == ("swanpre1.ftn", 12, 20)


def test_parse_taken_takes_a_test_and_its_failures_first_line() -> None:
    assert inventory.parse_taken("ocpcre.ftn:1357>1360") == (
        ("ocpcre.ftn", 1357),
        ("ocpcre.ftn", 1360),
    )


# --- evaluation --------------------------------------------------------------

COMPILED = {
    ("a.ftn", 1): "READ",
    ("a.ftn", 2): "READ",
    ("a.ftn", 3): "READ",
    ("a.ftn", 4): "READ",
    ("b.ftn", 1): "PHYS",
    ("b.ftn", 2): "PHYS",
    ("c.ftn", 1): "QCM",
    ("d.ftn", 1): "LOOSE",
    ("d.ftn", 2): "LOOSE",
}


def test_assign_gives_a_line_to_the_narrowest_range_or_else_its_routines_rows() -> None:
    rows = [
        Row("reader", "READ", "A", lines=("a.ftn:1-4",)),
        Row("option", "READ X", "B", lines=("a.ftn:2-3",)),
        Row("twin", "READ Y", "B", lines=("a.ftn:3-4",)),
        Row("physics", "PHYS", "B", routines=("phys",)),
        Row("also", "PHYS 2", "B", routines=("PHYS",), lines=("z.ftn:1-9",)),
    ]
    owned = inventory.assign(rows, COMPILED)
    assert owned == [
        {("a.ftn", 1)},
        {("a.ftn", 2), ("a.ftn", 3)},
        {("a.ftn", 3), ("a.ftn", 4)},
        {("b.ftn", 1), ("b.ftn", 2)},
        {("b.ftn", 1), ("b.ftn", 2)},
    ]


NM = """\
0000 T barracuda::swan::swread(barracuda::model::Modules&, int)
0000 T barracuda::swan::for_(barracuda::model::Modules&)
0000 W void barracuda::swan::strace<barracuda::model::Modules>(int&)
0000 t barracuda::swan::(anonymous namespace)::bounpt(int)
0000 T barracuda::swan::swboun(int)
0000 T barracuda::swan::cvmesh(int)
0000 T barracuda::swan::swanfindpoint(int)
0000 T barracuda::swan::detail::helper(int)
0000 T barracuda::fortran::nint(float)
"""


def test_port_of_reads_the_libraries_comments_and_stubs(tmp_path: Path) -> None:
    write(tmp_path / "tree" / "src" / "command" / "libbarracuda_command.a")
    nm = stand_in(tmp_path / "nm", f"#!/bin/sh\ncat <<'EOF'\n{NM}EOF\n")
    src = tmp_path / "src"
    # File-local helpers the compiler inlines away, over one or two lines, and
    # what defines nothing: a declaration, a call, a statement, a comment.
    write(
        src / "physics" / "swdncta.cpp",
        "namespace {\n"
        "// SANDN, a function internal to SWDNCTA.\n"
        "float sandn(float sig1,\n"
        "            float cosnm) {\n"
        "    return sig1;\n"
        "}\n"
        "[[nodiscard]] static int helper2(int x) noexcept {\n"
        "    return x;\n"
        "}\n"
        "}  // namespace\n"
        "void swinco(int k);\n"
        "void swdncta() {\n"
        "    const float ft = sandn(1.F, 2.F);\n"
        "    if (ft > 0.F) {\n"
        "    }\n"
        "    // swsnl1(x) {\n"
        "}\n",
    )
    # A caller still stopping at a stub for a routine the port has.
    write(src / "boundary" / "swboun.cpp", '    fortran::unported("CVMESH");\n')
    # Stubs that are a routine's body, in a file of its own and in its
    # caller's, and one for a branch.
    write(src / "command" / "pending.cpp", '    fortran::unported("SwanFindPoint");\n')
    write(
        src / "output" / "swoexa.cpp",
        'void swpart(int /*np*/) {\n    fortran::unported("SWPART");\n}\n'
        "void swoexa(int np) {\n    swpart(np);\n}\n",
    )
    write(src / "command" / "swread.cpp", '    fortran::unported("SWREAD: NGRID UNSTRUCTURED");\n')
    write(src / "command" / "x.txt", 'fortran::unported("FOR")')
    port = inventory.port_of(tmp_path / "tree", str(nm), src)
    assert port.defined == {
        "SWREAD",
        "FOR",
        "STRACE",
        "BOUNPT",
        "SWBOUN",
        "CVMESH",
        "SANDN",
        "HELPER2",
        "SWDNCTA",
        "SWOEXA",
    }
    assert port.unwired == {"CVMESH": {"SWBOUN"}}
    assert port.branches == {"SWREAD": {"NGRID UNSTRUCTURED"}}


def test_port_of_needs_the_ports_libraries(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="build it first"):
        inventory.port_of(tmp_path)
    write(tmp_path / "src" / "x.a")
    failing = stand_in(tmp_path / "nm", "#!/bin/sh\necho 'no symbols' >&2\nexit 1\n")
    with pytest.raises(Failure, match="no symbols"):
        inventory.port_of(tmp_path, str(failing), tmp_path)


def test_call_lines_finds_where_a_stubbed_caller_calls_the_routine(tmp_path: Path) -> None:
    port = inventory.Port({"CVMESH", "SWBOUN"}, {"CVMESH": {"SWBOUN"}})
    write(
        tmp_path / "swanpre2.ftn",
        "      SUBROUTINE SWBOUN\n"
        "!     calls CVMESH\n"
        "      X = 0   ! not CVMESH\n"
        "      CALL CVMESH (XP, YP,\n"
        "     &             XC)\n"
        "      IX = NINT(XC)\n"
        "      CALL CVMESH (XP, YP)\n",
    )
    compiled = {
        ("swanpre2.ftn", 1): "SWBOUN",
        ("swanpre2.ftn", 3): "SWBOUN",
        # -O2 gives the call's code to the statement after it.
        ("swanpre2.ftn", 6): "SWBOUN",
        ("swanpre2.ftn", 7): "OTHER",
        ("missing.ftn", 1): "SWBOUN",
    }
    assert inventory.call_lines(port, compiled, tmp_path) == {"CVMESH": {("swanpre2.ftn", 6)}}


@pytest.mark.parametrize(
    ("text", "file", "code"),
    [
        ("C     a comment", "x.ftn", ""),
        ("!     a comment", "x.ftn", ""),
        ("      X = 1 ! note", "x.ftn", "      X = 1 "),
        ("  ! a comment", "x.ftn90", "  "),
        ("Call x ! y", "x.ftn90", "Call x "),
    ],
)
def test_code_drops_comments(text: str, file: str, code: str) -> None:
    assert inventory.code(text, file) == code


def case(
    name: str, ran: set[tuple[str, int]], refused: str | None = None, corpus: bool = True
) -> Case:
    """A case that ran each line of ran once."""
    return Case(name, "0", dict.fromkeys(ran, 1), corpus, refused)


@pytest.fixture
def evaluated() -> inventory.Inventory:
    rows = [
        Row("reader", "READ", "A", routines=("READ",)),
        Row("physics", "PHYS", "B", routines=("PHYS",)),
        Row("qcm", "QCM", "B", routines=("QCM",)),
        Row("partly", "MIXED", "B", routines=("PHYS", "QCM")),
        Row("ring", "RING", "B", lines=("a.ftn:4",)),
        Row("never", "NEVER", "G", routines=("NOWHERE",), excluded="NetCDF"),
        Row("gone", "GONE", "G", lines=("a.ftn:3",), excluded="MPI"),
    ]
    features = Features("", {"PHYS": "physics"}, rows)
    cases = [
        case("synthetic/outer", {("a.ftn", 1), ("a.ftn", 2), ("d.ftn", 1)}),
        case("options/phys", {("a.ftn", 1), ("b.ftn", 1)}, refused="physics"),
        case("options/qcm", {("a.ftn", 1), ("c.ftn", 1)}),
        case("upstream/ring", {("a.ftn", 4)}, corpus=False),
    ]
    port = inventory.Port({"READ", "PHYSICS", "LOOSE"}, {})
    return inventory.evaluate(features, COMPILED, cases, port, {})


def test_evaluate_works_out_each_rows_fields(evaluated: inventory.Inventory) -> None:
    fields = [(row.id, row.cases, row.port, row.cpu, row.gpu) for row in evaluated.rows]
    assert fields == [
        (
            "reader",
            ("synthetic/outer", "options/phys", "options/qcm"),
            "ported",
            "parity",
            "parity",
        ),
        ("physics", ("options/phys",), "ported", "parity", "refused: physics"),
        ("qcm", ("options/qcm",), "not ported", "skipped", "skipped"),
        (
            "partly",
            ("options/phys", "options/qcm"),
            "partly (1 of 2 routines)",
            "parity",
            "refused: physics",
        ),
        ("ring", ("upstream/ring",), "ported", "outside corpus", "outside corpus"),
        ("never", (), "no code", "no case", "no case"),
        ("gone", (), "ported", "no case", "no case"),
    ]
    assert evaluated.unported[3] == ["QCM"]
    assert [c.missing for c in evaluated.cases] == [(), (), ("QCM",), ()]


def test_evaluate_stops_a_case_at_a_stubbed_call() -> None:
    rows = [
        Row("reader", "READ", "A", routines=("READ",)),
        Row("loose", "LOOSE", "E", routines=("LOOSE",)),
    ]
    port = inventory.Port({"READ", "LOOSE"}, {"LOOSE": {"READ"}})
    cases = [
        case("options/a", {("a.ftn", 1), ("d.ftn", 1)}),
        case("options/b", {("a.ftn", 2), ("d.ftn", 1)}),
    ]
    calls = {"LOOSE": {("a.ftn", 1)}}
    found = inventory.evaluate(Features("", {}, rows), COMPILED, cases, port, calls)
    assert [c.missing for c in found.cases] == [("LOOSE",), ()]
    assert [(row.port, row.cpu) for row in found.rows] == [
        ("ported", "parity"),
        ("not ported", "parity"),
    ]
    assert found.unported == [[], ["LOOSE"]]


def test_evaluate_stops_a_commands_rows_at_a_stub_for_its_branch() -> None:
    compiled = {("p.ftn", line): "SWREPS" for line in (1, 2, 3)}
    rows = [
        Row("ngrid", "NGRID", "A", lines=("p.ftn:1",)),
        Row("ngrid-unstructured", "NGRID UNSTRUCTURED", "F", lines=("p.ftn:2",)),
        Row("ngrid-easymesh", "NGRID UNSTRUCTURED EASYMESH", "F", lines=("p.ftn:3",)),
    ]
    stubs = {"SWREPS": {"NGRID UNSTRUCTURED", "NESTOUT UNSTRUCTURED"}}
    port = inventory.Port({"SWREPS"}, {}, stubs)
    cases = [
        case("synthetic/nest", {("p.ftn", 1)}),
        case("unstructured/nest", {("p.ftn", 1), ("p.ftn", 2), ("p.ftn", 3)}),
    ]
    found = inventory.evaluate(Features("", {}, rows), compiled, cases, port, {})
    stub = "SWREPS: NGRID UNSTRUCTURED"
    assert [c.missing for c in found.cases] == [(), (stub,)]
    assert [(row.port, row.cpu) for row in found.rows] == [
        ("ported", "parity"),
        ("not ported", "skipped"),
        ("not ported", "skipped"),
    ]
    assert found.unported == [[], [stub], [stub]]
    text = inventory.report(found)
    assert f"      port not ported: not {stub}; cpu skipped; gpu skipped" in text
    assert f"  unstructured/nest: status 0, 3 lines run, skipped: reaches {stub}" in text
    assert (
        "Stubs for a branch whose command no row has: 1\n  SWREPS: NESTOUT UNSTRUCTURED\n" in text
    )


def test_evaluate_takes_a_test_whose_line_runs_more_often_than_its_failures() -> None:
    tests = (1353, 1355, 1357, 1360)
    compiled = {("o.ftn", line): "ININTV" for line in tests}
    rows = [
        Row("day", "DAY", "D", taken=("o.ftn:1353>1355",)),
        Row("hr", "HR", "D", taken=("o.ftn:1355>1357",)),
        Row("min", "MIN", "D", taken=("o.ftn:1357>1360",)),
        Row("nowhere", "X", "D", taken=("x.ftn:1>2",)),
    ]

    def counted(name: str, counts: tuple[int, ...]) -> Case:
        ran = {("o.ftn", line): count for line, count in zip(tests, counts, strict=True) if count}
        return Case(name, "0", ran, True, None)

    # A day and then an hour; and seconds three times, reached when MIN fails.
    cases = [counted("nonstationary/day-hr", (2, 1, 0, 0)), counted("nonstationary/sec", (3,) * 4)]
    port = inventory.Port({"ININTV"}, {})
    found = inventory.evaluate(Features("", {}, rows), compiled, cases, port, {})
    assert [(row.id, row.cases, row.port, row.cpu) for row in found.rows] == [
        ("day", ("nonstationary/day-hr",), "ported", "parity"),
        ("hr", ("nonstationary/day-hr",), "ported", "parity"),
        ("min", (), "ported", "no case"),
        ("nowhere", (), "no code", "no case"),
    ]
    text = inventory.report(found)
    assert "  day [D] DAY: 0 of 0 lines run, 1 of 1 tests taken" in text
    assert "  min [D] MIN: 0 of 0 lines run, 0 of 1 tests taken" in text


def test_evaluate_counts_a_test_on_the_backend_it_tests() -> None:
    rows = [
        Row("fft", "FFT", "B", routines=("PHYS",)),
        Row("device", "QCM", "B", routines=("QCM",)),
        Row("refused", "READ", "A", lines=("a.ftn:2",)),
    ]
    cpu_ran = [("b.ftn", 1), ("a.ftn", 2)]
    cases = [
        case("options/read", {("a.ftn", 2)}, refused="read"),
        Case(
            "test differential_tests:P.*", "0", dict.fromkeys(cpu_ran, 1), True, None, backend="cpu"
        ),
        Case("test gpu_tests:Q.*", "0", {("c.ftn", 1): 1}, True, None, backend="gpu"),
    ]
    port = inventory.Port({"PHYSICS", "QCM", "READ"}, {})
    found = inventory.evaluate(Features("", {"PHYS": "physics"}, rows), COMPILED, cases, port, {})
    assert [(row.id, row.cpu, row.gpu) for row in found.rows] == [
        ("fft", "parity", "CPU tests only"),
        ("device", "device tests only", "parity"),
        ("refused", "parity", "refused: read"),
    ]
    text = inventory.report(found)
    assert "  test differential_tests:P.*: status 0, 2 lines run, a CPU test" in text
    assert "  test gpu_tests:Q.*: status 0, 1 lines run, a GPU test" in text
    assert text.endswith(
        "Totals: 9 lines compiled outside excluded rows; 3 run, 2 at parity on the CPU, 1 on the GPU"
    )


def test_report_lists_rows_cases_loose_routines_and_totals(
    evaluated: inventory.Inventory,
) -> None:
    text = inventory.report(evaluated)
    assert "  reader [A] READ: 2 of 2 lines run" in text
    assert "      port partly (1 of 2 routines): not QCM; cpu parity; gpu refused: physics" in text
    assert "      cases: options/phys, options/qcm" in text
    assert "  never [G] NEVER: 0 of 0 lines run, excluded: NetCDF" in text
    assert "  options/phys: status 0, 2 lines run, cpu parity, gpu refused: physics" in text
    assert "  options/qcm: status 0, 2 lines run, skipped: reaches QCM" in text
    assert "  synthetic/outer: status 0, 3 lines run, cpu and gpu parity" in text
    assert "  upstream/ring: status 0, 1 lines run, outside the corpus" in text
    assert (
        "Routines with lines in no row: 1, lines run of compiled\n  LOOSE (d.ftn): 1 of 2" in text
    )
    assert text.endswith(
        "Totals: 8 lines compiled outside excluded rows; 6 run, 4 at parity on the CPU, "
        "3 on the GPU"
    )


def test_report_of_one_slice_with_few_loose_routines(evaluated: inventory.Inventory) -> None:
    text = inventory.report(evaluated, "G", unmapped=0)
    assert "reader" not in text
    assert "  gone [G] GONE: 0 of 1 lines run, excluded: MPI" in text
    assert "  and 1 more" in text


# --- loading and the command line ----------------------------------------------


def test_inventory_loads_what_run_recorded(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    inventory.write_json(out / "compiled.json", {"a.ftn": {"READ": [[1, 2]]}})
    for name, ran in (
        ("options/setup", [[1, 1, 3], [2, 2, 1]]),
        ("options/gone", [[1, 1, 1]]),
        ("upstream/ring", []),
    ):
        record = {"case": name, "status": "0", "seconds": 1.0, "counts": {"a.ftn": ran}}
        inventory.write_json(out / "lines" / f"{name}.json", record)
    write(tmp_path / "tree" / "src" / "libx.a")
    write(tmp_path / "tree" / "CMakeCache.txt", f"BARRACUDA_SWAN_SOURCE_DIR:PATH={tmp_path}\n")
    nm = stand_in(tmp_path / "nm", "#!/bin/sh\necho 'T barracuda::swan::read(int)'\n")
    features = write(
        tmp_path / "features.toml",
        '[[feature]]\nid = "r"\ncommand = "R"\nslice = "A"\nroutines = ["READ"]\n',
    )
    monkeypatch.setattr(inventory, "SRC", tmp_path / "src")
    loaded, found = inventory.inventory(features, out, tmp_path / "tree", corpus, str(nm))
    assert [c.name for c in found.cases] == ["options/setup", "upstream/ring"]
    assert found.cases[0].counts == {("a.ftn", 1): 3, ("a.ftn", 2): 1}
    assert found.cases[0].refusal == "wave-induced set-up"
    assert not found.cases[1].in_corpus
    assert found.rows[0].gpu == "refused: wave-induced set-up"
    assert loaded.rows[0].gpu == ""


def test_inventory_loads_the_tests_that_rows_name(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    inventory.write_json(out / "compiled.json", {"a.ftn": {"READ": [[1, 2]]}})
    entry = "differential_tests:Read.*"
    record = {"test": entry, "status": "0", "seconds": 1.0, "counts": {"a.ftn": [[2, 2, 1]]}}
    inventory.write_json(inventory.record_path(out, entry), record)
    write(tmp_path / "tree" / "src" / "libx.a")
    write(tmp_path / "tree" / "CMakeCache.txt", f"BARRACUDA_SWAN_SOURCE_DIR:PATH={tmp_path}\n")
    nm = stand_in(tmp_path / "nm", "#!/bin/sh\necho 'T barracuda::swan::read(int)'\n")
    features = write(
        tmp_path / "features.toml",
        '[[feature]]\nid = "r"\ncommand = "R"\nslice = "A"\nroutines = ["READ"]\n'
        f'tests = ["{entry}"]\n',
    )
    monkeypatch.setattr(inventory, "SRC", tmp_path / "src")
    _, found = inventory.inventory(features, out, tmp_path / "tree", corpus, str(nm))
    assert [c.name for c in found.cases] == [f"test {entry}"]
    row = found.rows[0]
    assert (row.cases, row.cpu, row.gpu) == ((f"test {entry}",), "parity", "CPU tests only")


def test_load_compiled_needs_a_run(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="run the cases first"):
        inventory.load_compiled(tmp_path / "compiled.json")


def test_main_runs_each_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[object, ...]] = []

    def recorder(command: str, result: object = None) -> Callable[..., object]:
        def record(*args: object) -> object:
            calls.append((command, *args))
            return result

        return record

    row = Row("r", "R", "A")
    found = inventory.Inventory([replace_port(row)], [set()], {}, [], [[]])
    features = write(tmp_path / "features.toml", "# head\n")
    monkeypatch.setattr(inventory, "run", recorder("run"))
    monkeypatch.setattr(inventory, "corpus_cases", lambda: ["synthetic/outer"])
    monkeypatch.setattr(
        inventory, "inventory", recorder("inventory", (Features("# head\n", {}, [row]), found))
    )
    assert inventory.main(["run", "--jobs", "2"]) == 0
    assert inventory.main(["run", "options/setup", "--testcases", "t", "--timeout", "9"]) == 0
    assert inventory.main(["report", "--features", str(features), "--slice", "A"]) == 0
    assert "  r [A] R: 0 of 0 lines run" in capsys.readouterr().out
    assert inventory.main(["update", "--features", str(features), "--tree", "t"]) == 0
    assert features.read_text() == (
        '# head\n\n[[feature]]\nid = "r"\ncommand = "R"\nslice = "A"\nport = "ported"\n'
    )
    assert calls == [
        ("run", ["synthetic/outer"], None, 2, 4 * 3600),
        ("run", ["options/setup"], Path("t"), 1, 9.0),
        ("inventory", features, inventory.OUT, inventory.TREE),
        ("inventory", features, inventory.OUT, Path("t")),
    ]


def test_main_runs_the_tests_named_or_else_every_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(inventory, "run_tests", lambda *args: calls.append(args))
    features = write(
        tmp_path / "features.toml",
        '[[feature]]\nid = "a"\ncommand = "X"\nslice = "B"\ntests = ["t:B.*", "t:A.*"]\n'
        '[[feature]]\nid = "b"\ncommand = "Y"\nslice = "B"\ntests = ["t:A.*"]\n',
    )
    assert inventory.main(["run-tests", "--features", str(features), "--jobs", "3"]) == 0
    assert inventory.main(["run-tests", "x:Y.*", "--tree", "t", "--timeout", "5"]) == 0
    assert calls == [
        (["t:A.*", "t:B.*"], inventory.TREE, 3, 3600.0),
        (["x:Y.*"], Path("t"), 1, 5.0),
    ]


def replace_port(row: Row) -> Row:
    return Row(row.id, row.command, row.slice, port="ported")


def test_main_reports_a_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert inventory.main(["report", "--features", str(tmp_path / "none.toml")]) == 2
    assert capsys.readouterr().err == f"inventory: no {tmp_path / 'none.toml'}\n"
