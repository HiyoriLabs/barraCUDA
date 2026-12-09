# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/swan_variant.py, which builds and runs variants of the reference SWAN.

The parity experiments compare a variant's runs with the reference's byte
for byte. A variant built with other options than the reference's, compiled out
of module order, staged from the wrong inputs, or a comparison that misses a
file would report a difference that is not there, or hide one that is. The
tests use small stand-ins for the build tree, SWAN's Makefile, the compilers
and the test-case archives, so they need neither SWAN nor gfortran.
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

import swan_variant  # noqa: E402
from swan_variant import Failure, Variant  # noqa: E402

MAKEFILE = """\
include macros.inc

SWAN_OBJS = \\
swmod1.$(EXTO) \\
m_constants.$(EXTO) \\
$(PART_OBJS) \\
swancom1.$(EXTO)

SWAN_LIB = libswan.so
"""

GFORTRAN = "/usr/bin/gfortran"
OPTIONS = ["-g", "-O2", "-ffp-contract=off", "-fno-fast-math", "-nocpp"]

# Writes ARGV to ran.txt, one run a line, and exits 3, so a test sees what ran.
STAND_IN = """\
#!/bin/sh
echo "$@" >> ran.txt
echo out
echo err >&2
exit 3
"""


def entry(directory: Path, source: Path, *extra: str) -> dict[str, object]:
    command = [GFORTRAN, *OPTIONS[:1], "-Jswan-modules", *OPTIONS[1:], *extra]
    command += ["-c", str(source), "-o", f"CMakeFiles/swan_ref.dir/swan/{source.name}.o"]
    return {"directory": str(directory), "command": " ".join(command), "file": str(source)}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A debug build tree with four switched sources and their compile commands."""
    tree = tmp_path / "tree"
    swan = tree / "swan"
    swan.mkdir(parents=True)
    sources = {
        "swmod1.f": "      MODULE OCPCOMM1\n      END MODULE OCPCOMM1\n",
        "m_constants.f90": "module m_constants  ! constants\nend module m_constants\n",
        "swancom1.f": "      SUBROUTINE SWCOMP\n      USE OCPCOMM1\n      DO 400 JDUM = 1, 2\n",
        "swanprog.f": "      PROGRAM SWAN\n      END\n",
    }
    for name, text in sources.items():
        (swan / name).write_text(text)
    entries = [entry(tree, swan / name) for name in sorted(sources) if not name.endswith(".f90")]
    entries.append(entry(tree, swan / "m_constants.f90", "-ffree-line-length-none"))
    entries.append({"directory": str(tree), "command": "g++ -c x.cpp", "file": str(tree / "x.cpp")})
    (tree / "compile_commands.json").write_text(json.dumps(entries))
    source_dir = tmp_path / "swan4151"
    source_dir.mkdir()
    (source_dir / "Makefile").write_text(MAKEFILE)
    (tree / "CMakeCache.txt").write_text(
        f"X:BOOL=ON\nBARRACUDA_SWAN_SOURCE_DIR:PATH={source_dir}\n"
    )
    return tree


def compiled(argvs: list[list[str]]) -> list[str]:
    return [Path(argv[argv.index("-c") + 1]).name for argv in argvs]


# --- build -------------------------------------------------------------------


def test_makefile_order_lists_swan_objs_in_order() -> None:
    assert swan_variant.makefile_order(MAKEFILE) == ["swmod1", "m_constants", "swancom1"]


def test_a_makefile_without_swan_objs_fails() -> None:
    with pytest.raises(Failure, match="SWAN_OBJS"):
        swan_variant.makefile_order("all:\n")


def test_sources_follow_the_makefile_with_the_program_last() -> None:
    sources = ["swanprog.f", "swancom1.f", "m_constants.f90", "swmod1.f"]
    order = ["swmod1", "m_constants", "swancom1"]
    assert swan_variant.ordered_sources(sources, order) == [
        "swmod1.f",
        "m_constants.f90",
        "swancom1.f",
        "swanprog.f",
    ]


def test_a_source_the_makefile_leaves_out_fails() -> None:
    with pytest.raises(Failure, match="agioncmd.f90"):
        swan_variant.ordered_sources(["swmod1.f", "agioncmd.f90"], ["swmod1"])


def test_compile_commands_keeps_the_switched_sources(tree: Path) -> None:
    entries = json.loads((tree / "compile_commands.json").read_text())
    entries.append({"file": str(tree / "swan" / "extra.f"), "arguments": [GFORTRAN, "-c", "e"]})
    commands = swan_variant.compile_commands(entries, tree / "swan")
    assert sorted(commands) == [
        "extra.f",
        "m_constants.f90",
        "swancom1.f",
        "swanprog.f",
        "swmod1.f",
    ]
    assert commands["extra.f"] == [GFORTRAN, "-c", "e"]
    assert commands["m_constants.f90"][-5:] == [
        "-ffree-line-length-none",
        "-c",
        str(tree / "swan" / "m_constants.f90"),
        "-o",
        "CMakeFiles/swan_ref.dir/swan/m_constants.f90.o",
    ]


def test_rewrite_keeps_the_reference_options_and_adds_the_flags() -> None:
    argv = [GFORTRAN, "-g", "-Jswan-modules", "-O2", "-ffree-line-length-none"]
    argv += ["-c", "/t/swan/a.f90", "-o", "CMakeFiles/a.f90.o"]
    source, obj, modules = Path("/v/swan/a.f90"), Path("/v/obj/a.f90.o"), Path("/v/modules")
    assert swan_variant.rewrite(argv, source, obj, modules, ["-O0", "-fopenmp"]) == [
        GFORTRAN,
        "-g",
        "-J/v/modules",
        "-O2",
        "-ffree-line-length-none",
        "-O0",
        "-fopenmp",
        "-c",
        "/v/swan/a.f90",
        "-o",
        "/v/obj/a.f90.o",
    ]


def test_rewrite_rejects_an_option_value_it_cannot_place() -> None:
    with pytest.raises(Failure, match="unexpected operand 'include'"):
        swan_variant.rewrite([GFORTRAN, "-I", "include"], Path("a"), Path("b"), Path("c"), [])


@pytest.mark.parametrize(
    ("text", "defines"),
    [
        ("      MODULE SWCOMM1\n", True),
        ("module m_constants  ! the constants\n", True),
        ("      MODULE PROCEDURE SWAN_ADD\n", False),
        ("      END MODULE SWCOMM1\n", False),
        ("      USE SWCOMM1\n", False),
        ("!     MODULE SWCOMM1\n", False),
    ],
)
def test_defines_module(text: str, defines: bool) -> None:
    assert swan_variant.defines_module(text) is defines


def test_plan_compiles_the_modules_in_order_then_the_rest(tree: Path, tmp_path: Path) -> None:
    entries = json.loads((tree / "compile_commands.json").read_text())
    commands = swan_variant.compile_commands(entries, tree / "swan")
    texts = {name: (tree / "swan" / name).read_text() for name in commands}
    variant = Variant(flags=("-fopenmp",), link_flags=("-fopenmp",))
    out = tmp_path / "out"
    plan = swan_variant.plan_build(
        variant, out, commands, ["swmod1", "m_constants", "swancom1"], texts, tree
    )
    clock = str(out / "pinned_clock.o")
    assert plan.first[0] == [
        "gcc",
        "-O2",
        "-c",
        str(swan_variant.DATA / "pinned_clock.c"),
        "-o",
        clock,
    ]
    assert compiled(plan.first[1:]) == ["swmod1.f", "m_constants.f90"]
    assert compiled(plan.rest) == ["swancom1.f", "swanprog.f"]
    assert all(argv[-5] == "-fopenmp" for argv in plan.first[1:] + plan.rest)
    assert all(f"-J{out / 'modules'}" in argv for argv in plan.first[1:] + plan.rest)
    objects = [
        str(out / "obj" / f"{name}.o") for name in ("swmod1.f", "m_constants.f90", "swancom1.f")
    ]
    library = str(out / "libswan.a")
    assert plan.last == [
        ["ar", "qc", library, *objects],
        ["ranlib", library],
        [
            GFORTRAN,
            "-g",
            "-fopenmp",
            str(out / "obj" / "swanprog.f.o"),
            "-o",
            str(out / "swan.exe"),
            library,
            str(tree / "src" / "mathlib" / "libbarracuda_libm.a"),
            str(tree / "src" / "mathlib" / "libbarracuda_mathlib.a"),
            clock,
            swan_variant.WRAP_CLOCK,
        ],
    ]


def test_plan_without_modules_compiles_everything_in_any_order(tmp_path: Path) -> None:
    commands = {name: [GFORTRAN, "-c", name, "-o", "x"] for name in ("a.f", "swanprog.f")}
    plan = swan_variant.plan_build(
        Variant(), tmp_path, commands, ["a"], {"a.f": "", "swanprog.f": ""}, tmp_path
    )
    assert compiled(plan.rest) == ["a.f", "swanprog.f"]
    assert len(plan.first) == 1


@pytest.mark.parametrize("name", ["reference", "glibc"])
def test_plan_for_the_reference_relinks_its_library(tree: Path, tmp_path: Path, name: str) -> None:
    out = tmp_path / "out"
    plan = swan_variant.plan_build(
        swan_variant.VARIANTS[name], out, {"a.f": [GFORTRAN]}, ["a"], {}, tree
    )
    program = tree / "CMakeFiles" / "swan-ref.dir" / "swan" / "swanprog.f.o"
    # The glibc variant leaves the shim out, so libm serves SWAN's math calls.
    shim = [
        str(tree / "src" / "mathlib" / f"libbarracuda_{library}.a")
        for library in ("libm", "mathlib")
    ]
    assert plan.rest == []
    assert plan.last == [
        [
            GFORTRAN,
            "-g",
            str(program),
            "-o",
            str(out / "swan.exe"),
            str(tree / "libswan_ref.a"),
            *(shim if name == "reference" else []),
            str(out / "pinned_clock.o"),
            swan_variant.WRAP_CLOCK,
        ]
    ]


@pytest.fixture
def patched(tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A variant named "patched", whose patch changes swancom1.f's loop."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "loop.patch").write_text(
        "--- a/swancom1.f\n+++ b/swancom1.f\n@@ -3 +3 @@\n"
        "-      DO 400 JDUM = 1, 2\n+      DO 400 IADIAG = 0, 2\n"
    )
    monkeypatch.setattr(swan_variant, "DATA", data)
    variant = Variant(patches=("loop.patch",), flags=("-O0",))
    monkeypatch.setitem(swan_variant.VARIANTS, "patched", variant)
    return data


def test_build_patches_a_copy_and_runs_the_plan(
    tree: Path, tmp_path: Path, patched: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[tuple[list[str], Path | None]] = []
    real_call = swan_variant.call

    def record(argv: list[str], cwd: Path | None = None) -> None:
        if argv[0] == "patch":
            real_call(argv, cwd)
        else:
            ran.append((list(argv), cwd))

    monkeypatch.setattr(swan_variant, "call", record)
    out_root = tmp_path / "feasibility"
    (out_root / "patched").mkdir(parents=True)
    (out_root / "patched" / "stale.o").write_text("")
    exe = swan_variant.build("patched", 2, False, tree, out_root)
    out = out_root / "patched"
    assert exe == out / "swan.exe"
    assert not (out / "stale.o").exists()
    assert "IADIAG" in (out / "swan" / "swancom1.f").read_text()
    assert "JDUM" in (tree / "swan" / "swancom1.f").read_text()
    assert all(cwd == out for _, cwd in ran)
    argvs = [argv for argv, _ in ran]
    assert compiled(argvs[1:3]) == ["swmod1.f", "m_constants.f90"]
    assert sorted(compiled(argvs[3:5])) == ["swancom1.f", "swanprog.f"]
    assert all("-O0" in argv for argv in argvs[1:5])
    assert [argv[0] for argv in argvs[5:]] == ["ar", "ranlib", GFORTRAN]


def test_build_dry_run_prints_the_commands_and_changes_nothing(
    tree: Path, tmp_path: Path, patched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_root = tmp_path / "feasibility"
    swan_variant.build("patched", 1, True, tree, out_root)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 1 + 4 + 3
    assert printed[1].startswith(f"{GFORTRAN} -g -J{out_root / 'patched' / 'modules'} -O2")
    assert not out_root.exists()


def test_a_failing_command_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="no-such-file"):
        swan_variant.call(["ls", str(tmp_path / "no-such-file")])


def test_build_needs_the_switched_sources_compile_commands(tree: Path, tmp_path: Path) -> None:
    (tree / "compile_commands.json").write_text("[]")
    with pytest.raises(Failure, match="build swan-ref first"):
        swan_variant.build("rebuilt", 1, True, tree, tmp_path)


def test_build_needs_a_tree_with_the_reference(tree: Path, tmp_path: Path) -> None:
    (tree / "CMakeCache.txt").write_text("BARRACUDA_SWAN_SOURCE_DIR:PATH=\n")
    with pytest.raises(Failure, match="not configured with the reference SWAN"):
        swan_variant.build("rebuilt", 1, True, tree, tmp_path)


# --- MPI ---------------------------------------------------------------------


def test_switch_commands_switch_every_source_then_split_the_program(tmp_path: Path) -> None:
    source_dir = tmp_path / "swan4151"
    source_dir.mkdir()
    for name in ("swanmain.ftn", "Makefile", "SwanGriddata.ftn90", "switch.pl", "swmod1.ftn"):
        (source_dir / name).write_text("")
    out = tmp_path / "out" / "swan"
    assert swan_variant.switch_commands(source_dir, out, ["-jac", "-mpi"]) == [
        (
            ["perl", "switch.pl", "-unix", "-jac", "-mpi", "-outdir", str(out)]
            + ["SwanGriddata.ftn90", "swanmain.ftn", "swmod1.ftn"],
            source_dir,
        ),
        (
            [
                "cmake",
                f"-DSWANMAIN={out / 'swanmain.f'}",
                f"-DSWANPROG={out / 'swanprog.f'}",
                "-P",
                str(REPO / "cmake" / "SplitSwanProgram.cmake"),
            ],
            out,
        ),
    ]


def test_plan_puts_the_mpi_options_after_the_variant_flags_and_its_libraries_last(
    tree: Path, tmp_path: Path
) -> None:
    entries = json.loads((tree / "compile_commands.json").read_text())
    commands = swan_variant.compile_commands(entries, tree / "swan")
    texts = {name: (tree / "swan" / name).read_text() for name in commands}
    out = tmp_path / "out"
    plan = swan_variant.plan_build(
        swan_variant.VARIANTS["mpi-openmp"],
        out,
        commands,
        ["swmod1", "m_constants", "swancom1"],
        texts,
        tree,
        (["-I/mpi/mod"], ["-L/mpi/lib", "-lmpi_mpifh", "-lm"]),
    )
    assert all(argv[-6:-4] == ["-fopenmp", "-I/mpi/mod"] for argv in plan.first[1:] + plan.rest)
    link = plan.last[-1]
    assert link[2] == "-fopenmp"
    # After the libraries they serve: the linker drops a library listed ahead
    # of the objects that need it. The shim still comes ahead of libm.
    assert link[-6:] == [
        str(tree / "src" / "mathlib" / "libbarracuda_mathlib.a"),
        str(out / "pinned_clock.o"),
        "-L/mpi/lib",
        "-lmpi_mpifh",
        "-lm",
        swan_variant.WRAP_CLOCK,
    ]


def test_build_switches_an_mpi_variant_afresh_and_compiles_with_mpifort_options(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_dir = tmp_path / "swan4151"
    (source_dir / "swanmain.ftn").write_text("")
    ran: list[tuple[list[str], Path | None]] = []

    def record(argv: list[str], cwd: Path | None = None) -> None:
        ran.append((list(argv), cwd))
        if argv[0] == "perl":
            # switch.pl turns the !MPI lines on in every source it writes.
            out = Path(argv[argv.index("-outdir") + 1])
            for name in ("swmod1.f", "m_constants.f90", "swancom1.f", "swanprog.f"):
                text = (tree / "swan" / name).read_text()
                (out / name).write_text(text + "      CALL SWEXCHG\n")

    monkeypatch.setattr(swan_variant, "call", record)
    monkeypatch.setattr(swan_variant, "mpi_options", lambda: (["-I/mpi"], ["-lmpi"]))
    out_root = tmp_path / "feasibility"
    swan_variant.build("mpi-jac", 2, False, tree, out_root)
    out = out_root / "mpi-jac"
    assert ran[0] == (
        [
            "perl",
            "switch.pl",
            "-unix",
            "-jac",
            "-mpi",
            "-outdir",
            str(out / "swan"),
            "swanmain.ftn",
        ],
        source_dir,
    )
    assert ran[1][0][0] == "cmake"
    assert "SWEXCHG" in (out / "swan" / "swancom1.f").read_text()
    argvs = [argv for argv, _ in ran[2:]]
    assert all(argv[-5] == "-I/mpi" for argv in argvs[1:5])
    assert argvs[-1][-2:] == ["-lmpi", swan_variant.WRAP_CLOCK]


def test_build_dry_run_of_an_mpi_variant_prints_the_switching_too(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(swan_variant, "mpi_options", lambda: (["-I/mpi"], ["-lmpi"]))
    swan_variant.build("mpi", 1, True, tree, tmp_path / "feasibility")
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith(f"cd {tmp_path / 'swan4151'} && perl switch.pl -unix -mpi ")
    assert printed[1].startswith("cd ") and " && cmake " in printed[1]
    assert len(printed) == 2 + 1 + 4 + 3
    assert printed[-1].endswith(f"-lmpi {swan_variant.WRAP_CLOCK}")


def test_mpi_options_come_from_mpifort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(
        tmp_path / "bin" / "mpifort",
        '#!/bin/sh\n[ "$1" = --showme:compile ] && echo "-I/a b" && exit 0\necho "-L/c -lmpi"\n',
    )
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert swan_variant.mpi_options() == (["-I/a", "b"], ["-L/c", "-lmpi"])


def test_mpi_options_name_the_image_without_mpifort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(Failure, match="build in barracuda-mpi"):
        swan_variant.mpi_options()
    stand_in(tmp_path / "mpifort", "#!/bin/sh\necho broken >&2\nexit 1\n")
    with pytest.raises(Failure, match="mpifort --showme:compile failed:\nbroken"):
        swan_variant.mpi_options()


# --- run ---------------------------------------------------------------------


def archive(testcases: Path, name: str, files: dict[str, bytes]) -> str:
    testcases.mkdir(exist_ok=True)
    path = testcases / f"{name}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for member, data in files.items():
            info = tarfile.TarInfo(f"{name}/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def refrac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    testcases = tmp_path / "testcases"
    files = {"a11refr.swn": b"PROJ 'a11refr'\n", "a11refr.bot": b"1.\n", "a11refr.loc": b"0. 0.\n"}
    files["a11ref01.tab"] = b"stale output\n"
    digest = archive(testcases, "refrac", files)
    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "refrac", digest)
    return testcases


def test_stage_extracts_an_upstream_case_with_its_command_file_as_input(
    tmp_path: Path, refrac: Path
) -> None:
    directory = tmp_path / "run"
    (directory / "old").mkdir(parents=True)
    swan_variant.stage("a11refr", directory, refrac, tmp_path / "nest")
    assert sorted(path.name for path in directory.iterdir()) == [
        "INPUT",
        "a11refr.bot",
        "a11refr.loc",
    ]
    assert (directory / "INPUT").read_bytes() == b"PROJ 'a11refr'\n"


def test_stage_refuses_an_archive_with_another_checksum(
    tmp_path: Path, refrac: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "refrac", "0" * 64)
    with pytest.raises(Failure, match="does not match its recorded SHA-256"):
        swan_variant.stage("a11refr", tmp_path / "run", refrac, tmp_path)


def test_stage_reports_a_missing_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    testcases = tmp_path / "testcases"
    digest = archive(testcases, "refrac", {"a11refr.swn": b"PROJ\n"})
    monkeypatch.setitem(swan_variant.ARCHIVE_SHA256, "refrac", digest)
    with pytest.raises(Failure, match="no file refrac/a11refr.bot"):
        swan_variant.stage("a11refr", tmp_path / "run", testcases, tmp_path)


def test_stage_needs_the_archives_for_an_upstream_case(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="give --testcases"):
        swan_variant.stage("a21sho01", tmp_path / "run", None, tmp_path)


def test_every_upstream_case_comes_from_a_pinned_archive() -> None:
    sources = json.loads((REPO / "third_party" / "sources.json").read_text("utf-8"))
    archives = {f"{archive}.tar.gz" for archive, _ in swan_variant.UPSTREAM.values()}
    assert archives <= sources["testcases"]["sha256"].keys()


def test_stage_copies_a_synthetic_case(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    swan_variant.stage("transect", directory, None, tmp_path)
    expected = sorted(path.name for path in (swan_variant.SYNTHETIC_DIR / "transect").iterdir())
    assert sorted(path.name for path in directory.iterdir()) == expected


def test_stage_copies_an_unstructured_case(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    swan_variant.stage("current", directory, None, tmp_path)
    expected = sorted(path.name for path in (swan_variant.UNSTRUCTURED_DIR / "current").iterdir())
    assert sorted(path.name for path in directory.iterdir()) == expected
    assert "mesh.cur" in expected


def test_every_patch_of_a_variant_is_in_the_data_directory() -> None:
    patches = {patch for variant in swan_variant.VARIANTS.values() for patch in variant.patches}
    assert {patch for patch in patches if not (swan_variant.DATA / patch).is_file()} == set()


def test_stage_gives_inner_the_reference_nest_file(tmp_path: Path) -> None:
    nest = tmp_path / "reference" / "outer"
    with pytest.raises(Failure, match="run the reference on outer first"):
        swan_variant.stage("inner", tmp_path / "run", None, nest)
    nest.mkdir(parents=True)
    (nest / "inner.nst").write_text("nest\n")
    swan_variant.stage("inner", tmp_path / "run", None, nest)
    assert (tmp_path / "run" / "inner.nst").read_text() == "nest\n"
    assert (tmp_path / "run" / "INPUT").is_file()


def stand_in(path: Path, text: str = STAND_IN) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_run_case_records_the_streams_and_status(tmp_path: Path) -> None:
    exe = stand_in(tmp_path / "swan.exe")
    directory = tmp_path / "run"
    directory.mkdir()
    status = swan_variant.run_case(exe, directory, {}, [], 60)
    assert status == "3"
    assert (directory / ".stdout").read_text() == "out\n"
    assert (directory / ".stderr").read_text() == "err\n"
    assert (directory / ".status").read_text() == "3\n"
    assert (directory / "ran.txt").read_text() == "\n"


def test_run_case_records_a_timeout(tmp_path: Path) -> None:
    exe = stand_in(tmp_path / "swan.exe", "#!/bin/sh\necho started\nsleep 30\n")
    directory = tmp_path / "run"
    directory.mkdir()
    assert swan_variant.run_case(exe, directory, {}, [], 0.5) == "timeout"
    assert (directory / ".status").read_text() == "timeout\n"


def test_run_stages_each_case_and_sets_the_variant_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in(
        tmp_path / "openmp" / "swan.exe", '#!/bin/sh\necho "$OMP_NUM_THREADS $EXTRA" > env.txt\n'
    )
    swan_variant.run(
        "openmp", "two", ["transect"], None, {"EXTRA": "x"}, False, 60, out_root=tmp_path
    )
    runs = tmp_path / "runs" / "two"
    assert (runs / "transect" / "env.txt").read_text() == "2 x\n"
    assert (runs / "transect" / "INPUT").is_file()
    assert (runs / "transect.seconds").is_file()
    assert capsys.readouterr().out.startswith("two transect: status 0, ")


def test_run_under_memcheck_reports_its_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in(tmp_path / "reference" / "swan.exe", "#!/bin/sh\n")
    wrapper = stand_in(
        tmp_path / "memcheck",
        '#!/bin/sh\nlog="$1"; shift\necho "==1== ERROR SUMMARY: 0 errors from 0 contexts" > "$log"\nexec "$@"\n',
    )
    real_memcheck = swan_variant.memcheck
    monkeypatch.setattr(swan_variant, "memcheck", lambda log: [str(wrapper), str(log)])
    swan_variant.run("reference", "memcheck", ["transect"], None, {}, True, 60, out_root=tmp_path)
    assert "ERROR SUMMARY: 0 errors from 0 contexts" in capsys.readouterr().out
    assert real_memcheck(Path("x.log"))[-1] == "--log-file=x.log"


def test_run_needs_the_variant_built(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="build O0 first"):
        swan_variant.run("O0", "O0", ["transect"], None, {}, False, 60, out_root=tmp_path)


def test_run_starts_an_mpi_variant_with_mpirun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in(tmp_path / "mpi" / "swan.exe", "#!/bin/sh\necho ran > ran.txt\n")
    stand_in(
        tmp_path / "bin" / "mpirun", '#!/bin/sh\necho "$1 $2" > mpirun.txt\nshift 2\nexec "$@"\n'
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    swan_variant.run("mpi", "mpi-4", ["transect"], None, {}, False, 60, tmp_path, ranks=4)
    case = tmp_path / "runs" / "mpi-4" / "transect"
    assert (case / "mpirun.txt").read_text() == "-np 4\n"
    assert (case / "ran.txt").read_text() == "ran\n"


def test_run_gives_ranks_only_to_an_mpi_variant(tmp_path: Path) -> None:
    stand_in(tmp_path / "openmp" / "swan.exe", "#!/bin/sh\n")
    with pytest.raises(Failure, match="openmp is not an MPI variant"):
        swan_variant.run("openmp", "x", ["transect"], None, {}, False, 60, tmp_path, ranks=2)


# --- compare -----------------------------------------------------------------


def write(directory: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(data)
    return directory


PRINT = b" iteration    1; sweep 1\n iteration    1; sweep 4\n iteration   12; sweep 1\n"


def test_identical_runs_have_no_differences(tmp_path: Path) -> None:
    files = {"PRINT": PRINT, ".status": b"0\n", "out/x.tab": b"1 2\n"}
    a, b = write(tmp_path / "a", files), write(tmp_path / "b", files)
    assert swan_variant.compare_case(a, b) == []
    assert swan_variant.iterations(a) == 12


def test_differences_name_each_file_and_where_it_first_differs(tmp_path: Path) -> None:
    a = write(tmp_path / "a", {"t.tab": b"1\n2\n3\n", "b.bin": b"\0\1\2", "gone": b"", "n": b"1\n"})
    b = write(
        tmp_path / "b", {"t.tab": b"1\n2.5\n3\n", "b.bin": b"\0\1\3", "new": b"", "n": b"1\n2\n"}
    )
    assert swan_variant.compare_case(a, b) == [
        f"gone: only in {a}",
        f"new: only in {b}",
        "b.bin: byte 2",
        "n: 1 lines != 2 lines",
        "t.tab: line 2: '2' != '2.5'",
    ]


def test_first_difference_of_binary_files_of_other_lengths() -> None:
    assert swan_variant.first_difference(b"\0ab", b"\0a") == "byte 2 (3 != 2 bytes)"


def test_iterations_without_a_print_file(tmp_path: Path) -> None:
    assert swan_variant.iterations(tmp_path) is None
    write(tmp_path, {"PRINT": b"no iterations\n"})
    assert swan_variant.iterations(tmp_path) == 0


def test_iterations_on_a_mesh(tmp_path: Path) -> None:
    stationary = write(
        tmp_path / "stationary",
        {"PRINT": b" iteration    1\n       not possible, first iteration\n iteration    2\n"},
    )
    assert swan_variant.iterations(stationary) == 2
    # A nonstationary run reports its iterations on the screen only.
    screen = b"".join(
        b"+time 20261201.%06d   , step %6d; iteration %4d\n" % (500 * step, step, iteration)
        for step, iteration in [(1, 1), (1, 2), (1, 3), (2, 1)]
    )
    nonstationary = write(tmp_path / "nonstationary", {"PRINT": b"\n", ".stdout": screen})
    assert swan_variant.iterations(nonstationary) == 4


def test_compare_reports_each_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = tmp_path / "runs"
    for label in ("reference", "other"):
        write(runs / label / "transect", {"PRINT": PRINT})
    write(runs / "reference" / "outer", {"PRINT": PRINT, "OP.tbl": b"1.0\n"})
    write(runs / "other" / "outer", {"PRINT": PRINT, "OP.tbl": b"1.1\n"})
    cases = ["transect", "outer", "inner"]
    assert not swan_variant.compare("reference", "other", cases, out_root=tmp_path)
    assert capsys.readouterr().out.splitlines() == [
        "transect: identical, 1 files (iterations 12 and 12)",
        "outer: DIFFERS (iterations 12 and 12)",
        "    OP.tbl: line 1: '1.0' != '1.1'",
        "inner: not run by both",
    ]
    assert swan_variant.compare("reference", "other", ["transect"], out_root=tmp_path)


# --- command line --------------------------------------------------------------


def test_parse_env() -> None:
    assert swan_variant.parse_env(["A=1", "B=x=y", "C="]) == {"A": "1", "B": "x=y", "C": ""}
    with pytest.raises(Failure, match="NAME=VALUE"):
        swan_variant.parse_env(["A"])


def test_main_runs_each_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[object, ...]] = []

    def recorder(command: str, result: object = None) -> Callable[..., object]:
        def record(*args: object, **keywords: object) -> object:
            calls.append((command, *args, *keywords.values()))
            return result

        return record

    monkeypatch.setattr(swan_variant, "build", recorder("build", "x"))
    monkeypatch.setattr(swan_variant, "run", recorder("run"))
    monkeypatch.setattr(swan_variant, "compare", recorder("compare", False))
    assert swan_variant.main(["build", "openmp", "--jobs", "3", "--dry-run"]) == 0
    assert swan_variant.main(["build", "gcov", "--tree", "build/cpu/cpu-release"]) == 0
    assert swan_variant.main(["run", "O0", "--cases", "inner", "transect", "--env", "A=1"]) == 0
    assert swan_variant.main(["run", "mpi", "--cases", "outer", "--ranks", "4"]) == 0
    assert swan_variant.main(["compare", "reference", "O0", "--cases", "outer"]) == 1
    assert calls == [
        ("build", "openmp", 3, True, swan_variant.TREE),
        ("build", "gcov", 2, False, Path("build/cpu/cpu-release").resolve()),
        ("run", "O0", "O0", ["transect", "inner"], None, {"A": "1"}, False, 4 * 3600, 1),
        ("run", "mpi", "mpi", ["outer"], None, {}, False, 4 * 3600, 4),
        ("compare", "reference", "O0", ["outer"]),
    ]


def test_main_reports_a_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert swan_variant.main(["run", "reference", "--env", "A"]) == 2
    assert "swan_variant: --env takes NAME=VALUE" in capsys.readouterr().err
