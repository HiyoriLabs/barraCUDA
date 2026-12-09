# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/minmax_audit.py, which lists the reference's MIN and MAX of reals.

Each MIN or MAX of reals in the port takes its operands in the order of the
reference's minss or maxss, which the tool shows. A listing that missed a
MIN or MAX, named the wrong source operand, misread a constant or attributed
an instruction to the wrong line would send a port the wrong way. The tests
feed the parsers small listings in gfortran's formats, and run the whole tool
with stand-ins for the compiler and objdump, so they need neither SWAN nor
gfortran; one more test compiles a small program with gfortran when it is
there.
"""

from __future__ import annotations

import json
import platform
import shutil
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import minmax_audit  # noqa: E402
from minmax_audit import Call, Failure, Instruction, Unit  # noqa: E402


def word(value: float) -> int:
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return int(bits)


# A function of swancom3.f as gfortran -g -O2 -fverbose-asm writes it: TAUW =
# MIN(TAUW, 0.999*TAUTOT) at line 2550 with 0.999*TAUTOT the source, a
# vectorised MAX at 1200, and a maxss from an IF at 555.
ASSEMBLY = f"""\
	.file	"swancom3.f"
	.text
.Ltext0:
	.file 0 "/build" "/build/swan/swancom3.f"
	.p2align 4
	.globl	swind4_
	.type	swind4_, @function
swind4_:
	.file 1 "/build/swan/swancom3.f"
# /build/swan/swancom3.f:2549:         TAUW = RHOA * DD
	.loc 1 2549 72 view .LVU1750
	mulss	%xmm0, %xmm4	# _243, tmp835
# /build/swan/swancom3.f:2550:         TAUW = MIN ( TAUW , 0.999 * TAUTOT )
	.loc 1 2550 72 is_stmt 1 view .LVU1752
	movss	.LC110(%rip), %xmm0	#, tmp836
	mulss	%xmm5, %xmm0	# _231, tmp836
	comiss	%xmm0, %xmm3	# tmp836, x
	minss	%xmm0, %xmm4	# tmp836, M.322_687
	movss	%xmm4, 452(%rsp)	# M.322_687, tauw
	.loc 1 1200 108 view .LVU5
	xorps	%xmm2, %xmm2	# tmp1128
	movq	.LC26(%rip), %xmm0	#, vect__471.729
	maxps	%xmm2, %xmm0	# tmp1128, vect__830.730
	.loc 1 555 20 view .LVU6
	maxss	(%r12,%rax), %xmm0	# MEM[(real(kind=4) *)fl_1 + 4], dmax
	ret
	.size	swind4_, .-swind4_
	.section	.rodata.cst4,"aM",@progbits,4
	.align 4
.LC110:
	.long	{word(0.999)}
	.section	.rodata.cst16,"aM",@progbits,16
	.align 16
.LC300:
	.long	{word(1.0)}
	.long	{word(2.0)}
	.long	{word(0.5)}
	.long	{word(30.0)}
	.set	.LC26,.LC300+8
	.set	.LC27,.LC300
"""

# The front end's dump of the same source: a MIN of reals at 2550, a MAX of
# reals at 1200, a MIN of three reals at 3519, and the integer MAX_EXPRs of
# array bounds and an integer MIN, which the tool leaves out.
DUMP = """\
__attribute__((fn spec (". w w ")))
void swind4 (integer(kind=4) & restrict idwmin, real(kind=4)[0:D.4337] * restrict ac2)
{
  real(kind=4) M.322;
  real(kind=4) M.79;
  integer(kind=4) M.12;

  [/build/swan/swancom3.f:31:29] size.28 = [/build/swan/swancom3.f:31:29] MAX_EXPR <size.28, 0>;
  [/build/swan/swancom3.f:2550:72] M.322 = [/build/swan/swancom3.f:2550:72] MIN_EXPR <D.5626, M.322>;
  [/build/swan/swancom3.f:1200:108] M.79 = [/build/swan/swancom3.f:1200:108] MAX_EXPR <M.79, 0.0>;
  [/build/swan/swancom3.f:40:8] M.12 = [/build/swan/swancom3.f:40:8] MIN_EXPR <n, M.12>;
}

__attribute__((fn spec (". ")))
void fac3ww ()
{
  [/build/swan/swancom3.f:3519:72] M.5 = [/build/swan/swancom3.f:3519:72] MIN_EXPR <k2, M.5>;
  [/build/swan/swancom3.f:3519:72] M.5 = [/build/swan/swancom3.f:3519:72] MIN_EXPR <k3, M.5>;
}
"""


def fixed_form_source() -> list[str]:
    lines = ["C     line"] * 3600
    lines[554] = "          IF(KTHETA(IS,ID).GT.DMAX)DMAX=KTHETA(IS,ID)"
    lines[1199] = "         EBIG = EBIG + MAX ( X ,"
    lines[1200] = "     &                       0. )"
    lines[2549] = "         TAUW   = MIN ( TAUW , 0.999 * TAUTOT )"
    lines[3518] = "                     KM = MIN(K1,K2,K3)"
    return lines


# --- parsers -----------------------------------------------------------------


def test_the_source_is_the_first_att_operand() -> None:
    instructions, _ = minmax_audit.parse_assembly(ASSEMBLY, context=3)
    minss = instructions[0]
    assert (minss.function, Path(minss.path).name, minss.line) == ("swind4_", "swancom3.f", 2550)
    assert (minss.mnemonic, minss.operands) == ("minss", "%xmm0, %xmm4")
    assert minss.source == "%xmm0"
    assert minss.source_name == "tmp836"


def test_the_source_shows_how_it_was_computed() -> None:
    (minss, *_), _ = minmax_audit.parse_assembly(ASSEMBLY, context=3)
    # The comparison reads tmp836 but does not write it.
    assert minss.source_defined == (
        (2550, "movss\t.LC110(%rip), %xmm0\t#, tmp836"),
        (2550, "mulss\t%xmm5, %xmm0\t# _231, tmp836"),
    )
    assert [line for line, _ in minss.before] == [2550, 2550, 2550]
    assert minss.before[-1][1] == "comiss\t%xmm0, %xmm3\t# tmp836, x"


def test_packed_and_memory_operands_are_found() -> None:
    instructions, _ = minmax_audit.parse_assembly(ASSEMBLY, context=0)
    assert [(i.mnemonic, i.line) for i in instructions] == [
        ("minss", 2550),
        ("maxps", 1200),
        ("maxss", 555),
    ]
    assert instructions[1].before == ()
    assert instructions[2].source == "(%r12,%rax)"
    assert instructions[2].source_name == "MEM[(real(kind=4) *)fl_1 + 4]"


def test_constants_follow_set_aliases_and_offsets() -> None:
    _, constants = minmax_audit.parse_assembly(ASSEMBLY)
    assert minmax_audit.float_constant(constants[".LC110"], "minss") == repr(
        struct.unpack("<f", struct.pack("<f", 0.999))[0]
    )
    assert minmax_audit.float_constant(constants[".LC27"], "maxss") == "1.0"
    assert minmax_audit.float_constant(constants[".LC26"], "movq") == "0.5, 30.0"
    assert minmax_audit.float_constant(constants[".LC300"], "maxps") == "1.0, 2.0, 0.5, 30.0"


def test_double_constants_take_two_words() -> None:
    words = list(struct.unpack("<II", struct.pack("<d", 1.0e-8)))
    assert minmax_audit.float_constant(words, "maxsd") == "1e-08"
    assert minmax_audit.float_constant([*words, *words], "maxpd") == "1e-08, 1e-08"


def test_operands_split_outside_parentheses() -> None:
    assert minmax_audit.split_operands("4(%rax,%rbx,4), %xmm1") == ["4(%rax,%rbx,4)", "%xmm1"]
    assert minmax_audit.split_operands("") == []
    assert minmax_audit.result_name("_231, tmp836") == "tmp836"
    assert minmax_audit.result_name("") == ""
    assert not minmax_audit.writes_result("ucomiss")
    assert minmax_audit.writes_result("mulss")


def test_the_dump_gives_the_calls_of_reals() -> None:
    calls = minmax_audit.parse_dump(DUMP)
    assert [(c.function, c.line, c.name, c.kind, c.type, c.expressions) for c in calls] == [
        ("swind4", 2550, "M.322", "MIN", "real(4)", 1),
        ("swind4", 1200, "M.79", "MAX", "real(4)", 1),
        # Undeclared in the dump: its type is unknown, so it is left out.
    ]
    declared = DUMP.replace("void fac3ww ()\n{\n", "void fac3ww ()\n{\n  real(kind=8) M.5;\n")
    three = [c for c in minmax_audit.parse_dump(declared) if c.name == "M.5"]
    assert [(c.function, c.type, c.expressions) for c in three] == [("fac3ww", "real(8)", 2)]


def test_statements_take_their_continuation_lines() -> None:
    lines = fixed_form_source()
    assert minmax_audit.statement(lines, 1201, free_form=False) == [lines[1199], lines[1200]]
    assert minmax_audit.statement(lines, 1200, free_form=False) == [lines[1199], lines[1200]]
    free = ["x = 1", "y = max(a, &", "        b) ! c", "z = 2"]
    assert minmax_audit.statement(free, 3, free_form=True) == free[1:3]
    assert minmax_audit.statement(free, 2, free_form=True) == free[1:3]
    assert minmax_audit.is_continuation("     &  X")
    assert not minmax_audit.is_continuation("C    &  X")
    assert not minmax_audit.is_continuation("     0  X")


def test_short_names_drop_the_module_and_underscore() -> None:
    assert minmax_audit.short_name("__swaniem_MOD_swaniemsrfbeat") == "swaniemsrfbeat"
    assert minmax_audit.short_name("SWIND4_") == "swind4"


# --- report ------------------------------------------------------------------


def units() -> dict[str, Unit]:
    instructions, constants = minmax_audit.parse_assembly(ASSEMBLY, context=2)
    calls = minmax_audit.parse_dump(DUMP)
    calls.append(Call("fac3ww", "/build/swan/swancom3.f", 3519, "M.5", "MIN", "real(8)", 2))
    return {"swancom3.f": Unit(calls, instructions, constants)}


def test_the_report_lists_each_line_and_its_instructions() -> None:
    lines = minmax_audit.report(units(), {"swancom3.f": fixed_form_source()})
    text = "\n".join(lines)
    assert "swancom3.f:2550: swind4: MIN of 2 real(4)" in lines
    assert "    | " + fixed_form_source()[2549] in lines
    assert "    swind4_: minss %xmm0, %xmm4: NaN or two zeros give the source, tmp836" in lines
    assert "      tmp836 at 2550: mulss\t%xmm5, %xmm0\t# _231, tmp836" in lines
    assert "      tmp836 at 2550: movss\t.LC110(%rip), %xmm0\t#, tmp836    [.LC110 = 0.999" in text
    assert (
        "         1200  movq\t.LC26(%rip), %xmm0\t#, vect__471.729    [.LC26 = 0.5, 30.0]" in lines
    )
    # The constant a memory source reads, and the line without an instruction.
    assert "swancom3.f:1200: swind4: MAX of 2 real(4)" in lines
    assert "swancom3.f:3519: fac3ww: MIN of 3 real(8)" in lines
    assert lines[lines.index("swancom3.f:3519: fac3ww: MIN of 3 real(8)") + 2] == (
        "    no min or max instruction on this line"
    )
    # An instruction on a line with no MIN or MAX of reals.
    assert "swancom3.f:555: swind4_: no MIN or MAX of reals" in lines


def test_a_memory_constant_source_shows_its_value() -> None:
    unit = units()["swancom3.f"]
    minss = Instruction("f", "x.f", 1, "minss", ".LC110(%rip), %xmm1", ", M.1_2")
    assert minmax_audit.describe(minss, unit.constants).endswith(
        ".LC110 = " + repr(struct.unpack("<f", struct.pack("<f", 0.999))[0])
    )
    unknown = Instruction("f", "x.f", 1, "maxss", ".LC9(%rip), %xmm1", ", M.1_2")
    assert minmax_audit.describe(unknown, unit.constants).endswith("give the source, .LC9(%rip)")


def test_the_report_keeps_the_routines_asked_for() -> None:
    lines = minmax_audit.report(units(), {"swancom3.f": fixed_form_source()}, ["FAC3WW"])
    assert [line for line in lines if line.startswith("swancom3.f:")] == [
        "swancom3.f:3519: fac3ww: MIN of 3 real(8)"
    ]
    assert minmax_audit.summary(units(), ["fac3ww"]) == (
        "1 MIN and MAX of reals on 1 lines, 1 of them without a min or max instruction"
    )
    assert minmax_audit.summary(units()) == (
        "3 MIN and MAX of reals on 3 lines, 1 of them without a min or max instruction"
    )


# --- compiling ---------------------------------------------------------------

GFORTRAN = "/usr/bin/gfortran"
OPTIONS = ["-g", "-O2", "-ffp-contract=off", "-fno-fast-math", "-nocpp"]


def entry(tree: Path, source: Path) -> dict[str, object]:
    command = [GFORTRAN, OPTIONS[0], "-Jswan-modules", *OPTIONS[1:]]
    command += ["-c", str(source), "-o", f"CMakeFiles/swan_ref.dir/swan/{source.name}.o"]
    return {"directory": str(tree), "command": " ".join(command), "file": str(source)}


def test_the_audit_command_writes_a_listing_and_a_dump(tmp_path: Path) -> None:
    source = tmp_path / "swan" / "swancom3.f"
    argv = [GFORTRAN, "-g", "-Jswan-modules", "-O2", "-c", str(source), "-o", "x.o"]
    command = minmax_audit.audit_command(argv, source, tmp_path / "out", tmp_path)
    assert command == [
        GFORTRAN,
        "-fverbose-asm",
        f"-fdump-tree-original-lineno={tmp_path / 'out' / 'swancom3.f.original'}",
        f"-I{tmp_path / 'swan-modules'}",
        "-g",
        f"-J{tmp_path / 'out' / 'modules'}",
        "-O2",
        "-S",
        str(source),
        "-o",
        str(tmp_path / "out" / "swancom3.f.s"),
    ]


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A build tree with two switched sources, their compile commands and
    their reference objects."""
    tree = tmp_path / "tree"
    swan = tree / "swan"
    swan.mkdir(parents=True)
    (swan / "swancom3.f").write_text("\n".join(fixed_form_source()) + "\n")
    (swan / "swmod1.f").write_text("      MODULE OCPCOMM1\n      END MODULE OCPCOMM1\n")
    entries = [entry(tree, swan / name) for name in ("swancom3.f", "swmod1.f")]
    entries.append({"directory": str(tree), "command": "g++ -c x.cpp", "file": str(tree / "x.cpp")})
    (tree / "compile_commands.json").write_text(json.dumps(entries))
    objects = tree / "CMakeFiles" / "swan_ref.dir" / "swan"
    objects.mkdir(parents=True)
    for name in ("swancom3.f", "swmod1.f"):
        (objects / f"{name}.o").write_text(f"code of {name}\n")
    return tree


class StandIns:
    """Stand-ins for gfortran and objdump: compiling with -S writes the
    listing and the dump, -c copies the listing's code, and objdump prints
    it."""

    def __init__(self, code: dict[str, str]) -> None:
        self.code = code
        self.ran: list[list[str]] = []

    def __call__(self, argv: Sequence[str], cwd: Path | None = None) -> str:
        argv = list(argv)
        self.ran.append(argv)
        if argv[0] == "objdump":
            obj = Path(argv[-1])
            return f"\n{obj}:     file format elf64-x86-64\n\n" + obj.read_text()
        if "-S" in argv:
            source = Path(argv[argv.index("-S") + 1])
            listing = Path(argv[argv.index("-o") + 1])
            dump = next(a for a in argv if a.startswith("-fdump-tree-original-lineno="))
            if source.name == "swancom3.f":
                listing.write_text(ASSEMBLY)
                Path(dump.split("=", 1)[1]).write_text(DUMP)
            else:
                listing.write_text('\t.file\t"swmod1.f"\n')
            return ""
        listing = Path(argv[argv.index("-c") + 1])
        Path(argv[argv.index("-o") + 1]).write_text(self.code[listing.name])
        return ""


def test_the_audit_lists_the_compiled_sources(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = {"swancom3.f.s": "code of swancom3.f\n", "swmod1.f.s": "code of swmod1.f\n"}
    stand_ins = StandIns(code)
    monkeypatch.setattr(minmax_audit, "run", stand_ins)
    out = tree.parent / "out"
    units, texts = minmax_audit.audit(tree, out, jobs=2, context=2)
    assert sorted(units) == ["swancom3.f", "swmod1.f"]
    assert [c.line for c in units["swancom3.f"].calls] == [2550, 1200]
    assert units["swmod1.f"].calls == [] and units["swmod1.f"].instructions == []
    assert texts["swancom3.f"][2549] == fixed_form_source()[2549]
    compiles = [argv for argv in stand_ins.ran if "-S" in argv]
    assert sorted(Path(argv[argv.index("-S") + 1]).name for argv in compiles) == [
        "swancom3.f",
        "swmod1.f",
    ]
    assert all(argv[0] == GFORTRAN for argv in compiles)
    # Reading the listings again compiles nothing.
    stand_ins.ran.clear()
    again, _ = minmax_audit.audit(tree, out, jobs=1, context=2, reuse=True)
    assert stand_ins.ran == []
    assert [i.line for i in again["swancom3.f"].instructions] == [2550, 1200, 555]


def test_code_that_differs_from_the_reference_fails(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = {"swancom3.f.s": "other code\n", "swmod1.f.s": "code of swmod1.f\n"}
    monkeypatch.setattr(minmax_audit, "run", StandIns(code))
    with pytest.raises(Failure, match="does not assemble to the code of"):
        minmax_audit.audit(tree, tree.parent / "out", jobs=1, context=2)


def test_a_tree_without_the_reference_fails(tree: Path) -> None:
    (tree / "compile_commands.json").write_text("[]")
    with pytest.raises(Failure, match="build swan-ref first"):
        minmax_audit.audit(tree, tree.parent / "out", jobs=1, context=2)


def test_a_missing_reference_object_fails(tree: Path) -> None:
    with pytest.raises(Failure, match="no reference object for swanout1.f"):
        minmax_audit.reference_object(tree, "swanout1.f")
    (tree / "CMakeFiles" / "swan-ref.dir" / "swan").mkdir(parents=True)
    program = tree / "CMakeFiles" / "swan-ref.dir" / "swan" / "swanprog.f.o"
    program.write_text("")
    assert minmax_audit.reference_object(tree, "swanprog.f") == program


def test_a_failing_command_reports_its_output(tmp_path: Path) -> None:
    with pytest.raises(Failure, match="no such option"):
        minmax_audit.run([sys.executable, "-c", "import sys; sys.exit('no such option')"])
    assert minmax_audit.run([sys.executable, "-c", "print('ok')"], cwd=tmp_path) == "ok\n"


def test_main_prints_the_listing_and_its_summary(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = {"swancom3.f.s": "code of swancom3.f\n", "swmod1.f.s": "code of swmod1.f\n"}
    monkeypatch.setattr(minmax_audit, "run", StandIns(code))
    out = tree.parent / "out"
    assert minmax_audit.main(["--tree", str(tree), "--out", str(out), "--routine", "swind4"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert "swancom3.f:2550: swind4: MIN of 2 real(4)" in printed
    assert printed[-1] == (
        "2 MIN and MAX of reals on 2 lines, 0 of them without a min or max instruction"
    )


def test_main_reports_a_failure(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tree / "compile_commands.json").write_text("[]")
    assert minmax_audit.main(["--tree", str(tree), "--out", str(tree.parent / "out")]) == 1
    assert capsys.readouterr().err.startswith("minmax_audit: ")


def test_the_script_exits_with_mains_status(tree: Path) -> None:
    (tree / "compile_commands.json").write_text("[]")
    script = REPO / "tools" / "minmax_audit.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--tree", str(tree), "--out", str(tree.parent / "out")],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1
    assert "build swan-ref first" in completed.stderr


@pytest.mark.skipif(
    shutil.which("gfortran") is None
    or sys.platform != "linux"
    or platform.machine() not in ("x86_64", "AMD64"),
    reason="needs Linux gfortran's x86-64 assembly",
)
def test_gfortran_listings_parse(tmp_path: Path) -> None:
    """gfortran's own listing and dump of a MIN with a constant source."""
    source = tmp_path / "small.f90"
    source.write_text(
        "subroutine small(a, b)\n  real :: a, b\n  b = max(a, 0.5) * 2.\nend subroutine small\n"
    )
    dump = tmp_path / "small.original"
    subprocess.run(
        ["gfortran", "-g", "-O2", "-fverbose-asm", f"-fdump-tree-original-lineno={dump}"]
        + ["-S", str(source), "-o", str(tmp_path / "small.s")],
        check=True,
        cwd=tmp_path,
    )
    calls = minmax_audit.parse_dump(dump.read_text())
    assert [(c.function, c.line, c.kind, c.type, c.expressions) for c in calls] == [
        ("small", 3, "MAX", "real(4)", 1)
    ]
    instructions, constants = minmax_audit.parse_assembly((tmp_path / "small.s").read_text())
    (maxss,) = instructions
    assert (maxss.function, maxss.line, maxss.mnemonic) == ("small_", 3, "maxss")
    assert minmax_audit.describe(maxss, constants).endswith(" = 0.5")
