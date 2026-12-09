#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""List the reference's MIN and MAX of reals with the x86 instructions they became.

gfortran gives MIN and MAX of reals no defined result for NaN or for a pair of
zeros. It lowers them to MIN_EXPR and MAX_EXPR, which the reference build emits
as minss and maxss (minsd and maxsd for DOUBLE PRECISION, minps and maxps where
it vectorises), with the operands in whatever order register allocation left
them. Those instructions keep their destination only when the comparison holds,
so when either operand is NaN, or both are zeros, they return their source:
the first operand in AT&T syntax. The port takes each MIN and MAX of reals in
the order the reference's instruction has, with fortran::minss and
fortran::maxss (src/fortran/intrinsics.hpp), so it needs that order for each.

This tool compiles each switched source again with the reference's own compile
command from compile_commands.json, adding only -S, -fverbose-asm and
-fdump-tree-original-lineno, and checks that the code it gets is the reference
object's. Then for every MIN or MAX of reals in the front end's dump, a
MIN_EXPR or MAX_EXPR held in an M.n temporary of real type, it lists the
statement and each min or max instruction on that source line, with the
instructions before it. -fverbose-asm names each operand after the variable or
temporary it holds, which shows which Fortran operand is the source. A line
with a MIN or MAX of reals and no such instruction, which the compiler folded,
branched or merged into another line's vector instruction, is listed as such;
so is an instruction on a line with no MIN or MAX of reals, such as one from
MAXVAL.

    python3 tools/minmax_audit.py [--tree DIR] [--out DIR] [--routine NAME...]
        [--context N] [--jobs N]

The listing goes to standard output, and the assembly and dumps to --out,
build/minmax by default.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import swan_variant
from swan_variant import Failure

REPO_ROOT = Path(__file__).resolve().parent.parent
TREE = REPO_ROOT / "build" / "cpu" / "debug"
OUT = REPO_ROOT / "build" / "minmax"

# A min or max instruction: SSE scalar or packed, single or double, or AVX's.
MINMAX_INSN = re.compile(r"v?(min|max)(ss|sd|ps|pd)")
ASM_FILE = re.compile(r'^\s*\.file\s+(\d+)\s+(?:"[^"]*"\s+)?"([^"]+)"')
ASM_LOC = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)")
ASM_FUNCTION = re.compile(r"^\s*\.type\s+([\w.$]+),\s*@function")
ASM_LABEL = re.compile(r"^([\w.$]+):")
ASM_LONG = re.compile(r"^\s*\.long\s+(-?\d+)")
ASM_SET = re.compile(r"^\s*\.set\s+([\w.$]+),\s*([\w.$]+)(?:\+(\d+))?\s*$")
ASM_INSN = re.compile(r"^\t([a-z][a-z0-9]*)(?:\t([^#]*?))?\s*(?:#\s?(.*))?$")
DUMP_FUNCTION = re.compile(r"^\S.*?\b([\w.$]+) \(.*\)$")
DUMP_DECLARATION = re.compile(r"^\s*(real|integer|logical)\(kind=(\d+)\) (M\.\d+);")
DUMP_MINMAX = re.compile(r"\[([^\]:]+):(\d+):\d+\] (M\.\d+) = \[[^\]]+\] (MIN|MAX)_EXPR <")


@dataclass(frozen=True)
class Instruction:
    """A min or max instruction, with the instructions that show its operands."""

    function: str
    path: str
    line: int
    mnemonic: str
    operands: str
    comment: str
    # As the listing has it.
    text: str = ""
    # (source line, instruction) of the --context instructions before it.
    before: tuple[tuple[int, str], ...] = ()
    # Those in the function whose result has the source operand's name.
    source_defined: tuple[tuple[int, str], ...] = ()

    @property
    def source(self) -> str:
        """The source operand, which the instruction returns for NaN or two zeros."""
        return split_operands(self.operands)[0]

    @property
    def source_name(self) -> str:
        """gfortran's name for the source operand: a variable, an SSA name, or
        tmpN for an RTL temporary."""
        return self.comment.split(",")[0].strip()


@dataclass
class Call:
    """A MIN or MAX of reals: its M.n temporary gets one MIN_EXPR or MAX_EXPR
    for each argument after the first."""

    function: str
    path: str
    line: int
    name: str
    kind: str
    type: str
    expressions: int = 0


@dataclass
class Unit:
    """What one switched source holds: its calls, instructions and constants."""

    calls: list[Call] = field(default_factory=list)
    instructions: list[Instruction] = field(default_factory=list)
    constants: dict[str, list[int]] = field(default_factory=dict)


def float_constant(words: Sequence[int], mnemonic: str) -> str:
    """The value an instruction reads from a constant pool entry of .long
    words: a REAL for a scalar single (ss) instruction, a DOUBLE PRECISION for
    a scalar double (sd) one, and every element for a packed one."""
    raw = struct.pack(f"<{len(words)}I", *(w & 0xFFFFFFFF for w in words))
    if mnemonic.endswith(("sd", "pd")):
        values = struct.unpack(f"<{len(raw) // 8}d", raw[: len(raw) // 8 * 8])
    else:
        values = struct.unpack(f"<{len(raw) // 4}f", raw)
    if mnemonic.endswith(("ss", "sd")) or mnemonic in ("cvtss2sd", "cvtsd2ss"):
        values = values[:1]
    return ", ".join(repr(value) for value in values)


def split_operands(operands: str) -> list[str]:
    """AT&T operands split at the commas outside parentheses."""
    parts: list[str] = []
    depth = 0
    current = ""
    for char in operands:
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
            continue
        depth += {"(": 1, ")": -1}.get(char, 0)
        current += char
    return [*parts, current.strip()] if current.strip() or parts else []


def result_name(comment: str) -> str:
    """The name -fverbose-asm gives an instruction's result: its last."""
    return comment.rsplit(",", 1)[-1].strip() if comment else ""


def writes_result(mnemonic: str) -> bool:
    """Whether the instruction writes its last operand, as gfortran names it."""
    return not re.fullmatch(r"(u?comis[sd]|cmp\w*|test\w*|j\w+|push\w*|call)", mnemonic)


@dataclass
class Function:
    name: str
    # (source path, source line, mnemonic, operands, comment, text) of each
    # instruction.
    instructions: list[tuple[str, int, str, str, str, str]] = field(default_factory=list)


def analyse(function: Function, context: int) -> list[Instruction]:
    """The min and max instructions of function."""
    found = []
    texts = [(entry[1], entry[5]) for entry in function.instructions]
    for index, (path, line, mnemonic, operands, comment, text) in enumerate(function.instructions):
        if not MINMAX_INSN.fullmatch(mnemonic):
            continue
        source_name = comment.split(",")[0].strip()
        writes = [
            other
            for other, entry in enumerate(function.instructions)
            if source_name and result_name(entry[4]) == source_name and writes_result(entry[2])
        ]
        # The nearest writes before it in the listing, else the first after,
        # which a loop reaches first.
        nearest = [other for other in writes if other < index][-3:] or [
            other for other in writes if other > index
        ][:3]
        defined = tuple(texts[other] for other in nearest)
        found.append(
            Instruction(
                function.name,
                path,
                line,
                mnemonic,
                operands,
                comment,
                text,
                tuple(texts[max(0, index - context) : index]),
                defined,
            )
        )
    return found


def parse_assembly(text: str, context: int = 8) -> tuple[list[Instruction], dict[str, list[int]]]:
    """The min and max instructions of gfortran's -fverbose-asm output, and the
    .long words of each .LC constant."""
    files: dict[str, str] = {}
    functions: list[Function] = [Function("")]
    constants: dict[str, list[int]] = {}
    # .set ALIAS,LABEL+OFFSET: the constant at OFFSET bytes into LABEL's.
    aliases: dict[str, tuple[str, int]] = {}
    path = ""
    line = 0
    label = ""
    for raw in text.splitlines():
        if match := ASM_FILE.match(raw):
            files[match.group(1)] = match.group(2)
        elif match := ASM_LOC.match(raw):
            path = files.get(match.group(1), "")
            line = int(match.group(2))
        elif match := ASM_FUNCTION.match(raw):
            functions.append(Function(match.group(1)))
        elif match := ASM_LABEL.match(raw):
            label = match.group(1)
        elif match := ASM_SET.match(raw):
            aliases[match.group(1)] = (match.group(2), int(match.group(3) or 0))
        elif match := ASM_LONG.match(raw):
            if label.startswith(".LC"):
                constants.setdefault(label, []).append(int(match.group(1)))
        elif match := ASM_INSN.match(raw):
            functions[-1].instructions.append(
                (
                    path,
                    line,
                    match.group(1),
                    (match.group(2) or "").strip(),
                    (match.group(3) or "").strip(),
                    raw.strip(),
                )
            )
    for alias, (name, offset) in aliases.items():
        if name in constants and offset % 4 == 0:
            constants[alias] = constants[name][offset // 4 :]
    instructions = [found for function in functions for found in analyse(function, context)]
    return instructions, constants


def parse_dump(text: str) -> list[Call]:
    """The MIN and MAX of reals in a -fdump-tree-original-lineno dump."""
    types: dict[str, str] = {}
    calls: dict[str, Call] = {}
    function = ""
    for raw in text.splitlines():
        if match := DUMP_DECLARATION.match(raw):
            types[match.group(3)] = f"{match.group(1)}({match.group(2)})"
        elif match := DUMP_FUNCTION.match(raw):
            function = match.group(1)
        for match in DUMP_MINMAX.finditer(raw):
            path, line, name, kind = match.group(1), int(match.group(2)), *match.group(3, 4)
            call = calls.setdefault(name, Call(function, path, line, name, kind, ""))
            call.expressions += 1
    for call in calls.values():
        call.type = types.get(call.name, "?")
    return [call for call in calls.values() if call.type.startswith("real")]


def audit_command(argv: Sequence[str], source: Path, out: Path, tree: Path) -> list[str]:
    """The reference's compile command for source, writing assembly with
    gfortran's operand names and the front end's dump to out instead of an
    object, and module files to out/modules."""
    stem = source.name
    command = swan_variant.rewrite(argv, source, out / f"{stem}.s", out / "modules", [])
    command[command.index("-c")] = "-S"
    command[1:1] = [
        "-fverbose-asm",
        f"-fdump-tree-original-lineno={out / (stem + '.original')}",
        f"-I{tree / 'swan-modules'}",
    ]
    return command


def run(argv: Sequence[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(list(argv), cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise Failure(f"{' '.join(argv)} failed:\n{completed.stdout}{completed.stderr}")
    return completed.stdout


def disassembly(obj: Path) -> str:
    """objdump's disassembly of obj, without the line that names the file."""
    text = run(["objdump", "-d", "-r", "--no-show-raw-insn", str(obj)])
    return "\n".join(line for line in text.splitlines() if "file format" not in line)


def check_code(assembly: Path, reference: Path, compiler: str) -> None:
    """Assemble the listing and check its code is the reference object's."""
    obj = assembly.with_suffix(".o")
    run([compiler, "-c", str(assembly), "-o", str(obj)])
    if disassembly(obj) != disassembly(reference):
        raise Failure(f"{assembly} does not assemble to the code of {reference}")


def reference_object(tree: Path, name: str) -> Path:
    for target in ("swan_ref.dir", "swan-ref.dir"):
        obj = tree / "CMakeFiles" / target / "swan" / f"{name}.o"
        if obj.exists():
            return obj
    raise Failure(f"no reference object for {name} in {tree}: build swan-ref first")


def compile_unit(argv: Sequence[str], tree: Path, out: Path) -> None:
    """Compile one switched source to its listing and dump, and check the code."""
    source = Path(argv[argv.index("-c") + 1])
    run(audit_command(argv, source, out, tree), cwd=tree)
    check_code(out / f"{source.name}.s", reference_object(tree, source.name), argv[0])


def read_unit(out: Path, name: str, context: int) -> Unit:
    """The calls, instructions and constants of one switched source's listing."""
    instructions, constants = parse_assembly(
        (out / f"{name}.s").read_text(errors="replace"), context
    )
    # gfortran writes no dump for a source without procedures, such as a
    # module of declarations.
    dump = out / f"{name}.original"
    calls = parse_dump(dump.read_text(errors="replace")) if dump.exists() else []
    return Unit(calls, instructions, constants)


def statement(lines: Sequence[str], line: int, free_form: bool) -> list[str]:
    """The source text of the statement that starts or continues at line."""
    first = line
    if free_form:
        while first > 1 and lines[first - 2].split("!")[0].rstrip().endswith("&"):
            first -= 1
    else:
        while first > 1 and is_continuation(lines[first - 1]):
            first -= 1
    last = first
    if free_form:
        while last < len(lines) and lines[last - 1].split("!")[0].rstrip().endswith("&"):
            last += 1
    else:
        while last < len(lines) and is_continuation(lines[last]):
            last += 1
    return [text.rstrip() for text in lines[first - 1 : last]]


def is_continuation(text: str) -> bool:
    """A fixed-form continuation line: a character other than blank or zero in
    column 6 of a line that is not a comment."""
    return len(text) > 5 and text[0] not in "Cc*!" and text[5] not in " 0" and not text[:5].strip()


def describe(instruction: Instruction, constants: dict[str, list[int]]) -> str:
    source = instruction.source
    name = instruction.source_name
    label = re.match(r"(\.LC\d+)\(%rip\)", source)
    if label and label.group(1) in constants:
        name = (
            f"{label.group(1)} = {float_constant(constants[label.group(1)], instruction.mnemonic)}"
        )
    return (
        f"{instruction.mnemonic} {instruction.operands}: "
        f"NaN or two zeros give the source, {name or source}"
    )


def with_constants(text: str, constants: dict[str, list[int]]) -> str:
    """The instruction with the value it reads from each constant."""
    mnemonic = text.split("\t", 1)[0]
    labels = [label for label in re.findall(r"(\.LC\d+)\(%rip\)", text) if label in constants]
    values = ", ".join(
        f"{label} = {float_constant(constants[label], mnemonic)}" for label in labels
    )
    return f"{text}    [{values}]" if values else text


def report(
    units: dict[str, Unit], texts: dict[str, list[str]], routines: Iterable[str] = ()
) -> list[str]:
    """The listing: each line with a MIN or MAX of reals, and each min or max
    instruction on a line without one."""
    wanted = {name.lower() for name in routines}
    out: list[str] = []
    for name in sorted(units):
        unit = units[name]
        lines = texts[name]
        free_form = name.endswith(".f90")
        by_line: dict[int, list[Call]] = {}
        for call in unit.calls:
            by_line.setdefault(call.line, []).append(call)
        at_line: dict[int, list[Instruction]] = {}
        for instruction in unit.instructions:
            if Path(instruction.path).name == name:
                at_line.setdefault(instruction.line, []).append(instruction)
        for line in sorted(set(by_line) | set(at_line)):
            calls = by_line.get(line, [])
            function = calls[0].function if calls else at_line[line][0].function
            if wanted and short_name(function) not in wanted:
                continue
            kinds = ", ".join(f"{c.kind} of {c.expressions + 1} {c.type}" for c in calls)
            out.append(f"{name}:{line}: {function}: {kinds or 'no MIN or MAX of reals'}")
            out += [f"    | {text}" for text in statement(lines, line, free_form)]
            instructions = at_line.get(line, [])
            if not instructions:
                out.append("    no min or max instruction on this line")
            for instruction in instructions:
                out.append(f"    {instruction.function}: {describe(instruction, unit.constants)}")
                for before_line, text in instruction.before:
                    out.append(f"        {before_line:>5}  {with_constants(text, unit.constants)}")
                out.append(f"      > {instruction.line:>5}  {instruction.text}")
                for defined_line, text in instruction.source_defined:
                    out.append(
                        f"      {instruction.source_name} at {defined_line}: "
                        f"{with_constants(text, unit.constants)}"
                    )
            out.append("")
    return out


def summary(units: dict[str, Unit], routines: Iterable[str] = ()) -> str:
    """How many MIN and MAX of reals the listing has, and how many lines it
    lists without a min or max instruction."""
    wanted = {name.lower() for name in routines}
    calls = [
        (name, call)
        for name, unit in units.items()
        for call in unit.calls
        if not wanted or short_name(call.function) in wanted
    ]
    with_instruction = {
        (Path(instruction.path).name, instruction.line)
        for unit in units.values()
        for instruction in unit.instructions
    }
    lines = {(name, call.line) for name, call in calls}
    bare = lines - with_instruction
    return (
        f"{len(calls)} MIN and MAX of reals on {len(lines)} lines, "
        f"{len(bare)} of them without a min or max instruction"
    )


def short_name(function: str) -> str:
    """A routine's name without gfortran's module prefix or trailing underscore."""
    name = function.rsplit("_MOD_", 1)[-1]
    return name.removesuffix("_").lower()


def audit(
    tree: Path, out: Path, jobs: int, context: int, reuse: bool = False
) -> tuple[dict[str, Unit], dict[str, list[str]]]:
    """Each switched source's calls and instructions, and its lines. With
    reuse, read the listings an earlier run left in out instead."""
    entries = json.loads((tree / "compile_commands.json").read_text())
    commands = swan_variant.compile_commands(entries, tree / "swan")
    if not commands:
        raise Failure(
            f"{tree} has no compile commands for the switched sources: build swan-ref first"
        )
    names = sorted(commands)
    if not reuse:
        (out / "modules").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(lambda name: compile_unit(commands[name], tree, out), names))
    units = {name: read_unit(out, name, context) for name in names}
    texts = {
        name: (tree / "swan" / name).read_text(errors="replace").splitlines() for name in names
    }
    return units, texts


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tree", type=Path, default=TREE, help="build tree with the reference")
    parser.add_argument("--out", type=Path, default=OUT, help="where the listings go")
    parser.add_argument("--routine", nargs="*", default=[], help="list only these routines")
    parser.add_argument("--context", type=int, default=8, help="instructions shown before each")
    parser.add_argument("--jobs", type=int, default=1, help="compiles at once")
    parser.add_argument("--reuse", action="store_true", help="read the listings of an earlier run")
    args = parser.parse_args(argv)
    try:
        units, texts = audit(
            args.tree.resolve(), args.out.resolve(), args.jobs, args.context, args.reuse
        )
    except Failure as failure:
        print(f"minmax_audit: {failure}", file=sys.stderr)
        return 1
    print("\n".join([*report(units, texts, args.routine), summary(units, args.routine)]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
