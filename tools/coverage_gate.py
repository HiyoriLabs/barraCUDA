# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check a coverage report against its gate in docs/coverage-policy.md.

    python3 tools/coverage_gate.py GATE REPORT [--compile-commands FILE] [--report-only]

GATE is `cpu`, read from gcovr's --json-summary report, `cuda`, read from
gcovr's --json report, or `python`, read from coverage.py's JSON report. The
check fails when:

- an eligible file is missing from the report. gcovr and coverage.py report
  only the files they find data for, so a file that nothing compiles or
  imports would otherwise drop out of the totals instead of counting as
  uncovered;
- a total is below its floor. The floors live in coverage-baseline.json, and
  this is the only script that reads them.

The cuda gate measures host code. nvcc's host pass gives device code shadows
that gcov counts as host functions: each __global__ function a wrapper, which
runs only when host code launches the kernel with <<<>>>, and each __device__
function a stub, which never runs. The gate leaves out of its totals every
function declared __global__, or __device__ without __host__, with its lines.

With --compile-commands, the build's compilation database, a file whose every
compilation writes device code alone (nvcc -fatbin, -cubin or -ptx) holds no
host code for gcov to see: the inventory lists it apart instead of expecting
it in the report. A file that nothing compiles is still expected.

It prints each total against its floor, the files below a floor, and the
functions and files that it leaves out. --report-only prints the same and exits 0, for
a report that the gate does not judge, such as one suite's alone.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "coverage-baseline.json"

# Covered and total counts, by metric.
Counts = dict[str, tuple[int, int]]
# A function that a gate leaves out of its totals: its file, the line that
# gcov gives it, its name, and how many lines go with it.
LeftOut = tuple[str, int, str, int]
Reading = tuple[dict[str, Counts], list[LeftOut]]


def gcovr_files(report: Mapping[str, Any], root: Path) -> Reading:
    files = {
        entry["filename"]: {
            metric: (entry[f"{metric}_covered"], entry[f"{metric}_total"])
            for metric in ("line", "function", "branch")
        }
        for entry in report["files"]
    }
    return files, []


def coverage_py_files(report: Mapping[str, Any], root: Path) -> Reading:
    files = {
        name: {"line": (data["summary"]["covered_lines"], data["summary"]["num_statements"])}
        for name, data in report["files"].items()
    }
    return files, []


def declaration(source: Sequence[str], line: int) -> str:
    """The code that declares the function whose name gcov puts on line: that
    line, and those above it back to one that ends a statement or a block or
    is a preprocessor line, without their comments."""

    def code(text: str) -> str:
        return text.split("//", 1)[0].strip()

    start = line - 1
    while start > 0:
        above = code(source[start - 1])
        if above.endswith((";", "{", "}")) or above.startswith("#"):
            break
        start -= 1
    return " ".join(code(text) for text in source[start:line])


def is_device_code(declared: str) -> bool:
    words = set(re.findall(r"\w+", declared))
    return "__global__" in words or ("__device__" in words and "__host__" not in words)


def function_name(function: Mapping[str, Any]) -> str:
    # gcovr names a C++ function by its demangled name, and a C one by its name.
    return str(function.get("demangled_name") or function["name"])


def gcovr_host_files(report: Mapping[str, Any], root: Path) -> Reading:
    """Each file's lines and functions in gcovr's --json report, without the
    shadows of device code (module docstring), which it returns apart."""
    files: dict[str, Counts] = {}
    left_out: list[LeftOut] = []
    for entry in report["files"]:
        name = entry["file"]
        source = (root / name).read_text(encoding="utf-8").splitlines()
        functions = [f for f in entry["functions"] if not f.get("gcovr/excluded")]
        lines = [line for line in entry["lines"] if not line.get("gcovr/excluded")]
        shadows = {
            function_name(function): function["lineno"]
            for function in functions
            if is_device_code(declaration(source, function["lineno"]))
        }
        for label, start in shadows.items():
            count = sum(1 for line in lines if line.get("function_name") == label)
            left_out.append((name, start, label, count))
        functions = [f for f in functions if function_name(f) not in shadows]
        lines = [line for line in lines if line.get("function_name") not in shadows]
        files[name] = {
            "line": (sum(1 for line in lines if line["count"] > 0), len(lines)),
            "function": (sum(1 for f in functions if f["execution_count"] > 0), len(functions)),
        }
    return files, left_out


@dataclass(frozen=True)
class Gate:
    # The gate measures every file under `directory` outside the directories
    # in `outside`; the inventory expects each tracked file there with one of
    # `suffixes` in the report.
    directory: str
    outside: tuple[str, ...]
    suffixes: tuple[str, ...]
    metrics: tuple[str, ...]
    read: Callable[[Mapping[str, Any], Path], Reading]

    def measures(self, name: str) -> bool:
        return name.startswith(self.directory) and not name.startswith(self.outside)


GATES = {
    # Headers count too, when they hold code that a test build compiles.
    "cpu": Gate(
        "src/", ("src/backend/cuda/",), (".cpp",), ("line", "function", "branch"), gcovr_files
    ),
    # The CUDA backend's host code: its .cpp files, and the host side of its
    # .cu files, which nvcc compiles with the host compiler.
    "cuda": Gate("src/backend/cuda/", (), (".cpp", ".cu"), ("line", "function"), gcovr_host_files),
    "python": Gate("tools/", ("tools/tests/",), (".py",), ("line",), coverage_py_files),
}


def eligible(root: Path, gate: Gate) -> set[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", gate.directory],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        name for name in listed.split("\0") if gate.measures(name) and name.endswith(gate.suffixes)
    }


def relative(root: Path, name: str) -> str:
    path = Path(name)
    return (path.relative_to(root) if path.is_absolute() else path).as_posix()


# What nvcc writes when it compiles device code alone: CMake's
# CUDA_FATBIN_COMPILATION, CUDA_CUBIN_COMPILATION and CUDA_PTX_COMPILATION.
DEVICE_CODE = (".fatbin", ".cubin", ".ptx")


def device_only(root: Path, commands: Path) -> set[str]:
    """The files whose every compilation in the database writes device code
    alone. An entry without an output counts as a host compilation."""
    written: dict[str, list[str]] = {}
    for entry in json.loads(commands.read_text(encoding="utf-8")):
        source = relative(root, str(Path(entry["directory"], entry["file"])))
        written.setdefault(source, []).append(entry.get("output", ""))
    return {
        source
        for source, outputs in written.items()
        if all(output.endswith(DEVICE_CODE) for output in outputs)
    }


def floors(root: Path, gate_name: str, gate: Gate) -> dict[str, float]:
    entry = json.loads((root / BASELINE).read_text(encoding="utf-8"))[gate_name]
    result = {}
    for key, value in entry.items():
        metric = key.removesuffix("_min")
        if metric not in gate.metrics:
            raise ValueError(f"{BASELINE}: the {gate_name} gate does not measure {key}")
        # null marks a floor that is not set yet, such as the cpu branch floor.
        if value is not None:
            result[metric] = float(value)
    return result


def share(counts: tuple[int, int]) -> str:
    covered, total = counts
    return f"{100.0 * covered / total if total else 100.0:.2f}% ({covered} of {total})"


def meets(counts: tuple[int, int], floor: float) -> bool:
    covered, total = counts
    return 100 * covered >= floor * total


def check(
    root: Path, gate_name: str, report_path: Path, device: set[str], report_only: bool
) -> int:
    gate = GATES[gate_name]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    read, left_out = gate.read(report, root)
    measured = {relative(root, name): counts for name, counts in read.items()}
    files = {name: counts for name, counts in measured.items() if gate.measures(name)}
    gate_floors = floors(root, gate_name, gate)
    print(f"{gate_name} gate, {report_path}: {len(files)} files measured")
    passed = True
    for metric in gate.metrics:
        total = (
            sum(counts[metric][0] for counts in files.values()),
            sum(counts[metric][1] for counts in files.values()),
        )
        if metric not in gate_floors:
            print(f"  {metric} {share(total)}, no floor")
            continue
        ok = meets(total, gate_floors[metric])
        passed = passed and ok
        verdict = "met" if ok else "BELOW"
        print(f"  {metric} {share(total)}, floor {gate_floors[metric]:.2f}%: {verdict}")

    expected = eligible(root, gate)
    apart = sorted(expected & device - files.keys())
    missing = sorted(expected - device - files.keys())
    if missing:
        passed = False
        print(f"Missing from the report, so unmeasured ({len(missing)}):")
        for name in missing:
            print(f"  {name}")
    elif apart:
        print("Every eligible file that the build compiles for the host is in the report.")
    else:
        print("Every eligible file is in the report.")
    if apart:
        print(f"Compiled for the device alone, so not in the report ({len(apart)}):")
        for name in apart:
            print(f"  {name}")

    below = sorted(
        (name, counts)
        for name, counts in files.items()
        if any(not meets(counts[metric], floor) for metric, floor in gate_floors.items())
    )
    print(f"Files below a floor ({len(below)}):")
    for name, counts in below:
        print(f"  {name}: " + ", ".join(f"{m} {share(counts[m])}" for m in gate_floors))

    shadows = sorted(
        (relative(root, name), line, label, count) for name, line, label, count in left_out
    )
    shadows = [shadow for shadow in shadows if gate.measures(shadow[0])]
    if shadows:
        lines = sum(count for *_, count in shadows)
        print(f"Left out, device code's host shadows ({len(shadows)}, {lines} lines):")
        for name, line, label, count in shadows:
            print(f"  {name}:{line}: {label}, {count} lines")

    if report_only:
        print(f"Report only: the {gate_name} gate is not enforced.")
        return 0
    if not passed:
        print(f"FAIL: the {gate_name} gate is below a floor or misses files.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("gate", choices=GATES)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--compile-commands",
        type=Path,
        help="the build's compile_commands.json, to list the files it compiles for the device alone",
    )
    parser.add_argument("--report-only", action="store_true", help="always exit 0")
    args = parser.parse_args(argv)
    try:
        device = device_only(root, args.compile_commands) if args.compile_commands else set()
        return check(root, args.gate, args.report, device, args.report_only)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"coverage_gate: {error!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
