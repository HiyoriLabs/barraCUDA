# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Set up this worktree's pinned tools, or run a command with them.

Every local run, hook and CI job goes through this script:

  python3 tools/bootstrap.py run --component cpu -- ctest --preset unit

Components share one virtual environment per worktree, .venv:

  tools      Python linting, type checks, tests, hooks and lock generation
  reference  GCC and gfortran for the reference SWAN builds
  cpu        the C++ host build: GCC, gcovr, clang-format and clang-tidy
  cuda       the CUDA toolkit from NVIDIA's wheels, with GCC as host compiler

`run` sets a component up on first use and whenever its lock, this script or
.venv changes. Builds go in build/<component>/; `clean` previews deleting
them and deletes only with --apply.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import toolchains

ROOT = Path(__file__).resolve().parents[1]
# Each component's hash-locked requirements, and the GNU tools .gcc-version pins.
COMPONENTS: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "tools": ("requirements/tools.txt", ()),
    "reference": (None, ("gcc", "gfortran")),
    "cpu": ("requirements/cpu.txt", ("gcc", "g++", "gcov")),
    "cuda": ("requirements/cuda.txt", ("gcc", "g++")),
}
BUILDS = ("reference", "cpu", "cuda")
# Where the cuda-toolkit wheels install the toolkit; it follows the CUDA major version.
CUDA_TOOLKIT = Path("nvidia") / "cu13"


def site_packages(root: Path) -> Path:
    python = ".".join(toolchains.pinned(root, "python").split(".")[:2])
    return root / ".venv" / "lib" / f"python{python}" / "site-packages"


def environment(root: Path, inherited: Mapping[str, str], component: str) -> dict[str, str]:
    env = dict(inherited)
    for name in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    # Another activated environment must not shadow tools this one lacks.
    previous = inherited.get("VIRTUAL_ENV")
    path = [
        entry
        for entry in inherited.get("PATH", "").split(os.pathsep)
        if not previous or entry != str(Path(previous) / "bin")
    ]
    tools = [str(root / ".venv" / "bin")]
    if component == "cuda":
        toolkit = site_packages(root) / CUDA_TOOLKIT
        tools.append(str(toolkit / "bin"))
        env["CUDAToolkit_ROOT"] = str(toolkit)
        env["CUDACXX"] = str(toolkit / "bin" / "nvcc")
    env["PATH"] = os.pathsep.join([*tools, *path])
    env["VIRTUAL_ENV"] = str(root / ".venv")
    return env


def ready_marker(root: Path, component: str) -> Path:
    # Inside .venv, so recreating the environment discards every marker.
    return root / ".venv" / "bootstrap" / f"{component}.ready"


def digest(root: Path, component: str) -> str:
    lock = COMPONENTS[component][0]
    names = ["tools/bootstrap.py", "tools/toolchains.py", ".python-version", ".gcc-version"]
    sha = hashlib.sha256()
    for name in [*names, *([lock] if lock else [])]:
        sha.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return sha.hexdigest()


def is_ready(root: Path, component: str) -> bool:
    marker = ready_marker(root, component)
    return (
        (root / ".venv" / "bin" / "python").is_file()
        and marker.is_file()
        and marker.read_text(encoding="ascii") == digest(root, component)
    )


def python_version(root: Path, env: Mapping[str, str]) -> str:
    python = root / ".venv" / "bin" / "python"
    version = subprocess.check_output(
        [str(python), "-c", "import platform; print(platform.python_version())"],
        env=env,
        text=True,
    ).strip()
    expected = toolchains.pinned(root, "python")
    if version.split(".")[:2] != expected.split(".")[:2]:
        raise ValueError(
            f".venv runs Python {version}, but the locks are for {expected}. "
            "Delete .venv and run setup again."
        )
    return version


def checked(command: list[str], root: Path, env: Mapping[str, str]) -> None:
    print("+ " + " ".join(command), file=sys.stderr, flush=True)
    # stdout belongs to the command that `run` executes afterwards.
    subprocess.run(command, cwd=root, env=env, check=True, stdout=sys.stderr)


def link_nvvm(root: Path) -> None:
    # The device link's link-time optimisation loads NVVM from the toolkit's
    # nvvm/lib64, but the nvidia-nvvm wheel installs it as lib/libnvvm.so.4.
    link = site_packages(root) / CUDA_TOOLKIT / "nvvm" / "lib64" / "libnvvm.so"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(Path("..") / ".." / "lib" / "libnvvm.so.4")


def setup(root: Path, env: Mapping[str, str], component: str) -> None:
    marker = ready_marker(root, component)
    marker.unlink(missing_ok=True)
    venv = root / ".venv"
    if not (venv / "bin" / "python").is_file():
        expected = ".".join(toolchains.pinned(root, "python").split(".")[:2])
        if f"{sys.version_info[0]}.{sys.version_info[1]}" != expected:
            raise ValueError(f"Setup requires Python {expected}; run this script with it.")
        checked([sys.executable, "-m", "venv", "--clear", str(venv)], root, env)
    lock, compilers = COMPONENTS[component]
    toolchains.validate(root, env, python_version(root, env), compilers)
    if lock is not None:
        python = str(venv / "bin" / "python")
        install = [python, "-m", "pip", "install", "--require-hashes", "--only-binary=:all:"]
        checked([*install, "-r", lock], root, env)
    if component == "cuda":
        link_nvvm(root)
    marker.parent.mkdir(exist_ok=True)
    marker.write_text(digest(root, component), encoding="ascii")


def run(root: Path, env: Mapping[str, str], component: str, command: list[str]) -> int:
    if is_ready(root, component):
        toolchains.validate(root, env, python_version(root, env), COMPONENTS[component][1])
    else:
        setup(root, env, component)
    executable = shutil.which(command[0], path=env["PATH"])
    if executable is None:
        raise ValueError(f"Command not found in the {component} environment: {command[0]}")
    # Keep the caller's directory, so relative paths mean what was typed.
    return subprocess.run([executable, *command[1:]], env=env).returncode


def clean(root: Path, components: Iterable[str], apply: bool) -> None:
    paths = [root / "build" / name for name in components if (root / "build" / name).exists()]
    for path in paths:
        relative = path.relative_to(root).as_posix()
        listed = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", relative]
        if subprocess.check_output(listed, cwd=root):
            raise ValueError(f"Refusing to remove {relative}: it holds tracked or unignored files.")
    for path in paths:
        if apply:
            shutil.rmtree(path)
        print(f"{'Removed' if apply else 'Would remove'} {path.relative_to(root).as_posix()}")
    if not paths:
        print("No build output to clean.")
    elif not apply:
        print("Dry run only. Repeat with --apply to remove these directories.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("setup", help="create .venv and install a component's tools")
    execute = actions.add_parser("run", help="set a component up if needed, then run a command")
    for subparser in (prepare, execute):
        subparser.add_argument("--component", choices=COMPONENTS, default="tools")
    execute.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    remove = actions.add_parser("clean", help="preview deleting build output")
    remove.add_argument("--component", choices=BUILDS, help="one build tree (default: all)")
    remove.add_argument("--apply", action="store_true", help="delete the listed directories")
    args = parser.parse_args(argv)
    command = []
    if args.action == "run":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            execute.error("provide a command after run --")
    try:
        if args.action == "clean":
            clean(ROOT, [args.component] if args.component else BUILDS, args.apply)
            return 0
        env = environment(ROOT, os.environ, args.component)
        if args.action == "setup":
            setup(ROOT, env, args.component)
            return 0
        return run(ROOT, env, args.component, command)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"bootstrap: {error}", file=sys.stderr)
        return error.returncode if isinstance(error, subprocess.CalledProcessError) else 1


if __name__ == "__main__":
    sys.exit(main())
