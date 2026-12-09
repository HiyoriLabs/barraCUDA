# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/bootstrap.py, the one entry point for local runs, hooks and CI.

A component that looks ready but is not would lint, build or test with stale
or missing packages, and a command that found another environment's tools
would check something other than what CI checks. The tests cover when a
component is set up again, what setup installs, which tools a command finds,
and what `clean` agrees to delete.

The unit tests call bootstrap in process on a scratch worktree, with stand-in
GNU compilers and a stand-in interpreter that records the environments it
creates and the locks it installs. The integration tests run the command
line; one builds a real virtual environment from a local wheel. Nothing here
contacts the network.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "bootstrap.py"
sys.path.insert(0, str(REPO / "tools"))

import bootstrap  # noqa: E402

PYTHON = platform.python_version()
MINOR = ".".join(PYTHON.split(".")[:2])
GCC_13 = "gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
GFORTRAN_13 = "GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
# Records `-m venv` and `-m pip` calls, and answers the version probe.
STAND_IN_PYTHON = r"""
import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
if args[:1] == ["-c"]:
    print(os.environ["STAND_IN_VERSION"])
    sys.exit()
with open(os.environ["STAND_IN_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps([sys.argv[0], *args]) + "\n")
if args[:2] == ["-m", "venv"]:
    venv = Path(args[-1])
    if "--clear" in args and venv.exists():
        shutil.rmtree(venv)
    (venv / "bin").mkdir(parents=True)
    shutil.copy2(__file__, venv / "bin" / "python")
else:
    sys.exit(int(os.environ.get("STAND_IN_PIP_STATUS", "0")))
"""


def stand_in(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "worktree"
    (root / "tools").mkdir(parents=True)
    for name in ("bootstrap.py", "toolchains.py"):
        shutil.copy2(REPO / "tools" / name, root / "tools")
    (root / ".python-version").write_text(PYTHON + "\n")
    (root / ".gcc-version").write_text("13\n")
    (root / "requirements").mkdir()
    for component in ("tools", "cpu", "cuda"):
        (root / "requirements" / f"{component}.txt").write_text(f"# the {component} lock\n")
    (root / "bin").mkdir()
    for compiler in ("gcc", "g++", "gcov"):
        stand_in(root / "bin" / compiler, f"#!/bin/sh\necho '{GCC_13}'\n")
    stand_in(root / "bin" / "gfortran", f"#!/bin/sh\necho '{GFORTRAN_13}'\n")
    stand_in(tmp_path / "python3", f"#!{sys.executable}\n{STAND_IN_PYTHON}")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python3"))
    return root


def environment(root: Path, component: str = "tools", **variables: str) -> dict[str, str]:
    """What bootstrap gives a command, from a minimal inherited environment."""
    inherited = {
        "PATH": os.pathsep.join([str(root / "bin"), "/usr/bin", "/bin"]),
        "STAND_IN_LOG": str(root.parent / "calls.jsonl"),
        "STAND_IN_VERSION": PYTHON,
        **variables,
    }
    return bootstrap.environment(root, inherited, component)


def calls(root: Path) -> list[list[str]]:
    """The interpreter's venv and pip calls since the last look."""
    log = root.parent / "calls.jsonl"
    if not log.exists():
        return []
    lines = log.read_text().splitlines()
    log.unlink()
    return [json.loads(line) for line in lines]


def created(root: Path) -> list[str]:
    return [sys.executable, "-m", "venv", "--clear", str(root / ".venv")]


def installed(root: Path, component: str) -> list[str]:
    python = str(root / ".venv" / "bin" / "python")
    lock = f"requirements/{component}.txt"
    return [python, "-m", "pip", "install", "--require-hashes", "--only-binary=:all:", "-r", lock]


def test_setup_creates_the_environment_and_installs_hash_checked_wheels(worktree: Path) -> None:
    bootstrap.setup(worktree, environment(worktree, "cpu"), "cpu")

    assert calls(worktree) == [created(worktree), installed(worktree, "cpu")]
    assert bootstrap.is_ready(worktree, "cpu")
    assert not bootstrap.is_ready(worktree, "tools")


def test_the_reference_checks_gfortran_and_installs_nothing(worktree: Path) -> None:
    stand_in(worktree / "bin" / "gfortran", "#!/bin/sh\necho 'GNU Fortran (GCC) 12.4.0'\n")
    strict = {"BARRACUDA_REQUIRE_PARITY": "1"}

    bootstrap.setup(worktree, environment(worktree, "cpu", **strict), "cpu")
    with pytest.raises(ValueError, match="^gfortran parity requires 13; found 12"):
        bootstrap.setup(worktree, environment(worktree, "reference", **strict), "reference")
    stand_in(worktree / "bin" / "gfortran", f"#!/bin/sh\necho '{GFORTRAN_13}'\n")
    bootstrap.setup(worktree, environment(worktree, "reference", **strict), "reference")

    assert calls(worktree) == [created(worktree), installed(worktree, "cpu")]
    assert bootstrap.is_ready(worktree, "reference")


def test_run_sets_a_component_up_once_and_keeps_the_callers_directory(
    worktree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    (tmp_path / "caller").mkdir()
    monkeypatch.chdir(tmp_path / "caller")
    env = environment(worktree)

    assert bootstrap.run(worktree, env, "tools", ["sh", "-c", "pwd; exit 7"]) == 7
    assert bootstrap.run(worktree, env, "tools", ["sh", "-c", "pwd"]) == 0

    assert calls(worktree) == [created(worktree), installed(worktree, "tools")]
    assert capfd.readouterr().out == f"{os.getcwd()}\n" * 2


@pytest.mark.parametrize(
    ("edited", "stale"),
    [
        ("requirements/cpu.txt", ["cpu"]),
        (".python-version", ["tools", "cpu"]),
        (".gcc-version", ["tools", "cpu"]),
        ("tools/bootstrap.py", ["tools", "cpu"]),
        ("tools/toolchains.py", ["tools", "cpu"]),
    ],
)
def test_an_edited_lock_pin_or_tool_sets_up_what_it_affects_again(
    worktree: Path, edited: str, stale: list[str]
) -> None:
    for component in ("tools", "cpu"):
        bootstrap.setup(worktree, environment(worktree, component), component)
    calls(worktree)
    with (worktree / edited).open("a") as file:
        file.write("\n")

    for component in ("tools", "cpu"):
        bootstrap.run(worktree, environment(worktree, component), component, ["true"])

    assert calls(worktree) == [installed(worktree, component) for component in stale]


@pytest.mark.parametrize("damage", ["deleted", "lost its interpreter"])
def test_a_new_environment_needs_every_component_set_up_again(worktree: Path, damage: str) -> None:
    for component in ("tools", "cpu"):
        bootstrap.setup(worktree, environment(worktree, component), component)
    calls(worktree)
    if damage == "deleted":
        shutil.rmtree(worktree / ".venv")
    else:
        # As when the base interpreter that .venv links to is removed.
        (worktree / ".venv" / "bin" / "python").unlink()

    bootstrap.run(worktree, environment(worktree), "tools", ["true"])

    assert calls(worktree) == [created(worktree), installed(worktree, "tools")]
    assert not bootstrap.is_ready(worktree, "cpu")


def test_only_the_pinned_python_creates_the_environment(worktree: Path) -> None:
    (worktree / ".python-version").write_text("3.0.1\n")

    with pytest.raises(
        ValueError, match=r"^Setup requires Python 3\.0; run this script with it\.$"
    ):
        bootstrap.setup(worktree, environment(worktree), "tools")
    assert not (worktree / ".venv").exists()


def test_an_environment_on_another_python_minor_is_refused(worktree: Path) -> None:
    bootstrap.setup(worktree, environment(worktree), "tools")
    other = f"{sys.version_info[0]}.{sys.version_info[1] + 1}.0"
    message = (
        f".venv runs Python {other}, but the locks are for {PYTHON}. "
        "Delete .venv and run setup again."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        bootstrap.run(worktree, environment(worktree, STAND_IN_VERSION=other), "tools", ["true"])


def test_a_patch_release_mismatch_only_warns(worktree: Path, capfd: pytest.CaptureFixture) -> None:
    bootstrap.setup(worktree, environment(worktree), "tools")
    patched = environment(worktree, STAND_IN_VERSION=f"{MINOR}.99")

    assert bootstrap.run(worktree, patched, "tools", ["true"]) == 0
    assert f"Python parity requires {PYTHON}; found {MINOR}.99." in capfd.readouterr().err


def test_a_failed_install_leaves_the_component_unready(worktree: Path) -> None:
    bootstrap.setup(worktree, environment(worktree), "tools")

    with pytest.raises(subprocess.CalledProcessError) as failure:
        bootstrap.setup(worktree, environment(worktree, STAND_IN_PIP_STATUS="3"), "tools")

    assert failure.value.returncode == 3
    assert not bootstrap.is_ready(worktree, "tools")


def test_commands_find_this_worktrees_tools_first(worktree: Path) -> None:
    inherited = {
        "PATH": os.pathsep.join(["/other/.venv/bin", "/usr/bin"]),
        "VIRTUAL_ENV": "/other/.venv",
        "PYTHONHOME": "/other",
        "PYTHONPATH": "/other/lib",
        "PIP_TARGET": "/other/target",
        "PIP_PREFIX": "/other",
        "PIP_USER": "1",
        "HOME": "/home/developer",
    }

    assert bootstrap.environment(worktree, inherited, "tools") == {
        "PATH": os.pathsep.join([str(worktree / ".venv" / "bin"), "/usr/bin"]),
        "VIRTUAL_ENV": str(worktree / ".venv"),
        "HOME": "/home/developer",
    }


def test_cuda_commands_find_the_locked_toolkit(
    worktree: Path, capfd: pytest.CaptureFixture
) -> None:
    bootstrap.setup(worktree, environment(worktree, "cuda"), "cuda")
    # Where NVIDIA's cuda-toolkit wheels install it.
    toolkit = worktree / ".venv" / "lib" / f"python{MINOR}" / "site-packages" / "nvidia" / "cu13"
    (toolkit / "bin").mkdir(parents=True)
    stand_in(toolkit / "bin" / "nvcc", "#!/bin/sh\necho toolkit nvcc\n")
    stand_in(worktree / "bin" / "nvcc", "#!/bin/sh\necho host nvcc\n")
    env = environment(worktree, "cuda")

    assert bootstrap.run(worktree, env, "cuda", ["nvcc"]) == 0
    assert capfd.readouterr().out == "toolkit nvcc\n"
    assert env["CUDACXX"] == str(toolkit / "bin" / "nvcc")
    assert env["CUDAToolkit_ROOT"] == str(toolkit)


def test_cuda_setup_links_nvvm_where_the_device_link_loads_it(worktree: Path) -> None:
    bootstrap.setup(worktree, environment(worktree, "cuda"), "cuda")
    # Where the nvidia-nvvm wheel installs it.
    toolkit = worktree / ".venv" / "lib" / f"python{MINOR}" / "site-packages" / "nvidia" / "cu13"
    (toolkit / "lib").mkdir(parents=True)
    (toolkit / "lib" / "libnvvm.so.4").write_text("NVVM")
    # As when a changed lock sets the component up again.
    bootstrap.setup(worktree, environment(worktree, "cuda"), "cuda")

    assert (toolkit / "nvvm" / "lib64" / "libnvvm.so").read_text() == "NVVM"


def test_a_command_missing_from_the_environment_is_reported(worktree: Path) -> None:
    with pytest.raises(ValueError, match="^Command not found in the tools environment: nosuch$"):
        bootstrap.run(worktree, environment(worktree), "tools", ["nosuch"])


@pytest.fixture
def builds(worktree: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Git hooks export variables such as GIT_DIR and GIT_INDEX_FILE that would
    # point these Git commands at the repository being committed to.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    shutil.copy2(REPO / ".gitignore", worktree)
    subprocess.run(["git", "init", "--quiet"], cwd=worktree, check=True)
    for component in ("reference", "cpu"):
        (worktree / "build" / component / "release").mkdir(parents=True)
        (worktree / "build" / component / "release" / "CMakeCache.txt").write_text("")
    return worktree


def test_clean_lists_build_trees_until_told_to_apply(
    builds: Path, capsys: pytest.CaptureFixture
) -> None:
    bootstrap.clean(builds, bootstrap.BUILDS, apply=False)
    assert (builds / "build" / "reference").is_dir() and (builds / "build" / "cpu").is_dir()
    bootstrap.clean(builds, ["cpu"], apply=True)
    assert (builds / "build" / "reference").is_dir() and not (builds / "build" / "cpu").exists()
    bootstrap.clean(builds, bootstrap.BUILDS, apply=True)
    bootstrap.clean(builds, bootstrap.BUILDS, apply=True)

    assert capsys.readouterr().out == (
        "Would remove build/reference\n"
        "Would remove build/cpu\n"
        "Dry run only. Repeat with --apply to remove these directories.\n"
        "Removed build/cpu\n"
        "Removed build/reference\n"
        "No build output to clean.\n"
    )


def test_clean_refuses_to_remove_tracked_files(builds: Path) -> None:
    subprocess.run(["git", "add", "--force", "build/cpu"], cwd=builds, check=True)
    message = "Refusing to remove build/cpu: it holds tracked or unignored files."

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        bootstrap.clean(builds, bootstrap.BUILDS, apply=True)
    assert (builds / "build" / "reference").is_dir() and (builds / "build" / "cpu").is_dir()


@pytest.fixture
def cli(worktree: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(bootstrap, "ROOT", worktree)
    monkeypatch.setenv("PATH", os.pathsep.join([str(worktree / "bin"), "/usr/bin", "/bin"]))
    monkeypatch.setenv("STAND_IN_LOG", str(worktree.parent / "calls.jsonl"))
    monkeypatch.setenv("STAND_IN_VERSION", PYTHON)
    return worktree


def test_main_runs_a_command_after_setting_its_component_up(cli: Path) -> None:
    assert bootstrap.main(["run", "--", "sh", "-c", "exit 5"]) == 5
    assert bootstrap.main(["setup", "--component", "cpu"]) == 0
    assert bootstrap.main(["run", "--component", "cpu", "true"]) == 0

    assert calls(cli) == [created(cli), installed(cli, "tools"), installed(cli, "cpu")]


def test_main_reports_errors_without_a_traceback(
    cli: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    assert bootstrap.main(["run", "nosuch"]) == 1
    monkeypatch.setenv("STAND_IN_PIP_STATUS", "3")
    assert bootstrap.main(["setup", "--component", "cpu"]) == 3
    # A host without gfortran, such as a laptop outside the toolchain container.
    monkeypatch.setenv("PATH", str(cli / "bin"))
    (cli / "bin" / "gfortran").unlink()
    assert bootstrap.main(["setup", "--component", "reference"]) == 1

    errors = [line for line in capfd.readouterr().err.splitlines() if line.startswith("bootstrap:")]
    assert errors == [
        "bootstrap: Command not found in the tools environment: nosuch",
        f"bootstrap: Command '{installed(cli, 'cpu')}' returned non-zero exit status 3.",
        "bootstrap: [Errno 2] No such file or directory: 'gfortran'",
    ]


@pytest.mark.parametrize("argv", [["run"], ["run", "--"], ["run", "--component", "cpu"]])
def test_run_without_a_command_is_a_usage_error(
    argv: list[str], capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as usage:
        bootstrap.main(argv)

    assert usage.value.code == 2
    assert capsys.readouterr().err.endswith("error: provide a command after run --\n")


def test_clean_sets_nothing_up(cli: Path, builds: Path) -> None:
    assert bootstrap.main(["clean", "--component", "cpu", "--apply"]) == 0

    assert not (builds / "build" / "cpu").exists()
    assert (builds / "build" / "reference").is_dir()
    assert not (builds / ".venv").exists()


def test_the_script_runs_from_any_directory(tmp_path: Path) -> None:
    usage = subprocess.run(
        [sys.executable, str(TOOL), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert usage.returncode == 0, usage.stderr
    assert "{setup,run,clean}" in usage.stdout


def wheel(directory: Path) -> Path:
    """A wheel whose console script prints its directory and exits with its argument."""
    info = "stand_in_tool-1.0.dist-info"
    files = {
        "stand_in_tool.py": (
            "import os, sys\n\n\ndef main():\n    print(os.getcwd())\n    return int(sys.argv[1])\n"
        ),
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: stand-in-tool\nVersion: 1.0\n",
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
        f"{info}/entry_points.txt": "[console_scripts]\nstand-in-tool = stand_in_tool:main\n",
    }
    record = []
    for name, text in files.items():
        sha = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=")
        record.append(f"{name},sha256={sha.decode()},{len(text.encode())}\n")
    files[f"{info}/RECORD"] = "".join(record) + f"{info}/RECORD,,\n"
    path = directory / "stand_in_tool-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def test_command_line_builds_a_real_environment_once(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    (root / "tools").mkdir(parents=True)
    for name in ("bootstrap.py", "toolchains.py"):
        shutil.copy2(REPO / "tools" / name, root / "tools")
    (root / ".python-version").write_text(PYTHON + "\n")
    (root / ".gcc-version").write_text("13\n")
    (tmp_path / "wheels").mkdir()
    sha = hashlib.sha256(wheel(tmp_path / "wheels").read_bytes()).hexdigest()
    lock = root / "requirements" / "tools.txt"
    lock.parent.mkdir()
    lock.write_text(f"stand-in-tool==1.0 \\\n    --hash=sha256:{sha}\n")
    caller = tmp_path / "caller"
    caller.mkdir()
    env = {
        **os.environ,
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(tmp_path / "wheels"),
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }

    def run(status: int) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, str(root / "tools" / "bootstrap.py"), "run", "--"]
        return subprocess.run(
            [*command, "stand-in-tool", str(status)],
            cwd=caller,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )

    first = run(7)
    second = run(0)
    lock.write_text(lock.read_text() + "# Any change to the lock sets the component up again.\n")
    third = run(0)

    assert (first.returncode, first.stdout) == (7, f"{caller}\n"), first.stderr
    assert "-m venv --clear" in first.stderr and "-m pip install" in first.stderr
    assert (second.returncode, second.stdout, second.stderr) == (0, f"{caller}\n", "")
    assert "-m venv" not in third.stderr and "-m pip install" in third.stderr, third.stderr
