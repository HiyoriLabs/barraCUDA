# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/perf_chart.py, which draws the README's performance charts.

A chart that drew a bar out of scale, took a failed run for a speed-up, hid a
machine whose output differs from SWAN's, or rewrote the README outside its
markers would show readers something the measurements don't say.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import perf_chart  # noqa: E402

# A reference CPU whose serial SWAN takes 30 s in calm and 60 s in wind, so
# that one of its threads, back to back, runs 120 and 60 simulations an hour.
UNIT = {"cpu": "Intel Core i9-13900H", "serial_s": {"calm": 30.0, "wind": 60.0}}


def report(gpu: str = "NVIDIA GeForce RTX 4090", platform: str = "linux") -> dict[str, Any]:
    """A community_bench.py report, schema 1, of two cases."""

    def case(serial: float, openmp: float, cuda: float) -> dict[str, Any]:
        return {
            "swan_serial_s": serial,
            "swan_openmp_s": openmp,
            "openmp_threads": 32,
            "bcuda_cuda_s": [cuda, cuda, cuda],
            "gpu_ensemble": {"runs": 20, "makespan_s": 10.0, "mps": True},
            "cpu_ensemble": {"runs": 32, "makespan_s": 64.0},
        }

    return {
        "schema": 1,
        "date": "2026-12-07",
        "platform": platform,
        "cpu": {"model": "AMD Ryzen 9 7950X 16-Core Processor", "cores": 16, "threads": 32},
        "gpu": {"name": gpu, "vram_mib": 24564},
        "results": {"calm": case(20.0, 5.0, 2.0), "wind": case(40.0, 10.0, 2.5)},
        "parity": {"identical": True, "runs_compared": 12},
    }


def bars(svg: str) -> list[tuple[float, float]]:
    """Each bar's value and drawn width."""
    return [
        (float(value), float(width))
        for value, width in re.findall(r'data-value="([^"]+)"[^>]*width="([^"]+)"', svg)
    ]


def legend(svg: str) -> dict[str, str]:
    """Each legend entry's fill, by its name."""
    return {
        name: fill
        for fill, name in re.findall(r'height="12" fill="([^"]+)"/><text[^>]*>([^<]+)</text>', svg)
    }


def test_study_chart_draws_each_bar_to_one_scale() -> None:
    study = json.loads((REPO / "docs" / "performance" / "study.json").read_text())
    svg = perf_chart.study_chart(study)
    drawn = bars(svg)
    assert len(drawn) == 10
    # One scale for every bar: the chart's width over its end, 20x. Widths
    # are written to 0.1 px.
    scale = perf_chart.BAR_W / perf_chart.nice_max(max(value for value, _ in drawn))
    assert all(abs(width - value * scale) < 0.1 for value, width in drawn)
    # The large run's ratios are the serial time over each configuration's,
    # and each panel's serial SWAN is its 1x.
    assert "19.6×" in svg and "11.9×" in svg and "0.66×" in svg and svg.count(">1.00×<") == 2
    # Each of the large run's bars shows the time behind its speed-up.
    assert "> 323 s<" in svg and "> 16.5 s<" in svg
    assert re.search(r'data-value="19\.57"', svg)
    assert "url(#stripes)" in svg and "prefers-color-scheme:dark" in svg


def test_the_legend_names_each_colour_the_bars_use() -> None:
    study = perf_chart.study_chart(
        json.loads((REPO / "docs" / "performance" / "study.json").read_text())
    )
    by_gpu = perf_chart.gpu_chart([perf_chart.machine(report(), UNIT)], UNIT)
    for svg in (study, by_gpu):
        used = set(re.findall(r'class="bar"[^>]*fill="([^"]+)"', svg))
        assert set(legend(svg).values()) == used
    assert legend(study)["Fortran SWAN, MPI: output differs"] == "url(#stripes)"
    assert legend(by_gpu)["Fortran SWAN, OpenMP"] == perf_chart.FILLS["swan-omp"]


def test_scale_and_ticks_end_on_round_numbers() -> None:
    assert perf_chart.nice_max(19.57) == 20
    assert perf_chart.nice_max(11.88) == 15
    assert perf_chart.nice_max(1.0) == 1
    assert perf_chart.nice_max(0.66) == pytest.approx(0.8)
    assert perf_chart.tick_step(20) == 5
    assert perf_chart.tick_step(1) == pytest.approx(0.2)
    assert perf_chart.tick(2.5) == "2.5×" and perf_chart.tick(10.0) == "10×"


def test_machine_takes_each_speed_up_over_the_reference_in_both_cases() -> None:
    row = perf_chart.machine(report(), UNIT)
    # Each over one serial run on the reference CPU, per case, then their
    # geometric mean: serial 30 / 20 and 60 / 40; OpenMP 30 / 5 and 60 / 10;
    # the GPU 30 / 2 and 60 / 2.5.
    assert row["one_serial"] == pytest.approx(1.5)
    assert row["one_openmp"] == pytest.approx(6.0) and row["openmp_threads"] == 32
    assert row["one_gpu"] == pytest.approx((15 * 24) ** 0.5)
    # 20 runs in 10 s, 7,200 an hour, and 32 in 64 s, 1,800 an hour, each
    # over a reference thread's 120 and 60 an hour.
    assert row["many_gpu"] == pytest.approx((60 * 120) ** 0.5)
    assert row["many_cpu"] == pytest.approx((15 * 30) ** 0.5)
    # The times and rates beside the bars are the cases' geometric means.
    assert row["serial_s"] == pytest.approx((20 * 40) ** 0.5)
    assert row["gpu_rate"] == pytest.approx(7200) and row["cpu_rate"] == pytest.approx(1800)
    assert row["gpu"] == "GeForce RTX 4090" and row["cpu"] == "AMD Ryzen 9 7950X"
    assert row["vram_gib"] == 24 and row["platform"] == "Linux" and row["parity"] is True


def test_the_committed_results_are_over_the_laptops_serial_swan() -> None:
    unit = perf_chart.reference(REPO)
    assert unit["cpu"] == "Intel Core i9-13900H"
    assert unit["serial_s"] == {"calm": 23.57, "wind": 28.66}
    community = REPO / "docs" / "performance" / "community"
    laptop, desktop = (
        perf_chart.machine(json.loads((community / name).read_text()), unit)
        for name in (perf_chart.REFERENCE, "2026-12-06-geforce-rtx-3080-ti-issue-249.json")
    )
    # The laptop's own serial SWAN is the unit; its GPU, 3.287 and 4.580 s.
    assert laptop["one_serial"] == pytest.approx(1.0)
    assert laptop["one_gpu"] == pytest.approx((23.57 / (9.86 / 3) * 28.66 / 4.58) ** 0.5)
    assert shown_all(laptop) == ["1.00×", "3.3×", "6.7×", "6.9×", "35.4×"]
    # Another machine's serial SWAN is over the same unit, not 1x.
    assert desktop["one_serial"] == pytest.approx((23.57 / 11.51 * 28.66 / 14.35) ** 0.5)
    assert shown_all(desktop) == ["2.0×", "12.3×", "7.0×", "24.7×", "7.9×"]


def shown_all(row: dict[str, Any]) -> list[str]:
    keys = ("one_serial", "one_openmp", "one_gpu", "many_cpu", "many_gpu")
    return [perf_chart.shown(row[key]) for key in keys]


def test_a_failed_run_is_no_speed_up() -> None:
    failed = report()
    failed["results"]["wind"]["bcuda_cuda_s"][1] = None
    failed["results"]["calm"]["cpu_ensemble"]["makespan_s"] = None
    row = perf_chart.machine(failed, UNIT)
    assert row["one_gpu"] is None and row["many_cpu"] is None
    # Serial and OpenMP SWAN and the GPU's parallel runs still ran.
    svg = perf_chart.gpu_chart([row], UNIT)
    assert [value for value, _ in bars(svg)] == pytest.approx(
        [1.5, 6.0, (60 * 120) ** 0.5], rel=1e-3
    )
    assert svg.count(">failed</text>") == 2
    assert "> 28.3 s<" in svg and "> 7.07 s<" in svg and "> 7,200 an hour<" in svg
    assert "| 6.0× | failed | failed | 84.9× (MPS) |" in perf_chart.table([row])


def test_other_schemas_are_refused() -> None:
    old = report()
    old["schema"] = 2
    with pytest.raises(ValueError, match="r.json: schema 2, not 1"):
        perf_chart.machine(old, UNIT, "r.json")


def test_failed_runs_unknowns_and_differences_pass_the_check() -> None:
    assert perf_chart.check(report()) == []
    found = report()
    found["results"]["calm"]["bcuda_cuda_s"][0] = None
    found["results"]["wind"]["gpu_ensemble"]["makespan_s"] = None
    found["cpu"] |= {"model": None, "threads": None}
    found["gpu"]["vram_mib"] = None
    found["parity"]["identical"] = False
    assert perf_chart.check(found) == []


DROP = object()


def changed(path: str, value: Any) -> dict[str, Any]:
    """report() with the field at a dotted path set to value, or dropped."""
    found = report()
    *parents, key = path.split(".")
    target = found
    for parent in parents:
        target = target[parent]
    if value is DROP:
        del target[key]
    else:
        target[key] = value
    return found


@pytest.mark.parametrize(
    ("path", "value", "where"),
    [
        ("schema", 2, "schema"),
        ("schema", True, "schema"),
        ("date", "6 December 2026", "date"),
        ("date", "2026-02-30", "date"),
        ("platform", "macos", "platform"),
        ("gpu", DROP, "gpu.name"),
        ("gpu.name", "RTX | 4090", "gpu.name"),
        ("gpu.name", "RTX\n4090", "gpu.name"),
        ("gpu.name", "<img src=x>", "gpu.name"),
        ("gpu.name", "[RTX](https://example.com)", "gpu.name"),
        ("gpu.name", "`RTX`", "gpu.name"),
        ("gpu.name", "R" * 97, "gpu.name"),
        ("gpu.name", " ", "gpu.name"),
        ("gpu.name", "https://example.com", "gpu.name"),
        ("gpu.name", "RTX www.example.com", "gpu.name"),
        ("gpu.name", "WWW.EXAMPLE.COM", "gpu.name"),
        ("gpu.name", "**RTX** 4090", "gpu.name"),
        ("gpu.name", "_RTX_ 4090", "gpu.name"),
        ("gpu.name", "~~RTX~~ 4090", "gpu.name"),
        ("gpu.name", "RTX &amp; 4090", "gpu.name"),
        ("gpu.vram_mib", -1, "gpu.vram_mib"),
        ("cpu.model", "Intel | Core", "cpu.model"),
        ("cpu.model", "user@example.com", "cpu.model"),
        ("cpu.threads", 0, "cpu.threads"),
        ("cpu.threads", DROP, "cpu.threads"),
        ("results.mesh", {}, "results"),
        ("results.calm", DROP, "results"),
        ("results.calm.swan_serial_s", 0, "results.calm.swan_serial_s"),
        ("results.calm.swan_serial_s", -20.0, "results.calm.swan_serial_s"),
        ("results.calm.swan_serial_s", math.nan, "results.calm.swan_serial_s"),
        ("results.calm.swan_serial_s", math.inf, "results.calm.swan_serial_s"),
        ("results.calm.swan_serial_s", "20.0", "results.calm.swan_serial_s"),
        ("results.calm.swan_serial_s", True, "results.calm.swan_serial_s"),
        ("results.wind.swan_openmp_s", DROP, "results.wind.swan_openmp_s"),
        ("results.calm.bcuda_cuda_s", [], "results.calm.bcuda_cuda_s"),
        ("results.calm.bcuda_cuda_s", [2.0, 0.0], "results.calm.bcuda_cuda_s"),
        ("results.calm.openmp_threads", 2.5, "results.calm.openmp_threads"),
        ("results.wind.gpu_ensemble.runs", 0, "results.wind.gpu_ensemble.runs"),
        ("results.wind.cpu_ensemble.makespan_s", -1, "results.wind.cpu_ensemble.makespan_s"),
        ("results.calm.gpu_ensemble.mps", "yes", "results.calm.gpu_ensemble.mps"),
        ("parity.identical", "yes", "parity.identical"),
        ("parity", DROP, "parity.identical"),
    ],
)
def test_the_check_names_each_field_that_the_charts_cannot_take(
    path: str, value: Any, where: str
) -> None:
    errors = perf_chart.check(changed(path, value))
    assert errors and errors[0].startswith(f"{where} should be ")


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("gpu.name", "NVIDIA A100-SXM4-80GB"),
        ("gpu.name", "NVIDIA H100 80GB HBM3"),
        ("gpu.name", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
        ("gpu.name", "NVIDIA RTX 5000 Ada Generation Laptop GPU"),
        ("cpu.model", "Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz"),
        ("cpu.model", "AMD Ryzen 9 7940HS w/ Radeon 780M Graphics"),
        ("cpu.model", "13th Gen Intel(R) Core(TM) i9-13900H"),
    ],
)
def test_real_names_pass_the_check(path: str, name: str) -> None:
    assert perf_chart.check(changed(path, name)) == []


def test_the_check_says_what_each_field_should_be() -> None:
    found = report()
    found["gpu"]["name"] = "RTX | 4090"
    found["results"]["calm"]["swan_serial_s"] = 0
    assert perf_chart.check(found) == [
        "gpu.name should be the GPU's name, as the README's table shows it, at most 96 "
        "letters, digits, spaces and ( ) . + / -, without www.",
        "results.calm.swan_serial_s should be a positive number of seconds, or null for a run "
        "that failed",
    ]
    assert perf_chart.check([found]) == ["results.json should hold a JSON object"]


def test_times_whose_speed_ups_overflow_are_refused() -> None:
    found = report()
    found["results"]["calm"]["bcuda_cuda_s"] = [1e-320] * 3
    assert perf_chart.check(found) == ["the times should give speed-ups that the chart can draw"]


@pytest.mark.parametrize(
    ("model", "short"),
    [
        ("13th Gen Intel(R) Core(TM) i9-13900H", "Intel Core i9-13900H"),
        ("Intel(R) Xeon(R) Platinum 8480+ CPU @ 2.00GHz", "Intel Xeon Platinum 8480+"),
        ("Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz", "Intel Xeon E5-2690 v4"),
        (
            "AMD Ryzen Threadripper PRO 7995WX 96-Cores",
            "AMD Ryzen Threadripper PRO 7995WX 96-Cores",
        ),
        ("AMD EPYC 9654 96-Core Processor", "AMD EPYC 9654"),
    ],
)
def test_processor_names_lose_trademarks_and_clocks(model: str, short: str) -> None:
    assert perf_chart.short_cpu(model) == short


def test_parity_problems_are_shown_on_the_bars_and_in_the_table() -> None:
    differs, unchecked = report(), report("NVIDIA RTX A6000", "windows")
    differs["parity"]["identical"] = False
    unchecked["parity"]["identical"] = None
    unchecked["results"]["calm"]["gpu_ensemble"]["mps"] = False
    rows = [perf_chart.machine(differs, UNIT), perf_chart.machine(unchecked, UNIT)]
    svg = perf_chart.gpu_chart(rows, UNIT)
    # On each of a machine's two GPU bars, and on no SWAN bar.
    assert svg.count('class="bad" font-weight="400"> ✗ output differs') == 2
    assert svg.count('font-weight="400"> parity not checked') == 2
    assert "RTX A6000 · AMD Ryzen 9 7950X (Windows)" in svg
    text = perf_chart.table(rows)
    assert "| **differs** |" in text and "| not checked |" in text and "time-sliced" in text


def make_repo(tmp_path: Path, *reports: dict[str, Any]) -> Path:
    perf = tmp_path / "docs" / "performance"
    (perf / "community").mkdir(parents=True)
    (perf / "study.json").write_text((REPO / "docs" / "performance" / "study.json").read_text())
    for index, data in enumerate(reports):
        (perf / "community" / f"{index}.json").write_text(json.dumps(data))
    if reports:
        reference = REPO / "docs" / "performance" / "community" / perf_chart.REFERENCE
        (perf / "community" / perf_chart.REFERENCE).write_bytes(reference.read_bytes())
    (tmp_path / "README.md").write_text(
        f"# Title\n\nBefore.\n\n{perf_chart.START}\nold\n{perf_chart.END}\n\nAfter.\n"
    )
    return tmp_path


def test_main_writes_the_charts_and_only_the_readme_between_its_markers(tmp_path: Path) -> None:
    slower = report("NVIDIA GeForce RTX 3060")
    slower["results"]["calm"]["bcuda_cuda_s"] = [5.0, 5.0, 5.0]
    root = make_repo(tmp_path, slower, report())
    assert perf_chart.main([], root) == 0
    readme = (root / "README.md").read_text()
    assert readme.startswith("# Title\n\nBefore.\n\n") and readme.endswith("\n\nAfter.\n")
    assert "old" not in readme and "(docs/performance/by-gpu.svg)" in readme
    # The faster GPU comes first, in the table and in the chart.
    assert readme.index("RTX 4090") < readme.index("RTX 3060")
    chart = (root / "docs" / "performance" / "by-gpu.svg").read_text()
    assert chart.index("RTX 4090") < chart.index("RTX 3060")
    assert (root / "docs" / "performance" / "study.svg").exists()
    # A second run changes nothing.
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    perf_chart.main([], root)
    assert files == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_without_results_the_readme_says_so_and_there_is_no_gpu_chart(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    perf_chart.main([], root)
    assert "Results from other GPUs appear here" in (root / "README.md").read_text()
    assert not (root / "docs" / "performance" / "by-gpu.svg").exists()


def test_results_without_the_reference_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_repo(tmp_path, report())
    (root / "docs" / "performance" / "community" / perf_chart.REFERENCE).unlink()
    assert perf_chart.main([], root) == 1
    assert "the reference CPU's result, is missing" in capsys.readouterr().err
    assert not (root / "docs" / "performance" / "by-gpu.svg").exists()


def test_main_charts_no_report_that_fails_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_repo(tmp_path, report(), changed("gpu.name", "RTX | 4090"))
    assert perf_chart.main([], root) == 1
    assert capsys.readouterr().err.startswith("perf_chart: 1.json: gpu.name should be ")
    assert "\nold\n" in (root / "README.md").read_text()
    assert not (root / "docs" / "performance" / "by-gpu.svg").exists()


def test_the_committed_charts_and_readme_are_current(tmp_path: Path) -> None:
    """The repository's own files are what main writes from its data."""
    root = tmp_path / "repo"
    perf = root / "docs" / "performance"
    perf.mkdir(parents=True)
    for path in (REPO / "docs" / "performance").rglob("*"):
        target = root / path.relative_to(REPO)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.write_bytes(path.read_bytes())
    (perf / "community").mkdir(exist_ok=True)
    (root / "README.md").write_bytes((REPO / "README.md").read_bytes())
    before = copy.deepcopy({p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
    perf_chart.main([], root)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
