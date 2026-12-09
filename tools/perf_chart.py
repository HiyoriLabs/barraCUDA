# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Draws the README's performance charts, as SVG, from docs/performance/.

- study.json: #132's speed-ups on one laptop, as docs/benchmarks.md reports
  them, drawn as study.svg.
- community/*.json: one machine's tools/community_bench.py report each
  (schema 1), drawn as by-gpu.svg, each machine's bars under its name, and
  written as the README's table between its by-gpu markers. A report must
  pass check(), which tools/community_bench.py runs on its own report too.
  Every machine's bars are over one unit: serial SWAN on REFERENCE's CPU.

After adding a result, from the repository root:

    python3 tools/perf_chart.py

Each chart is a card with its own background, light or dark as the viewer's
system prefers, so that its text stays readable on either GitHub theme.
"""

from __future__ import annotations

import datetime
import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[1]
START = "<!-- performance:by-gpu:start -->"
END = "<!-- performance:by-gpu:end -->"
# The README's study-size cases, tools/community_bench.py's CASES, which the
# by-GPU chart says that every machine ran.
CASES = ("calm", "wind")
# A GPU's or CPU's name, as the README's table shows it (short_gpu,
# short_cpu): no longer than the longest name that NVML gives a GPU, and of
# characters that can't end a cell or read as markup, an entity or a link.
NAME_LIMIT = 96
SHOWN = re.compile(r"[A-Za-z0-9 ().+/-]+")
MISSING = object()
# The by-GPU chart's 1x: serial SWAN on this report's CPU, an Intel Core
# i9-13900H laptop's, measured once, so that every machine shares one scale.
REFERENCE = "2026-12-06-rtx-5000-ada-laptop.json"

# BarraCUDA in the logo's colours: the GPU in its sunset, the CPU backend in
# its foam. Fortran SWAN in greys: serial light, OpenMP dark, and MPI
# striped, as its output differs from serial SWAN's.
FILLS = {
    "gpu": "#f06028",
    "bcuda-cpu": "#5ad2e6",
    "swan": "#94a3b8",
    "swan-omp": "#475569",
    "swan-inexact": "url(#stripes)",
}
# A line a program, in aligned columns.
STUDY_LEGEND = [
    [
        ("swan", "Fortran SWAN, serial"),
        ("swan-omp", "Fortran SWAN, OpenMP"),
        ("swan-inexact", "Fortran SWAN, MPI: output differs"),
    ],
    [("bcuda-cpu", "BarraCUDA, CPU"), ("gpu", "BarraCUDA, GPU")],
]
GPU_LEGEND = [
    [("swan", "Fortran SWAN, serial"), ("swan-omp", "Fortran SWAN, OpenMP")],
    [("gpu", "BarraCUDA, GPU")],
]
STYLE = (
    ".card{fill:#ffffff;stroke:#d1d9e0}.t{fill:#1f2328}.m{fill:#59636e}.g{stroke:#d1d9e0}"
    ".one{stroke:#59636e}.bad{fill:#cf222e}"
    "@media (prefers-color-scheme:dark){.card{fill:#0d1117;stroke:#3d444d}.t{fill:#f0f6fc}"
    ".m{fill:#9198a1}.g{stroke:#3d444d}.one{stroke:#9198a1}.bad{fill:#ff7b72}}"
)
HALO = (
    ".h{paint-order:stroke;stroke:#ffffff;stroke-width:4px;stroke-linejoin:round}"
    "@media (prefers-color-scheme:dark){.h{stroke:#0d1117}}"
)
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
CHAR = 6.9  # a 12 px character's width, for laying out the labels
BAR_W, VALUE_W, PITCH, BAR_H = 440.0, 150.0, 24, 16


def shown(value: float) -> str:
    return f"{value:.2f}×" if value < 2 else f"{value:.1f}×"


def seconds(value: float) -> str:
    return f"{value:,.0f} s" if value >= 100 else f"{value:.3g} s"


def tick(value: float) -> str:
    return f"{value:g}×"


def nice_max(value: float) -> float:
    """The scale's end: the first of 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 and 10
    times a power of ten at or above value."""
    power = 10.0 ** math.floor(math.log10(value))
    return next(m * power for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * power >= value)


def tick_step(end: float) -> float:
    """The ticks' spacing: 1, 2, 2.5 or 5 times a power of ten, for 3 to 6
    ticks after zero."""
    power = 10.0 ** math.floor(math.log10(end))
    for scale in (power / 10, power):
        for m in (1, 2, 2.5, 5):
            if end / (m * scale) <= 6:
                return m * scale
    return power  # pragma: no cover - (power / 10) * 5 always gives at most 6


def wrap(text: str, width: float) -> list[str]:
    """Words in lines of at most width pixels."""
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width / CHAR:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def chart(
    title: str,
    subtitle: str,
    panels: Sequence[Mapping[str, Any]],
    footnote: str,
    legend: Sequence[Sequence[tuple[str, str]]],
    halo: bool = False,
) -> str:
    """Horizontal bars on one linear scale, a group a panel, with a dashed
    line at 1x: the baseline that each panel's bars are a speed-up over. A
    panel has a "title", a "baseline", optionally a line that says how to
    read its bars ("explain"), and its "bars". halo, if true, rings the text
    after each bar in the card's colour, so that the grid lines it crosses
    don't cut it.

    A panel's item is a bar, a mapping of "label", "value" (None for a run
    that failed), "kind" (a key of FILLS) and, optionally, "detail", the
    measurement behind a value, "note" and "bad", which draws the note in the
    colour of a problem; or a mapping of "heading" alone, which names the bars
    after it."""
    items = [item for panel in panels for item in panel["bars"]]
    bars = [item for item in items if "heading" not in item]

    def tail(bar: Mapping[str, Any]) -> list[str]:
        """The texts after a bar: its value, then its detail and note."""
        if bar["value"] is None:
            return ["failed", *filter(None, [bar.get("note")])]
        return [shown(bar["value"]), *filter(None, [bar.get("detail"), bar.get("note")])]

    label_w = min(440.0, max(200.0, max(len(bar["label"]) for bar in bars) * CHAR + 16))
    left = 24 + label_w
    tail_w = max(len(" ".join(tail(bar))) for bar in bars) * CHAR + 16
    width = left + BAR_W + max(VALUE_W, tail_w)
    values = [item["value"] for item in items if item.get("value") is not None]
    end = nice_max(max([1.0, *values]))
    step = tick_step(end)

    def x(value: float) -> float:
        return left + BAR_W * value / end

    body: list[str] = []
    y = 32.0
    body.append(
        f'<text class="t" x="24" y="{y:.0f}" font-size="18" font-weight="600">{escape(title)}</text>'
    )
    for line in wrap(subtitle, width - 48):
        y += 18
        body.append(f'<text class="m" x="24" y="{y:.0f}" font-size="12">{escape(line)}</text>')
    columns = [
        max(17 + len(entries[i][1]) * CHAR + 16 for entries in legend if i < len(entries))
        for i in range(max(len(entries) for entries in legend))
    ]
    y += 4
    for entries in legend:
        y += 20
        for i, (kind, name) in enumerate(entries):
            at = 24 + sum(columns[:i])
            body.append(
                f'<rect x="{at:.0f}" y="{y - 10:.0f}" width="12" height="12" fill="{FILLS[kind]}"/>'
                f'<text class="t" x="{at + 17:.0f}" y="{y:.0f}" font-size="12">{escape(name)}</text>'
            )
    rows: list[str] = []
    spans: list[tuple[float, float]] = []  # each run of bars, which the grid crosses
    for panel in panels:
        y += 34
        rows.append(
            f'<text class="t" x="24" y="{y:.0f}" font-size="13" font-weight="600">{escape(panel["title"])}</text>'
        )
        lines = wrap(f"1× = {panel['baseline']}", width - 48)
        lines += wrap(panel.get("explain", ""), width - 48)
        for i, line in enumerate(lines):
            y += 16 if i else 17
            rows.append(f'<text class="m" x="24" y="{y:.0f}" font-size="12">{escape(line)}</text>')
        y += 8
        start: float | None = None
        for bar in panel["bars"]:
            if "heading" in bar:
                if start is not None:
                    spans.append((start, y))
                start = None
                rows.append(
                    f'<text class="t" x="24" y="{y + 18:.0f}" font-size="12" font-weight="600">'
                    f"{escape(bar['heading'])}</text>"
                )
                y += 26
                continue
            start = y if start is None else start
            value, mid = bar["value"], y + PITCH / 2
            rows.append(
                f'<text class="t" x="{left - 10:.0f}" y="{mid + 4:.0f}" font-size="12" '
                f'text-anchor="end">{escape(bar["label"])}</text>'
            )
            text = "failed" if value is None else shown(value)
            if value is not None:
                rows.append(
                    f'<rect class="bar" data-value="{value:.4g}" x="{left:.0f}" y="{mid - BAR_H / 2:.0f}" '
                    f'width="{x(value) - left:.1f}" height="{BAR_H}" rx="2" fill="{FILLS[bar["kind"]]}"/>'
                )
            note, detail = bar.get("note"), bar.get("detail")
            after = x(value) if value is not None else left
            rows.append(
                f'<text class="{"t h" if halo else "t"}" x="{after + 6:.1f}" y="{mid + 4:.0f}" '
                'font-size="12" font-weight="600">'
                f"{escape(text)}"
                + (
                    f'<tspan class="m" font-weight="400"> {escape(detail)}</tspan>'
                    if detail and value is not None
                    else ""
                )
                + (
                    f'<tspan class="{"bad" if bar.get("bad") else "m"}" font-weight="400"> {escape(note)}</tspan>'
                    if note
                    else ""
                )
                + "</text>"
            )
            y += PITCH
        if start is not None:
            spans.append((start, y))
    bottom = y + 4
    ticks = [step * i for i in range(int(round(end / step)) + 1)]
    grid = [
        f'<line class="g" x1="{x(t):.1f}" y1="{a:.0f}" x2="{x(t):.1f}" y2="{b:.0f}"/>'
        for t in ticks
        for a, b in spans
    ]
    grid += [
        f'<text class="m" x="{x(t):.1f}" y="{bottom + 16:.0f}" font-size="11" text-anchor="middle">{tick(t)}</text>'
        for t in ticks
    ]
    grid += [
        f'<line class="one" x1="{x(1):.1f}" y1="{a:.0f}" x2="{x(1):.1f}" y2="{b:.0f}" stroke-dasharray="4 3"/>'
        for a, b in spans
    ]
    y = bottom + 16
    foot: list[str] = []
    for line in wrap(footnote, width - 48):
        y += 18
        foot.append(f'<text class="m" x="24" y="{y:.0f}" font-size="11">{escape(line)}</text>')
    height = y + 18
    summary = "; ".join(
        f"{panel['title']}: "
        + ", ".join(
            f"{bar['heading']}:" if "heading" in bar else " ".join([bar["label"], *tail(bar)])
            for bar in panel["bars"]
        )
        for panel in panels
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="{FONT}" role="img">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(summary)}</desc>",
            f"<style>{STYLE}{HALO if halo else ''}</style>",
            '<defs><pattern id="stripes" width="6" height="6" patternUnits="userSpaceOnUse" '
            'patternTransform="rotate(45)"><rect width="6" height="6" fill="#94a3b8"/>'
            '<rect width="3" height="6" fill="#cbd5e1"/></pattern></defs>',
            f'<rect class="card" x="0.5" y="0.5" width="{width - 1:.0f}" height="{height - 1:.0f}" rx="8"/>',
            *body,
            *grid,
            *rows,
            *foot,
            "</svg>",
            "",
        ]
    )


def study_chart(study: Mapping[str, Any]) -> str:
    """study.json's panels: a bar's "ratio" as given, or its "s" as the
    panel's "baseline_s" over it, with its seconds."""
    panels = [
        {
            "title": panel["title"],
            "baseline": panel["baseline"],
            "explain": panel.get("explain", ""),
            "bars": [
                {
                    "label": bar["label"],
                    "value": bar["ratio"] if "ratio" in bar else panel["baseline_s"] / bar["s"],
                    "kind": bar["kind"],
                    "detail": seconds(bar["s"]) if "s" in bar else None,
                }
                for bar in panel["bars"]
            ],
        }
        for panel in study["panels"]
    ]
    return chart(study["title"], study["subtitle"], panels, study["footnote"], STUDY_LEGEND)


def geometric_mean(values: Sequence[float | None]) -> float | None:
    """Over the cases, or None if any case has no value."""
    if not values or any(v is None for v in values):
        return None
    return math.exp(statistics.fmean(math.log(v) for v in values if v is not None))


def short_gpu(name: str) -> str:
    return re.sub(r"^NVIDIA\s+|\s+GPU$", "", name.strip())


def short_cpu(model: str) -> str:
    """The processor's model without trademarks, generation, the word CPU,
    which an older Xeon's name puts before its model, and clock."""
    model = re.sub(r"\((?:R|TM)\)|®|™|\b\d+(?:st|nd|rd|th) Gen\b|\bCPU\b", "", model)
    model = re.sub(r"\s+(?:@.*|\d+-Core Processor.*|Processor.*)$", "", model)
    return " ".join(model.split())


def per_hour(ensemble: Mapping[str, Any]) -> float | None:
    seconds = ensemble.get("makespan_s")
    return ensemble["runs"] / seconds * 3600.0 if seconds else None


def over(slow: float | None, fast: float | None) -> float | None:
    return slow / fast if slow and fast else None


def reference(root: Path = REPO) -> dict[str, Any]:
    """The unit of the by-GPU chart: REFERENCE's CPU and its serial SWAN
    time in each case."""
    path = root / "docs" / "performance" / "community" / REFERENCE
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "cpu": short_cpu(report["cpu"]["model"]),
        "serial_s": {case: report["results"][case]["swan_serial_s"] for case in CASES},
    }


def machine(
    report: Mapping[str, Any], unit: Mapping[str, Any], name: str = "report"
) -> dict[str, Any]:
    """One machine's row, from a community_bench.py report: its times and
    rates, and each as a speed-up over unit, one serial SWAN run on the
    reference CPU. Each speed-up is the cases' geometric mean, each time the
    same, and None where a run failed."""
    if report.get("schema") != 1:
        raise ValueError(f"{name}: schema {report.get('schema')!r}, not 1")
    results = report["results"]
    cases = list(results)
    first = results[cases[0]]

    def cuda(case: str) -> float | None:
        times = results[case]["bcuda_cuda_s"]
        return statistics.fmean(times) if times and None not in times else None

    def mean_over(
        slow: Callable[[str], float | None], fast: Callable[[str], float | None]
    ) -> float | None:
        return geometric_mean([over(slow(case), fast(case)) for case in cases])

    def one(case: str) -> float:
        return unit["serial_s"][case]

    def a_thread(case: str) -> float:
        """The simulations an hour of one reference thread, back to back."""
        return 3600.0 / unit["serial_s"][case]

    def rate(key: str) -> Callable[[str], float | None]:
        return lambda case: per_hour(results[case][key])

    gpu = report.get("gpu") or {}
    return {
        "gpu": short_gpu(gpu.get("name") or "an NVIDIA GPU"),
        "vram_gib": round(gpu["vram_mib"] / 1024) if gpu.get("vram_mib") else None,
        "cpu": short_cpu(report["cpu"]["model"] or "a CPU"),
        "threads": report["cpu"]["threads"],
        "platform": "Windows" if report["platform"] == "windows" else "Linux",
        "serial_s": geometric_mean([results[c]["swan_serial_s"] for c in cases]),
        "openmp_s": geometric_mean([results[c]["swan_openmp_s"] for c in cases]),
        "gpu_s": geometric_mean([cuda(c) for c in cases]),
        "cpu_rate": geometric_mean([rate("cpu_ensemble")(c) for c in cases]),
        "gpu_rate": geometric_mean([rate("gpu_ensemble")(c) for c in cases]),
        "one_serial": mean_over(one, lambda c: results[c]["swan_serial_s"]),
        "one_openmp": mean_over(one, lambda c: results[c]["swan_openmp_s"]),
        "one_gpu": mean_over(one, cuda),
        "many_cpu": mean_over(rate("cpu_ensemble"), a_thread),
        "many_gpu": mean_over(rate("gpu_ensemble"), a_thread),
        "openmp_threads": first["openmp_threads"],
        "gpu_runs": first["gpu_ensemble"]["runs"],
        "mps": first["gpu_ensemble"]["mps"],
        "cpu_runs": first["cpu_ensemble"]["runs"],
        "parity": report["parity"]["identical"],
        "date": report["date"],
    }


def in_parallel(runs: int, mps: bool) -> str:
    return f"{runs} in parallel" + (" under MPS" if mps else ", time-sliced")


def check(report: Any) -> list[str]:
    """What keeps a community_bench.py report from being a row, if anything:
    each field that machine() reads, of its type, each time positive and
    finite or null for a run that failed; the cases CASES; GPU and CPU names
    that the README's table can show; and speed-ups, over REFERENCE's serial
    SWAN, that the chart can draw.
    tools/community_bench.py checks its own report with this, so a report
    that it accepts is one that the charts take."""
    if not isinstance(report, dict):
        return ["results.json should hold a JSON object"]
    errors: list[str] = []
    named = (
        f"as the README's table shows it, at most {NAME_LIMIT} letters, digits, spaces and "
        "( ) . + / -, without www."
    )
    timed = "a positive number of seconds, or null for a run that failed"

    def need(where: str, ok: bool, what: str) -> None:
        if not ok:
            errors.append(f"{where} should be {what}")

    def get(parent: Any, key: str) -> Any:
        return parent.get(key, MISSING) if isinstance(parent, dict) else MISSING

    def positive(value: Any) -> bool:
        return value is None or (type(value) in (int, float) and 0 < value < math.inf)

    def count(value: Any) -> bool:
        return type(value) is int and value > 0

    def name(value: Any, short: Callable[[str], str]) -> bool:
        if not isinstance(value, str):
            return False
        shown = short(value)
        return (
            len(shown) <= NAME_LIMIT
            and SHOWN.fullmatch(shown) is not None
            and "www." not in shown.lower()
        )

    def date(value: Any) -> bool:
        if not (isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value)):
            return False
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return False
        return True

    need("schema", type(report.get("schema")) is int and report["schema"] == 1, "1")
    need("date", date(report.get("date")), "the run's date, as YYYY-MM-DD")
    need("platform", report.get("platform") in ("linux", "windows"), '"linux" or "windows"')
    gpu, cpu = get(report, "gpu"), get(report, "cpu")
    need("gpu.name", name(get(gpu, "name"), short_gpu), f"the GPU's name, {named}")
    need("gpu.vram_mib", positive(get(gpu, "vram_mib")), "the GPU's memory in MiB, or null")
    model = get(cpu, "model")
    need("cpu.model", model is None or name(model, short_cpu), f"the CPU's model or null, {named}")
    threads = get(cpu, "threads")
    need("cpu.threads", threads is None or count(threads), "the CPU's hardware threads, or null")
    results = get(report, "results")
    cases = isinstance(results, dict) and sorted(results) == sorted(CASES)
    need("results", cases, f"the cases {' and '.join(CASES)}, and no others")
    if cases:
        for case in CASES:
            where, each = f"results.{case}", results[case]
            times = get(each, "bcuda_cuda_s")
            need(
                f"{where}.bcuda_cuda_s",
                isinstance(times, list) and bool(times) and all(positive(t) for t in times),
                f"a list of times, each {timed}",
            )
            for key in ("swan_serial_s", "swan_openmp_s"):
                need(f"{where}.{key}", positive(get(each, key)), timed)
            need(
                f"{where}.openmp_threads",
                count(get(each, "openmp_threads")),
                "a whole number above 0",
            )
            for key in ("gpu_ensemble", "cpu_ensemble"):
                ensemble = get(each, key)
                need(f"{where}.{key}.runs", count(get(ensemble, "runs")), "a whole number above 0")
                need(f"{where}.{key}.makespan_s", positive(get(ensemble, "makespan_s")), timed)
            mps = get(get(each, "gpu_ensemble"), "mps")
            need(f"{where}.gpu_ensemble.mps", type(mps) is bool, "true or false")
    identical = get(get(report, "parity"), "identical")
    need("parity.identical", identical is None or type(identical) is bool, "true, false or null")
    if not errors:
        try:
            unit = reference()
            gpu_chart([machine(report, unit)], unit)
        except (ArithmeticError, ValueError):
            errors.append("the times should give speed-ups that the chart can draw")
    return errors


def label(row: Mapping[str, Any]) -> str:
    return f"{row['gpu']} · {row['cpu']}" + (" (Windows)" if row["platform"] == "Windows" else "")


def parity_note(row: Mapping[str, Any]) -> tuple[str | None, bool]:
    if row["parity"] is False:
        return "✗ output differs", True
    if row["parity"] is None:
        return "parity not checked", False
    return None, False


def gpu_chart(rows: Sequence[Mapping[str, Any]], unit: Mapping[str, Any]) -> str:
    """A panel a measurement, and in it each machine's Fortran SWAN and
    BarraCUDA, all over one unit: serial SWAN on the reference CPU."""
    times = unit["serial_s"].values()
    serial = math.prod(times) ** (1 / len(times))

    def took(time: float | None) -> str | None:
        return seconds(time) if time else None

    def hourly(rate: float | None) -> str | None:
        return f"{rate:,.0f} an hour" if rate else None

    def gpu_bar(
        row: Mapping[str, Any], text: str, value: float | None, detail: str | None
    ) -> dict[str, Any]:
        note, bad = parity_note(row)
        return {
            "label": text,
            "value": value,
            "kind": "gpu",
            "detail": detail,
            "note": note,
            "bad": bad,
        }

    single: list[dict[str, Any]] = []
    many: list[dict[str, Any]] = []
    for row in rows:
        single += [
            {"heading": label(row)},
            {
                "label": "Fortran SWAN, serial",
                "value": row["one_serial"],
                "kind": "swan",
                "detail": took(row["serial_s"]),
            },
            {
                "label": f"Fortran SWAN, OpenMP, {row['openmp_threads']} threads",
                "value": row["one_openmp"],
                "kind": "swan-omp",
                "detail": took(row["openmp_s"]),
            },
            gpu_bar(row, "BarraCUDA, GPU", row["one_gpu"], took(row["gpu_s"])),
        ]
        many += [
            {"heading": label(row)},
            {
                "label": f"Fortran SWAN, {row['cpu_runs']} in parallel (one per CPU thread)",
                "value": row["many_cpu"],
                "kind": "swan",
                "detail": hourly(row["cpu_rate"]),
            },
            gpu_bar(
                row,
                f"BarraCUDA, GPU, {in_parallel(row['gpu_runs'], row['mps'])}",
                row["many_gpu"],
                hourly(row["gpu_rate"]),
            ),
        ]
    panels = [
        {
            "title": "One simulation",
            "baseline": f"one serial Fortran SWAN run on an {unit['cpu']} laptop thread, "
            f"{seconds(serial)}",
            "bars": single,
        },
        {
            "title": "Many simulations at once (throughput)",
            "baseline": f"that thread running serial SWAN back to back, "
            f"{3600.0 / serial:,.0f} an hour",
            "bars": many,
        },
    ]
    return chart(
        "BarraCUDA against Fortran SWAN, by machine",
        f"Times faster than one serial SWAN run on an {unit['cpu']} laptop thread. Higher is "
        "better.",
        panels,
        "On the README's study-size cases calm and wind: each bar is their geometric mean, as "
        "are the times and rates beside it. Under Windows (WSL 2) NVIDIA's Multi-Process "
        "Service (MPS) isn't available, so parallel simulations time-slice the GPU. Each "
        "machine built BarraCUDA and the reference SWAN from source with the same pinned "
        "toolchain, and checked that BarraCUDA wrote SWAN's files.",
        GPU_LEGEND,
        halo=True,
    )


def table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Each speed-up is over one serial SWAN run on the reference CPU."""

    def cell(value: float | None) -> str:
        return "failed" if value is None else shown(value)

    lines = [
        "| GPU | CPU | Platform | One sim: SWAN OpenMP | One sim: GPU | Many sims: SWAN "
        "| Many sims: GPU | Parity | Date |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        vram = f" ({row['vram_gib']} GB)" if row["vram_gib"] else ""
        threads = f" ({row['threads']} threads)" if row["threads"] else ""
        parity = {True: "identical", False: "**differs**", None: "not checked"}[row["parity"]]
        sharing = "MPS" if row["mps"] else "time-sliced"
        lines.append(
            f"| {row['gpu']}{vram} | {row['cpu']}{threads} | {row['platform']} "
            f"| {cell(row['one_openmp'])} | {cell(row['one_gpu'])} | {cell(row['many_cpu'])} "
            f"| {cell(row['many_gpu'])} ({sharing}) | {parity} | {row['date']} |"
        )
    return "\n".join(lines)


def section(rows: Sequence[Mapping[str, Any]]) -> str:
    """The README's text between the by-gpu markers."""
    if not rows:
        return "Results from other GPUs appear here as they're submitted."
    return "\n\n".join(
        [
            "![Fortran SWAN and BarraCUDA's GPU on each machine, against one serial SWAN run on "
            "the reference laptop's CPU](docs/performance/by-gpu.svg)",
            table(rows),
        ]
    )


def replace_between(text: str, start: str, end: str, new: str) -> str:
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    return f"{before}{start}\n{new}\n{end}{after}"


def main(argv: Sequence[str] = (), root: Path = REPO) -> int:
    del argv
    perf = root / "docs" / "performance"
    study = json.loads((perf / "study.json").read_text(encoding="utf-8"))
    (perf / "study.svg").write_text(study_chart(study), encoding="utf-8")
    paths = sorted((perf / "community").glob("*.json"))
    if paths and not (perf / "community" / REFERENCE).exists():
        print(
            f"perf_chart: community/{REFERENCE}, the reference CPU's result, is missing",
            file=sys.stderr,
        )
        return 1
    unit = reference(root) if paths else {}
    rows = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        errors = check(report)
        if errors:
            print(f"perf_chart: {path.name}: " + "; ".join(errors), file=sys.stderr)
            return 1
        rows.append(machine(report, unit, path.name))
    rows.sort(key=lambda row: (row["one_gpu"] is None, -(row["one_gpu"] or 0.0), label(row)))
    if rows:
        (perf / "by-gpu.svg").write_text(gpu_chart(rows, unit), encoding="utf-8")
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    readme.write_text(replace_between(text, START, END, section(rows)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
