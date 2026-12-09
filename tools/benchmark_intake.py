#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adds submitted community benchmark results to the README's by-GPU chart.

Each result becomes a row of the chart and the table under it, through one
pull request that the owner merges.

A benchmark issue, from the form .github/ISSUE_TEMPLATE/benchmark.yml, holds
one machine's tools/community_bench.py report under its Results JSON heading.
That heading, not a label, makes an issue a submission: `gh issue create`
gets no label from the form, and GitHub drops the label that the script asks
for when the submitter can't write to the repository. Each run takes the
report of each open submission that passes perf_chart.check, and rebuilds
the branch benchmark-intake/results from origin's main: each report replaces
its issue's docs/performance/community/<date>-<gpu>-issue-<number>.json, and
perf_chart.main redraws the charts and the README's table. It pushes the
branch and opens or updates the one pull request that adds those results, or
closes it if nothing differs from main. Then it comments on the issue that
started the run: the pull request's link, or what keeps its report from being
a row. The branch depends only on main and the open submissions, so a run
that another replaced, an edit or a closed issue comes out right on the next
run.

    python3 tools/benchmark_intake.py event [PATH]   # an issues event, in GitHub Actions
    python3 tools/benchmark_intake.py issue NUMBER   # an issue, run locally

It works in a temporary worktree of main, never in this checkout, and calls
GitHub's REST API with the token in GH_TOKEN. It runs nothing that an issue
holds: a report is JSON, read and checked as data. Of an issue's text, only
the report goes into the commit, as its file. The commit message, the pull
request and the comments name issues by number and files by name, and a
file's name holds only the report's date, the GPU's name reduced to letters,
digits and hyphens, and the issue's number.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import perf_chart  # noqa: E402

REPOSITORY = "HiyoriLabs/barraCUDA"
API = "https://api.github.com"
MAIN = "main"
BRANCH = "benchmark-intake/results"
COMMUNITY = "docs/performance/community"
# The heading of the issue form's JSON field (community_bench.FIELDS).
HEADING = "### Results JSON"
# The words of a GPU's name that its file's name leaves out (docs/benchmarks.md).
DROPPED = ("nvidia", "generation", "gpu")
PAGE = 100
TITLE = "Add submitted benchmark results to the README's by-GPU chart"
# No issue numbers: each run pushes the commit again, and each push of a
# commit that named them would add a reference to every issue's timeline.
MESSAGE = (
    "Add the open benchmark issues' results to the README's chart\n\n"
    "tools/benchmark_intake.py rebuilt this commit on main from the open\n"
    "benchmark issues whose results pass perf_chart.check, and redrew the\n"
    "README's by-GPU chart and table with them.\n"
)
THANKS = "Thanks for benchmarking BarraCUDA."

Api = Callable[..., Any]


class Failure(Exception):
    """A run that cannot go on, with the reason."""


# --- an issue's report ---------------------------------------------------------------


def section(body: str | None) -> str | None:
    """What an issue holds under its Results JSON heading, up to the next
    heading, or None if it has no such heading and so isn't a submission. The
    form's web page sends CRLF line ends."""
    text = (body or "").replace("\r\n", "\n")
    found = re.search(
        rf"^{re.escape(HEADING)}[ \t]*$(.*?)(?=^### |\Z)", text, re.MULTILINE | re.DOTALL
    )
    return None if found is None else found[1]


def refuse(name: str) -> Any:
    raise ValueError(f"{name} isn't a JSON number")


def read(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """The report in a submission's Results JSON, from its first { to its
    last }, or what keeps it from being a row of the chart. Too deep a
    nesting is an error too, so that no issue stops a run."""
    start, end = text.find("{"), text.rfind("}")
    if not 0 <= start < end:
        return None, ["Results JSON should hold the run's results.json"]
    try:
        report = json.loads(text[start : end + 1], parse_constant=refuse)
    except json.JSONDecodeError as error:
        return None, [
            f"Results JSON should be valid JSON, but at line {error.lineno}, column "
            f"{error.colno}: {error.msg}"
        ]
    except (ValueError, RecursionError) as error:
        return None, [f"Results JSON should be valid JSON: {error}"]
    errors = perf_chart.check(report)
    return (None, errors) if errors else (report, [])


def file_name(report: Mapping[str, Any], number: int) -> str:
    """The report's file in docs/performance/community."""
    words = re.split(r"[^a-z0-9]+", report["gpu"]["name"].lower())
    gpu = "-".join(word for word in words if word and word not in DROPPED) or "gpu"
    return f"{report['date']}-{gpu}-issue-{number}.json"


# --- GitHub ------------------------------------------------------------------------


def github(method: str, path: str, body: Any = None) -> Any:
    """GitHub's REST API, with the token in GH_TOKEN."""
    token = os.environ.get("GH_TOKEN")
    if not token:
        raise Failure(
            "GH_TOKEN should hold a token that can push to the repository, and write its "
            "issues and pull requests"
        )
    request = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")
        raise Failure(f"{method} {path}: HTTP {error.code}: {message}") from error


def submissions(api: Api, repo: str) -> dict[int, str]:
    """What each open issue with a Results JSON heading holds under it, by
    the issue's number, labelled or not; but not the pull requests, which the
    API lists as issues too. Not through the search API, which lags behind
    new issues."""
    found: dict[int, str] = {}
    page = 1
    while True:
        query = urllib.parse.urlencode({"state": "open", "per_page": PAGE, "page": page})
        batch = api("GET", f"/repos/{repo}/issues?{query}")
        for issue in batch:
            text = section(issue.get("body"))
            if text is not None and "pull_request" not in issue:
                found[issue["number"]] = text
        if len(batch) < PAGE:
            return found
        page += 1


def pull_body(changed: Sequence[int], reports: Mapping[int, Mapping[str, Any]]) -> str:
    """The pull request's description, which closes each issue but one whose
    report says that BarraCUDA wrote different files from the reference:
    that's a bug in BarraCUDA, and its issue stays open."""
    lines = ["Add these benchmark issues' results to the README's by-GPU chart and table:", ""]
    for number in changed:
        path = f"`{COMMUNITY}/{file_name(reports[number], number)}`"
        if reports[number]["parity"]["identical"] is False:
            lines.append(
                f"- #{number}: add {path}. BarraCUDA wrote different files from the reference "
                "SWAN, a bug in BarraCUDA, so keep the issue open for it."
            )
        else:
            lines.append(f"- Closes #{number}: add {path}.")
    lines += [
        "",
        "tools/benchmark_intake.py rebuilds this pull request from main and the open "
        "submissions each time it runs. Before merging, read each report's `notes` and "
        "`problems`.",
    ]
    return "\n".join(lines)


def publish(
    api: Api, repo: str, changed: Sequence[int], reports: Mapping[int, Mapping[str, Any]]
) -> str | None:
    """Opens or updates the pull request of the branch, or closes it if no
    result is pending, and returns its link."""
    head = urllib.parse.urlencode({"state": "open", "head": f"{repo.split('/')[0]}:{BRANCH}"})
    pulls = api("GET", f"/repos/{repo}/pulls?{head}")
    if not changed:
        for pull in pulls:
            api("PATCH", f"/repos/{repo}/pulls/{pull['number']}", {"state": "closed"})
            print(f"Nothing differs from {MAIN}: closed {pull['html_url']}")
        return None
    body = pull_body(changed, reports)
    if not pulls:
        pull = api(
            "POST",
            f"/repos/{repo}/pulls",
            {"title": TITLE, "head": BRANCH, "base": MAIN, "body": body},
        )
    else:
        pull = pulls[0]
        if (pull["body"] or "").strip() != body:
            api("PATCH", f"/repos/{repo}/pulls/{pull['number']}", {"body": body})
    print(f"Pull request: {pull['html_url']}")
    return str(pull["html_url"])


def verdict(problems: Sequence[str], link: str | None, identical: bool | None) -> str:
    """The comment on an issue: what to fix, or the pull request that adds
    its result, if it isn't on main already."""
    if problems:
        return "\n".join(
            [
                f"{THANKS} The README's chart can't take this result yet:",
                "",
                *(f"- {problem}" for problem in problems),
                "",
                "To fix it, edit this issue: under Results JSON, paste the run's `results.json` "
                "from its directory in `benchmark-results`, unchanged. It's checked again after "
                "the edit.",
            ]
        )
    if link is None:
        return f"{THANKS} This result is already in the README's by-GPU chart and table."
    if identical is False:
        return (
            f"{THANKS} {link} adds this result to the README's by-GPU chart and table. "
            "BarraCUDA wrote different files from the reference SWAN, which is a bug in "
            "BarraCUDA, so this issue stays open until the bug is fixed."
        )
    return (
        f"{THANKS} {link} adds this result to the README's by-GPU chart and table, and closes "
        "this issue when it's merged. To change the result, edit this issue's Results JSON: "
        "the pull request follows."
    )


# --- the branch --------------------------------------------------------------------


def git(
    where: Path, *args: str, capture: bool = False, env: Mapping[str, str] | None = None
) -> str:
    done = subprocess.run(
        ["git", "-C", str(where), *args],
        check=True,
        text=True,
        env=env,
        stdout=subprocess.PIPE if capture else None,
    )
    return (done.stdout or "").strip()


def write(tree: Path, reports: Mapping[int, Mapping[str, Any]]) -> list[int]:
    """Writes each report as its issue's only file in tree, as
    community_bench.py writes results.json, and returns the issues whose
    files differ from what tree held."""
    community = tree / COMMUNITY
    changed = []
    for number, report in sorted(reports.items()):
        path = community / file_name(report, number)
        data = json.dumps(report, indent=1) + "\n"
        old = sorted(community.glob(f"*-issue-{number}.json"))
        if old == [path] and path.read_text(encoding="utf-8") == data:
            continue
        for stale in old:
            stale.unlink()
        path.write_text(data, encoding="utf-8")
        changed.append(number)
    return changed


def rebuild(root: Path, reports: Mapping[int, Mapping[str, Any]]) -> list[int]:
    """Rebuilds the branch from origin's main with the reports, in a
    temporary worktree, and pushes it if any report differs from main.
    Returns the issues whose files differ. The commit takes main's date, so
    that a run that changes nothing pushes the same commit, which leaves the
    pull request as it was."""
    git(root, "fetch", "--quiet", "origin", MAIN)
    main = git(root, "rev-parse", "FETCH_HEAD", capture=True)
    with tempfile.TemporaryDirectory() as temp:
        tree = Path(temp) / "benchmark-intake"
        git(root, "worktree", "add", "--quiet", "--detach", str(tree), main)
        try:
            changed = write(tree, reports)
            if not changed:
                return changed
            if perf_chart.main((), tree) != 0:
                raise Failure(f"perf_chart.py refused a result on {MAIN}")
            git(tree, "add", "--all")
            date = git(tree, "show", "--no-patch", "--format=%cI", main, capture=True)
            dated = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
            git(tree, "commit", "--quiet", "--message", MESSAGE, env=dated)
            git(tree, "push", "--quiet", "--force", "origin", f"HEAD:refs/heads/{BRANCH}")
            return changed
        finally:
            git(root, "worktree", "remove", "--force", str(tree))


# --- the run -----------------------------------------------------------------------


def intake(root: Path, api: Api, repo: str, trigger: int, comment: bool) -> None:
    """Rebuilds the pull request from main and the open submissions, and
    comments on the trigger, if it is one of them and comment is true."""
    reports: dict[int, dict[str, Any]] = {}
    problems: dict[int, list[str]] = {}
    for number, text in submissions(api, repo).items():
        report, found = read(text)
        if report is None:
            problems[number] = found
            print(f"#{number}: " + "; ".join(found))
        else:
            reports[number] = report
    changed = rebuild(root, reports)
    link = publish(api, repo, changed, reports)
    if trigger not in reports and trigger not in problems:
        print(f"#{trigger} isn't an open issue with a Results JSON heading: no comment")
        return
    if not comment:
        print(f"#{trigger}'s Results JSON didn't change: no comment")
        return
    identical = reports[trigger]["parity"]["identical"] if trigger in reports else None
    text = verdict(problems.get(trigger, []), link if trigger in changed else None, identical)
    api("POST", f"/repos/{repo}/issues/{trigger}/comments", {"body": text})
    print(f"Commented on #{trigger}")


def main(argv: Sequence[str] | None = None, api: Api = github, root: Path = REPO) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    event = commands.add_parser("event", help="the issue of an issues event, in GitHub Actions")
    event.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=os.environ.get("GITHUB_EVENT_PATH"),
        help="the event's payload (default: $GITHUB_EVENT_PATH)",
    )
    issue = commands.add_parser("issue", help="an issue, by its number, run locally")
    issue.add_argument("number", type=int)
    issue.add_argument("--repo", default=REPOSITORY, help=f"OWNER/NAME (default: {REPOSITORY})")
    args = parser.parse_args(argv)
    try:
        if args.command == "issue":
            intake(root, api, args.repo, args.number, comment=True)
            return 0
        if args.path is None:
            event.error("give the event's payload, or set GITHUB_EVENT_PATH")
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        body = payload["issue"].get("body")
        before = payload.get("changes", {}).get("body", {}).get("from", body)
        unchanged = payload["action"] == "edited" and section(before) == section(body)
        repo = payload["repository"]["full_name"]
        intake(root, api, repo, payload["issue"]["number"], comment=not unchanged)
    except (Failure, OSError, subprocess.CalledProcessError) as error:
        print(f"benchmark_intake: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
