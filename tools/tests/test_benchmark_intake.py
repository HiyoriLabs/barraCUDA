# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/benchmark_intake.py, which turns benchmark issues into rows
of the README's by-GPU chart and table, and for the workflow that runs it.

An intake that dropped a valid result, charted one that the check refuses,
kept an edited issue's old row, closed an issue whose result shows a bug, put
an issue's text where Markdown or Git reads it, worked in the caller's
checkout, or stopped for one bad issue would mislead the README's readers or
the people who submit. The tests stand in for GitHub's API, and run real Git
against a bare repository as origin, so they need no network.
"""

from __future__ import annotations

import copy
import email.message
import io
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import benchmark_intake as bi  # noqa: E402
import community_bench as cb  # noqa: E402
import perf_chart  # noqa: E402

# An issues event for a result that the script's link filled in on the form's
# web page: compact JSON, and CRLF line ends.
EVENT = Path(__file__).parent / "data" / "benchmark-issue-opened.json"
LAPTOP = "2026-12-06-rtx-5000-ada-laptop.json"
RTX_4090 = "2026-12-07-geforce-rtx-4090-issue-240.json"
REPOSITORY = "HiyoriLabs/barraCUDA"


def git(where: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(where), *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def event(action: str = "opened", issue: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = json.loads(EVENT.read_text())
    payload["action"] = action
    if issue is not None:
        payload["issue"] = copy.deepcopy(issue)
    return payload


def report(**changes: Any) -> dict[str, Any]:
    """The fixture's report, read without the intake, with changes."""
    (text,) = re.findall(r"```json\r\n(.+?)\r\n```", event()["issue"]["body"], re.DOTALL)
    return json.loads(text) | changes


def gpu(name: str) -> dict[str, Any]:
    return report()["gpu"] | {"name": name}


def body(found: dict[str, Any], notes: str = "") -> str:
    """An issue as tools/community_bench.py writes it for gh issue create."""
    fields = cb.form_fields(found, cb.summary(found), pretty=True)
    return cb.issue_body(fields | {"notes": notes})


def issue(number: int, text: str, labels: tuple[str, ...] = ("benchmark",)) -> dict[str, Any]:
    named = [{"name": label} for label in labels]
    return {"number": number, "state": "open", "labels": named, "body": text}


class GitHub:
    """GitHub's API for one repository, as far as the intake calls it: its
    issues, pull requests and comments, and each call."""

    def __init__(self, *issues: dict[str, Any]) -> None:
        self.issues = {found["number"]: copy.deepcopy(found) for found in issues}
        self.pulls: list[dict[str, Any]] = []
        self.comments: list[tuple[int, str]] = []
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method: str, path: str, body: Any = None) -> Any:
        self.calls.append((method, path))
        url = urllib.parse.urlsplit(path)
        query = dict(urllib.parse.parse_qsl(url.query))
        assert url.path.startswith(f"/repos/{REPOSITORY}/")
        route = url.path.split("/")[4:]
        if (method, route) == ("GET", ["issues"]):
            assert set(query) == {"state", "per_page", "page"} and query["state"] == "open"
            listed = [found for found in self.issues.values() if found["state"] == "open"]
            start = (int(query["page"]) - 1) * int(query["per_page"])
            return copy.deepcopy(listed[start : start + int(query["per_page"])])
        if method == "POST" and route[::2] == ["issues", "comments"]:
            self.comments.append((int(route[1]), body["body"]))
            return {"id": len(self.comments)}
        if (method, route) == ("GET", ["pulls"]):
            assert query == {"state": "open", "head": f"HiyoriLabs:{bi.BRANCH}"}
            return [copy.deepcopy(pull) for pull in self.pulls if pull["state"] == "open"]
        if (method, route) == ("POST", ["pulls"]):
            number = 300 + len(self.pulls)
            link = f"https://github.com/{REPOSITORY}/pull/{number}"
            self.pulls.append(body | {"number": number, "state": "open", "html_url": link})
            return copy.deepcopy(self.pulls[-1])
        if method == "PATCH" and route[0] == "pulls":
            (pull,) = [pull for pull in self.pulls if pull["number"] == int(route[1])]
            pull.update(body)
            return copy.deepcopy(pull)
        raise AssertionError(f"unexpected call: {method} {path}")

    def changes(self) -> list[tuple[str, str]]:
        return [call for call in self.calls if call[0] != "GET"]


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clone of an origin whose main holds the README with its by-GPU
    markers, study.json and the laptop's result, and the charts drawn from
    them, as the repository holds them."""
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    clone = tmp_path / "checkout"
    community = clone / bi.COMMUNITY
    community.mkdir(parents=True)
    shutil.copy(REPO / "docs" / "performance" / "study.json", community.parent)
    shutil.copy(REPO / bi.COMMUNITY / LAPTOP, community)
    (clone / "README.md").write_text(f"# BarraCUDA\n\n{perf_chart.START}\n{perf_chart.END}\n")
    assert perf_chart.main((), clone) == 0
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main", str(clone)], check=True)
    git(clone, "add", "--all")
    git(clone, "commit", "--quiet", "--message", "Start")
    subprocess.run(["git", "init", "--quiet", "--bare", str(tmp_path / "origin.git")], check=True)
    git(clone, "remote", "add", "origin", str(tmp_path / "origin.git"))
    git(clone, "push", "--quiet", "origin", "main")
    return clone


def origin(clone: Path) -> Path:
    return clone.parent / "origin.git"


def show(clone: Path, path: str) -> str:
    """A file on the pending branch, as origin has it."""
    where = ["git", "-C", str(origin(clone)), "show", f"{bi.BRANCH}:{path}"]
    return subprocess.run(where, check=True, capture_output=True, text=True).stdout


def files(clone: Path) -> list[str]:
    """The community results on the pending branch."""
    return git(origin(clone), "ls-tree", "--name-only", f"{bi.BRANCH}:{bi.COMMUNITY}").split()


def pushed(clone: Path) -> bool:
    return bool(git(origin(clone), "branch", "--list", bi.BRANCH))


def run(clone: Path, api: GitHub, payload: dict[str, Any]) -> int:
    path = clone.parent / "event.json"
    path.write_text(json.dumps(payload))
    return bi.main(["event", str(path)], api=api, root=clone)


def edit(clone: Path, api: GitHub, number: int, text: str) -> int:
    """Edits an issue's body, and runs the intake on the event."""
    payload = event("edited", api.issues[number])
    payload["changes"] = {"body": {"from": api.issues[number]["body"]}}
    payload["issue"]["body"] = api.issues[number]["body"] = text
    return run(clone, api, payload)


def test_a_submitted_result_becomes_a_pull_request_that_closes_its_issue(checkout: Path) -> None:
    payload = event()
    api = GitHub(payload["issue"])
    assert run(checkout, api, payload) == 0
    # The report, as community_bench.py writes results.json, beside the
    # laptop's, and redrawn into the charts and the README's table, the
    # faster machine first.
    assert files(checkout) == [LAPTOP, RTX_4090]
    assert show(checkout, f"{bi.COMMUNITY}/{RTX_4090}") == json.dumps(report(), indent=1) + "\n"
    readme = show(checkout, "README.md")
    assert readme.index("| GeForce RTX 4090 (24 GB) |") < readme.index("| RTX 5000 Ada")
    assert "GeForce RTX 4090" in show(checkout, "docs/performance/by-gpu.svg")
    # One commit on main, which names no issue.
    assert git(origin(checkout), "rev-parse", f"{bi.BRANCH}^") == git(
        origin(checkout), "rev-parse", "main"
    )
    assert "#" not in git(origin(checkout), "log", "-1", "--format=%B", bi.BRANCH)
    (pull,) = api.pulls
    assert (pull["head"], pull["base"], pull["title"]) == (bi.BRANCH, "main", bi.TITLE)
    assert f"\n- Closes #240: add `{bi.COMMUNITY}/{RTX_4090}`.\n" in pull["body"]
    ((number, comment),) = api.comments
    assert number == 240 and pull["html_url"] in comment and "closes this issue" in comment
    # The caller's checkout is as it was, and the temporary worktree gone.
    assert git(checkout, "status", "--porcelain") == ""
    assert len(git(checkout, "worktree", "list").splitlines()) == 1


def test_an_edit_replaces_the_issues_file_in_the_same_pull_request(checkout: Path) -> None:
    api = GitHub(issue(240, body(report())))
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    edited = report(date="2026-12-08", gpu=gpu("NVIDIA GeForce RTX 4080 SUPER"))
    assert edit(checkout, api, 240, body(edited)) == 0
    assert files(checkout) == [LAPTOP, "2026-12-08-geforce-rtx-4080-super-issue-240.json"]
    (pull,) = api.pulls
    assert "4080-super-issue-240" in pull["body"] and RTX_4090 not in pull["body"]
    assert [number for number, _ in api.comments] == [240, 240]


def test_an_edit_that_leaves_the_results_json_as_it_was_changes_nothing(checkout: Path) -> None:
    api = GitHub(issue(240, body(report())))
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    commit, changes = git(origin(checkout), "rev-parse", bi.BRANCH), api.changes()
    assert edit(checkout, api, 240, body(report(), notes="Water-cooled, {quiet} fans.")) == 0
    # An edit of the title alone has no changes to the body.
    assert run(checkout, api, event("edited", api.issues[240])) == 0
    # The same commit, and no new pull request, edit or comment.
    assert git(origin(checkout), "rev-parse", bi.BRANCH) == commit
    assert api.changes() == changes and len(api.comments) == 1


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (
            body(report()).replace('"schema": 1,', '"schema": 1'),
            "Results JSON should be valid JSON, but at line 3, column 2: Expecting ',' delimiter",
        ),
        (
            body(report(gpu=gpu("RTX | 4090"))),
            "gpu.name should be the GPU's name, as the README's table shows it",
        ),
        (
            body(report()).replace('"swan_serial_s": 17.92', '"swan_serial_s": NaN'),
            "Results JSON should be valid JSON: NaN isn't a JSON number",
        ),
        (
            f'### Results JSON\n\n```json\n{{"a": {"[" * 10**5}{"]" * 10**5}}}\n```\n',
            "Results JSON should be valid JSON: maximum recursion depth exceeded",
        ),
        (cb.issue_body({"gpu": "NVIDIA GeForce RTX 4090"}), "Results JSON should hold the run's"),
    ],
    ids=["invalid", "unsafe-name", "nan", "deep", "missing"],
)
def test_a_result_that_the_chart_cannot_take_gets_what_to_fix(
    checkout: Path, text: str, problem: str
) -> None:
    api = GitHub(issue(240, text))
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    assert not pushed(checkout) and not api.pulls
    ((number, comment),) = api.comments
    assert number == 240 and f"\n- {problem}" in comment and "edit this issue" in comment


def test_two_submissions_share_one_pull_request_labelled_or_not(checkout: Path) -> None:
    # gh issue create gets no label from the form, and GitHub drops the one
    # it asks for when the submitter can't write to the repository.
    unchecked = report(date="2026-12-08", gpu=gpu("NVIDIA RTX A6000"))
    unchecked["parity"]["identical"] = None
    api = GitHub(
        issue(240, body(report())),
        issue(241, body(unchecked), labels=()),
        issue(242, "### Describe the bug\n\n`bcuda --version` prints {nothing}.", ("bug",)),
    )
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    assert run(checkout, api, event("opened", api.issues[241])) == 0
    assert files(checkout) == [LAPTOP, RTX_4090, "2026-12-08-rtx-a6000-issue-241.json"]
    (pull,) = api.pulls
    assert "- Closes #240: add" in pull["body"] and "- Closes #241: add" in pull["body"]
    assert [(number, pull["html_url"] in text) for number, text in api.comments] == [
        (240, True),
        (241, True),
    ]
    # An issue without a Results JSON heading is no submission.
    assert bi.main(["issue", "242"], api=api, root=checkout) == 0
    assert "#242" not in pull["body"] and len(api.comments) == 2


def test_closed_issues_are_dropped_and_with_nothing_left_the_pull_request_closes(
    checkout: Path,
) -> None:
    api = GitHub(issue(240, body(report())), issue(241, body(report(gpu=gpu("NVIDIA L4")))))
    assert run(checkout, api, event("opened", api.issues[241])) == 0
    api.issues[241]["state"] = "closed"
    assert edit(checkout, api, 241, body(report(gpu=gpu("NVIDIA L40S")))) == 0
    assert files(checkout) == [LAPTOP, RTX_4090]
    (pull,) = api.pulls
    assert "#241" not in pull["body"] and pull["state"] == "open"
    api.issues[240]["state"] = "closed"
    assert run(checkout, api, event("edited", api.issues[240])) == 0
    assert pull["state"] == "closed"
    # No comment on a closed issue.
    assert [number for number, _ in api.comments] == [241]


def test_a_result_that_differs_from_the_reference_keeps_its_issue_open(checkout: Path) -> None:
    differs = report()
    difference = {"case": "calm", "run": "gpu-2", "files": ["PRINT"]}
    differs["parity"] |= {"identical": False, "differences": [difference]}
    api = GitHub(issue(240, body(differs)))
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    (pull,) = api.pulls
    assert f"\n- #240: add `{bi.COMMUNITY}/{RTX_4090}`. BarraCUDA wrote" in pull["body"]
    assert not re.search(r"(?i)\b(close[sd]?|fix(e[sd])?|resolve[sd]?)\b:? +#", pull["body"])
    assert "stays open until the bug is fixed" in api.comments[0][1]
    # Merged, the result is on main, and its issue still open: run locally,
    # the intake says so, and opens no pull request.
    git(origin(checkout), "update-ref", "refs/heads/main", f"refs/heads/{bi.BRANCH}")
    pull["state"] = "closed"
    assert bi.main(["issue", "240"], api=api, root=checkout) == 0
    assert len(api.pulls) == 1 and api.comments[-1] == (
        240,
        "Thanks for benchmarking BarraCUDA. This result is already in the README's by-GPU "
        "chart and table.",
    )
    # Run again once the bug is fixed, the edited issue's result replaces its
    # row on main, and closes it.
    assert edit(checkout, api, 240, body(report(date="2026-12-09"))) == 0
    assert files(checkout) == [LAPTOP, "2026-12-09-geforce-rtx-4090-issue-240.json"]
    assert "\n- Closes #240: add" in api.pulls[-1]["body"] and len(api.pulls) == 2


def test_an_issues_text_reaches_no_commit_message_pull_request_or_comment(
    checkout: Path,
) -> None:
    # The check lets the table's names hold ( ) . + /, and the issue's other
    # fields hold anything.
    name = "NVIDIA GeForce RTX 4090 (Founders Edition) v2.0+/OC"
    notes = "Thanks @someone, see #1 and [this](https://example.com) **now**."
    api = GitHub(issue(240, body(report(gpu=gpu(name)), notes)))
    assert run(checkout, api, event("opened", api.issues[240])) == 0
    file = "2026-12-07-geforce-rtx-4090-founders-edition-v2-0-oc-issue-240.json"
    assert files(checkout) == [LAPTOP, file]
    (pull,) = api.pulls
    message = git(origin(checkout), "log", "-1", "--format=%B", bi.BRANCH)
    for text in (pull["title"], pull["body"], api.comments[0][1], message):
        assert not re.search(r"[@(+\[*]|#1\b|Founders", text)


def test_a_failure_stops_the_run_with_its_reason(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (checkout / bi.COMMUNITY / "bad.json").write_text(json.dumps(report(schema=2)))
    git(checkout, "add", "--all")
    git(checkout, "commit", "--quiet", "--message", "Add a result that the chart refuses")
    git(checkout, "push", "--quiet", "origin", "main")
    api = GitHub(issue(240, body(report())))
    assert run(checkout, api, event("opened", api.issues[240])) == 1
    assert capsys.readouterr().err.endswith(
        "benchmark_intake: perf_chart.py refused a result on main\n"
    )
    assert not pushed(checkout) and not api.changes()
    assert len(git(checkout, "worktree", "list").splitlines()) == 1


def test_the_issue_reads_as_community_bench_writes_it() -> None:
    # issue.md, for gh issue create: indented JSON, LF line ends, and braces
    # in the Notes that follow.
    found = report()
    assert bi.read(bi.section(body(found, notes="Fans at {max}.")) or "") == (found, [])
    assert bi.file_name(found, 240) == RTX_4090
    assert bi.file_name(report(gpu=gpu("NVIDIA RTX 5000 Ada Generation Laptop GPU")), 7) == (
        "2026-12-07-rtx-5000-ada-laptop-issue-7.json"
    )
    assert bi.file_name(report(gpu=gpu("NVIDIA GPU")), 7) == "2026-12-07-gpu-issue-7.json"


def test_submissions_are_the_issues_on_every_page_with_the_heading() -> None:
    submitted = "### Results JSON\r\n\r\n```json\r\n{}\r\n```"
    pages: dict[str, list[dict[str, Any]]] = {
        "1": [{"number": n, "body": submitted} for n in range(97)]
        + [
            {"number": 97, "body": None},
            {"number": 98, "body": "### Results\n\nNo JSON heading."},
            {"number": 99, "body": submitted, "pull_request": {}},
        ],
        "2": [{"number": 100, "body": submitted}],
    }

    def api(method: str, path: str) -> list[dict[str, Any]]:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(path).query))
        assert (method, query["per_page"]) == ("GET", "100")
        return pages[query["page"]]

    found = bi.submissions(api, REPOSITORY)
    assert found == dict.fromkeys([*range(97), 100], "\n\n```json\n{}\n```")


class Response(io.BytesIO):
    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def test_github_calls_the_rest_api_with_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> Response:
        requests.append(request)
        if request.get_method() == "PATCH":
            refused = b'{"message": "GitHub Actions is not permitted to create pull requests."}'
            raise urllib.error.HTTPError(
                request.full_url, 403, "Forbidden", email.message.Message(), io.BytesIO(refused)
            )
        return Response(b'{"number": 7}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("GH_TOKEN", "a-token")
    assert bi.github("POST", "/repos/o/r/issues/7/comments", {"body": "Hi"}) == {"number": 7}
    (request,) = requests
    assert (request.get_method(), request.full_url) == (
        "POST",
        "https://api.github.com/repos/o/r/issues/7/comments",
    )
    assert request.get_header("Authorization") == "Bearer a-token"
    assert request.data == b'{"body": "Hi"}'
    with pytest.raises(bi.Failure, match="PATCH /repos/o/r/pulls/3: HTTP 403: .*not permitted"):
        bi.github("PATCH", "/repos/o/r/pulls/3", {"state": "closed"})
    monkeypatch.delenv("GH_TOKEN")
    with pytest.raises(bi.Failure, match="GH_TOKEN should hold a token"):
        bi.github("GET", "/repos/o/r/issues")


def test_the_event_comes_from_github_event_path(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(EVENT))
    api = GitHub(event()["issue"])
    assert bi.main(["event"], api=api, root=checkout) == 0
    assert files(checkout) == [LAPTOP, RTX_4090] and len(api.comments) == 1
    monkeypatch.delenv("GITHUB_EVENT_PATH")
    with pytest.raises(SystemExit):
        bi.main(["event"], api=api, root=checkout)
    assert "give the event's payload, or set GITHUB_EVENT_PATH" in capsys.readouterr().err


def test_the_tool_runs_as_a_program() -> None:
    done = subprocess.run(
        [sys.executable, str(REPO / "tools" / "benchmark_intake.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "event" in done.stdout and "issue" in done.stdout


def test_the_workflow_runs_the_intake_on_benchmark_issues_with_least_privilege() -> None:
    text = (REPO / ".github" / "workflows" / "benchmark-intake.yml").read_text()
    workflow = yaml.safe_load(text)
    # YAML 1.1 reads the key `on` as true.
    assert workflow[True] == {"issues": {"types": ["opened", "edited"]}}
    assert workflow["permissions"] == {}
    assert workflow["concurrency"] == {"group": "benchmark-intake", "cancel-in-progress": False}
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {
        "contents": "write",
        "issues": "write",
        "pull-requests": "write",
    }
    # Never while the repository is private, and only on submissions.
    assert job["if"] == (
        "${{ !github.event.repository.private && "
        "contains(github.event.issue.body, '### Results JSON') }}"
    )
    steps = job["steps"]
    assert all(
        re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", step["uses"])
        for step in steps
        if "uses" in step
    )
    runs = [step["run"] for step in steps if "run" in step]
    assert runs == ["python3 tools/benchmark_intake.py event"]
    # The issue's text reaches the intake only through the event's file.
    assert "${{" not in "".join(runs) and "github.event.issue" not in text.split("steps:")[1]
