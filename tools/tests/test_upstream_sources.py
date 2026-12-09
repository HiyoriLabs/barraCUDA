# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for tools/upstream_sources.py, which fills the upstream-sources release.

Development sessions cannot reach SourceForge, gitlab.inria.fr or NOAA, so they
build from whatever this tool attached. A download that slipped through
unchecked, an asset that changed after it was attached, or a re-run that
downloaded and attached everything again would only show up later, as a broken
build or a failed parity run.

The tests serve synthetic upstreams, archive a real local git repository, and
answer `gh api` with a stand-in on PATH that keeps the release in a directory
and rejects an asset name that is already attached, as GitHub does. The unit
tests call the tool in process; the integration tests run the command line the
workflow runs, against an HTTP server on the loopback interface. Nothing here
contacts the network or GitHub.
"""

from __future__ import annotations

import hashlib
import http.client
import http.server
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.parse
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "upstream_sources.py"
sys.path.insert(0, str(REPO / "tools"))

from upstream_sources import Release, SourceError, download, fetch  # noqa: E402

TARGET = "0123456789abcdef0123456789abcdef01234567"
PREFIX = "BlueTopo/_BlueTopo_Tile_Scheme/"
RETIRED = "BlueTopo_Tile_Scheme_20251201_000000.gpkg"
RECORDED = "BlueTopo_Tile_Scheme_20260101_000000.gpkg"
LATEST = "BlueTopo_Tile_Scheme_20260201_000000.gpkg"
UPLOAD_URL = "https://uploads.github.com/repos/owner/repo/releases/7/assets"
FIRST_DELIVERY = hashlib.sha256(b"BB raster as NOAA first delivered it").hexdigest()

STAND_IN_GH = f"""\
import hashlib, json, pathlib, shutil, sys, urllib.parse

state = pathlib.Path(__file__).parent
args = sys.argv[1:]
with open(state / "calls.jsonl", "a", encoding="utf-8") as calls:
    calls.write(json.dumps(args) + "\\n")
release, assets = state / "release.json", state / "assets"
if args == ["api", "repos/{{owner}}/{{repo}}/releases/tags/upstream-sources"]:
    if not release.exists():
        sys.exit("gh: Not Found (HTTP 404)")
    print(release.read_text(encoding="utf-8"))
elif args[:4] == ["api", "--method", "POST", "repos/{{owner}}/{{repo}}/releases"]:
    created = dict(field.split("=", 1) for field in args[5::2])
    reply = {{"id": 7, "upload_url": "{UPLOAD_URL}{{?name,label}}", "created": created}}
    release.write_text(json.dumps(reply), encoding="utf-8")
    assets.mkdir()
    print(json.dumps(reply))
elif args[:2] == ["api", "--paginate"]:
    assert args[2:] == [
        "repos/{{owner}}/{{repo}}/releases/7/assets?per_page=100",
        "--jq",
        ".[] | {{name, digest, size}} | @json",
    ], args
    for asset in sorted(assets.iterdir()):
        digest = "sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest()
        print(json.dumps({{"name": asset.name, "digest": digest, "size": asset.stat().st_size}}))
else:
    url, flag, path = args[6:]
    assert args[:6] == [
        "api", "--method", "POST", "--silent", "-H", "Content-Type: application/octet-stream"
    ], args
    assert flag == "--input" and url.startswith("{UPLOAD_URL}?name="), args
    name = urllib.parse.unquote(url.split("?name=", 1)[1])
    if (assets / name).exists():
        sys.exit("gh: Validation Failed: already_exists (HTTP 422)")
    shutil.copyfile(path, assets / name)
"""

RSS = """\
<?xml version="1.0" encoding="utf-8"?>
<rss xmlns:media="http://video.search.yahoo.com/mrss/" version="2.0">
  <channel>
    <item>
      <title><![CDATA[/testcases/refrac.tar.gz]]></title>
      <media:content url="https://sourceforge.net/projects/swanmodel/files/testcases/refrac.tar.gz/download" filesize="20">
        <media:hash algo="md5">{md5}</media:hash>
      </media:content>
    </item>
    <item>
      <title><![CDATA[/testcases/read me.txt]]></title>
      <media:content url="https://sourceforge.net/projects/swanmodel/files/testcases/read%20me.txt/download" filesize="9"/>
    </item>
  </channel>
</rss>
"""

LISTING = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Contents><Key>{PREFIX}{RECORDED}</Key></Contents>
  <Contents><Key>{PREFIX}{LATEST}</Key></Contents>
  <Contents><Key>{PREFIX}README.txt</Key></Contents>
</ListBucketResult>
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


class StandInGh:
    """The directory a stand-in gh keeps the release in and logs its calls to."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @property
    def calls(self) -> list[list[str]]:
        log = self.directory / "calls.jsonl"
        return [json.loads(line) for line in log.read_text("utf-8").splitlines()]

    @property
    def created(self) -> list[dict[str, str]]:
        """The fields of every request that created the release."""
        return [
            dict(field.split("=", 1) for field in call[5::2])
            for call in self.calls
            if call[:4] == ["api", "--method", "POST", "repos/{owner}/{repo}/releases"]
        ]

    @property
    def uploaded(self) -> list[str]:
        """The asset names of every upload, in order."""
        return [
            urllib.parse.unquote(call[6].split("?name=", 1)[1])
            for call in self.calls
            if "--input" in call
        ]

    @property
    def assets(self) -> dict[str, bytes]:
        directory = self.directory / "assets"
        return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


@dataclass
class Upstream:
    """The synthetic upstreams at ``base``: the sources to fetch and every URL's bytes.

    ``core_math`` is the CORE-MATH commit that the sources pin, and
    ``core_math_head`` the later head of its default branch.
    """

    base: str
    sources: dict[str, Any]
    pages: dict[str, bytes]
    core_math: str
    core_math_head: str
    requested: list[str] = field(default_factory=list)

    def urlopen(self, request: Any, timeout: float) -> io.BytesIO:
        self.requested.append(request.full_url)
        return io.BytesIO(self.pages[request.full_url])


def tile_scheme(path: Path, rows: list[tuple[str, ...]]) -> bytes:
    """A BlueTopo tile scheme: a GeoPackage whose tile table is named after the file."""
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            f'CREATE TABLE "{path.stem}" (tile TEXT, GeoTIFF_Link TEXT, '
            "GeoTIFF_SHA256_Checksum TEXT, RAT_Link TEXT, RAT_SHA256_Checksum TEXT, "
            "Delivered_Date TEXT)"
        )
        connection.executemany(f'INSERT INTO "{path.stem}" VALUES (?, ?, ?, ?, ?, ?)', rows)
    return path.read_bytes()


def make_upstream(base: str, directory: Path) -> Upstream:
    """Upstreams at ``base`` with a CORE-MATH repository in ``directory``.

    The sources pin the refraction test case, but not the read-me file, and
    CORE-MATH's first commit, which a second commit follows. Site alpha
    recorded a tile scheme that is still listed, and its tile is unchanged.
    Site beta recorded a scheme NOAA no longer lists, and NOAA has republished
    its tile since.
    """
    directory.mkdir()
    swan, refrac, readme = b"SWAN 41.51 sources", b"refraction test case", b"read me"
    bucket = f"{base}/bucket"
    pages = {
        f"{base}/swan4151.tar.gz": swan,
        f"{base}/rss": RSS.format(md5=hashlib.md5(refrac).hexdigest()).encode(),
        f"{base}/sf/testcases/refrac.tar.gz": refrac,
        f"{base}/sf/testcases/read%20me.txt": readme,
        f"{bucket}/?list-type=2&prefix={PREFIX}": LISTING.encode(),
    }
    rows: dict[str, tuple[str, ...]] = {}
    for tile in ("AA", "BB"):
        geotiff = f"{bucket}/BlueTopo/{tile}/BlueTopo_{tile}_1.tiff"
        rat = f"{geotiff}.aux.xml"
        pages[geotiff], pages[rat] = f"{tile} raster".encode(), f"{tile} attributes".encode()
        delivered = "2026-01-15 12:00:00"
        rows[tile] = (tile, geotiff, sha256(pages[geotiff]), rat, sha256(pages[rat]), delivered)
    pages[f"{bucket}/{PREFIX}{RECORDED}"] = tile_scheme(directory / RECORDED, [rows["AA"]])
    pages[f"{bucket}/{PREFIX}{LATEST}"] = tile_scheme(
        directory / LATEST, [rows["BB"], ("ZZ", "", "", "", "", "")]
    )

    repository = directory / "core-math"
    git("init", "--quiet", "--initial-branch=main", str(repository))
    # Serve partial clones, as gitlab.inria.fr does.
    git("-C", str(repository), "config", "uploadpack.allowFilter", "true")
    commits = []
    for text in ("CORE-MATH\n", "CORE-MATH, a later version\n"):
        (repository / "README").write_text(text, "utf-8")
        git("-C", str(repository), "add", "README")
        git("-C", str(repository), "commit", "--quiet", "-m", "Change README")
        commits.append(git("-C", str(repository), "rev-parse", "HEAD").strip())

    sources = {
        "swan": {
            "name": "swan4151.tar.gz",
            "url": f"{base}/swan4151.tar.gz",
            "sha256": sha256(swan),
        },
        "core_math": {"repository": repository.as_uri(), "commit": commits[0]},
        "testcases": {
            "rss": f"{base}/rss",
            "prefix": "/testcases/",
            "download": f"{base}/sf",
            "sha256": {"refrac.tar.gz": sha256(refrac)},
        },
        "bluetopo": {
            "bucket": bucket,
            "scheme_prefix": PREFIX,
            "sites": {
                "alpha": {
                    "tile_scheme": f"{bucket}/{PREFIX}{RECORDED}",
                    "tiles": [{"tile": "AA", "sha256": rows["AA"][2]}],
                },
                "beta": {
                    "tile_scheme": f"{bucket}/{PREFIX}{RETIRED}",
                    "tiles": [{"tile": "BB", "sha256": FIRST_DELIVERY}],
                },
            },
        },
    }
    return Upstream(base, sources, pages, commits[0], commits[1])


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's git configuration, such as commit signing, out of the tests."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)


@pytest.fixture
def gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StandInGh:
    directory = tmp_path / "gh"
    directory.mkdir()
    program = directory / "gh"
    program.write_text(f"#!{sys.executable}\n{STAND_IN_GH}", "utf-8")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
    return StandInGh(directory)


@pytest.fixture
def upstream(tmp_path: Path) -> Upstream:
    return make_upstream("https://upstream.test", tmp_path / "upstream")


def fetch_into(
    upstream: Upstream, work: Path, manifest: str, core_math_commit: str = ""
) -> list[dict[str, Any]]:
    return fetch(
        upstream.sources,
        Release("upstream-sources"),
        work,
        target=TARGET,
        core_math_commit=core_math_commit,
        manifest=manifest,
        urlopen=upstream.urlopen,
    )


def test_fetch_attaches_every_source_with_its_status(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    work = tmp_path / "work"
    entries = fetch_into(upstream, work, "sources-manifest-1-1.json")

    core_math = f"core-math-{upstream.core_math}.tar.gz"
    assert {entry["asset"]: (entry["kind"], entry["status"]) for entry in entries} == {
        "swan4151.tar.gz": ("swan", "verified"),
        core_math: ("core-math", "verified"),
        "testcases-refrac.tar.gz": ("testcase", "verified"),
        "testcases-read.me.txt": ("testcase", "recorded"),
        f"bluetopo-scheme-{RECORDED}": ("bluetopo-scheme", "recorded"),
        f"bluetopo-scheme-{LATEST}": ("bluetopo-scheme", "recorded"),
        "bluetopo-alpha-BlueTopo_AA_1.tiff": ("bluetopo-geotiff", "verified"),
        "bluetopo-alpha-BlueTopo_AA_1.tiff.aux.xml": ("bluetopo-rat", "recorded"),
        "bluetopo-beta-BlueTopo_BB_1.tiff": ("bluetopo-geotiff", "republished"),
        "bluetopo-beta-BlueTopo_BB_1.tiff.aux.xml": ("bluetopo-rat", "recorded"),
    }
    by_name = {entry["asset"]: entry for entry in entries}
    assert by_name[core_math]["commit"] == upstream.core_math
    assert (
        by_name["testcases-read.me.txt"]["url"]
        == "https://upstream.test/sf/testcases/read%20me.txt"
    )
    assert "md5" in by_name["testcases-refrac.tar.gz"]
    assert "md5" not in by_name["testcases-read.me.txt"]
    assert by_name[f"bluetopo-scheme-{RECORDED}"]["sites"] == ["alpha"]
    assert by_name[f"bluetopo-scheme-{LATEST}"]["sites"] == ["beta"]
    assert by_name["bluetopo-beta-BlueTopo_BB_1.tiff"]["recorded_sha256"] == FIRST_DELIVERY
    assert "recorded_sha256" not in by_name["bluetopo-alpha-BlueTopo_AA_1.tiff"]

    assets = gh.assets
    manifest = json.loads(assets.pop("sources-manifest-1-1.json"))
    assert manifest == {"commit": TARGET, "assets": entries}
    assert assets.keys() == by_name.keys()
    for name, data in assets.items():
        assert (by_name[name]["sha256"], by_name[name]["size"]) == (sha256(data), len(data))
    with tarfile.open(fileobj=io.BytesIO(assets[core_math])) as archive:
        assert f"core-math-{upstream.core_math}/README" in archive.getnames()

    created = [
        (fields["tag_name"], fields["target_commitish"], fields["prerelease"])
        for fields in gh.created
    ]
    assert created == [("upstream-sources", TARGET, "true")]
    assert [path.name for path in work.iterdir()] == ["sources-manifest-1-1.json"]


def test_rerun_downloads_only_what_it_reads_and_attaches_only_its_manifest(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    first = fetch_into(upstream, tmp_path / "first", "sources-manifest-1-1.json")
    uploads = len(gh.uploaded)
    upstream.requested.clear()

    second = fetch_into(upstream, tmp_path / "second", "sources-manifest-2-1.json")

    assert second == first
    assert gh.uploaded[uploads:] == ["sources-manifest-2-1.json"]
    bucket = upstream.sources["bluetopo"]["bucket"]
    assert upstream.requested == [
        "https://upstream.test/rss",
        f"{bucket}/?list-type=2&prefix={PREFIX}",
        f"{bucket}/{PREFIX}{RECORDED}",
        f"{bucket}/{PREFIX}{LATEST}",
    ]
    assert len(gh.created) == 1


def test_attached_asset_that_changed_is_not_trusted(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    fetch_into(upstream, tmp_path / "first", "sources-manifest-1-1.json")
    (gh.directory / "assets" / "swan4151.tar.gz").write_bytes(b"replaced by hand")

    with pytest.raises(SourceError, match=r"^swan4151\.tar\.gz \(attached\): SHA-256 is "):
        fetch_into(upstream, tmp_path / "second", "sources-manifest-2-1.json")


def test_download_that_fails_its_sha256_is_not_attached(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    upstream.pages["https://upstream.test/swan4151.tar.gz"] = b"SWAN 41.51 sources, altered"

    expected = upstream.sources["swan"]["sha256"]
    with pytest.raises(
        SourceError, match=rf"^swan4151\.tar\.gz: SHA-256 is [0-9a-f]{{64}}, expected {expected}$"
    ):
        fetch_into(upstream, tmp_path / "work", "sources-manifest-1-1.json")
    assert gh.assets == {}


def test_download_that_fails_its_md5_is_not_attached(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    # SourceForge can answer with an HTML page instead of the file. Without a
    # pin, only its listing's MD5 catches that.
    del upstream.sources["testcases"]["sha256"]["refrac.tar.gz"]
    page = b"<html>Your download will start shortly...</html>"
    upstream.pages["https://upstream.test/sf/testcases/refrac.tar.gz"] = page

    with pytest.raises(SourceError, match=r"^testcases-refrac\.tar\.gz: MD5 is "):
        fetch_into(upstream, tmp_path / "work", "sources-manifest-1-1.json")
    assert "testcases-refrac.tar.gz" not in gh.assets


def test_testcase_that_differs_from_its_pin_is_not_attached(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    # SourceForge republishes the archive, and its listing has the new MD5.
    republished = b"refraction test case, republished"
    upstream.pages["https://upstream.test/sf/testcases/refrac.tar.gz"] = republished
    upstream.pages["https://upstream.test/rss"] = RSS.format(
        md5=hashlib.md5(republished).hexdigest()
    ).encode()

    pinned = upstream.sources["testcases"]["sha256"]["refrac.tar.gz"]
    with pytest.raises(
        SourceError,
        match=rf"^testcases-refrac\.tar\.gz: SHA-256 is {sha256(republished)}, expected {pinned}$",
    ):
        fetch_into(upstream, tmp_path / "work", "sources-manifest-1-1.json")
    assert "testcases-refrac.tar.gz" not in gh.assets


def test_pinned_testcase_that_sourceforge_no_longer_lists_fails(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    upstream.sources["testcases"]["sha256"]["ring.tar.gz"] = sha256(b"ring test case")

    with pytest.raises(
        SourceError, match=r"^testcases: SourceForge no longer lists ring\.tar\.gz$"
    ):
        fetch_into(upstream, tmp_path / "work", "sources-manifest-1-1.json")
    assert not [name for name in gh.assets if name.startswith("testcases-")]


@pytest.mark.parametrize("pinned", [True, False], ids=["HEAD-given", "nothing-pinned"])
def test_core_math_head_is_archived_when_given_or_when_nothing_is_pinned(
    gh: StandInGh, upstream: Upstream, tmp_path: Path, pinned: bool
) -> None:
    if not pinned:
        del upstream.sources["core_math"]["commit"]

    entries = fetch_into(
        upstream, tmp_path / "work", "sources-manifest-1-1.json", "HEAD" if pinned else ""
    )

    head = upstream.core_math_head
    archived = [
        (entry["asset"], entry["status"], entry["commit"])
        for entry in entries
        if entry["kind"] == "core-math"
    ]
    assert archived == [(f"core-math-{head}.tar.gz", "recorded", head)]
    with tarfile.open(fileobj=io.BytesIO(gh.assets[f"core-math-{head}.tar.gz"])) as archive:
        readme = archive.extractfile(f"core-math-{head}/README")
        assert readme is not None
        assert readme.read() == b"CORE-MATH, a later version\n"


def test_tile_without_a_geotiff_in_its_scheme_fails(
    gh: StandInGh, upstream: Upstream, tmp_path: Path
) -> None:
    tiles = upstream.sources["bluetopo"]["sites"]["beta"]["tiles"]
    tiles.append({"tile": "ZZ", "sha256": sha256(b"ZZ raster")})

    with pytest.raises(
        SourceError, match=rf"^beta: tile ZZ has no GeoTIFF in {re.escape(LATEST)}$"
    ):
        fetch_into(upstream, tmp_path / "work", "sources-manifest-1-1.json")


class Truncated(io.BytesIO):
    """A response that ends early, which http.client reports as IncompleteRead."""

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        if not data:
            raise http.client.IncompleteRead(self.getvalue())
        return data


def test_download_starts_over_after_a_failure(tmp_path: Path) -> None:
    data = b"0123456789"
    replies: list[Any] = [OSError("connection reset"), Truncated(data[:4]), io.BytesIO(data)]
    sleeps: list[float] = []

    def urlopen(request: Any, timeout: float) -> Any:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    file = download("https://upstream.test/file", tmp_path / "file", urlopen, sleeps.append)

    assert file.path.read_bytes() == data
    assert (file.sha256, file.size) == (sha256(data), len(data))
    assert sleeps == [10, 20]
    assert [path.name for path in tmp_path.iterdir()] == ["file"]


def test_download_gives_up_after_four_attempts(tmp_path: Path) -> None:
    sleeps: list[float] = []

    def urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError("no route to host")

    with pytest.raises(
        SourceError,
        match=r"^https://upstream\.test/file: failed after 4 attempts: "
        r"<urlopen error no route to host>$",
    ):
        download("https://upstream.test/file", tmp_path / "file", urlopen, sleeps.append)
    assert sleeps == [10, 20, 40]
    assert not (tmp_path / "file").exists()


@pytest.fixture
def served(tmp_path: Path) -> Iterator[Upstream]:
    """The synthetic upstreams, served over HTTP on the loopback interface."""
    world: Upstream

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = world.base + self.path
            world.requested.append(url)
            body = world.pages.get(url)
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Length", str(len(body or b"")))
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        world = make_upstream(f"http://127.0.0.1:{server.server_port}", tmp_path / "upstream")
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield world
        finally:
            server.shutdown()
            thread.join()


def run_workflow_command(
    upstream: Upstream, tmp_path: Path, manifest: str
) -> subprocess.CompletedProcess[str]:
    """Run the tool as .github/workflows/upstream-sources.yml does."""
    sources = tmp_path / "sources.json"
    sources.write_text(json.dumps(upstream.sources), "utf-8")
    command = [sys.executable, str(TOOL), "fetch", "--sources", str(sources)]
    command += ["--release", "upstream-sources", "--target", TARGET]
    command += ["--work", str(tmp_path / "runner-temp" / "upstream")]
    command += ["--core-math-commit", upstream.core_math, "--manifest", manifest]
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def test_workflow_command_attaches_the_sources_and_resumes(
    gh: StandInGh, served: Upstream, tmp_path: Path
) -> None:
    first = run_workflow_command(served, tmp_path, "sources-manifest-1-1.json")
    # gh reports the missing release before the tool creates it.
    assert (first.returncode, first.stderr) == (0, "gh: Not Found (HTTP 404)\n")
    manifest = json.loads(gh.assets["sources-manifest-1-1.json"])
    assert sorted(gh.assets) == sorted(
        [entry["asset"] for entry in manifest["assets"]] + ["sources-manifest-1-1.json"]
    )
    commits = [entry["commit"] for entry in manifest["assets"] if entry["kind"] == "core-math"]
    assert commits == [served.core_math]

    second = run_workflow_command(served, tmp_path, "sources-manifest-2-1.json")

    assert (second.returncode, second.stderr) == (0, "")
    assert gh.uploaded[-2:] == ["sources-manifest-1-1.json", "sources-manifest-2-1.json"]
    assert json.loads(gh.assets["sources-manifest-2-1.json"]) == manifest


def test_workflow_command_reports_a_bad_source_without_a_traceback(
    gh: StandInGh, served: Upstream, tmp_path: Path
) -> None:
    served.sources["swan"]["sha256"] = sha256(b"a different tarball")

    result = run_workflow_command(served, tmp_path, "sources-manifest-1-1.json")

    actual = sha256(served.pages[served.sources["swan"]["url"]])
    expected = served.sources["swan"]["sha256"]
    assert result.returncode == 1
    assert result.stderr == (
        "gh: Not Found (HTTP 404)\n"
        f"upstream_sources: swan4151.tar.gz: SHA-256 is {actual}, expected {expected}\n"
    )
    assert gh.assets == {}
