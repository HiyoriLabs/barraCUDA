#!/usr/bin/env python3
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fetch BarraCUDA's upstream sources into the ``upstream-sources`` release.

The ``upstream-sources`` workflow downloads every input that
``third_party/sources.json`` lists, checks it, and attaches it to the
``upstream-sources`` release. Fetch the archives with ``gh release download``.
BlueTopo asset names start with ``bluetopo-<site>-``, so ``--pattern`` selects
one site's files.

The tool never replaces an asset. An asset that is already attached is checked
through its API digest and kept, so a re-run resumes where the last one stopped.
Files are deleted once attached, so the runner holds one download at a time. Each
run attaches its own manifest, which lists every asset with its source URL,
SHA-256, size and one of these statuses, relative to ``sources.json``:

- ``verified``: the SHA-256 matches the one in ``sources.json``, or for
  CORE-MATH, the archived commit is the one ``sources.json`` pins.
- ``recorded``: ``sources.json`` pins nothing for it, so the run records its
  SHA-256 (and CORE-MATH's commit). Where the upstream publishes a checksum
  (SourceForge's MD5, the BlueTopo tile scheme's SHA-256), the download matched it.
- ``republished``: NOAA has replaced the BlueTopo tile since the study recorded
  it. The download matched the current tile scheme, and the entry keeps the
  study's value as ``recorded_sha256``.

A test case whose SHA-256 differs from its pin fails the run, as the SWAN
tarball does, and so does a pinned test case that SourceForge no longer lists.
They are not flagged like BlueTopo tiles: the test cases are parity inputs, so
a change to one must be reviewed and pinned, while the study's bathymetry is
rebuilt from whatever NOAA serves, which no longer includes the tiles it
replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "barracuda-upstream-sources (+https://github.com/HiyoriLabs/barraCUDA)"
CHUNK = 1 << 20
TIMEOUT_S = 120
ATTEMPTS = 4
RELEASE_NOTES = (
    "Upstream sources for BarraCUDA, attached by the upstream-sources workflow. "
    "Each run attaches a sources-manifest-<run>-<attempt>.json that lists every "
    "asset with its source URL, SHA-256, size and status."
)

Run = Callable[[list[str]], str]
UrlOpen = Callable[..., Any]


class SourceError(RuntimeError):
    """An upstream source is missing or does not match its checksum."""


def run(command: list[str]) -> str:
    """Run a command and return its output. Its stderr goes to the job log."""
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


@dataclass(frozen=True)
class File:
    path: Path
    sha256: str
    md5: str
    size: int


def hash_file(path: Path) -> File:
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            sha256.update(chunk)
            md5.update(chunk)
    return File(path, sha256.hexdigest(), md5.hexdigest(), path.stat().st_size)


def download(
    url: str,
    path: Path,
    urlopen: UrlOpen = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> File:
    """Download ``url`` to ``path`` through ``<path>.part``, retrying failures."""
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=TIMEOUT_S) as response, part.open("wb") as out:
                while chunk := response.read(CHUNK):
                    out.write(chunk)
            break
        except (OSError, http.client.HTTPException) as error:
            if attempt == ATTEMPTS:
                raise SourceError(f"{url}: failed after {ATTEMPTS} attempts: {error}") from error
            sleep(5 * 2**attempt)
    part.replace(path)
    return hash_file(path)


def check(what: str, algorithm: str, actual: str, expected: str | None) -> None:
    if expected is not None and actual != expected:
        raise SourceError(f"{what}: {algorithm} is {actual}, expected {expected}")


@dataclass(frozen=True)
class Asset:
    name: str
    sha256: str
    size: int


class Release:
    """The GitHub release that holds the sources, reached through ``gh api``.

    Uploads go straight to the release's upload URL: one request per asset, which
    keeps a full run well inside the ``GITHUB_TOKEN`` rate limit.
    """

    def __init__(self, tag: str, run: Run = run) -> None:
        self.tag = tag
        self._run = run
        self._upload_url = ""

    def open(self, target: str) -> dict[str, Asset]:
        """Find the release, or create it at ``target``, and return its assets by name."""
        try:
            found = self._run(["gh", "api", f"repos/{{owner}}/{{repo}}/releases/tags/{self.tag}"])
        except subprocess.CalledProcessError:
            found = self._run(
                [
                    "gh",
                    "api",
                    "--method",
                    "POST",
                    "repos/{owner}/{repo}/releases",
                    "-f",
                    f"tag_name={self.tag}",
                    "-f",
                    f"target_commitish={target}",
                    "-f",
                    "name=Upstream sources",
                    "-f",
                    f"body={RELEASE_NOTES}",
                    "-F",
                    "prerelease=true",
                ]
            )
        release = json.loads(found)
        self._upload_url = release["upload_url"].split("{", 1)[0]
        listing = self._run(
            [
                "gh",
                "api",
                "--paginate",
                f"repos/{{owner}}/{{repo}}/releases/{release['id']}/assets?per_page=100",
                "--jq",
                ".[] | {name, digest, size} | @json",
            ]
        )
        assets = {}
        for line in listing.splitlines():
            asset = json.loads(line)
            digest = (asset["digest"] or "").removeprefix("sha256:")
            assets[asset["name"]] = Asset(asset["name"], digest, asset["size"])
        return assets

    def upload(self, path: Path) -> None:
        """Attach ``path`` under its file name. GitHub rejects a name that exists."""
        name = urllib.parse.quote(path.name)
        self._run(
            [
                "gh",
                "api",
                "--method",
                "POST",
                "--silent",
                "-H",
                "Content-Type: application/octet-stream",
                f"{self._upload_url}?name={name}",
                "--input",
                str(path),
            ]
        )


class Uploads:
    """Attaches files to the release and records them for the manifest."""

    def __init__(
        self, release: Release, attached: dict[str, Asset], work: Path, urlopen: UrlOpen
    ) -> None:
        self.release = release
        self.attached = attached
        self.work = work
        self.urlopen = urlopen
        self.entries: list[dict[str, Any]] = []

    def add(
        self,
        asset: str,
        produce: Callable[[Path], File],
        *,
        sha256: str | None = None,
        md5: str | None = None,
        **entry: Any,
    ) -> None:
        """Attach the file that ``produce`` writes, unless the release has ``asset``.

        The file must match ``sha256`` and ``md5`` where given. An attached asset is
        checked through its digest instead, and is not produced again.
        """
        found = self.attached.get(asset)
        if found is None:
            file = produce(self.work / asset)
            check(asset, "SHA-256", file.sha256, sha256)
            check(asset, "MD5", file.md5, md5)
            self.release.upload(file.path)
            file.path.unlink()
            found = Asset(asset, file.sha256, file.size)
        else:
            check(f"{asset} (attached)", "SHA-256", found.sha256, sha256)
        if md5 is not None:
            entry["md5"] = md5
        self.entries.append({"asset": asset, **entry, "sha256": found.sha256, "size": found.size})

    def fetch(self, asset: str, url: str, **entry: Any) -> None:
        """Attach the file at ``url`` as ``asset``; ``entry`` is as for ``add``."""
        self.add(asset, lambda path: download(url, path, self.urlopen), url=url, **entry)


def core_math(config: dict[str, Any], uploads: Uploads, commit: str, run: Run = run) -> None:
    """Archive CORE-MATH at ``commit``, or else at the commit ``config`` pins.

    With no pin either, or with ``commit`` HEAD, the archive is of the head of
    CORE-MATH's default branch.
    """
    pinned = config.get("commit")
    clone = uploads.work / "core-math"
    run(
        [
            "git",
            "clone",
            "--quiet",
            "--filter=blob:none",
            "--no-checkout",
            config["repository"],
            str(clone),
        ]
    )
    # Checking out first fetches the commit's files in one batch; archiving a
    # partial clone directly would fetch them one at a time.
    run(["git", "-C", str(clone), "checkout", "--quiet", "--detach", commit or pinned or "HEAD"])
    sha = run(["git", "-C", str(clone), "rev-parse", "HEAD"]).strip()

    def archive(path: Path) -> File:
        run(
            [
                "git",
                "-C",
                str(clone),
                "archive",
                "--format=tar.gz",
                f"--prefix=core-math-{sha}/",
                "-o",
                str(path),
                sha,
            ]
        )
        return hash_file(path)

    uploads.add(
        f"core-math-{sha}.tar.gz",
        archive,
        kind="core-math",
        url=config["repository"],
        status="verified" if sha == pinned else "recorded",
        commit=sha,
    )
    shutil.rmtree(clone)


def testcases(config: dict[str, Any], uploads: Uploads) -> None:
    """Attach every file that SourceForge lists under the SWAN test cases.

    A file with a SHA-256 in ``config["sha256"]``, by its path under the
    prefix, must match it, and each one pinned there must still be listed.
    """
    pins: dict[str, str] = config.get("sha256", {})
    feed = download(config["rss"], uploads.work / "testcases.rss", uploads.urlopen)
    items = list(ET.parse(feed.path).getroot().iter("item"))
    feed.path.unlink()
    paths = [item.findtext("title", "").strip() for item in items]
    files = [path.removeprefix(config["prefix"]) for path in paths]
    unlisted = sorted(pins.keys() - set(files))
    if unlisted:
        raise SourceError(f"testcases: SourceForge no longer lists {', '.join(unlisted)}")
    for item, path, file in zip(items, paths, files, strict=True):
        # GitHub renames assets with other characters, which would leave the
        # manifest and the next run looking for a name that is not attached.
        name = re.sub(r"[^A-Za-z0-9._-]", ".", file.replace("/", "-"))
        uploads.fetch(
            f"testcases-{name}",
            config["download"] + urllib.parse.quote(path),
            sha256=pins.get(file),
            md5=item.findtext("{*}content/{*}hash[@algo='md5']"),
            kind="testcase",
            status="verified" if file in pins else "recorded",
        )


@dataclass(frozen=True)
class Tile:
    tile: str
    geotiff: str
    geotiff_sha256: str
    rat: str
    rat_sha256: str
    delivered: str


def scheme_tiles(path: Path, table: str) -> dict[str, Tile]:
    """Every tile with a GeoTIFF in a BlueTopo tile scheme (a GeoPackage), by ID."""
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            "SELECT tile, GeoTIFF_Link, GeoTIFF_SHA256_Checksum, RAT_Link, "
            f'RAT_SHA256_Checksum, Delivered_Date FROM "{table}" '
            "WHERE GeoTIFF_Link IS NOT NULL AND GeoTIFF_Link != ''"
        ).fetchall()
    return {row[0]: Tile(*row) for row in rows}


def bluetopo_scheme(
    bucket: str, key: str, sites: list[str], uploads: Uploads
) -> tuple[str, dict[str, Tile]]:
    """Attach one tile scheme and return its name and tiles."""
    name = key.rsplit("/", 1)[1]
    url = f"{bucket}/{key}"
    scheme = download(url, uploads.work / f"bluetopo-scheme-{name}", uploads.urlopen)
    tiles = scheme_tiles(scheme.path, Path(name).stem)
    uploads.add(
        scheme.path.name,
        lambda _: scheme,
        sha256=scheme.sha256,
        kind="bluetopo-scheme",
        url=url,
        status="recorded",
        sites=sites,
    )
    scheme.path.unlink(missing_ok=True)
    return name, tiles


def bluetopo(config: dict[str, Any], uploads: Uploads) -> None:
    """Attach each site's BlueTopo tiles and their raster attribute tables.

    NOAA keeps only the latest tile scheme, and links in older schemes stop
    resolving once tiles are republished. A site uses the scheme the study
    recorded while it is still listed, and the latest scheme otherwise.
    """
    bucket, prefix = config["bucket"], config["scheme_prefix"]
    listing = download(
        f"{bucket}/?list-type=2&prefix={prefix}",
        uploads.work / "bluetopo-schemes.xml",
        uploads.urlopen,
    )
    keys = re.findall(
        rf"<Key>({re.escape(prefix)}[^<]+\.gpkg)</Key>", listing.path.read_text("utf-8")
    )
    listing.path.unlink()
    by_key: dict[str, list[str]] = {}
    for site, record in config["sites"].items():
        key = record["tile_scheme"].removeprefix(f"{bucket}/")
        by_key.setdefault(key if key in keys else max(keys), []).append(site)
    for key, sites in sorted(by_key.items()):
        name, tiles = bluetopo_scheme(bucket, key, sites, uploads)
        for site in sites:
            for recorded in config["sites"][site]["tiles"]:
                tile = tiles.get(recorded["tile"])
                if tile is None:
                    raise SourceError(f"{site}: tile {recorded['tile']} has no GeoTIFF in {name}")
                republished = tile.geotiff_sha256 != recorded["sha256"]
                uploads.fetch(
                    f"bluetopo-{site}-{tile.geotiff.rsplit('/', 1)[1]}",
                    tile.geotiff,
                    sha256=tile.geotiff_sha256,
                    kind="bluetopo-geotiff",
                    status="republished" if republished else "verified",
                    site=site,
                    tile=tile.tile,
                    delivered=tile.delivered,
                    **({"recorded_sha256": recorded["sha256"]} if republished else {}),
                )
                uploads.fetch(
                    f"bluetopo-{site}-{tile.rat.rsplit('/', 1)[1]}",
                    tile.rat,
                    sha256=tile.rat_sha256,
                    kind="bluetopo-rat",
                    status="recorded",
                    site=site,
                    tile=tile.tile,
                )


def fetch(
    sources: dict[str, Any],
    release: Release,
    work: Path,
    *,
    target: str,
    core_math_commit: str,
    manifest: str,
    urlopen: UrlOpen = urllib.request.urlopen,
    run: Run = run,
) -> list[dict[str, Any]]:
    """Attach every source, then this run's manifest, and return its entries."""
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    uploads = Uploads(release, release.open(target), work, urlopen)
    swan = sources["swan"]
    uploads.fetch(swan["name"], swan["url"], sha256=swan["sha256"], kind="swan", status="verified")
    core_math(sources["core_math"], uploads, core_math_commit, run)
    testcases(sources["testcases"], uploads)
    bluetopo(sources["bluetopo"], uploads)
    path = work / manifest
    path.write_text(
        json.dumps({"commit": target, "assets": uploads.entries}, indent=2) + "\n", "utf-8"
    )
    release.upload(path)
    return uploads.entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch BarraCUDA's upstream sources into the upstream-sources release."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch", help="download, check and attach every source")
    command.add_argument("--sources", type=Path, default=REPO_ROOT / "third_party" / "sources.json")
    command.add_argument("--release", default="upstream-sources", help="release tag")
    command.add_argument(
        "--target", required=True, help="commit to tag if the release does not exist yet"
    )
    command.add_argument("--work", type=Path, required=True, help="scratch directory")
    command.add_argument(
        "--core-math-commit",
        default="",
        help="CORE-MATH commit to archive; empty means the one sources.json pins, "
        "and HEAD the head of its default branch",
    )
    command.add_argument("--manifest", required=True, help="asset name for this run's manifest")
    args = parser.parse_args(argv)
    sources = json.loads(args.sources.read_text("utf-8"))
    try:
        fetch(
            sources,
            Release(args.release),
            args.work,
            target=args.target,
            core_math_commit=args.core_math_commit,
            manifest=args.manifest,
        )
    except SourceError as error:
        print(f"upstream_sources: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
