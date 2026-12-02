"""Download files politely, cache them, and record what was fetched.

Every download lands in ``data/raw/<subdir>/`` and gets a manifest entry with
its URL, SHA-256 checksum, size and retrieval time, so any processed figure can
be traced to the exact bytes it came from.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

from rtt_sim.config import RAW_DIR, USER_AGENT

MANIFEST_PATH = RAW_DIR / "manifest.json"


class FetchError(RuntimeError):
    """Raised when a file cannot be downloaded after all retries."""


@dataclass(frozen=True)
class ManifestEntry:
    """One downloaded file."""

    url: str
    path: str
    sha256: str
    bytes: int
    retrieved_at: str


def _client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(60.0, connect=20.0),
    )


def get_text(url: str, retries: int = 4) -> str:
    """Fetch a web page and return its text, retrying on transient failures.

    Args:
        url: Page to fetch.
        retries: Attempts before giving up.

    Returns:
        The decoded response body.

    Raises:
        FetchError: If every attempt fails.
    """
    last: Exception | None = None
    with _client() as client:
        for attempt in range(retries):
            try:
                response = client.get(url)
                response.raise_for_status()
                return response.text
            except (httpx.HTTPError, httpx.TransportError) as exc:
                last = exc
                time.sleep(2**attempt)
    raise FetchError(f"Could not fetch {url}: {last}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict[str, ManifestEntry]:
    """Read the download manifest, keyed by URL."""
    if not MANIFEST_PATH.exists():
        return {}
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {item["url"]: ManifestEntry(**item) for item in raw}


def _save_manifest(entries: dict[str, ManifestEntry]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted((asdict(e) for e in entries.values()), key=lambda e: e["path"])
    MANIFEST_PATH.write_text(json.dumps(ordered, indent=2), encoding="utf-8")


def download(url: str, subdir: str, retries: int = 4, force: bool = False) -> Path:
    """Download ``url`` into ``data/raw/<subdir>/`` unless it is already cached.

    NHS England file names carry a random suffix and a revised file gets a new
    name, so a cached file with the same name is the same publication.

    Args:
        url: File to download.
        subdir: Folder under ``data/raw`` for this source.
        retries: Attempts before giving up.
        force: Re-download even when a cached copy exists.

    Returns:
        Path to the local file.

    Raises:
        FetchError: If every attempt fails or the server returns an empty file.
    """
    name = unquote(Path(urlparse(url).path).name)
    target = RAW_DIR / subdir / name
    manifest = load_manifest()
    if target.exists() and target.stat().st_size > 0 and not force:
        if url not in manifest:
            manifest[url] = _entry(url, target)
            _save_manifest(manifest)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    last: Exception | None = None
    with _client() as client:
        for attempt in range(retries):
            try:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as fh:
                        for chunk in response.iter_bytes(1 << 16):
                            fh.write(chunk)
                if tmp.stat().st_size == 0:
                    raise FetchError(f"Empty response from {url}")
                tmp.replace(target)
                manifest[url] = _entry(url, target)
                _save_manifest(manifest)
                return target
            except (httpx.HTTPError, httpx.TransportError, FetchError) as exc:
                last = exc
                time.sleep(2**attempt)
    raise FetchError(f"Could not download {url}: {last}")


def _entry(url: str, path: Path) -> ManifestEntry:
    return ManifestEntry(
        url=url,
        path=path.relative_to(RAW_DIR).as_posix(),
        sha256=_sha256(path),
        bytes=path.stat().st_size,
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
