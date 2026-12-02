"""Local library inventory and content-addressed analysis results."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

from autodj import BeatloomError
from autodj.analysis import EXTRACTOR, analyze_pcm
from autodj.audio import FORMATS, FFmpeg

DB_VERSION = 1


def default_database() -> Path:
    if home := os.environ.get("BEATLOOM_HOME"):
        return Path(home) / "library.sqlite3"
    root = Path(os.environ["LOCALAPPDATA"]) if "LOCALAPPDATA" in os.environ else (
        Path.home() / ".local" / "share"
    )
    return root / "Beatloom" / "library.sqlite3"


@contextmanager
def library(path: Path, *, sources: tuple[Path, ...] = ()) -> Iterator[sqlite3.Connection]:
    path = path.resolve()
    if path.exists() and any(path.samefile(source) for source in sources):
        raise BeatloomError("The analysis database cannot be a source audio file")
    if path.suffix.lower() not in {".sqlite", ".sqlite3", ".db"}:
        raise BeatloomError("Library database must use a .sqlite, .sqlite3 or .db extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, DB_VERSION):
                raise BeatloomError(f"Unsupported library database version: {version}")
            if version == 0:
                db.execute(
                    "CREATE TABLE tracks(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, "
                    "size_bytes INTEGER NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE analyses(sha256 TEXT NOT NULL, extractor TEXT NOT NULL, "
                    "adapter TEXT NOT NULL, report TEXT NOT NULL, "
                    "PRIMARY KEY(sha256, extractor, adapter))"
                )
                db.execute(f"PRAGMA user_version = {DB_VERSION}")
        yield db


def discover(inputs: list[Path]) -> list[Path]:
    tracks = set()
    for path in inputs:
        if path.is_dir():
            tracks.update(p.resolve() for p in path.rglob("*")
                          if p.suffix.lower() in FORMATS and p.is_file())
        elif path.is_file() and path.suffix.lower() in FORMATS:
            tracks.add(path.resolve())
        else:
            raise BeatloomError(f"Not a supported audio file or directory: {path}")
    if not tracks:
        raise BeatloomError("No WAV, FLAC or MP3 files found")
    return sorted(tracks)


def fingerprint(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    current = path.stat()
    if any(
        (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        != (before.st_size, before.st_mtime_ns, before.st_ino)
        for stat in (after, current)
    ):
        raise BeatloomError(f"Source changed while reading: {path}")
    return digest, before.st_size


def _publish_track(db: sqlite3.Connection, path: Path, digest: str, size: int) -> None:
    db.execute(
        "INSERT INTO tracks VALUES (?, ?, ?) ON CONFLICT(path) DO UPDATE SET "
        "sha256 = excluded.sha256, size_bytes = excluded.size_bytes", (str(path), digest, size)
    )


def scan_track(db: sqlite3.Connection, path: Path) -> dict:
    digest, size = fingerprint(path)
    with db:
        _publish_track(db, path, digest, size)
    return {"path": str(path), "sha256": digest, "size_bytes": size}


def analyze_track(db: sqlite3.Connection, path: Path, ffmpeg: FFmpeg, adapter: str) -> dict:
    digest, size = fingerprint(path)
    # The format is forced from the extension; a renamed copy must pass the new demuxer.
    cache_adapter = f"{adapter} / {FORMATS[path.suffix.lower()]}"
    key = (digest, EXTRACTOR, cache_adapter)
    cached = db.execute(
        "SELECT report FROM analyses WHERE sha256 = ? AND extractor = ? AND adapter = ?", key
    ).fetchone()
    if cached:
        report = json.loads(cached[0])
    else:
        with TemporaryDirectory(prefix="beatloom-analysis-") as work:
            pcm = ffmpeg.decode(path, Path(work) / "audio.raw")
            report = analyze_pcm(pcm, path)
        if fingerprint(path) != (digest, size):
            raise BeatloomError(f"Source changed during analysis: {path}")
    with db:
        _publish_track(db, path, digest, size)
        if not cached:
            db.execute(
                "INSERT OR IGNORE INTO analyses VALUES (?, ?, ?, ?)",
                (*key, json.dumps(report, allow_nan=False)),
            )
    return {"path": str(path), "sha256": digest, "extractor": EXTRACTOR,
            "adapter": adapter, "cache_hit": cached is not None, **report}


def analyze_sources(sources: list[Path], database: Path) -> tuple[list[dict], list[dict]]:
    ffmpeg = FFmpeg()
    adapter = ffmpeg.version()
    reports, errors = [], []
    with library(database, sources=tuple(sources)) as db:
        for path in sources:
            try:
                reports.append(analyze_track(db, path, ffmpeg, adapter))
            except (BeatloomError, OSError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
    return reports, errors
