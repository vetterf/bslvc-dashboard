"""Discover the database snapshots installed alongside the current database."""

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import sqlite3


_RELEASES = {
    "20260512": "v.1.0",
    "20260616": "v.1.2",
    "20260629": "v.1.3",
    "20261208": "v.1.4",
}
_ARCHIVES = ("v.1.0", "v.1.2", "v.1.3")


@dataclass(frozen=True)
class DatabaseVersion:
    key: str
    path: Path
    version: str
    label: str
    identity: str


_active_database: ContextVar[DatabaseVersion | None] = ContextVar("active_database", default=None)


def _read_version(path: Path) -> str:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT Version FROM DatabaseMetadata").fetchall()
    if len(rows) != 1 or rows[0][0] is None or not str(rows[0][0]).strip():
        raise ValueError(f"Database {path.name} must contain exactly one version.")
    return str(rows[0][0]).strip()


@lru_cache(maxsize=8)
def discover_database_versions(latest_path: str | Path) -> tuple[DatabaseVersion, ...]:
    """Return installed, explicitly named snapshots, reading their metadata."""
    latest = Path(latest_path).resolve(strict=True)
    paths = [("latest", latest)]
    for tag in _ARCHIVES:
        path = latest.parent / f"BSLVC_sqlite_{tag}.db"
        if path.exists():
            paths.append((tag, path))

    versions = []
    for key, path in paths:
        version = _read_version(path)
        tag = _RELEASES.get(version)
        if key != "latest" and tag != key:
            raise ValueError(f"Database {path.name} does not match release {key}.")
        label = f"BSLVC {tag or 'latest'} ({version})"
        if key == "latest":
            label = f"{label} (default)"
        versions.append(DatabaseVersion(
            key=key,
            path=path,
            version=version,
            label=label,
            identity=_file_digest(path),
        ))
    default = next((version for version in versions if version.key == "latest"), None)
    others = sorted(
        (version for version in versions if version.key != "latest"),
        key=lambda version: version.label.casefold(),
    )
    return tuple(([default] if default is not None else []) + others)


@contextmanager
def database_scope(key: str, latest_path: str | Path, *, identity: str | None = None):
    """Select a validated snapshot for the current execution context."""
    versions = {version.key: version for version in discover_database_versions(latest_path)}
    if key not in versions:
        raise ValueError(f"Unknown database version: {key!r}")
    version = versions[key]
    if identity is not None and version.identity != identity:
        raise ValueError(f"Database snapshot {key!r} has changed; reload the dashboard.")
    token = _active_database.set(version)
    try:
        yield version
    finally:
        _active_database.reset(token)


def active_database(latest_path: str | Path) -> DatabaseVersion:
    """Return the snapshot selected in this context, or the configured default."""
    return _active_database.get() or discover_database_versions(latest_path)[0]


def _file_digest(path: Path) -> str:
    with path.open("rb") as database:
        return hashlib.file_digest(database, "sha256").hexdigest()
