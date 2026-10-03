from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock


def cache_key(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ArtifactCache:
    """Success-only cache. Per-key process locks prevent repeated seed computation."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "locks").mkdir(exist_ok=True)
        self.path = self.directory / "artifacts.sqlite3"
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS artifacts (
                    kind TEXT NOT NULL, cache_key TEXT NOT NULL, payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    PRIMARY KEY(kind, cache_key)
                );
                CREATE TABLE IF NOT EXISTS profile_seeds (
                    profile_id TEXT NOT NULL, seed_sha256 TEXT NOT NULL,
                    model_identity TEXT NOT NULL, embedding_cache_key TEXT NOT NULL,
                    PRIMARY KEY(profile_id, seed_sha256, model_identity)
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    run_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL,
                    utterance_sha256 TEXT NOT NULL, seed_sha256 TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.execute("PRAGMA busy_timeout=60000")
            with db:
                yield db
        finally:
            db.close()

    def get(self, kind: str, key: str) -> Any | None:
        with self.connection() as db:
            row = db.execute("SELECT payload_json FROM artifacts WHERE kind=? AND cache_key=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def get_or_compute(self, kind: str, key: str, compute: Callable[[], Any],
                       cacheable: Callable[[Any], bool] | None = None) -> tuple[Any, bool]:
        with FileLock(str(self.directory / "locks" / f"{cache_key(kind, key)}.lock")):
            existing = self.get(kind, key)
            if existing is not None:
                return existing, True
            value = compute()
            if value is not None and (cacheable is None or cacheable(value)):
                payload = json.dumps(value, ensure_ascii=False, allow_nan=False)
                with self.connection() as db:
                    db.execute("INSERT OR REPLACE INTO artifacts(kind,cache_key,payload_json) VALUES(?,?,?)", (kind, key, payload))
            return value, False

    def register_seed(self, profile: str, sha: str, model: str, key: str) -> None:
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO profile_seeds VALUES(?,?,?,?)", (profile, sha, model, key))

    def save_analysis(self, result: dict) -> None:
        with self.connection() as db:
            db.execute("INSERT INTO analyses(run_id,profile_id,utterance_sha256,seed_sha256,result_json) VALUES(?,?,?,?,?)",
                       (result["run_id"], result["profile_id"], result["audio_metadata"]["utterance"]["sha256"],
                        result["audio_metadata"]["seed"]["sha256"], json.dumps(result, ensure_ascii=False, allow_nan=False)))
