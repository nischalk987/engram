"""SQLite persistence adapter for ENGRAM memory records."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable


class SQLiteStoreError(RuntimeError):
    """Raised when persistent storage cannot be read or updated."""


class SQLiteMemoryStore:
    """Persist an ordered memory ledger and directed memory relationships."""

    SCHEMA_VERSION = 6

    def __init__(self, database_path: str | Path) -> None:
        if database_path is None:
            raise SQLiteStoreError("database_path must be a filesystem path")
        self.database_path = str(database_path)
        self._connection = None
        self._lock = threading.RLock()
        try:
            self._connection = sqlite3.connect(self.database_path, check_same_thread=False)
            self._connection.execute("PRAGMA foreign_keys = ON")
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2, 3, 4, 5, self.SCHEMA_VERSION):
                raise SQLiteStoreError(
                    f"unsupported database schema version {version}; expected 0, 1, 2, 3, 4, 5, or {self.SCHEMA_VERSION}"
                )
            with self._connection:
                self._connection.execute("""CREATE TABLE IF NOT EXISTS memories (
                    memory_id INTEGER PRIMARY KEY CHECK(memory_id > 0),
                    text TEXT NOT NULL CHECK(length(text) > 0),
                    pattern_json TEXT NOT NULL,
                    created_order INTEGER NOT NULL UNIQUE CHECK(created_order > 0)
                )""")
                columns = {row[1] for row in self._connection.execute("PRAGMA table_info(memories)")}
                if "metadata_json" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")
                if "tags_json" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")
                if "expires_at" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN expires_at REAL")
                if "created_at" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN created_at REAL")
                if "last_accessed_at" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN last_accessed_at REAL")
                if "access_count" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0")
                if "importance" not in columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN importance REAL NOT NULL DEFAULT 0.5 CHECK(importance >= 0 AND importance <= 1)")
                self._connection.execute(
                    "UPDATE memories SET created_at=? WHERE created_at IS NULL", (time.time(),)
                )
                self._connection.execute("""CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                )""")
                self._connection.execute(
                    "INSERT OR IGNORE INTO metadata(key,value) VALUES('vector_size','')"
                )
                next_id = self._connection.execute(
                    "SELECT COALESCE(MAX(memory_id), 0) + 1 FROM memories"
                ).fetchone()[0]
                self._connection.execute(
                    "INSERT OR IGNORE INTO metadata(key,value) VALUES('next_memory_id',?)",
                    (str(next_id),),
                )
                self._connection.execute("""CREATE TABLE IF NOT EXISTS memory_relationships (
                    relationship_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_memory_id INTEGER NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    target_memory_id INTEGER NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    relationship_type TEXT NOT NULL CHECK(length(relationship_type) > 0),
                    created_at REAL NOT NULL,
                    CHECK(source_memory_id <> target_memory_id),
                    UNIQUE(source_memory_id, target_memory_id, relationship_type)
                )""")
                self._connection.execute(
                    "INSERT OR IGNORE INTO metadata(key,value) VALUES('next_relationship_id','1')"
                )
                self._connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_relationships_source ON memory_relationships(source_memory_id)"
                )
                self._connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_relationships_target ON memory_relationships(target_memory_id)"
                )
                self._connection.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")
        except (sqlite3.Error, OSError, SQLiteStoreError) as exc:
            self.close()
            if isinstance(exc, SQLiteStoreError):
                raise
            raise SQLiteStoreError(f"could not initialize SQLite storage: {exc}") from exc

    def load(self):
        with self._lock:
            try:
                row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='vector_size'"
                ).fetchone()
                if row is None:
                    raise SQLiteStoreError("database metadata is incomplete")
                vector_size = int(row[0]) if row[0] else None
                next_id_row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='next_memory_id'"
                ).fetchone()
                if next_id_row is None:
                    raise SQLiteStoreError("database next_memory_id metadata is missing")
                next_memory_id = int(next_id_row[0])
                rows = self._connection.execute(
                    "SELECT memory_id,text,pattern_json,metadata_json,tags_json,expires_at,created_at,last_accessed_at,access_count,importance FROM memories ORDER BY created_order"
                ).fetchall()
                records = []
                for memory_id, text, encoded, metadata_json, tags_json, expires_at, created_at, last_accessed_at, access_count, importance in rows:
                    pattern = json.loads(encoded)
                    metadata = json.loads(metadata_json or "{}")
                    tags = json.loads(tags_json or "[]")
                    if not isinstance(pattern, list) or any(type(x) is not int or x not in (-1, 1) for x in pattern):
                        raise SQLiteStoreError(f"invalid bipolar pattern for memory {memory_id}")
                    if not isinstance(metadata, dict) or not isinstance(tags, list):
                        raise SQLiteStoreError(f"invalid metadata or tags for memory {memory_id}")
                    records.append((int(memory_id), text, tuple(pattern), metadata, tuple(tags), expires_at, created_at, last_accessed_at, access_count, importance))
                if next_memory_id <= max((record[0] for record in records), default=0):
                    raise SQLiteStoreError("next_memory_id must be greater than every stored memory ID")
                relationships = [
                    (int(rid), int(source), int(target), kind, float(created_at))
                    for rid, source, target, kind, created_at in self._connection.execute(
                        "SELECT relationship_id,source_memory_id,target_memory_id,relationship_type,created_at FROM memory_relationships ORDER BY relationship_id"
                    ).fetchall()
                ]
                next_relationship_row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='next_relationship_id'"
                ).fetchone()
                next_relationship_id = int(next_relationship_row[0]) if next_relationship_row else (
                    max((relationship[0] for relationship in relationships), default=0) + 1
                )
                if next_relationship_id <= max((edge[0] for edge in relationships), default=0):
                    raise SQLiteStoreError("next_relationship_id must be greater than every stored relationship ID")
                review_row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='consolidation_review_ledger'"
                ).fetchone()
                review_ledger = json.loads(review_row[0]) if review_row and review_row[0] else {}
                if not isinstance(review_ledger, dict):
                    raise SQLiteStoreError("consolidation review ledger must be an object")
                return vector_size, next_memory_id, records, relationships, next_relationship_id, review_ledger
            except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise SQLiteStoreError(f"could not load memory database: {exc}") from exc

    def save_state(self, vector_size: int, next_memory_id: int, records: Iterable[tuple],
                   relationships: Iterable[tuple] = (), next_relationship_id: int = 1,
                   review_ledger: dict | None = None) -> None:
        snapshot = []
        for record in records:
            if len(record) == 5:
                record = (*record, None)
            if len(record) == 6:
                record = (*record, time.time(), None, 0, 0.5)
            if len(record) == 9:
                record = (*record, 0.5)
            snapshot.append(record)
        relationship_snapshot = list(relationships)
        with self._lock:
            try:
                with self._connection:
                    row = self._connection.execute(
                        "SELECT value FROM metadata WHERE key='vector_size'"
                    ).fetchone()
                    current = row[0] if row else ""
                    if current and int(current) != vector_size:
                        raise SQLiteStoreError(f"database vector_size is {current}, not {vector_size}")
                    self._connection.execute("UPDATE metadata SET value=? WHERE key='vector_size'", (str(vector_size),))
                    self._connection.execute("UPDATE metadata SET value=? WHERE key='next_memory_id'", (str(next_memory_id),))
                    self._connection.execute(
                        "UPDATE metadata SET value=? WHERE key='next_relationship_id'",
                        (str(next_relationship_id),),
                    )
                    self._connection.execute(
                        "INSERT INTO metadata(key,value) VALUES('consolidation_review_ledger',?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (json.dumps(review_ledger or {}, ensure_ascii=False, allow_nan=False),),
                    )
                    # Capture relationships before replacing memory rows. Their foreign keys
                    # are intentionally removed/reinserted inside this same transaction.
                    self._connection.execute("DELETE FROM memory_relationships")
                    self._connection.execute("DELETE FROM memories")
                    self._connection.executemany(
                        """INSERT INTO memories
                        (memory_id,text,pattern_json,created_order,metadata_json,tags_json,expires_at,created_at,last_accessed_at,access_count,importance)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        [
                            (mid, text, json.dumps(list(pattern)), order,
                             json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                             json.dumps(list(tags), ensure_ascii=False), expires_at, created_at, last_accessed_at, access_count, importance)
                            for order, (mid, text, pattern, metadata, tags, expires_at, created_at, last_accessed_at, access_count, importance) in enumerate(snapshot, 1)
                        ],
                    )
                    self._connection.executemany(
                        """INSERT INTO memory_relationships
                        (relationship_id,source_memory_id,target_memory_id,relationship_type,created_at)
                        VALUES(?,?,?,?,?)""",
                        relationship_snapshot,
                    )
            except (sqlite3.Error, ValueError, TypeError) as exc:
                raise SQLiteStoreError(f"could not save memory database: {exc}") from exc


    def load_knowledge_graph(self) -> dict:
        """Return the typed graph ledger stored alongside the memory ledger."""
        with self._lock:
            try:
                row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='typed_knowledge_graph'"
                ).fetchone()
                if row is None or not row[0]:
                    return {"entities": [], "memory_links": [], "entity_relationships": [],
                            "next_entity_id": 1, "next_memory_link_id": 1,
                            "next_entity_relationship_id": 1}
                value = json.loads(row[0])
                if not isinstance(value, dict):
                    raise SQLiteStoreError("typed knowledge graph must be an object")
                return value
            except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise SQLiteStoreError(f"could not load typed knowledge graph: {exc}") from exc

    def save_knowledge_graph(self, graph: dict) -> None:
        """Atomically persist a validated typed graph ledger."""
        try:
            encoded = json.dumps(graph, ensure_ascii=False, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise SQLiteStoreError("typed knowledge graph must contain finite JSON values") from exc
        with self._lock:
            try:
                with self._connection:
                    self._connection.execute(
                        "INSERT INTO metadata(key,value) VALUES('typed_knowledge_graph',?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (encoded,)
                    )
            except sqlite3.Error as exc:
                raise SQLiteStoreError(f"could not save typed knowledge graph: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                try:
                    self._connection.close()
                except sqlite3.Error:
                    pass
                self._connection = None

    def __enter__(self) -> "SQLiteMemoryStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
