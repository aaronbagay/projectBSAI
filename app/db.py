"""
SQLite + sqlite-vec access layer.

Strategy:
- One connection per OS thread via `threading.local()`.
- Read-only URI (`mode=ro`) since the container never writes (architecture §1).
- `busy_timeout` guards against concurrent reads during WAL checkpoint.
- sqlite-vec is loaded lazily on first use per thread.

All public functions are synchronous and intended to be called from
`asyncio.to_thread(...)` by the retrieval layer.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any, Iterable

import sqlite_vec
from sqlite_vec import serialize_float32

from app.config import settings

_local = threading.local()


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------
def _conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is not None:
        return conn

    conn = sqlite3.connect(
        f"file:{settings.db_path}?mode=ro",
        uri=True,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    # sqlite_vec.load() only calls load_extension(); it does not enable extension loading,
    # so without these two calls it fails with "not authorized".
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    _local.conn = conn
    return conn


def close_thread_conn() -> None:
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
        _local.conn = None


# ---------------------------------------------------------------------------
# Search legs
# ---------------------------------------------------------------------------
def knn_chunks(qvec: list[float], k: int) -> list[sqlite3.Row]:
    """Return top-`k` chunks by cosine distance (ascending = closest first)."""
    sql = """
        SELECT vc.chunk_id, vc.distance, pc.reference, pc.verse_ids_json
        FROM vec_chunks vc
        JOIN passage_chunks pc ON pc.chunk_id = vc.chunk_id
        WHERE vc.embedding MATCH ? AND k = ?
        ORDER BY vc.distance ASC
    """
    return _conn().execute(sql, (serialize_float32(qvec), k)).fetchall()


def fts_verses(fts_query: str, limit: int) -> list[sqlite3.Row]:
    """Return top-`limit` verses by bm25 (ascending rank = better)."""
    if not fts_query:
        return []
    sql = """
        SELECT verse_id, reference, text, bm25(verses_fts) AS rank
        FROM verses_fts
        WHERE verses_fts MATCH ?
        ORDER BY rank ASC
        LIMIT ?
    """
    return _conn().execute(sql, (fts_query, limit)).fetchall()


# ---------------------------------------------------------------------------
# Batch verse lookups
# ---------------------------------------------------------------------------
def verses_by_ids(ids: Iterable[str]) -> dict[str, sqlite3.Row]:
    ids = list(ids)
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    sql = f"""
        SELECT id, book, book_order, chapter, verse_num, text,
               book || ' ' || chapter || ':' || verse_num AS reference
        FROM verses
        WHERE id IN ({placeholders})
    """
    return {row["id"]: row for row in _conn().execute(sql, ids).fetchall()}


# ---------------------------------------------------------------------------
# Cross-references
# ---------------------------------------------------------------------------
def xrefs_for_verse(verse_id: str, limit: int) -> list[sqlite3.Row]:
    sql = """
        SELECT cr.target_verse_id, v.book, v.chapter, v.verse_num, v.text,
               cr.source, cr.raw_ref,
               v.book || ' ' || v.chapter || ':' || v.verse_num AS reference
        FROM cross_refs cr
        JOIN verses v ON v.id = cr.target_verse_id
        WHERE cr.source_verse_id = ?
        LIMIT ?
    """
    return _conn().execute(sql, (verse_id, limit)).fetchall()


# ---------------------------------------------------------------------------
# Health probe (cheap)
# ---------------------------------------------------------------------------
def ping() -> bool:
    _conn().execute("SELECT 1 FROM verses LIMIT 1").fetchone()
    return True