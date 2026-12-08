"""SQLite WAL + FTS5 schema initialization and read-only Gateway queries."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any

from common.config import DEFAULT_LIST_LIMIT

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    lang TEXT NOT NULL,
    status TEXT NOT NULL,
    total_pages INTEGER NOT NULL,
    chord_task_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_sha256_lang_active
ON documents(sha256, lang) WHERE status != 'FAILED';

CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
    doc_id UNINDEXED,
    page_num UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


def init_database(db_path: Path) -> sqlite3.Connection:
    """Open the sole read-write SQLite WAL connection and ensure schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


def open_readonly_connection(db_path: Path, timeout: float = 5.0) -> sqlite3.Connection:
    """Open a read-only SQLite connection using URI ?mode=ro with busy timeout."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


def list_documents(
    db_path: Path,
    status: str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
) -> list[dict[str, Any]]:
    """Return registered documents ordered by doc_id DESC from read-only SQLite."""
    query = (
        "SELECT doc_id, filename, lang, status, total_pages, error_message, created_at "
        "FROM documents"
    )
    params: list[Any] = []
    if status is not None:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY doc_id DESC LIMIT ?"
    params.append(limit)

    with contextlib.closing(open_readonly_connection(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()

    return [
        {
            "doc_id": int(row["doc_id"]),
            "filename": str(row["filename"]),
            "lang": str(row["lang"]),
            "doc_status": str(row["status"]),
            "total_pages": int(row["total_pages"]),
            "error_message": row["error_message"],
            "created_at": str(row["created_at"]),
        }
        for row in rows
    ]
