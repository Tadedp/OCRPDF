"""SQLite WAL + FTS5 schema initialization and read-only Gateway queries."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.config import DEFAULT_LIST_LIMIT, DEFAULT_SEARCH_LIMIT


@dataclass(frozen=True, slots=True)
class ProcessingDocument:
    """In-flight Document record read by the Indexer supervision loop."""

    doc_id: int
    chord_task_id: str | None
    total_pages: int
    created_at: str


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


_DOCUMENT_SELECT = (
    "SELECT doc_id, filename, lang, status, total_pages, error_message, created_at FROM documents"
)


def _row_to_document_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite documents row into the wire-protocol document dictionary."""
    return {
        "doc_id": int(row["doc_id"]),
        "filename": str(row["filename"]),
        "lang": str(row["lang"]),
        "doc_status": str(row["status"]),
        "total_pages": int(row["total_pages"]),
        "error_message": row["error_message"],
        "created_at": str(row["created_at"]),
    }


def get_document(db_path: Path, doc_id: int) -> dict[str, Any] | None:
    """Return a single registered document by doc_id from read-only SQLite, or None."""
    query = f"{_DOCUMENT_SELECT} WHERE doc_id = ? LIMIT 1"
    with contextlib.closing(open_readonly_connection(db_path)) as conn:
        row = conn.execute(query, (doc_id,)).fetchone()
    return _row_to_document_dict(row) if row is not None else None


def find_active_document(
    conn: sqlite3.Connection,
    sha256: str,
    lang: str,
) -> dict[str, Any] | None:
    """Find an active (non-FAILED) document matching (sha256, lang)."""
    row = conn.execute(
        """
        SELECT doc_id, status, total_pages
        FROM documents
        WHERE sha256 = ? AND lang = ? AND status != 'FAILED'
        LIMIT 1
        """,
        (sha256, lang),
    ).fetchone()
    if row is None:
        return None
    return {
        "doc_id": int(row["doc_id"]),
        "doc_status": str(row["status"]),
        "total_pages": int(row["total_pages"]),
    }


def insert_processing_document(
    conn: sqlite3.Connection,
    filename: str,
    sha256: str,
    lang: str,
    total_pages: int,
    created_at: str,
) -> int:
    """Insert a new PROCESSING document row and return its generated doc_id."""
    cursor = conn.execute(
        """
        INSERT INTO documents (
            filename, sha256, lang, status, total_pages, chord_task_id, error_message, created_at
        )
        VALUES (?, ?, ?, 'PROCESSING', ?, NULL, NULL, ?)
        """,
        (filename, sha256, lang, total_pages, created_at),
    )
    conn.commit()
    assert cursor.lastrowid is not None
    return int(cursor.lastrowid)


def set_document_chord_task_id(conn: sqlite3.Connection, doc_id: int, chord_task_id: str) -> None:
    """Persist the dispatched Celery chord_task_id for a PROCESSING document."""
    conn.execute(
        "UPDATE documents SET chord_task_id = ? WHERE doc_id = ?",
        (chord_task_id, doc_id),
    )
    conn.commit()


def delete_document(conn: sqlite3.Connection, doc_id: int) -> None:
    """Delete a document row during rollback after failed dispatch."""
    conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
    conn.commit()


def mark_orphan_processing_failed(conn: sqlite3.Connection, error_message: str) -> list[int]:
    """Mark PROCESSING rows with NULL chord_task_id as FAILED and return their doc_ids."""
    rows = conn.execute(
        """
        SELECT doc_id
        FROM documents
        WHERE status = 'PROCESSING' AND chord_task_id IS NULL
        ORDER BY doc_id ASC
        """
    ).fetchall()
    doc_ids = [int(row["doc_id"]) for row in rows]
    if not doc_ids:
        return []
    conn.execute(
        """
        UPDATE documents
        SET status = 'FAILED', error_message = ?
        WHERE status = 'PROCESSING' AND chord_task_id IS NULL
        """,
        (error_message,),
    )
    conn.commit()
    return doc_ids


def list_processing_documents(conn: sqlite3.Connection) -> list[ProcessingDocument]:
    """Return all PROCESSING documents awaiting OCR completion supervision."""
    rows = conn.execute(
        """
        SELECT doc_id, chord_task_id, total_pages, created_at
        FROM documents
        WHERE status = 'PROCESSING'
        ORDER BY doc_id ASC
        """
    ).fetchall()
    return [
        ProcessingDocument(
            doc_id=int(row["doc_id"]),
            chord_task_id=row["chord_task_id"],
            total_pages=int(row["total_pages"]),
            created_at=str(row["created_at"]),
        )
        for row in rows
    ]


def index_document_pages(
    conn: sqlite3.Connection,
    doc_id: int,
    pages: Sequence[tuple[int, str]],
) -> None:
    """Insert all recognized Pages into pages_fts and mark Document INDEXED atomically."""
    with conn:
        conn.executemany(
            "INSERT INTO pages_fts (doc_id, page_num, text) VALUES (?, ?, ?)",
            [(doc_id, page_num, text) for page_num, text in pages],
        )
        conn.execute(
            "UPDATE documents SET status = 'INDEXED', error_message = NULL WHERE doc_id = ?",
            (doc_id,),
        )


def mark_document_failed(conn: sqlite3.Connection, doc_id: int, error_message: str) -> None:
    """Transition a Document to FAILED with its failure reason."""
    conn.execute(
        "UPDATE documents SET status = 'FAILED', error_message = ? WHERE doc_id = ?",
        (error_message, doc_id),
    )
    conn.commit()


_FTS5_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')


def sanitize_fts5_query(raw_query: str) -> str:
    """Deterministically normalize and quote a user query for safe FTS5 MATCH evaluation."""
    if not isinstance(raw_query, str):
        raise ValueError("Search query must be a string")
    if "\x00" in raw_query:
        raise ValueError("Search query must not contain NUL bytes")

    normalized = raw_query
    if normalized.count('"') % 2 == 1:
        idx = normalized.rfind('"')
        normalized = f"{normalized[:idx]} {normalized[idx + 1 :]}"

    tokens: list[str] = []
    for match in _FTS5_TOKEN_RE.finditer(normalized):
        phrase, word = match.groups()
        part = (phrase if phrase is not None else word).strip()
        if not part or not any(ch.isalnum() for ch in part):
            continue
        escaped = part.replace('"', '""')
        tokens.append(f'"{escaped}"')

    if not tokens:
        raise ValueError("Search query must contain at least one searchable term")
    return " ".join(tokens)


def search_pages(
    db_path: Path,
    raw_query: str,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> list[dict[str, Any]]:
    """Run a read-only FTS5 page search returning Search Hits ranked by -bm25."""
    fts_query = sanitize_fts5_query(raw_query)
    with contextlib.closing(open_readonly_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT
                pages_fts.doc_id,
                d.filename,
                d.lang,
                pages_fts.page_num,
                -bm25(pages_fts) AS score,
                snippet(pages_fts, 2, '[', ']', '...', 16) AS snippet
            FROM pages_fts
            JOIN documents AS d ON d.doc_id = pages_fts.doc_id
            WHERE pages_fts MATCH ?
              AND d.status = 'INDEXED'
            ORDER BY bm25(pages_fts) ASC, pages_fts.doc_id DESC, pages_fts.page_num ASC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    return [
        {
            "doc_id": int(row["doc_id"]),
            "filename": str(row["filename"]),
            "lang": str(row["lang"]),
            "page_num": int(row["page_num"]),
            "score": float(row["score"]),
            "snippet": str(row["snippet"]),
        }
        for row in rows
    ]


def list_documents(
    db_path: Path,
    status: str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
) -> list[dict[str, Any]]:
    """Return registered documents ordered by doc_id DESC from read-only SQLite."""
    query = _DOCUMENT_SELECT
    params: list[Any] = []
    if status is not None:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY doc_id DESC LIMIT ?"
    params.append(limit)

    with contextlib.closing(open_readonly_connection(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()

    return [_row_to_document_dict(row) for row in rows]
