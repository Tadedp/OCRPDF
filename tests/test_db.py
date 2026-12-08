"""Unit tests for SQLite WAL + FTS5 schema initialization and read-only queries."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest

from server.db import init_database, list_documents, open_readonly_connection


def _insert_doc(
    conn: sqlite3.Connection,
    filename: str,
    sha256: str,
    lang: str,
    status: str,
    total_pages: int,
    created_at: str,
) -> None:
    """Insert a document row for database constraint tests."""
    conn.execute(
        """
        INSERT INTO documents (filename, sha256, lang, status, total_pages, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (filename, sha256, lang, status, total_pages, created_at),
    )


def test_init_database_wal_partial_unique_index_and_fts5_diacritics(tmp_path: Path) -> None:
    """init_database configures WAL, partial unique index, and diacritic-insensitive FTS5."""
    db_path = tmp_path / "nested" / "index.db"
    with contextlib.closing(init_database(db_path)) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) == 5000

        _insert_doc(conn, "doc1.pdf", "abc123", "spa", "PROCESSING", 3, "2026-12-08T00:00:00Z")

        # Duplicate active (sha256, lang) must be rejected by the partial unique index.
        with pytest.raises(sqlite3.IntegrityError):
            _insert_doc(
                conn,
                "doc1_dup.pdf",
                "abc123",
                "spa",
                "PROCESSING",
                3,
                "2026-12-08T00:00:01Z",
            )

        # Same sha256 with a different OCR Language is allowed.
        _insert_doc(conn, "doc1_en.pdf", "abc123", "eng", "INDEXED", 3, "2026-12-08T00:00:02Z")

        # Multiple FAILED rows and a subsequent active row with same (sha256, lang) are allowed.
        _insert_doc(conn, "failed1.pdf", "def456", "spa", "FAILED", 2, "2026-12-08T00:00:03Z")
        _insert_doc(conn, "retry.pdf", "def456", "spa", "PROCESSING", 2, "2026-12-08T00:00:04Z")

        failed_id = conn.execute(
            "SELECT doc_id FROM documents WHERE filename = 'failed1.pdf'"
        ).fetchone()[0]
        retry_id = conn.execute(
            "SELECT doc_id FROM documents WHERE filename = 'retry.pdf'"
        ).fetchone()[0]
        assert retry_id > failed_id

        # FTS5 tokenizer unicode61 remove_diacritics 2 folds accents.
        conn.execute(
            "INSERT INTO pages_fts (doc_id, page_num, text) VALUES (?, ?, ?)",
            (1, 1, "Control de semáforo inteligente"),
        )
        conn.commit()

        matches = conn.execute(
            "SELECT doc_id, page_num FROM pages_fts WHERE pages_fts MATCH ?",
            ('"semaforo"',),
        ).fetchall()
        assert len(matches) == 1
        assert tuple(matches[0]) == (1, 1)


def test_list_documents_readonly_ordering_filter_and_limit(tmp_path: Path) -> None:
    """list_documents opens ?mode=ro, orders by doc_id DESC, and filters by status/limit."""
    db_path = tmp_path / "index.db"
    with contextlib.closing(init_database(db_path)) as conn:
        assert list_documents(db_path) == []

        rows = [
            ("a.pdf", "h1", "spa", "INDEXED", 2, None, "2026-12-08T00:00:01Z"),
            ("b.pdf", "h2", "eng", "FAILED", 4, "ocr error", "2026-12-08T00:00:02Z"),
            ("c.pdf", "h3", "spa", "PROCESSING", 5, None, "2026-12-08T00:00:03Z"),
        ]
        conn.executemany(
            """
            INSERT INTO documents (
                filename, sha256, lang, status, total_pages, error_message, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    with (
        contextlib.closing(open_readonly_connection(db_path)) as ro_conn,
        pytest.raises(sqlite3.OperationalError),
    ):
        ro_conn.execute(
            "INSERT INTO documents (filename, sha256, lang, status, total_pages, created_at) "
            "VALUES ('x.pdf', 'hx', 'spa', 'PROCESSING', 1, '2026-12-08T00:00:04Z')"
        )

    all_docs = list_documents(db_path)
    assert [doc["filename"] for doc in all_docs] == ["c.pdf", "b.pdf", "a.pdf"]
    assert all_docs[0]["doc_status"] == "PROCESSING"
    assert all_docs[1]["error_message"] == "ocr error"

    limited = list_documents(db_path, limit=2)
    assert [doc["filename"] for doc in limited] == ["c.pdf", "b.pdf"]

    failed_only = list_documents(db_path, status="FAILED")
    assert [doc["filename"] for doc in failed_only] == ["b.pdf"]
