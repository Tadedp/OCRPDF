"""Unit tests for SQLite WAL + FTS5 schema initialization and read-only queries."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest

from server.db import (
    ProcessingDocument,
    delete_document,
    find_active_document,
    get_document,
    index_document_pages,
    init_database,
    insert_processing_document,
    list_documents,
    list_processing_documents,
    mark_document_failed,
    mark_orphan_processing_failed,
    open_readonly_connection,
    sanitize_fts5_query,
    search_pages,
    set_document_chord_task_id,
)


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


def test_document_lifecycle_helpers_and_readonly_get_document(tmp_path: Path) -> None:
    """Write helpers insert/update/delete documents and get_document reads via ?mode=ro."""
    db_path = tmp_path / "index.db"
    with contextlib.closing(init_database(db_path)) as conn:
        assert get_document(db_path, 999) is None

        doc_id = insert_processing_document(
            conn,
            filename="scan.pdf",
            sha256="deadbeef",
            lang="spa",
            total_pages=4,
            created_at="2026-12-08T10:00:00Z",
        )
        assert doc_id == 1

        active_spa = find_active_document(conn, "deadbeef", "spa")
        assert active_spa == {"doc_id": 1, "doc_status": "PROCESSING", "total_pages": 4}
        assert find_active_document(conn, "deadbeef", "eng") is None

        set_document_chord_task_id(conn, doc_id, "chord-xyz")
        row = conn.execute(
            "SELECT chord_task_id FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        assert row is not None
        assert row["chord_task_id"] == "chord-xyz"

        fetched = get_document(db_path, doc_id)
        assert fetched == {
            "doc_id": 1,
            "filename": "scan.pdf",
            "lang": "spa",
            "doc_status": "PROCESSING",
            "total_pages": 4,
            "error_message": None,
            "created_at": "2026-12-08T10:00:00Z",
        }

        failed_id = insert_processing_document(
            conn,
            filename="broken.pdf",
            sha256="cafe01",
            lang="eng",
            total_pages=2,
            created_at="2026-12-08T10:01:00Z",
        )
        conn.execute(
            "UPDATE documents SET status = 'FAILED', error_message = 'boom' WHERE doc_id = ?",
            (failed_id,),
        )
        conn.commit()
        assert find_active_document(conn, "cafe01", "eng") is None

        delete_document(conn, doc_id)
        assert get_document(db_path, doc_id) is None


def test_sanitize_fts5_query_handles_phrases_special_tokens_and_rejects_empty() -> None:
    """FTS5 sanitizer preserves phrases, neutralizes unbalanced quotes/operators, rejects empty."""
    assert sanitize_fts5_query("semaforo") == '"semaforo"'
    assert sanitize_fts5_query("control semaforo") == '"control" "semaforo"'
    assert sanitize_fts5_query('"control de semaforo" inteligente') == (
        '"control de semaforo" "inteligente"'
    )
    assert sanitize_fts5_query("UTF-8 C++ AF_INET6") == '"UTF-8" "C++" "AF_INET6"'
    assert sanitize_fts5_query('"semaforo') == '"semaforo"'
    assert sanitize_fts5_query('"frase exacta" "abierta') == '"frase exacta" "abierta"'
    assert sanitize_fts5_query("AND OR NOT NEAR text:foo") == ('"AND" "OR" "NOT" "NEAR" "text:foo"')

    for empty_query in ("", "   ", "\t\n", '""', '"', '"""', "+++", "---", "a\x00b"):
        with pytest.raises(ValueError, match="query"):
            sanitize_fts5_query(empty_query)


def test_search_pages_ranking_diacritics_phrases_special_tokens_and_empty_pages(
    tmp_path: Path,
) -> None:
    """search_pages evaluates intra-page AND, BM25 score, snippets, and valid empty-text pages."""
    db_path = tmp_path / "index.db"
    with contextlib.closing(init_database(db_path)) as conn:
        doc1 = insert_processing_document(
            conn,
            filename="redes.pdf",
            sha256="h1",
            lang="spa",
            total_pages=2,
            created_at="2026-12-08T10:00:00Z",
        )
        index_document_pages(
            conn,
            doc1,
            [
                (1, "Protocolo AF_INET6 con codificación UTF-8 y semáforo en C++."),
                (2, "Semáforo semáforo semáforo control distribuido en semáforo."),
            ],
        )

        doc2 = insert_processing_document(
            conn,
            filename="blank.pdf",
            sha256="h2",
            lang="eng",
            total_pages=2,
            created_at="2026-12-08T10:01:00Z",
        )
        # Empty OCR text pages must still index cleanly and transition to INDEXED.
        index_document_pages(conn, doc2, [(1, ""), (2, "")])

    doc2_row = get_document(db_path, doc2)
    assert doc2_row is not None
    assert doc2_row["doc_status"] == "INDEXED"

    # Diacritic folding + BM25 positive score ordering (higher term density ranks first).
    hits = search_pages(db_path, "semaforo", limit=10)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == doc1
    assert hits[0]["page_num"] == 2
    assert hits[1]["page_num"] == 1
    assert hits[0]["score"] > hits[1]["score"] > 0
    assert hits[0]["filename"] == "redes.pdf"
    assert hits[0]["lang"] == "spa"
    assert "[" in hits[0]["snippet"]
    assert "]" in hits[0]["snippet"]

    # Exact phrase match.
    phrase_hits = search_pages(db_path, '"control distribuido"', limit=10)
    assert [(h["doc_id"], h["page_num"]) for h in phrase_hits] == [(doc1, 2)]

    # Intra-page AND must not match terms split across different pages of the same Document.
    assert search_pages(db_path, "AF_INET6 distribuido", limit=10) == []

    # Special tokens and unbalanced quotes execute safely without FTS5 syntax errors.
    for special in ("UTF-8", "C++", "AF_INET6", '"semaforo'):
        res = search_pages(db_path, special, limit=10)
        assert len(res) >= 1

    # Limit bounds result count.
    assert len(search_pages(db_path, "semaforo", limit=1)) == 1


def test_supervision_db_helpers_orphans_processing_and_failed(tmp_path: Path) -> None:
    """Indexer DB helpers recover orphans without chord_task_id and track PROCESSING/FAILED."""
    db_path = tmp_path / "index.db"
    with contextlib.closing(init_database(db_path)) as conn:
        orphan_id = insert_processing_document(
            conn,
            filename="orphan.pdf",
            sha256="o1",
            lang="spa",
            total_pages=2,
            created_at="2026-12-08T10:00:00Z",
        )
        active_id = insert_processing_document(
            conn,
            filename="active.pdf",
            sha256="a1",
            lang="eng",
            total_pages=3,
            created_at="2026-12-08T10:01:00Z",
        )
        set_document_chord_task_id(conn, active_id, "chord-active")

        recovered_ids = mark_orphan_processing_failed(
            conn,
            error_message="Orphaned processing document recovered on startup",
        )
        assert recovered_ids == [orphan_id]

        orphan_doc = get_document(db_path, orphan_id)
        assert orphan_doc is not None
        assert orphan_doc["doc_status"] == "FAILED"
        assert orphan_doc["error_message"] == "Orphaned processing document recovered on startup"

        processing = list_processing_documents(conn)
        assert processing == [
            ProcessingDocument(
                doc_id=active_id,
                chord_task_id="chord-active",
                total_pages=3,
                created_at="2026-12-08T10:01:00Z",
            )
        ]

        mark_document_failed(conn, active_id, "OCR timeout")
        failed_doc = get_document(db_path, active_id)
        assert failed_doc is not None
        assert failed_doc["doc_status"] == "FAILED"
        assert failed_doc["error_message"] == "OCR timeout"
        assert list_processing_documents(conn) == []
