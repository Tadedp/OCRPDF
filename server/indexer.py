"""Single-threaded Indexer process owning SQLite WAL writes and IPC coordination."""

from __future__ import annotations

import logging
import os
import signal
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from common.config import CHORD_GET_TIMEOUT, DOC_TIMEOUT, MAX_PAGES, SUPERVISION_INTERVAL, OcrLang
from common.protocol import make_error_response
from server.backend import OcrBackend
from server.db import (
    delete_document,
    find_active_document,
    index_document_pages,
    init_database,
    insert_processing_document,
    list_processing_documents,
    mark_document_failed,
    mark_orphan_processing_failed,
    set_document_chord_task_id,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestRequest:
    """IPC message transferring ownership of a validated Staging File to the Indexer."""

    staging_path: Path
    filename: str
    sha256: str
    lang: OcrLang


def _validate_pdf_page_count(pdf_path: Path) -> int:
    """Validate PDF readability, encryption, and page bounds using pypdf."""
    try:
        with pdf_path.open("rb") as fh:
            reader = PdfReader(fh)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported")
            page_count = len(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable PDF: {exc}") from exc

    if page_count == 0:
        raise ValueError("PDF has no pages")
    if page_count > MAX_PAGES:
        raise ValueError(f"PDF has {page_count} pages, exceeding limit of {MAX_PAGES}")
    return page_count


def _handle_ingest(
    conn: sqlite3.Connection,
    data_dir: Path,
    backend: OcrBackend,
    request: IngestRequest,
) -> dict[str, Any]:
    """Deduplicate, validate, store Raw PDF, and dispatch OCR work for one Staging File."""
    staging_moved = False
    try:
        existing = find_active_document(conn, request.sha256, request.lang)
        if existing is not None:
            return {
                "status": "ok",
                "doc_id": existing["doc_id"],
                "doc_status": existing["doc_status"],
                "total_pages": existing["total_pages"],
                "deduplicated": True,
            }

        try:
            total_pages = _validate_pdf_page_count(request.staging_path)
        except ValueError as exc:
            return make_error_response("invalid_pdf", str(exc))

        created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        doc_id = insert_processing_document(
            conn,
            filename=request.filename,
            sha256=request.sha256,
            lang=request.lang,
            total_pages=total_pages,
            created_at=created_at,
        )

        raw_path = data_dir / "raw" / f"{doc_id}.pdf"
        try:
            os.replace(request.staging_path, raw_path)
            staging_moved = True
        except OSError:
            logger.exception("Failed to move Staging File for doc_id=%s", doc_id)
            delete_document(conn, doc_id)
            return make_error_response("internal_error", "Failed to store Raw PDF")

        try:
            chord_task_id = backend.dispatch_document(doc_id, raw_path, total_pages, request.lang)
            set_document_chord_task_id(conn, doc_id, chord_task_id)
        except Exception:
            logger.exception("Failed to dispatch OCR job for doc_id=%s", doc_id)
            delete_document(conn, doc_id)
            raw_path.unlink(missing_ok=True)
            return make_error_response("internal_error", "Failed to dispatch OCR job")

        return {
            "status": "ok",
            "doc_id": doc_id,
            "doc_status": "PROCESSING",
            "total_pages": total_pages,
            "deduplicated": False,
        }
    finally:
        if not staging_moved:
            request.staging_path.unlink(missing_ok=True)


def _parse_created_at(created_at: str) -> datetime:
    """Parse persisted ISO-8601 UTC timestamp into a timezone-aware UTC datetime."""
    parsed = datetime.fromisoformat(created_at)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _cleanup_startup_state(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Remove residual Staging Files and mark chord-less PROCESSING Documents as FAILED."""
    staging_dir = data_dir / "staging"
    for staging_file in staging_dir.glob("*.part"):
        staging_file.unlink(missing_ok=True)

    orphan_ids = mark_orphan_processing_failed(
        conn,
        error_message="Orphaned processing document recovered on startup",
    )
    for doc_id in orphan_ids:
        (data_dir / "raw" / f"{doc_id}.pdf").unlink(missing_ok=True)
        logger.warning("Marked orphaned PROCESSING doc_id=%s as FAILED on startup", doc_id)


def _fail_document(
    conn: sqlite3.Connection,
    data_dir: Path,
    backend: OcrBackend,
    doc_id: int,
    chord_task_id: str | None,
    error_message: str,
) -> None:
    """Abort queued page tasks, commit FAILED in SQLite, then forget job and delete Raw PDF."""
    try:
        backend.mark_aborted(doc_id)
    except Exception:
        logger.warning("Failed to publish abort flag for doc_id=%s", doc_id, exc_info=True)

    try:
        mark_document_failed(conn, doc_id, error_message)
    except sqlite3.Error:
        logger.exception("Failed to commit FAILED status for doc_id=%s", doc_id)
        return

    if chord_task_id is not None:
        try:
            backend.forget_job(chord_task_id)
        except Exception:
            logger.warning(
                "Failed to forget job %s for doc_id=%s",
                chord_task_id,
                doc_id,
                exc_info=True,
            )

    (data_dir / "raw" / f"{doc_id}.pdf").unlink(missing_ok=True)
    logger.warning("Document doc_id=%s marked FAILED: %s", doc_id, error_message)


def _supervise_processing_documents(
    conn: sqlite3.Connection,
    data_dir: Path,
    backend: OcrBackend,
) -> None:
    """Inspect all PROCESSING Documents for completion, failure, or global DOC_TIMEOUT."""
    processing_docs = list_processing_documents(conn)
    if not processing_docs:
        return

    now_utc = datetime.now(UTC)
    for doc in processing_docs:
        doc_id = doc.doc_id
        chord_task_id = doc.chord_task_id
        if chord_task_id is None:
            _fail_document(
                conn,
                data_dir,
                backend,
                doc_id,
                None,
                "Missing chord_task_id for processing document",
            )
            continue

        elapsed = (now_utc - _parse_created_at(doc.created_at)).total_seconds()
        if elapsed >= DOC_TIMEOUT:
            _fail_document(
                conn,
                data_dir,
                backend,
                doc_id,
                chord_task_id,
                f"Document processing exceeded timeout ({DOC_TIMEOUT:g}s)",
            )
            continue

        try:
            outcome = backend.poll_job(chord_task_id, timeout=CHORD_GET_TIMEOUT)
        except Exception:
            logger.warning("Failed to poll OCR job for doc_id=%s", doc_id, exc_info=True)
            continue

        if outcome.state == "PENDING":
            continue
        if outcome.state == "FAILURE":
            _fail_document(
                conn,
                data_dir,
                backend,
                doc_id,
                chord_task_id,
                outcome.error or "OCR processing failed",
            )
            continue

        if outcome.pages is None:
            _fail_document(
                conn,
                data_dir,
                backend,
                doc_id,
                chord_task_id,
                "OCR processing aborted before consolidation",
            )
            continue

        ordered_pages = [
            (page.page, page.text) for page in sorted(outcome.pages, key=lambda item: item.page)
        ]
        try:
            index_document_pages(conn, doc_id, ordered_pages)
        except sqlite3.Error:
            logger.exception("Failed to commit FTS5 pages for doc_id=%s", doc_id)
            continue

        try:
            backend.forget_job(chord_task_id)
        except Exception:
            logger.warning(
                "Failed to forget completed job %s for doc_id=%s",
                chord_task_id,
                doc_id,
                exc_info=True,
            )
        logger.info("Indexed doc_id=%s (%d pages)", doc_id, len(ordered_pages))


def run_indexer(
    child_conn: Connection,
    parent_conn: Connection,
    db_ready: MpEvent,
    db_path: Path,
    data_dir: Path,
    backend: OcrBackend,
) -> None:
    """Entry point for the spawned single-threaded Indexer process."""
    parent_conn.close()
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    (data_dir / "staging").mkdir(parents=True, exist_ok=True)
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)

    conn = init_database(db_path)
    _cleanup_startup_state(conn, data_dir)
    db_ready.set()
    logger.info("Indexer ready (db=%s)", db_path)

    next_supervision = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if now >= next_supervision:
                _supervise_processing_documents(conn, data_dir, backend)
                next_supervision = time.monotonic() + SUPERVISION_INTERVAL
                continue

            wait_timeout = min(1.0, max(0.0, next_supervision - now))
            try:
                if child_conn.poll(wait_timeout):
                    message = child_conn.recv()
                    if message is None:
                        logger.info("Indexer received shutdown sentinel")
                        break
                    if isinstance(message, IngestRequest):
                        reply = _handle_ingest(conn, data_dir, backend, message)
                        child_conn.send(reply)
            except EOFError:
                logger.info("Indexer detected closed Pipe EOF")
                break
    finally:
        conn.close()
        child_conn.close()
