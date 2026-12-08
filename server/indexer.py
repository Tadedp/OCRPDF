"""Single-threaded Indexer process owning SQLite WAL writes and IPC coordination."""

from __future__ import annotations

import logging
import os
import signal
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from common.config import MAX_PAGES, OcrLang
from common.protocol import make_error_response
from server.backend import OcrBackend
from server.db import (
    delete_document,
    find_active_document,
    init_database,
    insert_processing_document,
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
    db_ready.set()
    logger.info("Indexer ready (db=%s)", db_path)

    try:
        while True:
            try:
                if child_conn.poll(1.0):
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
