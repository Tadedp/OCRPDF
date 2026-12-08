"""Integration tests over Seam 1 for INGEST streaming, validation, and STATUS."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import signal
import socket
import sqlite3
import struct
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pypdf
import pytest

from common.config import MAX_PAGES, MAX_PDF_CHUNK, MAX_PDF_SIZE
from common.protocol import recv_json_sync, send_frame_sync, send_json_sync
from server.gateway import Gateway
from tests.fakes import TempDirOcrBackend, query_tcp


def _make_pdf_bytes(num_pages: int, *, encrypted: bool = False) -> bytes:
    """Build a valid in-memory PDF with the requested page count."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    if encrypted:
        writer.encrypt("secret")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@contextlib.contextmanager
def _open_ingest_session(
    host: str,
    port: int,
    filename: str,
    size: int,
    lang: str = "spa",
) -> Generator[tuple[socket.socket, dict[str, Any]]]:
    """Open a TCP connection, send the INGEST metadata frame, and yield (sock, first_reply)."""
    with socket.create_connection((host, port), timeout=5.0) as sock:
        send_json_sync(
            sock,
            {"op": "INGEST", "filename": filename, "size": size, "lang": lang},
        )
        first_reply = recv_json_sync(sock)
        yield sock, first_reply


def _ingest_tcp(
    host: str,
    port: int,
    filename: str,
    payload: bytes,
    lang: str = "spa",
) -> dict[str, Any]:
    """Perform a full INGEST handshake and chunked streaming upload over TCP."""
    with _open_ingest_session(host, port, filename, len(payload), lang) as (sock, ready):
        if ready.get("status") != "ready":
            assert sock.recv(1) == b""
            return ready
        for offset in range(0, len(payload), MAX_PDF_CHUNK):
            send_frame_sync(
                sock,
                payload[offset : offset + MAX_PDF_CHUNK],
                max_length=MAX_PDF_CHUNK,
            )
        send_frame_sync(sock, b"", max_length=MAX_PDF_CHUNK)
        reply = recv_json_sync(sock)
        assert sock.recv(1) == b""
        return reply


def test_ingest_happy_path_and_status_states(tmp_path: Path) -> None:
    """Happy-path INGEST stores Raw PDF, dispatches job, and STATUS handles all doc states."""
    pdf_bytes = _make_pdf_bytes(3)
    db_path = tmp_path / "db" / "index.db"
    data_dir = tmp_path / "data"

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=db_path,
            data_dir=data_dir,
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            ingest_reply = await asyncio.to_thread(
                _ingest_tcp,
                "127.0.0.1",
                port,
                "nested/path/report.pdf",
                pdf_bytes,
                "spa",
            )
            assert ingest_reply == {
                "status": "ok",
                "doc_id": 1,
                "doc_status": "PROCESSING",
                "total_pages": 3,
                "deduplicated": False,
            }
            raw_pdf = data_dir / "raw" / "1.pdf"
            assert raw_pdf.read_bytes() == pdf_bytes
            assert list((data_dir / "staging").iterdir()) == []

            jobs = backend.list_dispatched_jobs()
            assert len(jobs) == 1
            assert jobs[0]["doc_id"] == 1
            assert jobs[0]["total_pages"] == 3
            assert jobs[0]["lang"] == "spa"

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                row = conn.execute(
                    "SELECT filename, chord_task_id FROM documents WHERE doc_id = 1"
                ).fetchone()
            assert row is not None
            assert row[0] == "report.pdf"
            assert isinstance(row[1], str)
            assert row[1].startswith("fake-chord-1-")

            backend.set_done_pages(1, [1, 3, 3])
            status_proc = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": 1}
            )
            assert status_proc["status"] == "ok"
            assert status_proc["doc_id"] == 1
            assert status_proc["filename"] == "report.pdf"
            assert status_proc["lang"] == "spa"
            assert status_proc["doc_status"] == "PROCESSING"
            assert status_proc["done_pages"] == 2
            assert status_proc["total_pages"] == 3
            assert status_proc["error_message"] is None
            assert isinstance(status_proc["created_at"], str)
            assert backend.done_pages_queries == [1]

            # INDEXED returns total_pages without querying the progress backend.
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("UPDATE documents SET status = 'INDEXED' WHERE doc_id = 1")
                conn.commit()
            backend.done_pages_queries.clear()
            backend.set_done_pages(1, [])
            status_idx = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": 1}
            )
            assert status_idx["doc_status"] == "INDEXED"
            assert status_idx["done_pages"] == 3
            assert backend.done_pages_queries == []

            # FAILED returns done_pages=None without querying the progress backend.
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    "UPDATE documents SET status = 'FAILED', error_message = 'page 2 failed' "
                    "WHERE doc_id = 1"
                )
                conn.commit()
            backend.done_pages_queries.clear()
            status_fail = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": 1}
            )
            assert status_fail["doc_status"] == "FAILED"
            assert status_fail["done_pages"] is None
            assert status_fail["error_message"] == "page 2 failed"
            assert backend.done_pages_queries == []

            missing = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": 999}
            )
            assert missing["status"] == "error"
            assert missing["code"] == "not_found"

            for bad_doc_id in ("bad", 0, -5, True):
                invalid = await asyncio.to_thread(
                    query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": bad_doc_id}
                )
                assert invalid["status"] == "error"
                assert invalid["code"] == "invalid_request"
        finally:
            await gateway.stop()
        assert gateway.indexer_exitcode == 0

    asyncio.run(exercise())


def test_ingest_deduplication_cross_language_and_reingest_after_failed(tmp_path: Path) -> None:
    """Deduplication matches active (sha256, lang) only and allocates new doc_id after FAILED."""
    pdf_bytes = _make_pdf_bytes(2)
    db_path = tmp_path / "db" / "index.db"
    data_dir = tmp_path / "data"

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=db_path,
            data_dir=data_dir,
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            first = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "doc.pdf", pdf_bytes, "spa"
            )
            assert first == {
                "status": "ok",
                "doc_id": 1,
                "doc_status": "PROCESSING",
                "total_pages": 2,
                "deduplicated": False,
            }

            dup_proc = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "renamed.pdf", pdf_bytes, "spa"
            )
            assert dup_proc == {
                "status": "ok",
                "doc_id": 1,
                "doc_status": "PROCESSING",
                "total_pages": 2,
                "deduplicated": True,
            }
            assert len(backend.list_dispatched_jobs()) == 1

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("UPDATE documents SET status = 'INDEXED' WHERE doc_id = 1")
                conn.commit()

            dup_idx = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "again.pdf", pdf_bytes, "spa"
            )
            assert dup_idx == {
                "status": "ok",
                "doc_id": 1,
                "doc_status": "INDEXED",
                "total_pages": 2,
                "deduplicated": True,
            }
            assert len(backend.list_dispatched_jobs()) == 1

            # Same binary with a different OCR Language creates a separate Document.
            other_lang = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "doc.pdf", pdf_bytes, "eng"
            )
            assert other_lang == {
                "status": "ok",
                "doc_id": 2,
                "doc_status": "PROCESSING",
                "total_pages": 2,
                "deduplicated": False,
            }
            assert len(backend.list_dispatched_jobs()) == 2

            # Re-ingesting a FAILED Document creates a brand-new doc_id.
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    "UPDATE documents SET status = 'FAILED', error_message = 'ocr boom' "
                    "WHERE doc_id = 1"
                )
                conn.commit()

            retry = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "doc.pdf", pdf_bytes, "spa"
            )
            assert retry == {
                "status": "ok",
                "doc_id": 3,
                "doc_status": "PROCESSING",
                "total_pages": 2,
                "deduplicated": False,
            }
            assert (data_dir / "raw" / "3.pdf").read_bytes() == pdf_bytes
            assert len(backend.list_dispatched_jobs()) == 3
            assert list((data_dir / "staging").iterdir()) == []
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_ingest_server_busy_when_upload_slots_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway returns server_busy when Semaphore(max_uploads) stays full past slot timeout."""
    monkeypatch.setattr("server.gateway.UPLOAD_SLOT_TIMEOUT", 0.2)
    pdf_bytes = _make_pdf_bytes(1)
    data_dir = tmp_path / "data"

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=tmp_path / "db" / "index.db",
            data_dir=data_dir,
            backend=backend,
            max_uploads=1,
        )
        await gateway.start()
        port = gateway.bound_port
        try:

            def hold_and_complete() -> tuple[dict[str, Any], dict[str, Any]]:
                with _open_ingest_session("127.0.0.1", port, "hold.pdf", len(pdf_bytes)) as (
                    sock1,
                    ready,
                ):
                    assert ready == {"status": "ready"}

                    # Competing upload must time out waiting for the single slot.
                    busy_reply = _ingest_tcp("127.0.0.1", port, "second.pdf", pdf_bytes, "spa")

                    send_frame_sync(sock1, pdf_bytes, max_length=MAX_PDF_CHUNK)
                    send_frame_sync(sock1, b"", max_length=MAX_PDF_CHUNK)
                    first_reply = recv_json_sync(sock1)
                    assert sock1.recv(1) == b""
                    return busy_reply, first_reply

            busy_reply, first_reply = await asyncio.to_thread(hold_and_complete)
            assert busy_reply["status"] == "error"
            assert busy_reply["code"] == "server_busy"
            assert first_reply["status"] == "ok"
            assert first_reply["doc_id"] == 1
            assert list((data_dir / "staging").iterdir()) == []
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_ingest_mid_upload_disconnect_and_frame_timeout_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Client disconnect or idle timeout mid-stream leaves zero residual Staging Files."""
    monkeypatch.setattr("server.gateway.IDLE_TIMEOUT", 0.2)
    data_dir = tmp_path / "data"

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=tmp_path / "db" / "index.db",
            data_dir=data_dir,
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:

            def disconnect_mid_stream() -> None:
                with _open_ingest_session("127.0.0.1", port, "partial.pdf", 1024) as (sock, ready):
                    assert ready == {"status": "ready"}
                    send_frame_sync(sock, b"%PDF-1.7\npartial", max_length=MAX_PDF_CHUNK)

            await asyncio.to_thread(disconnect_mid_stream)
            await asyncio.sleep(0.05)
            assert list((data_dir / "staging").iterdir()) == []

            def timeout_mid_stream() -> None:
                with _open_ingest_session("127.0.0.1", port, "slow.pdf", 1024) as (sock, ready):
                    assert ready == {"status": "ready"}
                    send_frame_sync(sock, b"%PDF-1.7\n", max_length=MAX_PDF_CHUNK)
                    # Wait for Gateway frame timeout to close the socket.
                    assert sock.recv(1) == b""

            await asyncio.to_thread(timeout_mid_stream)
            assert list((data_dir / "staging").iterdir()) == []
            assert backend.list_dispatched_jobs() == []
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_ingest_streaming_validation_errors_and_cleanup(tmp_path: Path) -> None:
    """Gateway rejects bad metadata, non-%PDF-, byte excess, and EOF mismatch cleanly."""
    data_dir = tmp_path / "data"

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=tmp_path / "db" / "index.db",
            data_dir=data_dir,
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            bad_metadata = [
                {"op": "INGEST", "filename": "..", "size": 10, "lang": "spa"},
                {"op": "INGEST", "filename": "bad\x00.pdf", "size": 10, "lang": "spa"},
                {"op": "INGEST", "filename": "a" * 256, "size": 10, "lang": "spa"},
                {"op": "INGEST", "filename": "ok.pdf", "size": 0, "lang": "spa"},
                {"op": "INGEST", "filename": "ok.pdf", "size": True, "lang": "spa"},
                {"op": "INGEST", "filename": "ok.pdf", "size": MAX_PDF_SIZE + 1, "lang": "spa"},
                {"op": "INGEST", "filename": "ok.pdf", "size": 10, "lang": "fra"},
            ]
            for req in bad_metadata:
                reply = await asyncio.to_thread(query_tcp, "127.0.0.1", port, req)
                assert reply["status"] == "error"
                assert reply["code"] == "invalid_request"

            def send_stream_case(declared_size: int, chunks: list[bytes]) -> dict[str, Any]:
                with _open_ingest_session("127.0.0.1", port, "stream.pdf", declared_size) as (
                    sock,
                    ready,
                ):
                    assert ready == {"status": "ready"}
                    for chunk in chunks:
                        send_frame_sync(sock, chunk, max_length=MAX_PDF_CHUNK * 2)
                    send_frame_sync(sock, b"", max_length=MAX_PDF_CHUNK)
                    return recv_json_sync(sock)

            bad_magic = await asyncio.to_thread(send_stream_case, 9, [b"NOT_A_PDF"])
            assert bad_magic["status"] == "error"
            assert bad_magic["code"] == "invalid_pdf"

            def send_excess_bytes() -> dict[str, Any]:
                with _open_ingest_session("127.0.0.1", port, "over.pdf", 8) as (sock, ready):
                    assert ready == {"status": "ready"}
                    send_frame_sync(sock, b"%PDF-1.7", max_length=MAX_PDF_CHUNK)
                    send_frame_sync(sock, b"extra", max_length=MAX_PDF_CHUNK)
                    return recv_json_sync(sock)

            excess = await asyncio.to_thread(send_excess_bytes)
            assert excess["status"] == "error"
            assert excess["code"] == "invalid_request"

            eof_mismatch = await asyncio.to_thread(send_stream_case, 20, [b"%PDF-1.7"])
            assert eof_mismatch["status"] == "error"
            assert eof_mismatch["code"] == "invalid_request"

            def send_oversized_chunk_frame() -> dict[str, Any]:
                with _open_ingest_session("127.0.0.1", port, "bigframe.pdf", MAX_PDF_CHUNK + 1) as (
                    sock,
                    ready,
                ):
                    assert ready == {"status": "ready"}
                    sock.sendall(struct.pack("!I", MAX_PDF_CHUNK + 1))
                    return recv_json_sync(sock)

            oversized_chunk = await asyncio.to_thread(send_oversized_chunk_frame)
            assert oversized_chunk["status"] == "error"
            assert oversized_chunk["code"] == "invalid_request"

            assert list((data_dir / "staging").iterdir()) == []
            assert list((data_dir / "raw").iterdir()) == []
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_ingest_rejects_invalid_pdfs_at_indexer_and_rolls_back_dispatch_failure(
    tmp_path: Path,
) -> None:
    """Indexer rejects corrupt, encrypted, 0-page, and >MAX_PAGES PDFs, and rolls back errors."""
    db_path = tmp_path / "db" / "index.db"
    data_dir = tmp_path / "data"

    invalid_payloads = [
        b"%PDF-1.7\ncorrupt-payload",
        _make_pdf_bytes(1, encrypted=True),
        _make_pdf_bytes(0),
        _make_pdf_bytes(MAX_PAGES + 1),
    ]

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=db_path,
            data_dir=data_dir,
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            for idx, payload in enumerate(invalid_payloads):
                reply = await asyncio.to_thread(
                    _ingest_tcp, "127.0.0.1", port, f"bad_{idx}.pdf", payload, "spa"
                )
                assert reply["status"] == "error"
                assert reply["code"] == "invalid_pdf"

            assert list((data_dir / "staging").iterdir()) == []
            assert list((data_dir / "raw").iterdir()) == []
            assert backend.list_dispatched_jobs() == []

            valid_pdf = _make_pdf_bytes(2)
            backend.set_fail_dispatch(True)
            dispatch_err = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "rollback.pdf", valid_pdf, "spa"
            )
            assert dispatch_err["status"] == "error"
            assert dispatch_err["code"] == "internal_error"

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            assert count == 0
            assert list((data_dir / "staging").iterdir()) == []
            assert list((data_dir / "raw").iterdir()) == []

            # Subsequent upload after dispatch recovery succeeds cleanly.
            backend.set_fail_dispatch(False)
            recovered = await asyncio.to_thread(
                _ingest_tcp, "127.0.0.1", port, "rollback.pdf", valid_pdf, "spa"
            )
            assert recovered["status"] == "ok"
            assert recovered["doc_status"] == "PROCESSING"
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_cli_local_validation_rejects_invalid_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI ingest validates existence, regular file, size bounds, and %PDF- locally."""
    from client.cli import main

    missing = tmp_path / "missing.pdf"
    assert main(["--host", "127.0.0.1", "--port", "1", "ingest", str(missing)]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    directory = tmp_path / "folder.pdf"
    directory.mkdir()
    assert main(["--host", "127.0.0.1", "--port", "1", "ingest", str(directory)]) == 1
    assert "regular file" in capsys.readouterr().err.lower()

    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    assert main(["--host", "127.0.0.1", "--port", "1", "ingest", str(empty_file)]) == 1
    assert "empty" in capsys.readouterr().err.lower()

    not_pdf = tmp_path / "plain.pdf"
    not_pdf.write_bytes(b"hello world")
    assert main(["--host", "127.0.0.1", "--port", "1", "ingest", str(not_pdf)]) == 1
    assert "%PDF-" in capsys.readouterr().err

    monkeypatch.setattr("client.cli.MAX_PDF_SIZE", 16)
    oversized = tmp_path / "big.pdf"
    oversized.write_bytes(b"%PDF-" + b"x" * 32)
    assert main(["--host", "127.0.0.1", "--port", "1", "ingest", str(oversized)]) == 1
    assert "exceeds" in capsys.readouterr().err.lower()


def test_cli_ingest_and_status_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI ingest and status work end-to-end against Gateway and report errors with exit 1."""
    from client.cli import main

    pdf_file = tmp_path / "scan.pdf"
    pdf_file.write_bytes(_make_pdf_bytes(2))

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=tmp_path / "db" / "index.db",
            data_dir=tmp_path / "data",
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            code = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--timeout",
                    "5",
                    "ingest",
                    str(pdf_file),
                    "--lang",
                    "eng",
                ],
            )
            assert code == 0
            out_ingest = capsys.readouterr().out
            assert "doc_id=1" in out_ingest
            assert "PROCESSING" in out_ingest
            assert "pages=2" in out_ingest

            backend.set_done_pages(1, [1])
            code_status = await asyncio.to_thread(
                main,
                ["--host", "127.0.0.1", "--port", str(port), "status", "1"],
            )
            assert code_status == 0
            out_status = capsys.readouterr().out
            assert "scan.pdf" in out_status
            assert "eng" in out_status
            assert "PROCESSING" in out_status
            assert "1/2" in out_status

            code_missing = await asyncio.to_thread(
                main,
                ["--host", "127.0.0.1", "--port", str(port), "status", "999"],
            )
            assert code_missing == 1
            err_missing = capsys.readouterr().err
            assert "not_found" in err_missing

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                unused_port = probe.getsockname()[1]

            code_conn = await asyncio.to_thread(
                main,
                ["--host", "127.0.0.1", "--port", str(unused_port), "status", "1"],
            )
            assert code_conn == 1
            assert capsys.readouterr().err.strip() != ""
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_ingest_returns_indexer_unavailable_and_triggers_fail_fast_on_sigkill(
    tmp_path: Path,
) -> None:
    """Abrupt Indexer death raises EOFError, returns indexer_unavailable, and stops Gateway."""
    pdf_bytes = _make_pdf_bytes(1)

    async def exercise() -> None:
        backend = TempDirOcrBackend(tmp_path / "ocr_state")
        gateway = Gateway(
            host="::",
            port=0,
            db_path=tmp_path / "db" / "index.db",
            data_dir=tmp_path / "data",
            backend=backend,
        )
        await gateway.start()
        port = gateway.bound_port
        try:
            pid = gateway.indexer_pid
            assert pid is not None
            os.kill(pid, signal.SIGKILL)

            reply = await asyncio.to_thread(_ingest_tcp, "127.0.0.1", port, "dead.pdf", pdf_bytes)
            assert reply["status"] == "error"
            assert reply["code"] == "indexer_unavailable"
            assert gateway.fatal_error is not None

            # Wait briefly for the triggered fail-fast shutdown task to stop the Gateway.
            await gateway.stop()
            assert gateway.indexer_exitcode == -signal.SIGKILL
        finally:
            await gateway.stop()

    asyncio.run(exercise())
