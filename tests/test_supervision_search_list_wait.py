"""Integration tests over Seam 1 for Indexer supervision, SEARCH, LIST, and ingest --wait."""

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from server.db import (
    init_database,
    insert_processing_document,
    search_pages,
    set_document_chord_task_id,
)
from server.gateway import Gateway
from tests.fakes import TempDirOcrBackend, ingest_tcp, make_pdf_bytes, query_tcp


async def _wait_for_doc_status(
    port: int,
    doc_id: int,
    expected_status: str,
    max_wait: float = 5.0,
) -> dict[str, Any]:
    """Poll STATUS over TCP until `doc_id` reaches `expected_status` or fail on timeout."""
    deadline = time.monotonic() + max_wait
    last_reply: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last_reply = await asyncio.to_thread(
            query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": doc_id}
        )
        if last_reply.get("doc_status") == expected_status:
            return last_reply
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Timed out waiting for doc_id={doc_id} to reach {expected_status}; last={last_reply!r}"
    )


async def _wait_for_first_job(backend: TempDirOcrBackend, max_wait: float = 5.0) -> dict[str, Any]:
    """Poll Seam 1 backend until at least one job has been dispatched."""
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        jobs = backend.list_dispatched_jobs()
        if jobs:
            return jobs[0]
        await asyncio.sleep(0.02)
    raise AssertionError("Timed out waiting for Indexer to dispatch OCR job")


def test_indexer_startup_cleans_residual_staging_and_marks_orphans_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On startup, Indexer removes residual .part Staging Files and fails chord-less orphans."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
    db_path = tmp_path / "db" / "index.db"
    data_dir = tmp_path / "data"
    staging_dir = data_dir / "staging"
    raw_dir = data_dir / "raw"
    staging_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Pre-seed residual Staging Files and one orphan + one valid PROCESSING Document.
    stale_part = staging_dir / "stale-upload.part"
    stale_part.write_bytes(b"%PDF-1.7\npartial")

    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    with contextlib.closing(init_database(db_path)) as conn:
        orphan_id = insert_processing_document(
            conn,
            filename="orphan.pdf",
            sha256="orphan-sha",
            lang="spa",
            total_pages=2,
            created_at=now_iso,
        )
        active_id = insert_processing_document(
            conn,
            filename="active.pdf",
            sha256="active-sha",
            lang="spa",
            total_pages=1,
            created_at=now_iso,
        )
        set_document_chord_task_id(conn, active_id, "fake-chord-existing")

    orphan_raw = raw_dir / f"{orphan_id}.pdf"
    orphan_raw.write_bytes(make_pdf_bytes(2))
    active_raw = raw_dir / f"{active_id}.pdf"
    active_raw.write_bytes(make_pdf_bytes(1))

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
            assert not stale_part.exists()
            assert not orphan_raw.exists()
            assert active_raw.exists()

            orphan_status = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": orphan_id}
            )
            assert orphan_status["doc_status"] == "FAILED"
            assert orphan_status["done_pages"] is None
            assert orphan_status["error_message"]

            active_status = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": active_id}
            )
            assert active_status["doc_status"] == "PROCESSING"
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_indexer_supervision_indexes_completed_and_empty_pages_and_forgets_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervision indexes completed/empty pages atomically, keeps Raw PDF, and forgets job."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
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
            reply1 = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "manual.pdf",
                make_pdf_bytes(2, marker=b"doc1"),
                "spa",
            )
            reply2 = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "blank.pdf",
                make_pdf_bytes(2, marker=b"doc2"),
                "eng",
            )
            jobs = {job["doc_id"]: job for job in backend.list_dispatched_jobs()}
            chord1 = jobs[reply1["doc_id"]]["chord_task_id"]
            chord2 = jobs[reply2["doc_id"]]["chord_task_id"]

            backend.complete_job(
                chord1,
                [
                    {"page": 1, "text": "Guía de semáforo distribuido con UTF-8"},
                    {"page": 2, "text": "Soporte de sockets AF_INET6"},
                ],
            )
            backend.complete_job(
                chord2,
                [
                    {"page": 1, "text": ""},
                    {"page": 2, "text": ""},
                ],
            )

            status1 = await _wait_for_doc_status(port, reply1["doc_id"], "INDEXED")
            status2 = await _wait_for_doc_status(port, reply2["doc_id"], "INDEXED")

            assert status1["done_pages"] == 2
            assert status2["done_pages"] == 2
            assert backend.is_job_forgotten(chord1)
            assert backend.is_job_forgotten(chord2)
            assert (data_dir / "raw" / f"{reply1['doc_id']}.pdf").exists()
            assert (data_dir / "raw" / f"{reply2['doc_id']}.pdf").exists()

            hits = search_pages(db_path, "semaforo", limit=10)
            assert len(hits) == 1
            assert hits[0]["doc_id"] == reply1["doc_id"]
            assert hits[0]["page_num"] == 1
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_indexer_supervision_failure_aborts_forgets_and_deletes_raw_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed OCR job triggers abort marker, job forget, Raw PDF deletion, and FAILED status."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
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
            reply = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "bad_ocr.pdf",
                make_pdf_bytes(2, marker=b"fail"),
                "spa",
            )
            doc_id = reply["doc_id"]
            raw_pdf = data_dir / "raw" / f"{doc_id}.pdf"
            assert raw_pdf.exists()

            chord_id = backend.list_dispatched_jobs()[0]["chord_task_id"]
            backend.fail_job(chord_id, "Tesseract crashed on page 2")

            failed = await _wait_for_doc_status(port, doc_id, "FAILED")
            assert failed["done_pages"] is None
            assert "Tesseract crashed on page 2" in str(failed["error_message"])
            assert backend.is_aborted(doc_id)
            assert backend.is_job_forgotten(chord_id)
            assert not raw_pdf.exists()
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_indexer_global_timeout_persists_across_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global DOC_TIMEOUT is evaluated against persisted created_at and survives server restarts."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
    monkeypatch.setenv("OCRPDF_DOC_TIMEOUT", "60")
    db_path = tmp_path / "db" / "index.db"
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    backend = TempDirOcrBackend(tmp_path / "ocr_state")
    expired_created_at = (
        (datetime.now(UTC) - timedelta(seconds=120)).isoformat().replace("+00:00", "Z")
    )
    with contextlib.closing(init_database(db_path)) as conn:
        doc_id = insert_processing_document(
            conn,
            filename="expired.pdf",
            sha256="expired-sha",
            lang="spa",
            total_pages=3,
            created_at=expired_created_at,
        )
        raw_pdf = raw_dir / f"{doc_id}.pdf"
        raw_pdf.write_bytes(make_pdf_bytes(3, marker=b"expired"))
        chord_id = backend.dispatch_document(doc_id, raw_pdf, 3, "spa")
        set_document_chord_task_id(conn, doc_id, chord_id)

    async def exercise() -> None:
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
            failed = await _wait_for_doc_status(port, doc_id, "FAILED")
            assert failed["done_pages"] is None
            assert "timeout" in str(failed["error_message"]).lower()
            assert backend.is_aborted(doc_id)
            assert backend.is_job_forgotten(chord_id)
            assert not raw_pdf.exists()
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_indexer_supervision_not_starved_under_continuous_ingests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monotonic supervision still indexes finished jobs while continuous INGEST traffic arrives."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.15")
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
                ingest_tcp,
                "127.0.0.1",
                port,
                "first.pdf",
                make_pdf_bytes(1, marker=b"first"),
                "spa",
            )
            first_doc_id = first["doc_id"]
            first_chord = backend.list_dispatched_jobs()[0]["chord_task_id"]
            backend.complete_job(first_chord, [{"page": 1, "text": "Monotonic supervision ok"}])

            # Keep sending ingests continuously faster than SUPERVISION_INTERVAL.
            indexed = False
            for idx in range(15):
                await asyncio.to_thread(
                    ingest_tcp,
                    "127.0.0.1",
                    port,
                    f"burst_{idx}.pdf",
                    make_pdf_bytes(1, marker=f"burst-{idx}".encode("ascii")),
                    "spa",
                )
                status = await asyncio.to_thread(
                    query_tcp, "127.0.0.1", port, {"op": "STATUS", "doc_id": first_doc_id}
                )
                if status["doc_status"] == "INDEXED":
                    indexed = True
                    break
                await asyncio.sleep(0.03)

            assert indexed, "Supervision was starved by continuous INGEST traffic"
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_gateway_search_and_list_protocol_over_tcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway serves SEARCH and SQLite-only LIST over TCP with full validation and zero Redis."""
    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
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
            r1 = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "doc1.pdf",
                make_pdf_bytes(2, marker=b"s1"),
                "spa",
            )
            r2 = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "doc2.pdf",
                make_pdf_bytes(1, marker=b"s2"),
                "eng",
            )
            r3 = await asyncio.to_thread(
                ingest_tcp,
                "127.0.0.1",
                port,
                "doc3.pdf",
                make_pdf_bytes(1, marker=b"s3"),
                "spa",
            )
            jobs = {j["doc_id"]: j["chord_task_id"] for j in backend.list_dispatched_jobs()}
            backend.complete_job(
                jobs[r1["doc_id"]],
                [
                    {"page": 1, "text": "Semáforo distribuido en C++ con codificación UTF-8"},
                    {"page": 2, "text": "Dual-stack AF_INET6 para servidores TCP"},
                ],
            )
            backend.fail_job(jobs[r2["doc_id"]], "worker fatal error")
            # Keep r3 in PROCESSING.

            await _wait_for_doc_status(port, r1["doc_id"], "INDEXED")
            await _wait_for_doc_status(port, r2["doc_id"], "FAILED")
            backend.done_pages_queries.clear()

            # Valid SEARCH with diacritics, phrase, special tokens, and unbalanced quote.
            res = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "SEARCH", "query": "semaforo UTF-8"}
            )
            assert res["status"] == "ok"
            assert len(res["results"]) == 1
            hit = res["results"][0]
            assert hit["doc_id"] == r1["doc_id"]
            assert hit["filename"] == "doc1.pdf"
            assert hit["lang"] == "spa"
            assert hit["page_num"] == 1
            assert hit["score"] > 0
            assert "[Semáforo]" in hit["snippet"]

            for special_q in ('"Dual-stack AF_INET6"', "C++", '"semaforo'):
                sp = await asyncio.to_thread(
                    query_tcp,
                    "127.0.0.1",
                    port,
                    {"op": "SEARCH", "query": special_q, "limit": 5},
                )
                assert sp["status"] == "ok"
                assert len(sp["results"]) == 1

            # Invalid SEARCH queries & limits return invalid_request.
            for bad_req in (
                {"op": "SEARCH", "query": ""},
                {"op": "SEARCH", "query": "   "},
                {"op": "SEARCH", "query": '""'},
                {"op": "SEARCH", "query": "+++"},
                {"op": "SEARCH", "query": "a\x00b"},
                {"op": "SEARCH", "query": 123},
                {"op": "SEARCH", "query": "semaforo", "limit": 0},
                {"op": "SEARCH", "query": "semaforo", "limit": 101},
                {"op": "SEARCH", "query": "semaforo", "limit": True},
            ):
                err = await asyncio.to_thread(query_tcp, "127.0.0.1", port, bad_req)
                assert err["status"] == "error"
                assert err["code"] == "invalid_request"

            # LIST ordered by doc_id DESC, filterable by status, and strictly SQLite-only.
            listed = await asyncio.to_thread(query_tcp, "127.0.0.1", port, {"op": "LIST"})
            assert listed["status"] == "ok"
            assert [d["doc_id"] for d in listed["documents"]] == [
                r3["doc_id"],
                r2["doc_id"],
                r1["doc_id"],
            ]
            listed_failed = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "LIST", "status": "FAILED", "limit": 10}
            )
            assert [d["doc_id"] for d in listed_failed["documents"]] == [r2["doc_id"]]
            assert backend.done_pages_queries == []
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_cli_full_lifecycle_ingest_wait_search_list_and_dedup_immediate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI supports ingest --wait progress, immediate dedup INDEXED return, search, and list."""
    from client.cli import main

    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
    monkeypatch.setattr("client.cli.WAIT_POLL_INTERVAL", 0.05)

    pdf_file = tmp_path / "apunte.pdf"
    pdf_file.write_bytes(make_pdf_bytes(3, marker=b"cli-e2e"))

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

            async def simulate_workers() -> None:
                job = await _wait_for_first_job(backend)
                doc_id = job["doc_id"]
                chord_id = job["chord_task_id"]

                backend.set_done_pages(doc_id, [1])
                await asyncio.sleep(0.12)
                backend.set_done_pages(doc_id, [1, 2])
                await asyncio.sleep(0.12)
                backend.set_done_pages(doc_id, [1, 2, 3])
                backend.complete_job(
                    chord_id,
                    [
                        {"page": 1, "text": "Introducción a semáforo en sistemas distribuidos"},
                        {"page": 2, "text": "Manejo de señales y sockets AF_INET6"},
                        {"page": 3, "text": ""},
                    ],
                )

            worker_task = asyncio.create_task(simulate_workers())
            code_wait = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "ingest",
                    str(pdf_file),
                    "--lang",
                    "spa",
                    "--wait",
                ],
            )
            await worker_task
            assert code_wait == 0
            out_wait = capsys.readouterr().out
            assert "doc_id=1" in out_wait
            assert "1/3" in out_wait or "2/3" in out_wait
            assert "INDEXED" in out_wait
            assert "3/3" in out_wait
            assert "elapsed=" in out_wait

            # Deduplicated already-INDEXED ingest --wait must return immediately without polling.
            monkeypatch.setattr("client.cli.WAIT_POLL_INTERVAL", 60.0)
            t0 = time.monotonic()
            code_dedup = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "ingest",
                    str(pdf_file),
                    "--lang",
                    "spa",
                    "--wait",
                ],
            )
            assert code_dedup == 0
            assert time.monotonic() - t0 < 2.0
            out_dedup = capsys.readouterr().out
            assert "deduplicated=True" in out_dedup
            assert "INDEXED" in out_dedup

            # CLI search returns matching hits with snippet and score.
            code_search = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "search",
                    "semaforo",
                    "--limit",
                    "5",
                ],
            )
            assert code_search == 0
            out_search = capsys.readouterr().out
            assert "apunte.pdf" in out_search
            assert "page=1" in out_search
            assert "[semáforo]" in out_search

            # CLI search with no matches succeeds with exit 0; invalid query exits 1.
            code_none = await asyncio.to_thread(
                main,
                ["--host", "127.0.0.1", "--port", str(port), "search", "inexistente"],
            )
            assert code_none == 0
            assert capsys.readouterr().out.strip() != ""

            code_bad_search = await asyncio.to_thread(
                main,
                ["--host", "127.0.0.1", "--port", str(port), "search", "   "],
            )
            assert code_bad_search == 1
            assert "invalid_request" in capsys.readouterr().err

            # CLI list displays documents and supports --status and --limit.
            code_list = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "list",
                    "--status",
                    "INDEXED",
                    "--limit",
                    "10",
                ],
            )
            assert code_list == 0
            out_list = capsys.readouterr().out
            assert "doc_id=1" in out_list
            assert "apunte.pdf" in out_list
            assert "INDEXED" in out_list

            code_list_empty = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "list",
                    "--status",
                    "FAILED",
                ],
            )
            assert code_list_empty == 0
            assert capsys.readouterr().out.strip() != ""
        finally:
            await gateway.stop()

    asyncio.run(exercise())


def test_cli_ingest_wait_exits_nonzero_with_stderr_on_failed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI ingest --wait returns exit code 1 and prints error to stderr if Document fails."""
    from client.cli import main

    monkeypatch.setenv("OCRPDF_SUPERVISION_INTERVAL", "0.05")
    monkeypatch.setattr("client.cli.WAIT_POLL_INTERVAL", 0.05)

    pdf_file = tmp_path / "broken_ocr.pdf"
    pdf_file.write_bytes(make_pdf_bytes(2, marker=b"cli-fail"))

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

            async def fail_soon() -> None:
                job = await _wait_for_first_job(backend)
                chord_id = job["chord_task_id"]
                await asyncio.sleep(0.08)
                backend.fail_job(chord_id, "pdftoppm exit 1")

            worker_task = asyncio.create_task(fail_soon())
            code = await asyncio.to_thread(
                main,
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "ingest",
                    str(pdf_file),
                    "--wait",
                ],
            )
            await worker_task
            assert code == 1
            captured = capsys.readouterr()
            assert "pdftoppm exit 1" in captured.err
            assert "FAILED" in captured.err
        finally:
            await gateway.stop()

    asyncio.run(exercise())
