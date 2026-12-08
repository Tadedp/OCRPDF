"""Asynchronous dual-stack TCP Gateway coordinating clients and the Indexer process."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import multiprocessing
import socket
import sqlite3
import uuid
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import Any, BinaryIO, cast

from common.config import (
    DB_READY_TIMEOUT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_MAX_UPLOADS,
    DEFAULT_SEARCH_LIMIT,
    IDLE_TIMEOUT,
    INDEXER_JOIN_TIMEOUT,
    MAX_PDF_CHUNK,
    MAX_PDF_SIZE,
    PDF_MAGIC_HEADER,
    PIPE_TIMEOUT,
    SHUTDOWN_DRAIN_TIMEOUT,
    UPLOAD_SLOT_TIMEOUT,
    VALID_LANGS,
    VALID_STATUSES,
    OcrLang,
)
from common.protocol import (
    FrameTooLargeError,
    IncompleteFrameError,
    ProtocolError,
    make_error_response,
    normalize_peer_address,
    read_frame_async,
    read_json_async,
    sanitize_filename,
    validate_limit,
    write_json_async,
)
from server.backend import OcrBackend
from server.db import get_document, list_documents, search_pages
from server.indexer import IngestRequest, run_indexer

logger = logging.getLogger(__name__)


def _write_and_hash(fh: BinaryIO, hasher: Any, chunk: bytes) -> None:
    """Write a PDF chunk to disk and update the incremental SHA-256 digest."""
    fh.write(chunk)
    hasher.update(chunk)


def _pipe_exchange(conn: Connection, request: IngestRequest, timeout: float) -> dict[str, Any]:
    """Send an IngestRequest to the Indexer and wait up to `timeout` seconds for its reply."""
    conn.send(request)
    if not conn.poll(timeout):
        raise TimeoutError(f"Indexer Pipe timed out after {timeout}s")
    reply = conn.recv()
    if not isinstance(reply, dict):
        raise OSError("Unexpected non-dict reply from Indexer")
    return reply


def create_dual_stack_socket(host: str, port: int) -> socket.socket:
    """Create a non-blocking IPv6 dual-stack TCP listening socket."""
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        sock.bind((host, port))
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


class Gateway:
    """Asyncio TCP Gateway managing client connections and the spawned Indexer."""

    def __init__(
        self,
        host: str,
        port: int,
        db_path: Path,
        data_dir: Path,
        backend: OcrBackend,
        max_uploads: int = DEFAULT_MAX_UPLOADS,
    ) -> None:
        self.host = host
        self.port = port
        self.db_path = db_path
        self.data_dir = data_dir
        self.backend = backend
        self.max_uploads = max_uploads

        self._server: asyncio.Server | None = None
        self._indexer: SpawnProcess | None = None
        self._parent_conn: Connection | None = None
        self._upload_semaphore = asyncio.Semaphore(max_uploads)
        self._ipc_lock = asyncio.Lock()
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._stopped = False
        self._fatal_error: str | None = None
        self._shutdown_task: asyncio.Task[None] | None = None

    @property
    def fatal_error(self) -> str | None:
        """Return the fatal Indexer IPC error that triggered fail-fast shutdown, if any."""
        return self._fatal_error

    @property
    def bound_port(self) -> int:
        """Return the bound TCP port once the server has started."""
        if self._server is None or not self._server.sockets:
            raise RuntimeError("Gateway server is not listening")
        return int(self._server.sockets[0].getsockname()[1])

    @property
    def indexer_pid(self) -> int | None:
        """Return the Indexer child process PID, or None if not started."""
        if self._indexer is None:
            return None
        return self._indexer.pid

    @property
    def indexer_exitcode(self) -> int | None:
        """Return the Indexer child process exit code, or None if still running/unstarted."""
        if self._indexer is None:
            return None
        return self._indexer.exitcode

    async def start(self) -> None:
        """Spawn the Indexer process, wait for SQLite WAL readiness, and bind the TCP socket."""
        ctx = multiprocessing.get_context("spawn")
        db_ready = ctx.Event()
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        indexer = ctx.Process(
            target=run_indexer,
            args=(child_conn, parent_conn, db_ready, self.db_path, self.data_dir, self.backend),
            name="ocrpdf-indexer",
        )
        indexer.start()
        # Close the child endpoint in the Gateway so child death surfaces as EOFError.
        child_conn.close()

        self._indexer = indexer
        self._parent_conn = parent_conn

        ready = await asyncio.to_thread(db_ready.wait, DB_READY_TIMEOUT)
        if not ready or not indexer.is_alive():
            await self._shutdown_indexer()
            raise RuntimeError("Indexer failed to signal database readiness in time")

        sock: socket.socket | None = None
        try:
            sock = create_dual_stack_socket(self.host, self.port)
            self._server = await asyncio.start_server(self._on_client_connected, sock=sock)
        except BaseException:
            if sock is not None:
                sock.close()
            await self._shutdown_indexer()
            raise

        logger.info("Gateway listening on %s:%s", self.host, self.bound_port)

    async def _on_client_connected(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Track active client tasks for bounded graceful drain on shutdown."""
        task = asyncio.current_task()
        if task is not None:
            self._active_tasks.add(task)
        try:
            await self._handle_client(reader, writer)
        finally:
            if task is not None:
                self._active_tasks.discard(task)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle exactly one TCP operation and close the connection immediately."""
        peer_host, peer_port = normalize_peer_address(writer.get_extra_info("peername"))
        peer = f"{peer_host}:{peer_port}"
        try:
            try:
                request = await read_json_async(reader, frame_timeout=IDLE_TIMEOUT)
            except IncompleteFrameError, TimeoutError:
                logger.debug(
                    "Client %s disconnected or timed out before completing frame",
                    peer,
                )
                return
            except ProtocolError as exc:
                response: dict[str, Any] | None = make_error_response(
                    "invalid_request", str(exc) or "Invalid request"
                )
            else:
                response = await self._dispatch_request(request, reader, writer, peer)

            if response is not None:
                await write_json_async(writer, response, frame_timeout=IDLE_TIMEOUT)
        except (OSError, TimeoutError) as exc:
            logger.debug("Connection error with %s: %s", peer, exc)
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            if self._fatal_error is not None and not self._stopped and self._shutdown_task is None:
                self._shutdown_task = asyncio.create_task(self.stop())

    async def _dispatch_request(
        self,
        request: dict[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        peer: str,
    ) -> dict[str, Any] | None:
        """Validate and execute one protocol operation."""
        op = request.get("op")
        if op == "INGEST":
            return await self._handle_ingest(request, reader, writer, peer)
        if op == "STATUS":
            return await self._handle_status(request, peer)
        if op == "SEARCH":
            return await self._handle_search(request, peer)
        if op == "LIST":
            return await self._handle_list(request, peer)
        return make_error_response("invalid_request", f"Unsupported operation: {op!r}")

    async def _handle_ingest(
        self,
        request: dict[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        peer: str,
    ) -> dict[str, Any] | None:
        """Validate INGEST metadata, acquire slot, stream Staging File, and hand off to Indexer."""
        try:
            filename = sanitize_filename(request.get("filename"))
        except ValueError as exc:
            return make_error_response("invalid_request", str(exc))

        size = request.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_PDF_SIZE:
            return make_error_response(
                "invalid_request",
                f"size must be an integer between 1 and {MAX_PDF_SIZE} bytes",
            )

        lang_raw = request.get("lang")
        if not isinstance(lang_raw, str) or lang_raw not in VALID_LANGS:
            return make_error_response("invalid_request", f"Unsupported lang: {lang_raw!r}")
        lang = cast(OcrLang, lang_raw)

        try:
            await asyncio.wait_for(
                self._upload_semaphore.acquire(),
                timeout=UPLOAD_SLOT_TIMEOUT,
            )
        except TimeoutError:
            logger.warning("INGEST from %s rejected: server_busy", peer)
            return make_error_response("server_busy", "Upload capacity temporarily exhausted")

        try:
            await write_json_async(writer, {"status": "ready"}, frame_timeout=IDLE_TIMEOUT)
            return await self._stream_and_handoff(reader, filename, size, lang, peer)
        finally:
            self._upload_semaphore.release()

    async def _stream_and_handoff(
        self,
        reader: asyncio.StreamReader,
        filename: str,
        size: int,
        lang: OcrLang,
        peer: str,
    ) -> dict[str, Any] | None:
        """Stream PDF chunks into a Staging File off-loop and pass ownership to the Indexer."""
        staging_path = self.data_dir / "staging" / f"{uuid.uuid4().hex}.part"
        fh: BinaryIO | None = cast(BinaryIO, await asyncio.to_thread(staging_path.open, "wb"))
        staging_owned_by_gateway = True
        received_bytes = 0
        hasher = hashlib.sha256()

        try:
            while True:
                try:
                    chunk = await read_frame_async(
                        reader,
                        max_length=MAX_PDF_CHUNK,
                        frame_timeout=IDLE_TIMEOUT,
                    )
                except IncompleteFrameError, TimeoutError:
                    logger.debug(
                        "INGEST stream from %s interrupted after %d bytes",
                        peer,
                        received_bytes,
                    )
                    return None
                except FrameTooLargeError as exc:
                    return make_error_response("invalid_request", str(exc))

                if chunk == b"":
                    break
                if received_bytes == 0 and not chunk.startswith(PDF_MAGIC_HEADER):
                    return make_error_response(
                        "invalid_pdf",
                        "File does not start with %PDF- header",
                    )
                if received_bytes + len(chunk) > size:
                    return make_error_response(
                        "invalid_request",
                        "Received bytes exceed declared size",
                    )

                await asyncio.to_thread(_write_and_hash, fh, hasher, chunk)
                received_bytes += len(chunk)

            await asyncio.to_thread(fh.close)
            fh = None

            if received_bytes != size:
                return make_error_response(
                    "invalid_request",
                    f"Declared size {size} does not match received {received_bytes} bytes",
                )

            ipc_request = IngestRequest(
                staging_path=staging_path,
                filename=filename,
                sha256=hasher.hexdigest(),
                lang=lang,
            )
            async with self._ipc_lock:
                if self._parent_conn is None:
                    return make_error_response("indexer_unavailable", "Indexer channel closed")
                # Transfer Staging File cleanup ownership to the Indexer right before Pipe handoff.
                staging_owned_by_gateway = False
                try:
                    reply = await asyncio.to_thread(
                        _pipe_exchange,
                        self._parent_conn,
                        ipc_request,
                        PIPE_TIMEOUT,
                    )
                except (EOFError, BrokenPipeError, TimeoutError, OSError) as exc:
                    logger.error("Indexer IPC failure during INGEST: %s", exc)
                    self._fatal_error = f"Indexer IPC failure: {exc}"
                    with contextlib.suppress(OSError):
                        self._parent_conn.close()
                    self._parent_conn = None
                    return make_error_response(
                        "indexer_unavailable",
                        "Indexer is unavailable or timed out",
                    )
            logger.info(
                "INGEST from %s -> doc_id=%s status=%s deduplicated=%s",
                peer,
                reply.get("doc_id"),
                reply.get("doc_status"),
                reply.get("deduplicated"),
            )
            return reply
        finally:
            if fh is not None:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(fh.close)
            if staging_owned_by_gateway:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(staging_path.unlink, missing_ok=True)

    async def _handle_status(
        self,
        request: dict[str, Any],
        peer: str,
    ) -> dict[str, Any]:
        """Handle read-only STATUS from SQLite and live page progress when PROCESSING."""
        doc_id = request.get("doc_id")
        if isinstance(doc_id, bool) or not isinstance(doc_id, int) or doc_id <= 0:
            return make_error_response("invalid_request", "doc_id must be a positive integer")

        try:
            doc = await asyncio.to_thread(get_document, self.db_path, doc_id)
        except sqlite3.Error:
            logger.exception("Failed to read SQLite status for doc_id=%s", doc_id)
            return make_error_response("internal_error", "Failed to query document status")
        if doc is None:
            return make_error_response("not_found", f"Document {doc_id} not found")

        doc_status = doc["doc_status"]
        done_pages: int | None
        if doc_status == "INDEXED":
            done_pages = int(doc["total_pages"])
        elif doc_status == "PROCESSING":
            try:
                done_pages = await self.backend.get_done_pages(doc_id)
            except Exception:
                logger.exception("Failed to read done_pages for doc_id=%s", doc_id)
                return make_error_response("internal_error", "Failed to read document progress")
        else:
            done_pages = None

        logger.debug("STATUS from %s doc_id=%s status=%s", peer, doc_id, doc_status)
        return {"status": "ok", **doc, "done_pages": done_pages}

    async def _handle_search(
        self,
        request: dict[str, Any],
        peer: str,
    ) -> dict[str, Any]:
        """Handle read-only FTS5 SEARCH directly against SQLite WAL."""
        raw_query = request.get("query")
        if not isinstance(raw_query, str):
            return make_error_response("invalid_request", "query must be a string")

        try:
            limit = validate_limit(request.get("limit"), DEFAULT_SEARCH_LIMIT)
        except ValueError as exc:
            return make_error_response("invalid_request", str(exc))

        try:
            results = await asyncio.to_thread(search_pages, self.db_path, raw_query, limit)
        except ValueError as exc:
            return make_error_response("invalid_request", str(exc))
        except sqlite3.Error:
            logger.exception("Failed to execute SQLite FTS5 search")
            return make_error_response("internal_error", "Failed to search documents")

        logger.info("SEARCH from %s returned %d hits", peer, len(results))
        return {"status": "ok", "results": results}

    async def _handle_list(
        self,
        request: dict[str, Any],
        peer: str,
    ) -> dict[str, Any]:
        """Handle read-only LIST directly against SQLite WAL."""
        status = request.get("status")
        if status is not None and (not isinstance(status, str) or status not in VALID_STATUSES):
            return make_error_response("invalid_request", f"Invalid status filter: {status!r}")

        try:
            limit = validate_limit(request.get("limit"), DEFAULT_LIST_LIMIT)
        except ValueError as exc:
            return make_error_response("invalid_request", str(exc))

        try:
            documents = await asyncio.to_thread(list_documents, self.db_path, status, limit)
        except sqlite3.Error:
            logger.exception("Failed to list documents from SQLite")
            return make_error_response("internal_error", "Failed to list documents")

        logger.info("LIST from %s returned %d documents", peer, len(documents))
        return {"status": "ok", "documents": documents}

    async def stop(self) -> None:
        """Stop accepting connections, drain active clients, and shut down the Indexer."""
        if self._shutdown_task is not None and self._shutdown_task is not asyncio.current_task():
            await self._shutdown_task
            return
        if self._stopped:
            return
        self._stopped = True

        if self._server is not None:
            self._server.close()
            pending = [t for t in self._active_tasks if t is not asyncio.current_task()]
            if pending:
                _, still_running = await asyncio.wait(
                    pending,
                    timeout=SHUTDOWN_DRAIN_TIMEOUT,
                )
                for task in still_running:
                    task.cancel()
                if still_running:
                    await asyncio.gather(*still_running, return_exceptions=True)
            await self._server.wait_closed()
            self._server = None

        await self._shutdown_indexer()
        await self.backend.close()

    async def _shutdown_indexer(self) -> None:
        """Send None sentinel on Pipe and wait for clean Indexer exit."""
        if self._parent_conn is not None:
            try:
                await asyncio.to_thread(self._parent_conn.send, None)
            except BrokenPipeError, OSError:
                pass
            finally:
                self._parent_conn.close()
                self._parent_conn = None

        if self._indexer is not None:
            await asyncio.to_thread(self._indexer.join, INDEXER_JOIN_TIMEOUT)
            if self._indexer.is_alive():
                logger.warning("Indexer did not exit cleanly; terminating")
                self._indexer.terminate()
                await asyncio.to_thread(self._indexer.join, 2.0)
            if self._indexer.is_alive():
                logger.error("Indexer still alive after terminate; killing")
                self._indexer.kill()
                await asyncio.to_thread(self._indexer.join, 2.0)
