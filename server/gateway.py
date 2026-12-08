"""Asynchronous dual-stack TCP Gateway coordinating clients and the Indexer process."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import socket
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import Any

from common.config import (
    DB_READY_TIMEOUT,
    DEFAULT_LIST_LIMIT,
    IDLE_TIMEOUT,
    INDEXER_JOIN_TIMEOUT,
    SHUTDOWN_DRAIN_TIMEOUT,
    VALID_STATUSES,
)
from common.protocol import (
    IncompleteFrameError,
    ProtocolError,
    make_error_response,
    normalize_peer_address,
    read_json_async,
    validate_limit,
    write_json_async,
)
from server.backend import OcrBackend
from server.db import list_documents
from server.indexer import run_indexer

logger = logging.getLogger(__name__)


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
    ) -> None:
        self.host = host
        self.port = port
        self.db_path = db_path
        self.data_dir = data_dir
        self.backend = backend

        self._server: asyncio.Server | None = None
        self._indexer: SpawnProcess | None = None
        self._parent_conn: Connection | None = None
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._stopped = False

    @property
    def bound_port(self) -> int:
        """Return the bound TCP port once the server has started."""
        if self._server is None or not self._server.sockets:
            raise RuntimeError("Gateway server is not listening")
        return int(self._server.sockets[0].getsockname()[1])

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
        try:
            try:
                request = await read_json_async(reader, frame_timeout=IDLE_TIMEOUT)
            except IncompleteFrameError, TimeoutError:
                logger.debug(
                    "Client %s:%s disconnected or timed out before completing frame",
                    peer_host,
                    peer_port,
                )
                return
            except ProtocolError as exc:
                response = make_error_response("invalid_request", str(exc) or "Invalid request")
            else:
                response = await self._dispatch_request(request, peer_host, peer_port)

            await write_json_async(writer, response, frame_timeout=IDLE_TIMEOUT)
        except (OSError, TimeoutError) as exc:
            logger.debug("Connection error with %s:%s: %s", peer_host, peer_port, exc)
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _dispatch_request(
        self,
        request: dict[str, Any],
        peer_host: str,
        peer_port: int,
    ) -> dict[str, Any]:
        """Validate and execute one protocol operation."""
        op = request.get("op")
        if op == "LIST":
            return await self._handle_list(request, peer_host, peer_port)
        return make_error_response("invalid_request", f"Unsupported operation: {op!r}")

    async def _handle_list(
        self,
        request: dict[str, Any],
        peer_host: str,
        peer_port: int,
    ) -> dict[str, Any]:
        """Handle read-only LIST directly against SQLite WAL."""
        status = request.get("status")
        if status is not None and (not isinstance(status, str) or status not in VALID_STATUSES):
            return make_error_response("invalid_request", f"Invalid status filter: {status!r}")

        try:
            limit = validate_limit(request.get("limit"), DEFAULT_LIST_LIMIT)
        except ValueError as exc:
            return make_error_response("invalid_request", str(exc))

        documents = await asyncio.to_thread(list_documents, self.db_path, status, limit)
        logger.info("LIST from %s:%s returned %d documents", peer_host, peer_port, len(documents))
        return {"status": "ok", "documents": documents}

    async def stop(self) -> None:
        """Stop accepting connections, drain active clients, and shut down the Indexer."""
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
