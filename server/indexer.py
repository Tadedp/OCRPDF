"""Single-threaded Indexer process owning SQLite WAL writes and IPC coordination."""

from __future__ import annotations

import logging
import signal
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

from server.backend import OcrBackend
from server.db import init_database

logger = logging.getLogger(__name__)


def run_indexer(
    child_conn: Connection,
    parent_conn: Connection,
    db_ready: MpEvent,
    db_path: Path,
    data_dir: Path,
    backend: OcrBackend,
) -> None:
    """Entry point for the spawned single-threaded Indexer process."""
    del backend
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
            except EOFError:
                logger.info("Indexer detected closed Pipe EOF")
                break
    finally:
        conn.close()
        child_conn.close()
