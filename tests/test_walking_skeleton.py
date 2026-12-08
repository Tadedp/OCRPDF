"""End-to-end integration test for Gateway + spawn Indexer + Seam 1 LIST over TCP."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from server.gateway import Gateway
from tests.fakes import TempDirOcrBackend, query_tcp


def test_walking_skeleton_dual_stack_empty_list_and_clean_shutdown(tmp_path: Path) -> None:
    """Gateway + spawned Indexer answer empty LIST over IPv4 and IPv6 and shut down cleanly."""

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
            ipv4_reply = await asyncio.to_thread(query_tcp, "127.0.0.1", port, {"op": "LIST"})
            assert ipv4_reply == {"status": "ok", "documents": []}

            try:
                ipv6_reply = await asyncio.to_thread(query_tcp, "::1", port, {"op": "LIST"})
            except OSError as exc:
                pytest.skip(f"IPv6 loopback unavailable in environment: {exc}")
            assert ipv6_reply == {"status": "ok", "documents": []}

            bad_limit = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "LIST", "limit": 0}
            )
            assert bad_limit["status"] == "error"
            assert bad_limit["code"] == "invalid_request"

            bad_status = await asyncio.to_thread(
                query_tcp, "127.0.0.1", port, {"op": "LIST", "status": "BOGUS"}
            )
            assert bad_status["status"] == "error"
            assert bad_status["code"] == "invalid_request"

            unknown_op = await asyncio.to_thread(query_tcp, "127.0.0.1", port, {"op": "UNKNOWN"})
            assert unknown_op["status"] == "error"
            assert unknown_op["code"] == "invalid_request"
        finally:
            await gateway.stop()

        assert gateway.indexer_exitcode == 0

    asyncio.run(exercise())
