"""Unit tests for protocol framing, validation, and dual-stack peer normalization."""

from __future__ import annotations

import asyncio
import socket
import struct

import pytest

from common.config import DEFAULT_LIST_LIMIT, MAX_JSON_FRAME, MAX_PDF_CHUNK
from common.protocol import (
    FrameTooLargeError,
    IncompleteFrameError,
    InvalidFrameError,
    encode_json_frame,
    make_error_response,
    normalize_peer_address,
    read_json_async,
    recv_frame_sync,
    recv_json_sync,
    sanitize_filename,
    send_frame_sync,
    send_json_sync,
    validate_limit,
    write_json_async,
)


def test_sync_json_frame_roundtrip() -> None:
    """Sync helpers roundtrip a JSON payload with uint32 big-endian length prefix."""
    payload = {"op": "LIST", "status": None, "limit": 20}
    encoded = encode_json_frame(payload)
    expected_body = b'{"op":"LIST","status":null,"limit":20}'
    assert encoded[:4] == struct.pack("!I", len(expected_body))

    left, right = socket.socketpair()
    try:
        send_json_sync(left, payload)
        received = recv_json_sync(right)
        assert received == payload
    finally:
        left.close()
        right.close()


def test_sync_recv_rejects_oversized_frame_before_reading_body() -> None:
    """recv_frame_sync checks declared length against max_length before reading payload."""
    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("!I", MAX_JSON_FRAME + 1))
        with pytest.raises(FrameTooLargeError):
            recv_frame_sync(right, max_length=MAX_JSON_FRAME)
    finally:
        left.close()
        right.close()


def test_sync_recv_rejects_non_object_json_and_truncated_stream() -> None:
    """recv_json_sync requires a JSON object and raises IncompleteFrameError on EOF."""
    left, right = socket.socketpair()
    try:
        body = b"[1, 2, 3]"
        left.sendall(struct.pack("!I", len(body)) + body)
        with pytest.raises(InvalidFrameError):
            recv_json_sync(right)

        left.close()
        with pytest.raises(IncompleteFrameError):
            recv_frame_sync(right, max_length=MAX_JSON_FRAME)
    finally:
        right.close()


def test_async_json_frame_roundtrip_and_oversized_rejection() -> None:
    """Async stream helpers roundtrip JSON and reject frames exceeding max_length."""

    async def exercise() -> None:
        received_frames: list[dict[str, object]] = []
        oversized_errors: list[FrameTooLargeError] = []

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                msg = await read_json_async(reader, max_length=64)
                received_frames.append(msg)
                await write_json_async(writer, {"status": "ok", "documents": []})
            except FrameTooLargeError as exc:
                oversized_errors.append(exc)
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(handle, host="127.0.0.1", port=0)
        port = server.sockets[0].getsockname()[1]
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                await write_json_async(writer, {"op": "LIST"})
                reply = await read_json_async(reader)
                assert reply == {"status": "ok", "documents": []}
                assert received_frames == [{"op": "LIST"}]
            finally:
                writer.close()
                await writer.wait_closed()

            reader2, writer2 = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer2.write(struct.pack("!I", 128))
                await writer2.drain()
                assert await reader2.read(1) == b""
                assert len(oversized_errors) == 1
            finally:
                writer2.close()
                await writer2.wait_closed()
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(exercise())


def test_make_error_response() -> None:
    """make_error_response builds the closed protocol error payload."""
    assert make_error_response("invalid_request", "bad input") == {
        "status": "error",
        "code": "invalid_request",
        "error": "bad input",
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, DEFAULT_LIST_LIMIT),
        (1, 1),
        (50, 50),
        (100, 100),
    ],
)
def test_validate_limit_accepts_valid_bounds(raw: int | None, expected: int) -> None:
    """validate_limit accepts None (returning default) and integers in 1..100."""
    assert validate_limit(raw, DEFAULT_LIST_LIMIT) == expected


@pytest.mark.parametrize("raw", [0, -1, 101, True, False, "10", 1.5])
def test_validate_limit_rejects_invalid_values(raw: object) -> None:
    """validate_limit rejects out-of-range ints, booleans, and non-integers."""
    with pytest.raises(ValueError, match="limit must"):
        validate_limit(raw, DEFAULT_LIST_LIMIT)


@pytest.mark.parametrize(
    ("peer", "expected"),
    [
        (("::ffff:127.0.0.1", 54321, 0, 0), ("127.0.0.1", 54321)),
        (("::1", 54321, 0, 0), ("::1", 54321)),
        (("127.0.0.1", 54321), ("127.0.0.1", 54321)),
        (None, ("unknown", 0)),
    ],
)
def test_normalize_peer_address(peer: tuple[object, ...] | None, expected: tuple[str, int]) -> None:
    """normalize_peer_address handles 4-tuple IPv6, IPv4-mapped addresses, and IPv4."""
    assert normalize_peer_address(peer) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("dir/sub/report.pdf", "report.pdf"),
        ("../ok.pdf", "ok.pdf"),
        ("a" * 251 + ".pdf", "a" * 251 + ".pdf"),
    ],
)
def test_sanitize_filename_accepts_and_strips_paths(raw: str, expected: str) -> None:
    """sanitize_filename reduces paths to base name and accepts up to 255 characters."""
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        123,
        "",
        "   ",
        ".",
        "..",
        "/",
        "dir/",
        "dir/.",
        "dir/..",
        "a" * 252 + ".pdf",
        "bad\x00.pdf",
        "bad\n.pdf",
        "bad\r.pdf",
        "bad\t.pdf",
        "bad\x1f.pdf",
        "bad\x7f.pdf",
        "bad\x85.pdf",
    ],
)
def test_sanitize_filename_rejects_invalid_inputs(raw: object) -> None:
    """sanitize_filename rejects non-strings, empty/relative names, >255 chars, and controls."""
    with pytest.raises(ValueError, match="filename"):
        sanitize_filename(raw)


def test_send_frame_sync_binary_eof_and_oversized() -> None:
    """send_frame_sync sends binary chunks, zero-length EOF frames, and rejects oversized ones."""
    left, right = socket.socketpair()
    try:
        send_frame_sync(left, b"%PDF-1.7", max_length=MAX_PDF_CHUNK)
        send_frame_sync(left, b"", max_length=MAX_PDF_CHUNK)

        assert recv_frame_sync(right, max_length=MAX_PDF_CHUNK) == b"%PDF-1.7"
        assert recv_frame_sync(right, max_length=MAX_PDF_CHUNK) == b""

        with pytest.raises(FrameTooLargeError):
            send_frame_sync(left, b"x" * 17, max_length=16)
    finally:
        left.close()
        right.close()
