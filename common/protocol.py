"""Binary uint32 length-prefixed framing and JSON protocol helpers."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import struct
from pathlib import Path
from typing import Any

from common.config import (
    IDLE_TIMEOUT,
    MAX_FILENAME_LENGTH,
    MAX_JSON_FRAME,
    MAX_LIMIT,
    MIN_LIMIT,
    ErrorCode,
)

HEADER_FORMAT = "!I"
HEADER_SIZE = 4


class ProtocolError(Exception):
    """Base error for malformed, oversized, or truncated TCP frames."""


class FrameTooLargeError(ProtocolError):
    """Raised when a declared frame length exceeds the allowed maximum."""


class IncompleteFrameError(ProtocolError):
    """Raised when the TCP stream closes before a complete frame is received."""


class InvalidFrameError(ProtocolError):
    """Raised when a frame payload cannot be decoded as a valid JSON object."""


def encode_frame(payload: bytes, max_length: int) -> bytes:
    """Prefix raw bytes with a 4-byte big-endian uint32 length header."""
    if len(payload) > max_length:
        raise FrameTooLargeError(f"Frame size {len(payload)} exceeds max {max_length}")
    return struct.pack(HEADER_FORMAT, len(payload)) + payload


def encode_json_frame(payload: dict[str, Any], max_length: int = MAX_JSON_FRAME) -> bytes:
    """Serialize a dict to compact UTF-8 JSON wrapped in a length-prefixed frame."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return encode_frame(body, max_length=max_length)


def _decode_json_object(raw: bytes) -> dict[str, Any]:
    """Decode UTF-8 bytes and require a top-level JSON object."""
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidFrameError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidFrameError("JSON payload must be an object")
    return decoded


def recv_exact_sync(sock: socket.socket, size: int) -> bytes:
    """Read exactly `size` bytes from a blocking socket or raise IncompleteFrameError."""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise IncompleteFrameError("Unexpected EOF while reading frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame_sync(sock: socket.socket, max_length: int) -> bytes:
    """Read a length-prefixed frame synchronously, checking header bounds before payload."""
    header = recv_exact_sync(sock, HEADER_SIZE)
    (length,) = struct.unpack(HEADER_FORMAT, header)
    if length > max_length:
        raise FrameTooLargeError(f"Frame length {length} exceeds max {max_length}")
    if length == 0:
        return b""
    return recv_exact_sync(sock, length)


def recv_json_sync(sock: socket.socket, max_length: int = MAX_JSON_FRAME) -> dict[str, Any]:
    """Read and parse a single JSON object frame from a blocking socket."""
    raw = recv_frame_sync(sock, max_length=max_length)
    return _decode_json_object(raw)


def send_frame_sync(sock: socket.socket, payload: bytes, max_length: int) -> None:
    """Encode and send a raw binary frame on a blocking socket."""
    sock.sendall(encode_frame(payload, max_length=max_length))


def send_json_sync(
    sock: socket.socket,
    payload: dict[str, Any],
    max_length: int = MAX_JSON_FRAME,
) -> None:
    """Encode and send a JSON object frame on a blocking socket."""
    sock.sendall(encode_json_frame(payload, max_length=max_length))


async def read_frame_async(
    reader: asyncio.StreamReader,
    max_length: int,
    frame_timeout: float = IDLE_TIMEOUT,
) -> bytes:
    """Read a length-prefixed frame asynchronously with header validation and timeout."""
    try:
        header = await asyncio.wait_for(reader.readexactly(HEADER_SIZE), timeout=frame_timeout)
    except asyncio.IncompleteReadError as exc:
        raise IncompleteFrameError("Unexpected EOF while reading frame header") from exc

    (length,) = struct.unpack(HEADER_FORMAT, header)
    if length > max_length:
        raise FrameTooLargeError(f"Frame length {length} exceeds max {max_length}")
    if length == 0:
        return b""

    try:
        return await asyncio.wait_for(reader.readexactly(length), timeout=frame_timeout)
    except asyncio.IncompleteReadError as exc:
        raise IncompleteFrameError("Unexpected EOF while reading frame payload") from exc


async def read_json_async(
    reader: asyncio.StreamReader,
    max_length: int = MAX_JSON_FRAME,
    frame_timeout: float = IDLE_TIMEOUT,
) -> dict[str, Any]:
    """Read and parse a single JSON object frame from an asyncio StreamReader."""
    raw = await read_frame_async(reader, max_length=max_length, frame_timeout=frame_timeout)
    return _decode_json_object(raw)


async def write_json_async(
    writer: asyncio.StreamWriter,
    payload: dict[str, Any],
    max_length: int = MAX_JSON_FRAME,
    frame_timeout: float = IDLE_TIMEOUT,
) -> None:
    """Write a JSON object frame to an asyncio StreamWriter and drain with timeout."""
    writer.write(encode_json_frame(payload, max_length=max_length))
    await asyncio.wait_for(writer.drain(), timeout=frame_timeout)


def make_error_response(code: ErrorCode, error: str) -> dict[str, str]:
    """Build a closed-code protocol error response dictionary."""
    return {"status": "error", "code": code, "error": error}


def validate_limit(value: Any, default: int) -> int:
    """Validate an optional query limit within [MIN_LIMIT, MAX_LIMIT], rejecting booleans."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("limit must be an integer")
    if not MIN_LIMIT <= value <= MAX_LIMIT:
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}")
    return value


def sanitize_filename(value: Any) -> str:
    """Reduce a filename to a safe base name within length and character bounds."""
    if not isinstance(value, str):
        raise ValueError("filename must be a non-empty string")
    if any(ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F for ch in value):
        raise ValueError("filename contains control characters")
    raw_tail = value.replace("\\", "/").rsplit("/", 1)[-1]
    if raw_tail in ("", ".", ".."):
        raise ValueError("filename must not be empty or relative")

    name = Path(value).name
    if not name or not name.strip() or name in (".", "..") or len(name) > MAX_FILENAME_LENGTH:
        raise ValueError(
            f"filename base name must be 1..{MAX_FILENAME_LENGTH} non-whitespace characters"
        )
    return name


def normalize_peer_address(peer: tuple[Any, ...] | None) -> tuple[str, int]:
    """Extract (host, port) from IPv4/IPv6 peer tuples and unwrap ::ffff: mapped IPv4."""
    if peer is None or len(peer) < 2:
        return ("unknown", 0)

    raw_host = str(peer[0])
    port = int(peer[1])
    try:
        addr = ipaddress.ip_address(raw_host)
    except ValueError:
        return (raw_host, port)

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return (str(addr.ipv4_mapped), port)
    return (str(addr), port)
