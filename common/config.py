"""Protocol constants, env-overridable limits/timeouts, and domain types."""

from __future__ import annotations

import os
from typing import Literal


def _env_int(name: str, default: int) -> int:
    """Read an integer configuration bound from the environment."""
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    """Read a floating-point timeout configuration bound from the environment."""
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


MAX_JSON_FRAME = _env_int("OCRPDF_MAX_JSON_FRAME", 1024 * 1024)  # 1 MiB
MAX_PDF_CHUNK = _env_int("OCRPDF_MAX_PDF_CHUNK", 64 * 1024)  # 64 KiB
MAX_PDF_SIZE = _env_int("OCRPDF_MAX_PDF_SIZE", 50 * 1024 * 1024)  # 50 MiB
MAX_PAGES = _env_int("OCRPDF_MAX_PAGES", 50)

UPLOAD_SLOT_TIMEOUT = _env_float("OCRPDF_UPLOAD_SLOT_TIMEOUT", 5.0)
IDLE_TIMEOUT = _env_float("OCRPDF_IDLE_TIMEOUT", 15.0)
PIPE_TIMEOUT = _env_float("OCRPDF_PIPE_TIMEOUT", 10.0)
DOC_TIMEOUT = _env_float("OCRPDF_DOC_TIMEOUT", 300.0)
CHORD_GET_TIMEOUT = _env_float("OCRPDF_CHORD_GET_TIMEOUT", 5.0)
SUBPROCESS_TIMEOUT = _env_float("OCRPDF_SUBPROCESS_TIMEOUT", 25.0)
DB_READY_TIMEOUT = _env_float("OCRPDF_DB_READY_TIMEOUT", 15.0)
SHUTDOWN_DRAIN_TIMEOUT = _env_float("OCRPDF_SHUTDOWN_DRAIN_TIMEOUT", 10.0)
INDEXER_JOIN_TIMEOUT = _env_float("OCRPDF_INDEXER_JOIN_TIMEOUT", 10.0)
REDIS_SOCKET_TIMEOUT = _env_float("OCRPDF_REDIS_SOCKET_TIMEOUT", 5.0)
SUPERVISION_INTERVAL = _env_float("OCRPDF_SUPERVISION_INTERVAL", 1.0)
WAIT_POLL_INTERVAL = _env_float("OCRPDF_WAIT_POLL_INTERVAL", 0.5)

DEFAULT_SERVER_HOST = "::"
DEFAULT_CLIENT_HOST = "127.0.0.1"
DEFAULT_PORT = 9000
DEFAULT_MAX_UPLOADS = _env_int("OCRPDF_MAX_UPLOADS", 4)
DEFAULT_CLIENT_TIMEOUT = _env_float("OCRPDF_CLIENT_TIMEOUT", 30.0)
DEFAULT_LIST_LIMIT = 20
DEFAULT_SEARCH_LIMIT = 10
MIN_LIMIT = 1
MAX_LIMIT = 100
MAX_FILENAME_LENGTH = 255
PDF_MAGIC_HEADER = b"%PDF-"

ErrorCode = Literal[
    "invalid_request",
    "invalid_pdf",
    "server_busy",
    "not_found",
    "indexer_unavailable",
    "internal_error",
]
DocStatus = Literal["PROCESSING", "INDEXED", "FAILED"]
OcrLang = Literal["spa", "eng"]

VALID_STATUSES: tuple[DocStatus, ...] = ("PROCESSING", "INDEXED", "FAILED")
VALID_LANGS: tuple[OcrLang, ...] = ("spa", "eng")
