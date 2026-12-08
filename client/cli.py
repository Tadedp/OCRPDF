"""Blocking TCP CLI client for OCRPDF document ingestion and status queries."""

from __future__ import annotations

import argparse
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from socket import create_connection
from typing import Any

from common.config import (
    DEFAULT_CLIENT_HOST,
    DEFAULT_CLIENT_TIMEOUT,
    DEFAULT_PORT,
    MAX_PDF_CHUNK,
    MAX_PDF_SIZE,
    PDF_MAGIC_HEADER,
    VALID_LANGS,
    OcrLang,
)
from common.protocol import (
    ProtocolError,
    recv_json_sync,
    send_frame_sync,
    send_json_sync,
)


@dataclass(frozen=True, slots=True)
class GatewayTarget:
    """Connection parameters for a single TCP operation against the Gateway."""

    host: str
    port: int
    timeout: float

    def __post_init__(self) -> None:
        if self.port <= 0:
            raise ValueError("--port must be a positive integer")
        if self.timeout <= 0:
            raise ValueError("--timeout must be positive")


def validate_local_pdf(path: Path) -> int:
    """Validate that `path` is an existing, non-empty regular PDF within MAX_PDF_SIZE."""
    if not path.exists():
        raise ValueError(f"File not found: {path}")

    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Path is not a regular file: {path}")

    size = st.st_size
    if size <= 0:
        raise ValueError(f"PDF file is empty: {path}")
    if size > MAX_PDF_SIZE:
        raise ValueError(f"PDF size ({size} bytes) exceeds maximum allowed ({MAX_PDF_SIZE} bytes)")

    with path.open("rb") as fh:
        header = fh.read(len(PDF_MAGIC_HEADER))
    if header != PDF_MAGIC_HEADER:
        raise ValueError(f"File does not start with %PDF- header: {path}")

    return size


def ingest_document(
    target: GatewayTarget,
    pdf_path: Path,
    lang: OcrLang,
) -> dict[str, Any]:
    """Validate a local PDF and stream it to the Gateway via INGEST."""
    size = validate_local_pdf(pdf_path)

    with create_connection((target.host, target.port), timeout=target.timeout) as sock:
        send_json_sync(
            sock,
            {
                "op": "INGEST",
                "filename": pdf_path.name,
                "size": size,
                "lang": lang,
            },
        )
        ready = recv_json_sync(sock)
        if ready.get("status") == "error":
            return ready
        if ready.get("status") != "ready":
            raise ProtocolError(f"Unexpected handshake response: {ready!r}")

        with pdf_path.open("rb") as fh:
            while chunk := fh.read(MAX_PDF_CHUNK):
                send_frame_sync(sock, chunk, max_length=MAX_PDF_CHUNK)
        send_frame_sync(sock, b"", max_length=MAX_PDF_CHUNK)
        return recv_json_sync(sock)


def get_document_status(target: GatewayTarget, doc_id: int) -> dict[str, Any]:
    """Query the current status and page progress of a Document via STATUS."""
    with create_connection((target.host, target.port), timeout=target.timeout) as sock:
        send_json_sync(sock, {"op": "STATUS", "doc_id": doc_id})
        return recv_json_sync(sock)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for OCRPDF."""
    parser = argparse.ArgumentParser(prog="ocrpdf", description="OCRPDF distributed CLI client")
    parser.add_argument("--host", default=DEFAULT_CLIENT_HOST, help="Gateway host or IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Gateway TCP port")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_CLIENT_TIMEOUT,
        help="TCP socket timeout in seconds per operation",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a PDF Document for OCR indexing")
    ingest_parser.add_argument("file", type=Path, help="Path to the PDF file")
    ingest_parser.add_argument(
        "--lang",
        choices=VALID_LANGS,
        default="spa",
        help="OCR recognition language (default: spa)",
    )

    status_parser = subparsers.add_parser("status", help="Inspect Document status and progress")
    status_parser.add_argument("doc_id", type=int, help="Document identifier")

    return parser


def _print_ingest_reply(reply: dict[str, Any]) -> None:
    """Format and print an INGEST ok response to stdout."""
    print(
        f"doc_id={reply['doc_id']} status={reply['doc_status']} "
        f"pages={reply['total_pages']} deduplicated={reply['deduplicated']}"
    )


def _print_status_reply(reply: dict[str, Any]) -> None:
    """Format and print a STATUS ok response to stdout."""
    done = reply["done_pages"]
    total = reply["total_pages"]
    progress = f"{done}/{total}" if done is not None else f"-/{total}"
    line = (
        f"doc_id={reply['doc_id']} filename={reply['filename']} lang={reply['lang']} "
        f"status={reply['doc_status']} pages={progress} created_at={reply['created_at']}"
    )
    if reply.get("error_message") is not None:
        line += f" error={reply['error_message']}"
    print(line)


def _check_error_reply(reply: dict[str, Any]) -> bool:
    """Print server error response to stderr and return True if the reply failed."""
    if reply.get("status") != "error":
        return False
    code = reply.get("code", "unknown")
    detail = reply.get("error", "Request failed")
    print(f"Error [{code}]: {detail}", file=sys.stderr)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Run the OCRPDF CLI entrypoint and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        target = GatewayTarget(host=args.host, port=args.port, timeout=args.timeout)

        if args.command == "ingest":
            reply = ingest_document(target, args.file, args.lang)
            if _check_error_reply(reply):
                return 1
            _print_ingest_reply(reply)
            return 0

        if args.command == "status":
            reply = get_document_status(target, args.doc_id)
            if _check_error_reply(reply):
                return 1
            _print_status_reply(reply)
            return 0

        raise ValueError(f"Unsupported command: {args.command}")
    except (ValueError, OSError, TimeoutError, ProtocolError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
