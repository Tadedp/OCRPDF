"""Blocking TCP CLI client for OCRPDF ingestion, status, search, and list operations."""

from __future__ import annotations

import argparse
import stat
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from socket import create_connection
from typing import Any

from common.config import (
    DEFAULT_CLIENT_HOST,
    DEFAULT_CLIENT_TIMEOUT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_PORT,
    DEFAULT_SEARCH_LIMIT,
    MAX_PDF_CHUNK,
    MAX_PDF_SIZE,
    PDF_MAGIC_HEADER,
    VALID_LANGS,
    VALID_STATUSES,
    WAIT_POLL_INTERVAL,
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


def _request_json(target: GatewayTarget, payload: dict[str, Any]) -> dict[str, Any]:
    """Send a single JSON request frame to the Gateway and return its JSON reply."""
    with create_connection((target.host, target.port), timeout=target.timeout) as sock:
        send_json_sync(sock, payload)
        return recv_json_sync(sock)


def get_document_status(target: GatewayTarget, doc_id: int) -> dict[str, Any]:
    """Query the current status and page progress of a Document via STATUS."""
    return _request_json(target, {"op": "STATUS", "doc_id": doc_id})


def search_documents(
    target: GatewayTarget,
    query: str,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> dict[str, Any]:
    """Query indexed Pages matching `query` via SEARCH."""
    return _request_json(target, {"op": "SEARCH", "query": query, "limit": limit})


def list_documents(
    target: GatewayTarget,
    status: str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
) -> dict[str, Any]:
    """List registered Documents ordered by doc_id DESC via LIST."""
    return _request_json(target, {"op": "LIST", "status": status, "limit": limit})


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
    ingest_parser.add_argument(
        "--wait",
        action="store_true",
        help="Poll STATUS until the Document reaches INDEXED or FAILED",
    )

    status_parser = subparsers.add_parser("status", help="Inspect Document status and progress")
    status_parser.add_argument("doc_id", type=int, help="Document identifier")

    search_parser = subparsers.add_parser("search", help="Search indexed Pages via FTS5")
    search_parser.add_argument("query", help="Search terms or quoted exact phrases")
    search_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SEARCH_LIMIT,
        help=f"Maximum Search Hits to return (1..100, default: {DEFAULT_SEARCH_LIMIT})",
    )

    list_parser = subparsers.add_parser("list", help="List registered Documents")
    list_parser.add_argument(
        "--status",
        choices=VALID_STATUSES,
        default=None,
        help="Optional Document status filter",
    )
    list_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIST_LIMIT,
        help=f"Maximum Documents to list (1..100, default: {DEFAULT_LIST_LIMIT})",
    )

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


def _print_search_reply(reply: dict[str, Any]) -> None:
    """Format and print Search Hits from a SEARCH ok response to stdout."""
    results = reply.get("results", [])
    if not results:
        print("No results found.")
        return
    for hit in results:
        print(
            f"doc_id={hit['doc_id']} filename={hit['filename']} lang={hit['lang']} "
            f"page={hit['page_num']} score={hit['score']:.4f} snippet={hit['snippet']}"
        )


def _print_list_reply(reply: dict[str, Any]) -> None:
    """Format and print registered Documents from a LIST ok response to stdout."""
    documents = reply.get("documents", [])
    if not documents:
        print("No documents found.")
        return
    for doc in documents:
        line = (
            f"doc_id={doc['doc_id']} filename={doc['filename']} lang={doc['lang']} "
            f"status={doc['doc_status']} pages={doc['total_pages']} created_at={doc['created_at']}"
        )
        if doc.get("error_message") is not None:
            line += f" error={doc['error_message']}"
        print(line)


def _print_indexed_summary(doc_id: int, total_pages: int, started: float) -> None:
    """Print final INDEXED completion summary with total elapsed seconds."""
    elapsed = time.monotonic() - started
    print(
        f"doc_id={doc_id} status=INDEXED pages={total_pages}/{total_pages} elapsed={elapsed:.2f}s"
    )


def _wait_for_ingest_completion(
    target: GatewayTarget,
    reply: dict[str, Any],
    started: float,
) -> int:
    """Poll STATUS every WAIT_POLL_INTERVAL until the Document reaches INDEXED or FAILED."""
    doc_id = int(reply["doc_id"])
    total_pages = int(reply["total_pages"])
    if reply["doc_status"] == "INDEXED":
        _print_indexed_summary(doc_id, total_pages, started)
        return 0

    last_progress: tuple[int | None, int] | None = None
    while True:
        status_reply = get_document_status(target, doc_id)
        if _check_error_reply(status_reply):
            return 1

        elapsed = time.monotonic() - started
        doc_status = status_reply["doc_status"]
        done_pages = status_reply["done_pages"]
        total_pages = int(status_reply["total_pages"])

        if doc_status == "INDEXED":
            _print_indexed_summary(doc_id, total_pages, started)
            return 0

        if doc_status == "FAILED":
            detail = status_reply.get("error_message") or "Document processing failed"
            print(
                f"Error [FAILED]: doc_id={doc_id} {detail} (elapsed={elapsed:.2f}s)",
                file=sys.stderr,
            )
            return 1

        progress_key = (done_pages, total_pages)
        if progress_key != last_progress:
            print(f"Progress: {done_pages}/{total_pages} ({elapsed:.2f}s)", flush=True)
            last_progress = progress_key

        time.sleep(WAIT_POLL_INTERVAL)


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
            started = time.monotonic()
            reply = ingest_document(target, args.file, args.lang)
            if _check_error_reply(reply):
                return 1
            _print_ingest_reply(reply)
            if args.wait:
                return _wait_for_ingest_completion(target, reply, started)
            return 0

        if args.command == "status":
            reply = get_document_status(target, args.doc_id)
            if _check_error_reply(reply):
                return 1
            _print_status_reply(reply)
            return 0

        if args.command == "search":
            reply = search_documents(target, args.query, args.limit)
            if _check_error_reply(reply):
                return 1
            _print_search_reply(reply)
            return 0

        if args.command == "list":
            reply = list_documents(target, args.status, args.limit)
            if _check_error_reply(reply):
                return 1
            _print_list_reply(reply)
            return 0

        raise ValueError(f"Unsupported command: {args.command}")
    except (ValueError, OSError, TimeoutError, ProtocolError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
