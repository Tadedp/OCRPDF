"""Seam 1 boundary protocol for distributed OCR dispatch and progress tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from common.config import CHORD_GET_TIMEOUT


@dataclass(frozen=True, slots=True)
class PageResult:
    """Recognized text for a single numbered page."""

    page: int
    text: str


@dataclass(frozen=True, slots=True)
class JobOutcome:
    """Current state and optional result of a dispatched OCR document job."""

    state: Literal["PENDING", "SUCCESS", "FAILURE"]
    pages: list[PageResult] | None = None
    error: str | None = None


class OcrBackend(Protocol):
    """Boundary between the server processes and the distributed OCR/Redis runtime."""

    def dispatch_document(self, doc_id: int, pdf_path: Path, total_pages: int, lang: str) -> str:
        """Enqueue OCR work for a validated PDF and return its chord task ID."""
        ...

    def poll_job(self, chord_task_id: str, timeout: float = CHORD_GET_TIMEOUT) -> JobOutcome:
        """Inspect job completion and return pages or failure details within timeout."""
        ...

    def forget_job(self, chord_task_id: str) -> None:
        """Release stored job results after committing or failing in SQLite."""
        ...

    def mark_aborted(self, doc_id: int) -> None:
        """Publish the abort flag so queued/in-flight page tasks exit early."""
        ...

    async def get_done_pages(self, doc_id: int) -> int:
        """Return the number of uniquely completed pages for a processing document."""
        ...

    async def close(self) -> None:
        """Release any async client resources owned by the backend."""
        ...
