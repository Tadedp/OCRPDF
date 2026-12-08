"""Test fakes implementing Seam 1 (`OcrBackend`) over a shared temporary directory."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from common.config import CHORD_GET_TIMEOUT
from server.backend import JobOutcome, OcrBackend, PageResult


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via a sibling temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp_path.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp_path, path)


class TempDirOcrBackend(OcrBackend):
    """Cross-process Seam 1 test backend backed by JSON files in `state_dir`."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self._jobs_dir = state_dir / "jobs"
        self._done_dir = state_dir / "done"
        self._aborted_dir = state_dir / "aborted"
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._done_dir.mkdir(parents=True, exist_ok=True)
        self._aborted_dir.mkdir(parents=True, exist_ok=True)

    def _job_path(self, chord_task_id: str) -> Path:
        return self._jobs_dir / f"{chord_task_id}.json"

    def _done_path(self, doc_id: int) -> Path:
        return self._done_dir / f"{doc_id}.json"

    def _aborted_path(self, doc_id: int) -> Path:
        return self._aborted_dir / f"{doc_id}.flag"

    def dispatch_document(self, doc_id: int, pdf_path: Path, total_pages: int, lang: str) -> str:
        """Record a pending job and return a generated chord task ID."""
        chord_task_id = f"fake-chord-{doc_id}-{uuid.uuid4().hex[:8]}"
        _atomic_write_json(
            self._job_path(chord_task_id),
            {
                "doc_id": doc_id,
                "pdf_path": str(pdf_path),
                "total_pages": total_pages,
                "lang": lang,
                "state": "PENDING",
                "pages": None,
                "error": None,
            },
        )
        return chord_task_id

    def poll_job(self, chord_task_id: str, timeout: float = CHORD_GET_TIMEOUT) -> JobOutcome:
        """Read current job state from `state_dir`."""
        del timeout
        job_path = self._job_path(chord_task_id)
        if not job_path.exists():
            return JobOutcome(state="PENDING")
        raw = json.loads(job_path.read_text(encoding="utf-8"))
        state = raw["state"]
        if state == "SUCCESS":
            pages = [PageResult(page=int(p["page"]), text=str(p["text"])) for p in raw["pages"]]
            return JobOutcome(state="SUCCESS", pages=pages)
        if state == "FAILURE":
            return JobOutcome(state="FAILURE", error=str(raw.get("error") or "OCR failed"))
        return JobOutcome(state="PENDING")

    def forget_job(self, chord_task_id: str) -> None:
        """Remove stored job state."""
        self._job_path(chord_task_id).unlink(missing_ok=True)

    def mark_aborted(self, doc_id: int) -> None:
        """Create the abort marker file for `doc_id`."""
        self._aborted_dir.mkdir(parents=True, exist_ok=True)
        self._aborted_path(doc_id).write_text("1", encoding="utf-8")

    async def get_done_pages(self, doc_id: int) -> int:
        """Return unique completed page count recorded for `doc_id`."""
        done_path = self._done_path(doc_id)
        if not done_path.exists():
            return 0
        pages = json.loads(done_path.read_text(encoding="utf-8"))
        return len(set(pages))

    async def close(self) -> None:
        """No-op cleanup for temp-directory backend."""
        return None
