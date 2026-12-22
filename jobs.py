"""Lightweight in-process async jobs for heavy DSP calls."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone

MAX_JOBS = 20


class Job:
    def __init__(self, job_id: str, operation: str, parameters: dict):
        self.id = job_id
        self.operation = operation
        self.parameters = parameters
        self.status = "pending"
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.result = None
        self.error: str | None = None
        self.event = threading.Event()

    def snapshot(self, include_result: bool = True) -> dict:
        out = {
            "jobId": self.id,
            "operation": self.operation,
            "status": self.status,
            "createdAt": self.created_at,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
        }
        if self.started_at and not self.finished_at:
            try:
                t0 = datetime.fromisoformat(self.started_at)
                out["elapsedSec"] = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
            except Exception:
                pass
        if include_result and self.status in ("completed", "error"):
            if self.status == "completed":
                out["result"] = self.result
            else:
                out["error"] = self.error
        return out


_lock = threading.Lock()
_jobs: dict[str, Job] = {}


def submit(operation: str, parameters: dict, fn) -> Job:
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    job = Job(job_id, operation, parameters)

    def runner():
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat()
        try:
            job.result = fn()
            job.status = "completed"
        except Exception as e:  # noqa: BLE001 - surfaced through job status
            job.error = f"{type(e).__name__}: {e}"
            job.status = "error"
        finally:
            job.finished_at = datetime.now(timezone.utc).isoformat()
            job.event.set()

    with _lock:
        _jobs[job_id] = job
        # Drop the oldest completed jobs if the in-memory table grows.
        if len(_jobs) > MAX_JOBS:
            for old_id, old in sorted(_jobs.items(), key=lambda kv: kv[1].created_at):
                if old_id == job_id:
                    continue
                if old.status in ("completed", "error"):
                    del _jobs[old_id]
                if len(_jobs) <= MAX_JOBS:
                    break
    threading.Thread(target=runner, name=f"drumsmcp-{job_id}", daemon=True).start()
    return job


def get(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)


def wait_for(job_id: str, timeout: float) -> Job | None:
    job = get(job_id)
    if job is None:
        return None
    if timeout > 0 and not job.event.is_set():
        job.event.wait(timeout=min(timeout, 60.0))
    return job
