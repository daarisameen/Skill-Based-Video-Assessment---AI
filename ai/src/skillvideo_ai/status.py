"""Job status for background jobs.

Statuses live in this process's memory: run the service as one process (the default ``uvicorn`` command). After a
restart the store is empty, so the API gets 404 for a job it was waiting on and submits the attempt again.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger

_memory_status_cache: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


class StatusStore:
    """Job statuses in memory, shared by every request in this process."""

    def get(self, job_id: str) -> dict[str, Any] | None:
        """The status dict for a job id, or None if there is none."""
        with _lock:
            status = _memory_status_cache.get(job_id)
            return dict(status) if status is not None else None

    def set(self, job_id: str, status: dict[str, Any]) -> None:
        """Merge ``status`` into the job's stored status; a partial update (e.g. a heartbeat) keeps the rest.

        A cancelled job stays cancelled: later updates may only complete or cancel it again.
        """
        now = datetime.now(UTC).isoformat()
        with _lock:
            current = _memory_status_cache.get(job_id)
            if current is None:
                _memory_status_cache[job_id] = {"job_id": job_id, "status": "pending", "created_at": now, **status, "updated_at": status.get("updated_at") or now}
                return
            new_status = status.get("status")
            if str(current.get("status", "")).lower() == "cancelled" and new_status and str(new_status).lower() not in ("cancelled", "completed"):
                logger.warning(f"[status] Job {job_id} is already cancelled; ignoring update to '{new_status}'")
                return
            _memory_status_cache[job_id] = {**current, **status, "updated_at": status.get("updated_at") or now}

    async def get_async(self, job_id: str) -> dict[str, Any] | None:
        """Async version of get."""
        return self.get(job_id)

    async def set_async(self, job_id: str, status: dict[str, Any]) -> None:
        """Async version of set."""
        self.set(job_id, status)


def status_update() -> StatusStore:
    """FastAPI dependency providing the shared StatusStore."""
    return StatusStore()


async def raise_if_cancelled(
    job_id: str | None,
    status_store: StatusStore | None,
    *,
    log_context: str = "task",
) -> None:
    """Raise ``CancelledError`` if shared status marks the job as cancelled."""
    if not job_id or not status_store:
        return
    get_fn = getattr(status_store, "get_async", None)
    if not callable(get_fn):
        sync_get = getattr(status_store, "get", None)
        if not callable(sync_get):
            return
        job_status = await asyncio.to_thread(sync_get, job_id)
    else:
        job_status = await get_fn(job_id)

    if job_status and str(job_status.get("status", "")).lower() == "cancelled":
        logger.warning(f"[{job_id}] {log_context} cancelled via shared status store")
        msg = f"Task {job_id} cancelled via API"
        raise asyncio.CancelledError(msg)


# In-memory global task tracker
active_tasks = {}


# ---------------------------------------------------------------------------
# Background job helpers (status-only; results that are too big for a status row
# are stored by the caller, which returns their location from `work`).
# ---------------------------------------------------------------------------

STALE_JOB_AFTER = timedelta(minutes=15)
ACTIVE_JOB_STATUSES = ("started", "in_progress")
TERMINAL_JOB_STATUSES = ("completed", "failed", "cancelled", "error")
# How often a running job checks the shared store for a cancel made on another worker.
CANCEL_POLL_SECONDS = 5.0
# A running job refreshes its `updated_at` this often, however long a single step takes, so only a job
# whose process really died goes stale (STALE_JOB_AFTER) and is reported as interrupted.
HEARTBEAT_SECONDS = 60.0

ProgressCallback = Callable[[str], Awaitable[None]]


def now_iso() -> str:
    """Current UTC time as ISO-8601 (status timestamps)."""
    return datetime.now(UTC).isoformat()


def describe_error(err: BaseException, limit: int = 1000) -> str:
    """'<ExceptionType>: <message>', truncated: for logs and technical fields, not end users."""
    return f"{type(err).__name__}: {err}"[:limit]


async def _is_cancelled(job_id: str, status_store: StatusStore) -> bool:
    job = await status_store.get_async(job_id)
    return bool(job) and str(job.get("status", "")).lower() == "cancelled"


async def run_tracked_job(
    job_id: str,
    status_store: StatusStore,
    base_fields: dict[str, Any],
    work: Callable[[ProgressCallback], Awaitable[dict[str, Any]]],
    error_message: Callable[[BaseException], str] = describe_error,
) -> None:
    """Run `work(progress)` as a cancellable background job, recording its status in `status_store`.

    - `progress(stage)` marks the job in_progress with `stage` as its detail (and keeps it fresh).
    - The dict `work` returns is merged into the final `completed` status (e.g. a result path).
    - Any exception marks the job `failed` with `error_message(err)` as its `error`.
    - Cancellation (`cancel_job`): the job is registered in `active_tasks`, so a cancel on this worker
      stops it at once. A cancel recorded by another worker is seen within `CANCEL_POLL_SECONDS`
      (a watcher polls the shared store) or at the next `progress` call, whichever comes first, and
      stops the work mid-call. Either way the job ends `cancelled`.
    """
    task = asyncio.create_task(_run_tracked_job(job_id, status_store, base_fields, work, error_message))
    active_tasks[job_id] = task
    task.add_done_callback(lambda _t: active_tasks.pop(job_id, None))
    try:
        await task
    except asyncio.CancelledError:
        logger.info(f"Job {job_id} cancelled")


async def _run_tracked_job(
    job_id: str,
    status_store: StatusStore,
    base_fields: dict[str, Any],
    work: Callable[[ProgressCallback], Awaitable[dict[str, Any]]],
    error_message: Callable[[BaseException], str],
) -> None:
    work_task: asyncio.Task | None = None

    async def _progress(stage: str) -> None:
        if await _is_cancelled(job_id, status_store):
            if work_task:
                work_task.cancel()  # also stops sibling sub-tasks the work awaits (e.g. a gather)
            msg = f"Job {job_id} cancelled via shared status"
            raise asyncio.CancelledError(msg)
        await status_store.set_async(job_id, {**base_fields, "status": "in_progress", "detail": stage, "updated_at": now_iso()})

    async def _watch_for_cancel() -> None:
        """Every few seconds: stop on a cancel from another worker; every HEARTBEAT_SECONDS: show we are alive."""
        last_beat = time.monotonic()
        while True:
            await asyncio.sleep(CANCEL_POLL_SECONDS)
            try:
                if await _is_cancelled(job_id, status_store):
                    logger.info(f"Job {job_id} cancelled from another worker; stopping it")
                    work_task.cancel()
                    return
                if time.monotonic() - last_beat >= HEARTBEAT_SECONDS:
                    last_beat = time.monotonic()
                    await status_store.set_async(job_id, {"updated_at": now_iso()})  # merged: touches nothing else
            except Exception as err:  # a failed poll or heartbeat must not kill the job
                logger.warning(f"Cancel check / heartbeat for job {job_id} failed: {err}")

    work_task = asyncio.create_task(work(_progress))
    watcher = asyncio.create_task(_watch_for_cancel())
    try:
        extra = await work_task
        if await _is_cancelled(job_id, status_store):  # cancelled after the last progress call
            final: dict[str, Any] = {"status": "cancelled", "detail": "Cancelled"}
        else:
            final = {"status": "completed", "detail": "Completed", **extra}
    except asyncio.CancelledError:
        work_task.cancel()  # when this job task itself was cancelled locally
        final = {"status": "cancelled", "detail": "Cancelled"}
    except Exception as err:
        logger.exception(f"{base_fields.get('task_type', 'task')} job {job_id} failed: {err}")
        final = {"status": "failed", "detail": "Failed", "error": error_message(err)}
    finally:
        watcher.cancel()
    await status_store.set_async(job_id, {**base_fields, **final, "end_time": now_iso(), "updated_at": now_iso()})


async def cancel_job(job_id: str, status_store: StatusStore) -> bool:
    """Cancel a job started with `run_tracked_job`. Returns True if it was running on this worker.

    The status is set to `cancelled` first (seen by the job's own worker within CANCEL_POLL_SECONDS);
    if the job runs on this worker it is also stopped immediately.
    """
    await status_store.set_async(job_id, {"status": "cancelled", "detail": "Cancelled", "updated_at": now_iso()})
    task = active_tasks.get(job_id)
    if task is not None and not task.done():
        task.cancel()
        return True
    return False


def parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def effective_job_status(
    job: dict[str, Any],
    now: datetime | None = None,
    stale_after: timedelta = STALE_JOB_AFTER,
) -> tuple[str, str | None]:
    """(status, error) to report: an active job with no update for `stale_after` is 'failed'.

    A restart kills running background tasks and leaves their status active forever; this reports
    them as interrupted. (No startup sweep: with several workers it would fail live jobs elsewhere.)
    A job that is still running is never stale: it refreshes `updated_at` every HEARTBEAT_SECONDS.
    """
    status = str(job.get("status") or "started")
    error = job.get("error")
    if status in ACTIVE_JOB_STATUSES:
        updated = parse_time(job.get("updated_at")) or parse_time(job.get("created_at"))
        if updated and (now or datetime.now(UTC)) - updated > stale_after:
            minutes = int(stale_after.total_seconds() // 60)
            return "failed", f"This job was interrupted (the server restarted) and made no progress for over {minutes} minutes. Please start it again."
    return status, error


def detail_text(value: Any) -> str | None:
    """A status `detail` as text (the SQL store may return it JSON-decoded)."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value)
