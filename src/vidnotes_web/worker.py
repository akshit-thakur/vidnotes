"""The single serial worker.

It runs in a background thread: claims the oldest unclaimed job, runs it stage by stage, retries
transient failures, and on start resumes jobs a previous run left claimed. `stop()` abandons the
running stage without touching the job (it resumes next start); `cancel()` fails it.
"""

from __future__ import annotations

import gc
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from vidnotes_web.errors import Cancelled, classify
from vidnotes_web.models import EventType, Job, JobStage
from vidnotes_web.paths import DataPaths
from vidnotes_web.settings import Settings
from vidnotes_web.stages import RUNNERS, Engines, ModelSlot, StageContext, StageResult, StageRunner
from vidnotes_web.store import Store
from vidnotes_web.tools import CancelToken

log = logging.getLogger("vidnotes.worker")


@dataclass
class CurrentStage:
    job_id: int
    stage: JobStage
    since: datetime


class ProgressThrottle:
    """Emits when the message changes, or the fraction moves 2 points, or it moves at all after 2 s."""

    def __init__(self) -> None:
        self.last_time = 0.0
        self.last_fraction = -1.0
        self.last_message: str | None = None

    def should_emit(self, fraction: float | None, message: str | None, now: float) -> bool:
        changed = message != self.last_message
        delta = abs(fraction - self.last_fraction) if fraction is not None else 0.0
        if not (changed or delta >= 0.02 or (delta > 0 and now - self.last_time >= 2)):
            return False
        self.last_time = now
        if fraction is not None:
            self.last_fraction = fraction
        self.last_message = message
        return True


class Worker:
    def __init__(
        self,
        store: Store,
        engines: Engines,
        paths: DataPaths,
        settings: Callable[[], Settings],
        *,
        slot: ModelSlot | None = None,
        worker_id: str | None = None,
        runner_override: Callable[[JobStage], StageRunner | None] | None = None,
    ) -> None:
        self.store, self.engines, self.paths, self.settings = store, engines, paths, settings
        self.slot = slot or ModelSlot()
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}"
        self.runner_override = runner_override
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._token: CancelToken | None = None
        self._cancel_requested: set[int] = set()
        self.current: CurrentStage | None = None
        self.error_backoff_s = 5.0  # pause after an unexpected loop error

    # --- lifecycle --------------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        try:
            for job in self.store.reclaim_abandoned():
                self.store.append_event(
                    job.id,
                    job.stage,
                    EventType.PROGRESS,
                    message="worker restarted; resuming from last completed stage",
                )
        except Exception:
            log.exception("reclaiming abandoned jobs failed")
        self._thread = threading.Thread(target=self._loop, name="vidnotes-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Abandons the running stage; the job keeps its stage and claim and resumes on the next start."""
        self._stop.set()
        with self._lock:
            if self._token:
                self._token.cancel()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)
            if self._thread.is_alive():
                # Still inside a stage that can't be interrupted (a model load, say). Keep the handle so
                # `running` stays true and `start()` can't launch a second worker beside it.
                log.warning("worker did not stop within %ss; its job resumes on the next start", timeout)
                return
        self._thread = None

    def poke(self) -> None:
        self._wake.set()

    def cancel(self, job_id: int) -> None:
        """Running job: stop its stage and fail it with "Cancelled by user". Queued job: fail it now."""
        with self._lock:
            if self.current and self.current.job_id == job_id:
                self._cancel_requested.add(job_id)
                if self._token:
                    self._token.cancel()
                return
            # Not running here: fail it, still under the lock so no claim slips in.
            self.store.fail_if_unclaimed(job_id, "Cancelled by user")

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # --- loop ---------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                # Claim and publish under one lock, so a cancel can't fall between them.
                with self._lock:
                    job = self.store.claim_next(self.worker_id)
                    if job is not None:
                        self.current = CurrentStage(job.id, job.stage, utcnow())
                if job is not None:
                    self._process(job)
                    continue
                self._wake.wait(self.settings().worker.poll_interval_s)
                self._wake.clear()
            except Exception:
                # Never let the worker thread die: log, back off, keep going.
                log.exception("worker loop error")
                self._stop.wait(self.error_backoff_s)

    def _process(self, job: Job) -> None:
        # Visible to cancel() from the moment of the claim, not only once a stage starts.
        with self._lock:
            self.current = CurrentStage(job.id, job.stage, utcnow())
        try:
            if job.stage == JobStage.QUEUED:
                self.store.advance(job.id, JobStage.INGEST)
                job.stage = JobStage.INGEST
            while not job.stage.is_terminal:
                stage = job.stage
                runner = (self.runner_override(stage) if self.runner_override else None) or RUNNERS.get(stage)
                if runner is None:
                    self.store.fail_stage(job.id, stage, f"no runner for stage {stage}")
                    break
                start = self.store.append_event(job.id, stage, EventType.START)
                with self._lock:
                    self.current = CurrentStage(job.id, stage, start.created_at)
                outcome = self._run_with_retry(job, stage, runner)
                if outcome == "abandoned":
                    return
                if isinstance(outcome, str):
                    self.store.fail_stage(job.id, stage, outcome)
                    log.warning("job %s failed at %s: %s", job.id, stage, outcome)
                    job.stage = JobStage.FAILED
                    continue
                self.store.complete_stage(job.id, stage, outcome.next, outcome.details)
                job = self.store.job(job.id) or job  # later stages see what earlier ones wrote
                job.stage = outcome.next
        except Exception as exc:
            log.exception("processing job %s failed", job.id)
            if not self._stop.is_set() and not job.stage.is_terminal:
                try:
                    self.store.fail_stage(job.id, job.stage, f"internal error: {exc}")
                except Exception:
                    log.exception("could not record failure")
        finally:
            with self._lock:
                if self.current and self.current.job_id == job.id:
                    self.current = None
                self._cancel_requested.discard(job.id)
                self._token = None

    def _run_with_retry(self, job: Job, stage: JobStage, runner: StageRunner) -> StageResult | str:
        settings = self.settings()
        attempts = max(1, settings.worker.transient_retry_attempts)
        for attempt in range(1, attempts + 1):
            if self._stop.is_set():
                return "abandoned"
            token = CancelToken()
            with self._lock:
                self._token = token
                if job.id in self._cancel_requested:
                    return "Cancelled by user"
            ctx = StageContext(
                self.store, self.engines, self.paths, settings, self.slot, token, self._progress(job.id, stage)
            )
            try:
                return runner(job, ctx)
            except Cancelled:
                if self._stop.is_set():
                    return "abandoned"
                return "Cancelled by user" if job.id in self._cancel_requested else "Cancelled"
            except Exception as exc:
                if self._stop.is_set():
                    return "abandoned"
                if job.id in self._cancel_requested:
                    return "Cancelled by user"
                err = classify(exc)
                # Keep only the message: the traceback holds the stage's locals, the model among them.
                message, transient = str(err), err.transient
                err = None
            if not transient or attempt == attempts:
                return message
            _release_memory()  # so the retry doesn't load a second model beside the first
            wait = settings.worker.transient_retry_wait_s
            log.warning("job %s %s transient failure (attempt %s): %s", job.id, stage, attempt, message)
            self.store.append_event(
                job.id,
                stage,
                EventType.PROGRESS,
                message=f"Retrying in {int(wait)}s (attempt {attempt + 1} of {attempts}): {message}",
            )
            if token.wait(wait):
                if self._stop.is_set():
                    return "abandoned"
                return "Cancelled by user"
        return "retries exhausted"

    def _progress(self, job_id: int, stage: JobStage) -> Callable[[float | None, str | None], None]:
        throttle = ProgressThrottle()

        def report(fraction: float | None, message: str | None) -> None:
            if not throttle.should_emit(fraction, message, time.monotonic()):
                return
            pct = None if fraction is None else max(0.0, min(100.0, fraction * 100))
            try:
                self.store.append_event(job_id, stage, EventType.PROGRESS, pct, message)
            except Exception:
                log.exception("progress event failed")

        return report


def _release_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:
        from vidnotes_web.llm import free_accelerator_memory

        free_accelerator_memory()


def utcnow() -> datetime:
    return datetime.now(UTC)
