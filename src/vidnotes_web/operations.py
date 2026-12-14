"""User actions on jobs, notes and uploads."""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path, PureWindowsPath

from vidnotes_web.models import WHISPER_MODELS, AlignedSegment, JobStage, NewJob, SourceKind, retry_stage
from vidnotes_web.paths import AUDIO, NOTE, SOURCE_PREFIX, SUMMARY, DataPaths, note_file, write_atomic
from vidnotes_web.settings import Settings
from vidnotes_web.store import Store
from vidnotes_web.text import validate_source_url

log = logging.getLogger("vidnotes.operations")

UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_SPACE_MARGIN = 1024**3  # left free beyond the upload, for the audio and the notes
PENDING_DELETES = "pending-deletes.json"
UPLOAD_TTL = timedelta(hours=24)


class OperationError(Exception):
    """A refused action. `status` is the HTTP status the API returns."""

    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


class Operations:
    def __init__(
        self, store: Store, paths: DataPaths, model_problem: Callable[[str], str | None] = lambda _: None
    ) -> None:
        self.store, self.paths = store, paths
        self.model_problem = model_problem  # why a summary model can't be used, or None
        self.unlink: Callable[[Path], None] = lambda p: p.unlink(missing_ok=True)

    # --- create -----------------------------------------------------------------

    def create_url_job(self, url: str, title: str | None, whisper_model: str, settings: Settings) -> int:
        clean = validate_source_url(url)
        if clean is None:
            raise OperationError("Enter an http:// or https:// link (2048 characters at most).", 422)
        self._check_model(whisper_model)
        t = (title or "").strip()
        return self.store.enqueue(
            NewJob(title=t or clean, source_kind=SourceKind.URL, source_url=clean, whisper_model=whisper_model,
                   summarize_model=settings.llm.model_id)
        )  # fmt: skip

    def create_file_job(self, path: str, title: str | None, whisper_model: str, move: bool, settings: Settings) -> int:
        """A file already on this computer (used by tests and the upload flow)."""
        p = Path(path)
        if not p.is_file() or p.stat().st_size == 0:
            raise OperationError(f"Can't read {p.name}", 422)
        self._check_model(whisper_model)
        t = (title or "").strip()
        return self.store.enqueue(
            NewJob(title=t or p.name, source_kind=SourceKind.UPLOAD, source_filename=p.name[:512], import_path=str(p),
                   import_move=move, source_size_bytes=p.stat().st_size, whisper_model=whisper_model,
                   summarize_model=settings.llm.model_id)
        )  # fmt: skip

    @staticmethod
    def _check_model(model: str) -> None:
        if model not in WHISPER_MODELS:
            raise OperationError(f"Unknown Whisper model {model!r}.", 422)

    # --- uploads (chunked, sequential, resumable) -------------------------------

    def upload_init(self, filename: str, total_size: int, title: str | None, whisper_model: str) -> dict:
        name = os.path.basename(filename.replace("\\", "/")).strip()[:512]
        if not name or total_size <= 0:
            raise OperationError("Choose a non-empty file.", 422)
        self._check_model(whisper_model)
        self.paths.uploads.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.paths.uploads).free < total_size + UPLOAD_SPACE_MARGIN:
            raise OperationError("Not enough free disk space for this file.", 507)
        session = secrets.token_hex(16)
        folder = self.paths.uploads / session
        storage = folder / "upload.partial"
        # The row comes first: cleanup never removes a folder an unfinished session points at.
        self.store.create_upload(session, name, total_size, str(storage), (title or "").strip() or None, whisper_model)
        folder.mkdir(parents=True, exist_ok=True)
        storage.touch()
        return {"session_id": session, "chunk_size": UPLOAD_CHUNK_BYTES, "received_bytes": 0}

    def upload_status(self, session_id: str) -> dict:
        s = self.store.upload(session_id)
        if s is None:
            raise OperationError("Unknown upload.", 404)
        return {"received_bytes": s.received_bytes, "total_size": s.total_size, "completed": s.completed_at is not None,
                "job_id": s.job_id}  # fmt: skip

    def upload_chunk(self, session_id: str, offset: int, data: bytes) -> dict:
        s = self.store.upload(session_id)
        if s is None:
            raise OperationError("Unknown upload.", 404)
        if s.completed_at is not None:
            raise OperationError("This upload is already complete.")
        if not data:
            raise OperationError("Empty chunk.", 400)
        if len(data) > UPLOAD_CHUNK_BYTES:
            raise OperationError(f"Chunks are at most {UPLOAD_CHUNK_BYTES} bytes.", 413)
        if offset != s.received_bytes:
            raise OperationError(f"Out-of-order chunk: expected offset {s.received_bytes}, got {offset}.")
        end = offset + len(data)
        if end > s.total_size:
            raise OperationError("Chunk goes past the end of the file.", 400)
        # The bytes reach the disk before the counter moves, so a crash never leaves a counted hole.
        # A chunk sent twice writes the same bytes to the same place; only one claim succeeds.
        with open(s.storage_path, "r+b") as f:
            f.seek(offset)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if not self.store.claim_upload_offset(session_id, offset, end):
            raise OperationError(f"Offset {offset} was already received.")
        return {"received_bytes": end, "total_size": s.total_size}

    def upload_complete(self, session_id: str, settings: Settings) -> int:
        s = self.store.upload(session_id)
        if s is None:
            raise OperationError("Unknown upload.", 404)
        if s.completed_at is not None and s.job_id:
            return s.job_id
        if s.completed_at is not None:
            raise OperationError("This upload's job was deleted. Upload the file again.", 410)
        if s.received_bytes != s.total_size:
            raise OperationError(f"Incomplete upload: {s.received_bytes} of {s.total_size} bytes.", 400)
        try:
            on_disk = os.path.getsize(s.storage_path)
        except OSError:
            on_disk = -1
        if on_disk != s.total_size:
            raise OperationError(
                f"The uploaded file is {on_disk} bytes on disk, not {s.total_size}. Upload it again.", 400
            )
        job_id = self.store.complete_upload(
            session_id,
            NewJob(title=s.title or s.filename, source_kind=SourceKind.UPLOAD, source_filename=s.filename,
                   import_path=s.storage_path, import_move=True, source_size_bytes=s.total_size,
                   whisper_model=s.whisper_model, summarize_model=settings.llm.model_id),
        )  # fmt: skip
        if job_id is None:
            raise OperationError("This upload's job was deleted. Upload the file again.", 410)
        return job_id

    def cleanup_uploads(self, now: datetime | None = None) -> int:
        """Deletes unfinished uploads idle for 24 hours, finished sessions older than that whose file
        is no longer waiting for ingest, and empty upload folders."""
        cutoff = (now or datetime.now(UTC)) - UPLOAD_TTL
        removed = 0
        for s in self.store.expired_uploads(cutoff):
            shutil.rmtree(Path(s.storage_path).parent, ignore_errors=True)
            self.store.delete_upload(s.id)
            removed += 1
        for s in self.store.finished_uploads(cutoff):
            job = self.store.job(s.job_id) if s.job_id else None
            if job is not None and Path(s.storage_path).exists():
                continue  # its job hasn't ingested (moved) the file yet
            shutil.rmtree(Path(s.storage_path).parent, ignore_errors=True)
            self.store.delete_upload(s.id)
            removed += 1
        if self.paths.uploads.is_dir():
            live = {Path(s.storage_path).parent.name for s in self.store.open_uploads()}
            for folder in self.paths.uploads.iterdir():
                try:
                    if folder.is_dir() and folder.name not in live and not any(folder.iterdir()):
                        folder.rmdir()
                except OSError:
                    continue
        return removed

    # --- approve, rerun, retry ----------------------------------------------------

    def approve(self, job_id: int, keep_audio: bool) -> None:
        job = self._job(job_id)
        if job.stage != JobStage.DONE:
            raise OperationError(f"The job isn't finished (stage: {job.stage}).")
        if keep_audio or job.audio_discarded_at is not None:
            self.store.approve(job_id, discarded_audio=False)
            return
        self.store.approve(job_id, discarded_audio=True)  # the database first, then the files
        for p in self._media(job_id):
            self._delete_file(p)

    def rerun(
        self,
        job_id: int,
        from_stage: JobStage,
        settings: Settings,
        whisper_model: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        job = self._job(job_id)
        if not job.stage.is_terminal:
            raise OperationError(f"The job is still processing (stage: {job.stage}). Wait for it to finish.")
        if from_stage == JobStage.TRANSCRIBE:
            if job.audio_discarded_at is not None:
                raise OperationError("The audio was discarded, so it can't be transcribed again.")
            if self.audio_path(job_id) is None:
                raise OperationError("There's no audio to transcribe. Retry the job instead.")
            model = whisper_model or job.whisper_model
            self._check_model(model)
            self._reset(job_id, JobStage.TRANSCRIBE, model, None, self._summary_model(settings))
        elif from_stage == JobStage.SUMMARIZE:
            run = self.store.run(job_id, job.whisper_model)
            if run is None or run.aligned_segments is None:
                raise OperationError("There's no transcript to summarize yet. Retry the job instead.")
            version = prompt_version if prompt_version in ("summarize_v1", "chapter_v1") else "summarize_v1"
            # Allowed after the audio is discarded.
            self._reset(job_id, JobStage.SUMMARIZE, None, version, self._summary_model(settings))
        else:
            raise OperationError("Re-run starts from transcribe or summarize.", 422)

    def retry(self, job_id: int, settings: Settings) -> None:
        job = self._job(job_id)
        if job.stage != JobStage.FAILED:
            raise OperationError(f"The job hasn't failed (stage: {job.stage}).")
        restart = retry_stage(job.error_stage)
        if job.audio_discarded_at is not None and restart in (
            JobStage.INGEST,
            JobStage.EXTRACT,
            JobStage.TRANSCRIBE,
            JobStage.DIARIZE,
        ):
            raise OperationError("The audio was discarded. Re-summarize instead.")
        stale = restart in (JobStage.SUMMARIZE, JobStage.PERSIST)
        cleanup = (lambda: self._remove_summary_files(job_id)) if stale else (lambda: None)
        model = self._summary_model(settings)
        if not self.store.reset_for_retry(job_id, restart, model, cleanup=cleanup):
            raise OperationError("The job changed while you were looking. Reload and try again.")

    # --- delete ---------------------------------------------------------------------

    def delete_job(self, job_id: int) -> None:
        job = self._job(job_id)
        if job.is_running:
            raise OperationError("The job is being processed. Cancel it or wait for it to finish.")
        note = self.store.note_for_job(job_id)
        # The row goes first: a worker that claimed the job since the check keeps it, files and all.
        if not self.store.delete_job(job_id):
            raise OperationError("The job is being processed. Cancel it or wait for it to finish.")
        if note:
            self._delete_file(note_file(self.paths, note.file_path))
        shutil.rmtree(self.paths.job_dir(job_id), ignore_errors=True)
        if self.paths.job_dir(job_id).exists():
            self._remember(self.paths.job_dir(job_id))
        self._remove_pending_upload(job)

    def _remove_pending_upload(self, job) -> None:
        """An upload job deleted before ingest still owns `Uploads/<session>/upload.partial`."""
        if not job.import_path or not job.import_move:
            return
        folder = Path(job.import_path).parent
        try:
            inside = folder.resolve().parent == self.paths.uploads.resolve()
        except OSError:
            return
        if inside:
            shutil.rmtree(folder, ignore_errors=True)

    def delete_note(self, note_uuid: str) -> int:
        note = self.store.note(note_uuid)
        if note is None:
            raise OperationError("Note not found.", 404)
        self.store.delete_note(note.id)
        self._delete_file(note_file(self.paths, note.file_path))
        self._remove_summary_files(note.job_id)
        return note.job_id

    # --- deletes that have to wait ------------------------------------------------

    def _media(self, job_id: int) -> list[Path]:
        d = self.paths.job_dir(job_id)
        if not d.is_dir():
            return []
        return [p for p in d.iterdir() if p.name.startswith(SOURCE_PREFIX) or p.name == AUDIO]

    def _delete_file(self, path: Path) -> None:
        try:
            self.unlink(path)
        except OSError as exc:
            log.warning("could not delete %s yet: %s", path, exc)
            self._remember(path)

    def _pending(self) -> list[str]:
        try:
            return json.loads((self.paths.root / PENDING_DELETES).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _save_pending(self, names: list[str]) -> None:
        write_atomic(self.paths.root / PENDING_DELETES, json.dumps(sorted(set(names))))

    def _remember(self, path: Path) -> None:
        self._save_pending([*self._pending(), path.relative_to(self.paths.root).as_posix()])

    def retry_deletes(self) -> None:
        """Finishes deletes that failed earlier: remembered files, and the audio of jobs discarded."""
        left = []
        in_use = {PureWindowsPath(p).name for p in self.store.note_paths()}
        for name in self._pending():
            path = self.paths.root / name
            if not path.resolve().is_relative_to(self.paths.root.resolve()):
                continue
            if path.parent == self.paths.notes and path.name in in_use:
                continue  # a newer note has taken the name
            try:
                shutil.rmtree(path) if path.is_dir() else self.unlink(path)
            except OSError:
                left.append(name)
        if (self.paths.root / PENDING_DELETES).exists():
            self._save_pending(left)
        for job_id in self.store.discarded_job_ids():
            for p in self._media(job_id):
                try:
                    self.unlink(p)
                except OSError:
                    continue

    # --- reads --------------------------------------------------------------------------

    def transcript(self, job_id: int) -> list[AlignedSegment]:
        job = self.store.job(job_id)
        if job is None:
            return []
        run = self.store.run(job_id, job.whisper_model)
        if run is None or run.aligned_segments is None:
            run = self.store.latest_run(job_id)
        return (run.aligned_segments or []) if run else []

    def audio_path(self, job_id: int) -> Path | None:
        p = self.paths.job_dir(job_id) / AUDIO
        return p if p.is_file() else None

    # --- helpers --------------------------------------------------------------------

    def _job(self, job_id: int):
        job = self.store.job(job_id)
        if job is None:
            raise OperationError("Job not found.", 404)
        return job

    def _summary_model(self, settings: Settings) -> str:
        """The summary model chosen in Settings now, which must be usable."""
        problem = self.model_problem(settings.llm.model_id)
        if problem:
            raise OperationError(problem)
        return settings.llm.model_id

    def _reset(
        self, job_id: int, stage: JobStage, whisper_model: str | None, version: str | None, summary_model: str
    ) -> None:
        changed, note_path = self.store.reset_for_rerun(
            job_id, stage, whisper_model, version, summary_model, cleanup=lambda: self._remove_summary_files(job_id)
        )
        if not changed:
            raise OperationError("The job is still processing. Wait for it to finish.")
        if note_path:
            self._delete_file(note_file(self.paths, note_path))

    def _remove_summary_files(self, job_id: int) -> None:
        d = self.paths.job_dir(job_id)
        for name in (SUMMARY, NOTE):
            (d / name).unlink(missing_ok=True)
