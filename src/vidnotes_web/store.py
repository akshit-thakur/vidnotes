"""The store: SQLite through the standard library."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid as uuidlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from vidnotes_web.models import (
    ActionItem,
    AlignedSegment,
    EventType,
    Job,
    JobEvent,
    JobStage,
    JobSummary,
    KeyPoint,
    LLMCall,
    NewJob,
    NewNote,
    Note,
    NoteSummary,
    QueueCounts,
    SearchHit,
    SourceKind,
    SpeakerSegment,
    TranscriptionRun,
    TranscriptMatch,
    TranscriptSegment,
    UploadSession,
    WhisperOutput,
    template_version,
)
from vidnotes_web.schema import MIGRATIONS
from vidnotes_web.settings import Settings
from vidnotes_web.text import fts_query, like_pattern


class NewerDatabaseError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("This library was written by a newer version of VidNotes. Update it to open the library.")


def stamp(now: datetime) -> str:
    now = now.astimezone(UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def parse(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Store:
    """Thread-safe: one connection guarded by a lock, used by request threads and the worker."""

    def __init__(self, path: str, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._now = now
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- plumbing -----------------------------------------------------------

    def _migrate(self) -> None:
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (identifier TEXT PRIMARY KEY)")
            applied = {r[0] for r in self._conn.execute("SELECT identifier FROM schema_migrations")}
            known = {name for name, _ in MIGRATIONS}
            if applied - known:
                raise NewerDatabaseError()
            for name, sql in MIGRATIONS:
                if name in applied:
                    continue
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    for statement in _split_sql(sql):
                        self._conn.execute(statement)
                    self._conn.execute("INSERT INTO schema_migrations (identifier) VALUES (?)", (name,))
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _one(self, sql: str, args: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, args).fetchone()

    def _all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def stamp(self) -> str:
        return stamp(self._now())

    # --- row mapping ------------------------------------------------------------

    @staticmethod
    def _job(r: sqlite3.Row) -> Job:
        return Job(
            id=r["id"],
            title=r["title"],
            source_kind=SourceKind(r["source_kind"]),
            source_url=r["source_url"],
            source_filename=r["source_filename"],
            import_path=r["import_path"],
            import_move=bool(r["import_move"]),
            source_size_bytes=r["source_size_bytes"],
            duration_seconds=r["duration_seconds"],
            stage=JobStage(r["stage"]),
            whisper_model=r["whisper_model"],
            summarize_model=r["summarize_model"],
            summarize_prompt_version=r["summarize_prompt_version"],
            claimed_at=parse(r["claimed_at"]),
            claimed_by=r["claimed_by"],
            note_id=r["note_id"],
            note_path=r["note_path"],
            approved_at=parse(r["approved_at"]),
            audio_discarded_at=parse(r["audio_discarded_at"]),
            error_message=r["error_message"],
            error_stage=JobStage(r["error_stage"]) if r["error_stage"] else None,
            retry_count=r["retry_count"],
            created_at=parse(r["created_at"]),
            updated_at=parse(r["updated_at"]),
            completed_at=parse(r["completed_at"]),
        )

    @staticmethod
    def _event(r: sqlite3.Row) -> JobEvent:
        return JobEvent(
            id=r["id"],
            job_id=r["job_id"],
            stage=JobStage(r["stage"]),
            type=EventType(r["event_type"]),
            progress_pct=r["progress_pct"],
            message=r["message"],
            details=json.loads(r["details"]) if r["details"] else None,
            created_at=parse(r["created_at"]),
        )

    @staticmethod
    def _run(r: sqlite3.Row) -> TranscriptionRun:
        def load(col: str, model: Any) -> Any:
            return [model.model_validate(x) for x in json.loads(r[col])] if r[col] is not None else None

        return TranscriptionRun(
            id=r["id"],
            job_id=r["job_id"],
            whisper_model=r["whisper_model"],
            language=r["language"],
            duration_seconds=r["duration_seconds"],
            segments=load("segments", TranscriptSegment) or [],
            speaker_segments=load("speaker_segments", SpeakerSegment),
            speaker_count=r["speaker_count"],
            aligned_segments=load("aligned_segments", AlignedSegment),
            transcribed_at=parse(r["transcribed_at"]),
            diarized_at=parse(r["diarized_at"]),
        )

    @staticmethod
    def _note(r: sqlite3.Row) -> Note:
        return Note(
            id=r["id"],
            uuid=r["note_uuid"],
            job_id=r["job_id"],
            transcription_run_id=r["transcription_run_id"],
            template_version=r["template_version"],
            prompt_version=r["prompt_version"],
            summarize_model=r["summarize_model"],
            title=r["title"],
            body_md=r["body_md"],
            tldr=r["tldr"],
            key_points=[KeyPoint.model_validate(x) for x in json.loads(r["key_points"] or "[]")],
            action_items=[ActionItem.model_validate(x) for x in json.loads(r["action_items"] or "[]")],
            speakers=json.loads(r["speakers"] or "{}"),
            file_path=r["file_path"],
            created_at=parse(r["created_at"]),
        )

    @staticmethod
    def _note_summary(r: sqlite3.Row) -> NoteSummary:
        return NoteSummary(
            uuid=r["note_uuid"], job_id=r["job_id"], title=r["title"], tldr=r["tldr"], created_at=parse(r["created_at"])
        )

    def _insert_event(
        self,
        c: sqlite3.Connection,
        job_id: int,
        stage: JobStage,
        type_: EventType,
        pct: float | None = None,
        message: str | None = None,
        details: Any = None,
    ) -> JobEvent:
        cur = c.execute(
            "INSERT INTO job_events (job_id, stage, event_type, progress_pct, message, details, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                str(stage),
                str(type_),
                pct,
                message,
                _dumps(details) if details is not None else None,
                self.stamp(),
            ),
        )
        return self._event(c.execute("SELECT * FROM job_events WHERE id = ?", (cur.lastrowid,)).fetchone())

    # --- jobs -----------------------------------------------------------------

    def enqueue(self, j: NewJob) -> int:
        with self._tx() as c:
            return self._insert_job(c, j)

    def _insert_job(self, c: sqlite3.Connection, j: NewJob) -> int:
        now = self.stamp()
        cur = c.execute(
            "INSERT INTO jobs (title, source_kind, source_url, source_filename, import_path, import_move,"
            " source_size_bytes, stage, whisper_model, summarize_model, summarize_prompt_version, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'ingest', ?, ?, ?, ?, ?)",
            (
                j.title,
                str(j.source_kind),
                j.source_url,
                j.source_filename,
                j.import_path,
                int(j.import_move),
                j.source_size_bytes,
                j.whisper_model,
                j.summarize_model,
                j.prompt_version,
                now,
                now,
            ),
        )
        return int(cur.lastrowid)

    def job(self, job_id: int) -> Job | None:
        r = self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._job(r) if r else None

    def jobs(self, filter_: str = "all", limit: int = 100) -> list[JobSummary]:
        clause = {
            "active": "WHERE j.stage NOT IN ('done','failed')",
            "done": "WHERE j.stage = 'done'",
            "failed": "WHERE j.stage = 'failed'",
        }.get(filter_, "")
        rows = self._all(
            "SELECT j.id, j.title, j.stage, j.source_kind, j.created_at, j.completed_at, j.error_message, j.claimed_at,"
            f" n.note_uuid FROM jobs j LEFT JOIN notes n ON n.job_id = j.id {clause}"
            " ORDER BY j.created_at DESC, j.id DESC LIMIT ?",
            (limit,),
        )
        return [
            JobSummary(
                id=r["id"],
                title=r["title"],
                stage=JobStage(r["stage"]),
                source_kind=SourceKind(r["source_kind"]),
                created_at=parse(r["created_at"]),
                completed_at=parse(r["completed_at"]),
                note_uuid=r["note_uuid"],
                error_message=r["error_message"],
                is_claimed=r["claimed_at"] is not None,
            )
            for r in rows
        ]

    def queue_counts(self) -> QueueCounts:
        r = self._one(
            "SELECT COALESCE(SUM(stage NOT IN ('done','failed')),0), COALESCE(SUM(stage='done'),0),"
            " COALESCE(SUM(stage='failed'),0) FROM jobs"
        )
        return QueueCounts(active=r[0], done=r[1], failed=r[2])

    def claim_next(self, worker_id: str) -> Job | None:
        """Claims the oldest unclaimed non-terminal job (FIFO by creation time)."""
        with self._tx() as c:
            r = c.execute(
                "SELECT id FROM jobs WHERE stage NOT IN ('done','failed') AND claimed_at IS NULL"
                " ORDER BY created_at ASC, id ASC LIMIT 1"
            ).fetchone()
            if r is None:
                return None
            c.execute("UPDATE jobs SET claimed_at = ?, claimed_by = ? WHERE id = ?", (self.stamp(), worker_id, r[0]))
            return self._job(c.execute("SELECT * FROM jobs WHERE id = ?", (r[0],)).fetchone())

    def reclaim_abandoned(self) -> list[Job]:
        with self._tx() as c:
            rows = c.execute(
                "SELECT * FROM jobs WHERE claimed_at IS NOT NULL AND stage NOT IN ('done','failed')"
            ).fetchall()
            c.execute(
                "UPDATE jobs SET claimed_at = NULL, claimed_by = NULL"
                " WHERE claimed_at IS NOT NULL AND stage NOT IN ('done','failed')"
            )
            # A terminal job never keeps a claim; clear any a crash left behind.
            c.execute(
                "UPDATE jobs SET claimed_at = NULL, claimed_by = NULL,"
                " completed_at = CASE WHEN stage = 'done' THEN COALESCE(completed_at, ?) ELSE completed_at END"
                " WHERE claimed_at IS NOT NULL AND stage IN ('done','failed')",
                (self.stamp(),),
            )
        return [self._job(r) for r in rows]

    def advance(self, job_id: int, stage: JobStage) -> None:
        with self._tx() as c:
            c.execute("UPDATE jobs SET stage = ? WHERE id = ?", (str(stage), job_id))

    def complete_stage(self, job_id: int, stage: JobStage, next_stage: JobStage, details: Any) -> JobEvent:
        """Records the stage as complete and advances the job; reaching `done` also releases the claim."""
        with self._tx() as c:
            event = self._insert_event(c, job_id, stage, EventType.COMPLETE, details=details)
            if next_stage == JobStage.DONE:
                c.execute(
                    "UPDATE jobs SET stage = 'done', completed_at = ?, claimed_at = NULL, claimed_by = NULL"
                    " WHERE id = ?",
                    (self.stamp(), job_id),
                )
            else:
                c.execute("UPDATE jobs SET stage = ? WHERE id = ?", (str(next_stage), job_id))
            return event

    def fail_stage(self, job_id: int, stage: JobStage, message: str) -> JobEvent:
        with self._tx() as c:
            event = self._insert_event(c, job_id, stage, EventType.ERROR, message=message)
            c.execute(
                "UPDATE jobs SET stage = 'failed', error_stage = ?, error_message = ?, retry_count = retry_count + 1,"
                " claimed_at = NULL, claimed_by = NULL WHERE id = ?",
                (str(stage), message, job_id),
            )
            return event

    def fail_if_unclaimed(self, job_id: int, message: str) -> JobEvent | None:
        """Fails a job the worker hasn't claimed yet; None if it was claimed or finished meanwhile."""
        with self._tx() as c:
            r = c.execute(
                "SELECT stage FROM jobs WHERE id = ? AND claimed_at IS NULL AND stage NOT IN ('done','failed')",
                (job_id,),
            ).fetchone()
            if r is None:
                return None
            stage = JobStage(r[0])
            event = self._insert_event(c, job_id, stage, EventType.ERROR, message=message)
            c.execute(
                "UPDATE jobs SET stage = 'failed', error_stage = ?, error_message = ?, retry_count = retry_count + 1"
                " WHERE id = ?",
                (str(stage), message, job_id),
            )
            return event

    def set_source(self, job_id: int, size: int, title: str | None) -> None:
        with self._tx() as c:
            if title is None:
                c.execute("UPDATE jobs SET source_size_bytes = ? WHERE id = ?", (size, job_id))
            else:
                c.execute("UPDATE jobs SET source_size_bytes = ?, title = ? WHERE id = ?", (size, title, job_id))

    def set_duration(self, job_id: int, seconds: float) -> None:
        with self._tx() as c:
            c.execute("UPDATE jobs SET duration_seconds = ? WHERE id = ?", (seconds, job_id))

    def approve(self, job_id: int, discarded_audio: bool) -> None:
        now = self.stamp()
        with self._tx() as c:
            if discarded_audio:
                c.execute("UPDATE jobs SET approved_at = ?, audio_discarded_at = ? WHERE id = ?", (now, now, job_id))
            else:
                c.execute("UPDATE jobs SET approved_at = COALESCE(approved_at, ?) WHERE id = ?", (now, job_id))

    _RESET = (
        "note_id = NULL, note_path = NULL, claimed_at = NULL, claimed_by = NULL, error_stage = NULL,"
        " error_message = NULL, completed_at = NULL"
    )

    def reset_for_rerun(
        self,
        job_id: int,
        stage: JobStage,
        whisper_model: str | None,
        prompt_version: str | None,
        summarize_model: str | None = None,
        cleanup: Callable[[], None] = lambda: None,
    ) -> tuple[bool, str | None]:
        """Resets a finished or failed job and drops its note, in one transaction. `cleanup` runs inside
        it, before the worker can claim the job. Returns (changed, the dropped note's stored path)."""
        with self._tx() as c:
            r = c.execute("SELECT stage FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if r is None or not JobStage(r[0]).is_terminal:
                return False, None
            note = c.execute("SELECT file_path FROM notes WHERE job_id = ?", (job_id,)).fetchone()
            c.execute("UPDATE jobs SET note_id = NULL, note_path = NULL WHERE id = ?", (job_id,))
            c.execute("DELETE FROM notes WHERE job_id = ?", (job_id,))
            if summarize_model:
                c.execute("UPDATE jobs SET summarize_model = ? WHERE id = ?", (summarize_model, job_id))
            if stage == JobStage.TRANSCRIBE:
                model = whisper_model or "medium"
                c.execute(
                    f"UPDATE jobs SET stage = 'transcribe', whisper_model = ?, {self._RESET} WHERE id = ?",
                    (model, job_id),
                )
                c.execute("DELETE FROM transcription_runs WHERE job_id = ? AND whisper_model = ?", (job_id, model))
                c.execute("DELETE FROM transcript_fts WHERE job_id = ?", (job_id,))
            else:
                c.execute(
                    f"UPDATE jobs SET stage = 'summarize', summarize_prompt_version = ?, {self._RESET} WHERE id = ?",
                    (prompt_version or "summarize_v1", job_id),
                )
            cleanup()
            return True, note[0] if note else None

    def reset_for_retry(
        self,
        job_id: int,
        stage: JobStage,
        summarize_model: str | None = None,
        cleanup: Callable[[], None] = lambda: None,
    ) -> bool:
        """Restarts a failed job. False when it is no longer failed."""
        with self._tx() as c:
            cur = c.execute(
                "UPDATE jobs SET stage = ?, claimed_at = NULL, claimed_by = NULL, error_stage = NULL,"
                " error_message = NULL, completed_at = NULL WHERE id = ? AND stage = 'failed'",
                (str(stage), job_id),
            )
            if cur.rowcount == 0:
                return False
            if summarize_model:
                c.execute("UPDATE jobs SET summarize_model = ? WHERE id = ?", (summarize_model, job_id))
            cleanup()
            return True

    def delete_job(self, job_id: int) -> bool:
        """Deletes the job unless a worker holds it. False when nothing was deleted."""
        with self._tx() as c:
            cur = c.execute(
                "DELETE FROM jobs WHERE id = ? AND (claimed_at IS NULL OR stage IN ('done','failed'))", (job_id,)
            )
            return cur.rowcount > 0

    # --- transcription runs ---------------------------------------------------

    def upsert_transcription(self, job_id: int, model: str, output: WhisperOutput) -> None:
        segments = _dumps([s.model_dump() for s in output.segments])
        with self._tx() as c:
            c.execute(
                "INSERT INTO transcription_runs (job_id, whisper_model, language, duration_seconds, segments, transcribed_at)"
                " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (job_id, whisper_model) DO UPDATE SET"
                " language = excluded.language, duration_seconds = excluded.duration_seconds,"
                " segments = excluded.segments, transcribed_at = excluded.transcribed_at,"
                " speaker_segments = NULL, speaker_count = NULL, aligned_segments = NULL, diarized_at = NULL",
                (job_id, model, output.language, output.duration_seconds, segments, self.stamp()),
            )

    def run(self, job_id: int, model: str) -> TranscriptionRun | None:
        r = self._one("SELECT * FROM transcription_runs WHERE job_id = ? AND whisper_model = ?", (job_id, model))
        return self._run(r) if r else None

    def latest_run(self, job_id: int) -> TranscriptionRun | None:
        r = self._one(
            "SELECT * FROM transcription_runs WHERE job_id = ? ORDER BY transcribed_at DESC, id DESC LIMIT 1", (job_id,)
        )
        return self._run(r) if r else None

    def set_speakers(self, job_id: int, model: str, segments: list[SpeakerSegment]) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE transcription_runs SET speaker_segments = ?, speaker_count = ?, diarized_at = ?,"
                " aligned_segments = NULL WHERE job_id = ? AND whisper_model = ?",
                (
                    _dumps([s.model_dump() for s in segments]),
                    len({s.speaker_id for s in segments}),
                    self.stamp(),
                    job_id,
                    model,
                ),
            )

    def set_aligned(self, job_id: int, model: str, segments: list[AlignedSegment]) -> None:
        """Stores the aligned transcript and rewrites the job's transcript search rows."""
        with self._tx() as c:
            c.execute(
                "UPDATE transcription_runs SET aligned_segments = ? WHERE job_id = ? AND whisper_model = ?",
                (_dumps([s.model_dump() for s in segments]), job_id, model),
            )
            c.execute("DELETE FROM transcript_fts WHERE job_id = ?", (job_id,))
            c.executemany(
                "INSERT INTO transcript_fts (job_id, segment_index, start_seconds, speaker_id, text) VALUES (?, ?, ?, ?, ?)",
                [(job_id, i, s.start, s.speaker_id, s.text) for i, s in enumerate(segments)],
            )

    # --- notes ------------------------------------------------------------------

    def insert_note(self, n: NewNote) -> Note:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO notes (note_uuid, job_id, transcription_run_id, template_version, prompt_version,"
                " summarize_model, title, body_md, tldr, key_points, action_items, speakers, file_path, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(uuidlib.uuid4()),
                    n.job_id,
                    n.transcription_run_id,
                    template_version(n.prompt_version),
                    n.prompt_version,
                    n.summarize_model,
                    n.title,
                    n.body_md,
                    n.tldr,
                    _dumps([k.model_dump() for k in n.key_points]),
                    _dumps([a.model_dump() for a in n.action_items]),
                    _dumps(n.speakers),
                    n.file_path,
                    self.stamp(),
                ),
            )
            c.execute("UPDATE jobs SET note_id = ?, note_path = ? WHERE id = ?", (cur.lastrowid, n.file_path, n.job_id))
            return self._note(c.execute("SELECT * FROM notes WHERE id = ?", (cur.lastrowid,)).fetchone())

    def note(self, note_uuid: str) -> Note | None:
        r = self._one("SELECT * FROM notes WHERE note_uuid = ?", (note_uuid.lower(),))
        return self._note(r) if r else None

    def note_for_job(self, job_id: int) -> Note | None:
        r = self._one("SELECT * FROM notes WHERE job_id = ?", (job_id,))
        return self._note(r) if r else None

    def recent_notes(self, limit: int = 25) -> list[NoteSummary]:
        rows = self._all(
            "SELECT note_uuid, job_id, title, tldr, created_at FROM notes ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [self._note_summary(r) for r in rows]

    def note_paths(self) -> list[str]:
        return [r[0] for r in self._all("SELECT file_path FROM notes")]

    def discarded_job_ids(self) -> list[int]:
        return [r[0] for r in self._all("SELECT id FROM jobs WHERE audio_discarded_at IS NOT NULL")]

    def delete_note(self, note_id: int) -> None:
        with self._tx() as c:
            c.execute("UPDATE jobs SET note_id = NULL, note_path = NULL WHERE note_id = ?", (note_id,))
            c.execute("DELETE FROM notes WHERE id = ?", (note_id,))

    # --- events and audit ---------------------------------------------------

    def append_event(
        self, job_id: int, stage: JobStage, type_: EventType, pct: float | None = None, message: str | None = None
    ) -> JobEvent:
        with self._tx() as c:
            return self._insert_event(c, job_id, stage, type_, pct, message)

    def events(self, job_id: int, after_id: int = 0) -> list[JobEvent]:
        rows = self._all("SELECT * FROM job_events WHERE job_id = ? AND id > ? ORDER BY id", (job_id, after_id))
        return [self._event(r) for r in rows]

    def events_since(self, after_id: int, limit: int = 500) -> list[JobEvent]:
        rows = self._all("SELECT * FROM job_events WHERE id > ? ORDER BY id LIMIT ?", (after_id, limit))
        return [self._event(r) for r in rows]

    def last_event_id(self) -> int:
        r = self._one("SELECT COALESCE(MAX(id), 0) FROM job_events")
        return int(r[0])

    def record_llm_call(self, call: LLMCall) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO llm_calls (purpose, job_id, model, prompt_tokens, completion_tokens, latency_ms, success,"
                " error, request, response, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    call.purpose,
                    call.job_id,
                    call.model,
                    call.prompt_tokens,
                    call.completion_tokens,
                    call.latency_ms,
                    int(call.success),
                    call.error,
                    _dumps(call.request) if call.request is not None else None,
                    _dumps(call.response) if call.response is not None else None,
                    self.stamp(),
                ),
            )

    def llm_calls(self, job_id: int) -> list[LLMCall]:
        rows = self._all("SELECT * FROM llm_calls WHERE job_id = ? ORDER BY id", (job_id,))
        return [
            LLMCall(
                purpose=r["purpose"],
                job_id=r["job_id"],
                model=r["model"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                latency_ms=r["latency_ms"],
                success=bool(r["success"]),
                error=r["error"],
                request=json.loads(r["request"]) if r["request"] else None,
                response=json.loads(r["response"]) if r["response"] else None,
            )
            for r in rows
        ]

    # --- settings and search --------------------------------------------------

    def load_settings(self) -> Settings:
        r = self._one("SELECT value FROM settings WHERE key = 'settings'")
        return Settings.load(r[0] if r else None)

    def save_settings(self, settings: Settings) -> None:
        with self._tx() as c:
            r = c.execute("SELECT value FROM settings WHERE key = 'settings'").fetchone()
            c.execute(
                "INSERT INTO settings (key, value) VALUES ('settings', ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (settings.stored_over(r[0] if r else None),),
            )

    def search(self, query: str, limit: int = 50) -> list[SearchHit]:
        """Note text and transcript lines, newest first, unranked."""
        q = query.strip()
        if not q:
            return []
        match = fts_query(q)
        with self._lock:
            ids: set[int] = set()
            if match:
                ids |= {
                    r[0] for r in self._conn.execute("SELECT rowid FROM notes_fts WHERE notes_fts MATCH ?", (match,))
                }
            ids |= {
                r[0]
                for r in self._conn.execute("SELECT id FROM notes WHERE title LIKE ? ESCAPE '\\'", (like_pattern(q),))
            }
            transcript: dict[int, TranscriptMatch] = {}
            if match:
                rows = self._conn.execute(
                    "SELECT n.id AS note_id, t.start_seconds AS start, snippet(transcript_fts, 4, '', '', '…', 16) AS snip,"
                    " CAST(t.segment_index AS INTEGER) AS idx FROM transcript_fts t JOIN notes n ON n.job_id = t.job_id"
                    " WHERE transcript_fts MATCH ? ORDER BY n.id, idx",
                    (match,),
                ).fetchall()
                for r in rows:
                    transcript.setdefault(r["note_id"], TranscriptMatch(float(r["start"] or 0), r["snip"] or ""))
            ids |= set(transcript)
            if not ids:
                return []
            marks = ",".join("?" * len(ids))
            rows = self._conn.execute(
                f"SELECT id, note_uuid, job_id, title, tldr, created_at FROM notes WHERE id IN ({marks})"
                " ORDER BY created_at DESC, id DESC LIMIT ?",
                (*ids, limit),
            ).fetchall()
        return [SearchHit(self._note_summary(r), transcript.get(r["id"])) for r in rows]

    # --- uploads ----------------------------------------------------------------

    @staticmethod
    def _upload(r: sqlite3.Row) -> UploadSession:
        return UploadSession(
            id=r["id"],
            filename=r["filename"],
            total_size=r["total_size"],
            received_bytes=r["received_bytes"],
            storage_path=r["storage_path"],
            title=r["title"],
            whisper_model=r["whisper_model"],
            created_at=parse(r["created_at"]),
            updated_at=parse(r["updated_at"]),
            completed_at=parse(r["completed_at"]),
            job_id=r["job_id"],
        )

    def create_upload(
        self, session_id: str, filename: str, total: int, path: str, title: str | None, model: str
    ) -> None:
        now = self.stamp()
        with self._tx() as c:
            c.execute(
                "INSERT INTO upload_sessions (id, filename, total_size, storage_path, title, whisper_model, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, filename, total, path, title, model, now, now),
            )

    def upload(self, session_id: str) -> UploadSession | None:
        r = self._one("SELECT * FROM upload_sessions WHERE id = ?", (session_id,))
        return self._upload(r) if r else None

    def claim_upload_offset(self, session_id: str, offset: int, new_received: int) -> bool:
        """Atomically moves `received_bytes` from `offset` to `new_received`; False if someone else did."""
        with self._tx() as c:
            cur = c.execute(
                "UPDATE upload_sessions SET received_bytes = ?, updated_at = ?"
                " WHERE id = ? AND received_bytes = ? AND completed_at IS NULL",
                (new_received, self.stamp(), session_id, offset),
            )
            return cur.rowcount == 1

    def complete_upload(self, session_id: str, job: NewJob) -> int | None:
        """Marks the session complete and enqueues its job, in one transaction. Only the first caller
        enqueues; a repeated or concurrent call gets the existing job id (None if that job was deleted)."""
        with self._tx() as c:
            r = c.execute("SELECT completed_at, job_id FROM upload_sessions WHERE id = ?", (session_id,)).fetchone()
            if r is None:
                return None
            if r["completed_at"] is not None:
                return r["job_id"]
            job_id = self._insert_job(c, job)
            c.execute(
                "UPDATE upload_sessions SET completed_at = ?, job_id = ? WHERE id = ? AND completed_at IS NULL",
                (self.stamp(), job_id, session_id),
            )
            return job_id

    def open_uploads(self) -> list[UploadSession]:
        return [self._upload(r) for r in self._all("SELECT * FROM upload_sessions WHERE completed_at IS NULL")]

    def finished_uploads(self, cutoff: datetime) -> list[UploadSession]:
        """Completed sessions older than `cutoff` (their file has normally been ingested by then)."""
        rows = self._all(
            "SELECT * FROM upload_sessions WHERE completed_at IS NOT NULL AND completed_at < ?", (stamp(cutoff),)
        )
        return [self._upload(r) for r in rows]

    def expired_uploads(self, cutoff: datetime) -> list[UploadSession]:
        rows = self._all(
            "SELECT * FROM upload_sessions WHERE completed_at IS NULL AND updated_at < ?", (stamp(cutoff),)
        )
        return [self._upload(r) for r in rows]

    def delete_upload(self, session_id: str) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM upload_sessions WHERE id = ?", (session_id,))


def _split_sql(script: str) -> list[str]:
    """Splits a migration into statements using SQLite's own completeness check (trigger bodies stay whole)."""
    statements, current = [], ""
    for line in script.splitlines(keepends=True):
        current += line
        if current.strip() and sqlite3.complete_statement(current):
            statements.append(current.strip())
            current = ""
    if current.strip():
        statements.append(current.strip())
    return statements
