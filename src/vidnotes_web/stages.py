"""The seven idempotent stages."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vidnotes_web.errors import PermanentError
from vidnotes_web.models import (
    AlignedSegment,
    Job,
    JobStage,
    NewNote,
    SpeakerSegment,
    SummaryOutput,
)
from vidnotes_web.paths import (
    ALIGNED,
    AUDIO,
    DIARIZED,
    NOTE,
    SUMMARY,
    TRANSCRIPT,
    DataPaths,
    clear_sources,
    nonempty,
    note_file,
    source_candidates,
    source_file,
    write_atomic,
)
from vidnotes_web.settings import Settings
from vidnotes_web.store import Store
from vidnotes_web.text import (
    align,
    iso_seconds,
    looks_like_url,
    render_note,
    slug_for,
    sorted_speakers,
    source_extension,
)
from vidnotes_web.tools import CancelToken


@dataclass
class StageResult:
    stage: JobStage
    next: JobStage
    cached: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def details(self) -> dict[str, Any]:
        return {"cached": self.cached, **dict(sorted(self.artifacts.items()))}


class ModelSlot:
    """Only one heavy model (Whisper, speakers, LLM) is resident at a time."""

    def __init__(self) -> None:
        self.holder: str | None = None
        self.acquisitions = 0

    def acquire(self, owner: str) -> None:
        if self.holder is not None:
            raise RuntimeError(f"model slot held by {self.holder}; {owner} cannot load")
        self.holder = owner
        self.acquisitions += 1

    def release(self, owner: str) -> None:
        if self.holder == owner:
            self.holder = None


@dataclass
class Engines:
    extractor: Any
    fetcher: Any
    transcriber: Any
    diarizer: Any
    generator: Any


@dataclass
class StageContext:
    store: Store
    engines: Engines
    paths: DataPaths
    settings: Settings
    slot: ModelSlot
    cancel: CancelToken
    progress: Callable[[float | None, str | None], None]
    now: Callable[[], datetime] = lambda: datetime.now(UTC)

    def with_model(self, owner: str, unload: Callable[[], None], body: Callable[[], Any]) -> Any:
        self.slot.acquire(owner)
        try:
            return body()
        finally:
            try:
                unload()
            finally:
                self.slot.release(owner)


StageRunner = Callable[[Job, StageContext], StageResult]


def _job_dir(ctx: StageContext, job_id: int) -> Path:
    d = ctx.paths.job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stranded_import(job_dir: Path) -> Path | None:
    """A moved original left under a scratch name, when the file it came from is gone."""
    found = [p for p in job_dir.glob("source.*") if p.is_file() and p.stat().st_size > 0]
    return found[0] if len(found) == 1 else None


def ingest(job: Job, ctx: StageContext) -> StageResult:
    d = _job_dir(ctx, job.id)
    if job.source_kind == "url" and len(source_candidates(d)) > 1:
        # An interrupted download left more than one finished-looking file; fetch again from scratch.
        clear_sources(d)
    existing = source_file(d)
    if existing:
        ctx.store.set_source(job.id, existing.stat().st_size, None)
        return StageResult(JobStage.INGEST, JobStage.EXTRACT, True, {"source": str(existing)})
    if job.source_kind == "upload":
        if not job.import_path or not os.path.isfile(job.import_path):
            stranded = _stranded_import(d) if job.import_move else None
            if stranded:  # a crash between the move and the rename: finish it
                target = d / ("source" + source_extension(job.source_filename or job.import_path))
                os.replace(stranded, target)
                ctx.store.set_source(job.id, target.stat().st_size, None)
                return StageResult(JobStage.INGEST, JobStage.EXTRACT, False, {"source": str(target)})
            raise PermanentError(f"the imported file is missing: {job.import_path or 'no path recorded'}")
        target = d / ("source" + source_extension(job.source_filename or job.import_path))
        partial = target.with_name(target.name + ".partial")
        partial.unlink(missing_ok=True)
        if job.import_move:
            shutil.move(job.import_path, partial)
        else:
            shutil.copyfile(job.import_path, partial)
        os.replace(partial, target)
        ctx.store.set_source(job.id, target.stat().st_size, None)
        return StageResult(JobStage.INGEST, JobStage.EXTRACT, False, {"source": str(target)})
    if not job.source_url:
        raise PermanentError("URL job has no URL")
    ctx.progress(None, "Downloading audio")
    path, title = ctx.engines.fetcher.fetch_audio(job.source_url, d, ctx.cancel)
    new_title = title if (job.title == job.source_url or looks_like_url(job.title)) else None
    ctx.store.set_source(job.id, path.stat().st_size, new_title)
    return StageResult(JobStage.INGEST, JobStage.EXTRACT, False, {"source": str(path)})


def extract(job: Job, ctx: StageContext) -> StageResult:
    d = _job_dir(ctx, job.id)
    src = source_file(d)
    if src is None:
        raise PermanentError("source file missing; ingest must run first")
    audio = d / AUDIO
    cached = True
    if not nonempty(audio):
        cached = False
        partial = d / "audio.partial.wav"
        partial.unlink(missing_ok=True)
        ctx.progress(None, "Extracting audio")
        try:
            ctx.engines.extractor.extract_audio(src, partial, ctx.cancel)
            if not nonempty(partial):
                raise PermanentError("ffmpeg produced no audio")
            os.replace(partial, audio)
        finally:
            partial.unlink(missing_ok=True)
    if job.duration_seconds is None:
        ctx.store.set_duration(job.id, ctx.engines.extractor.probe_duration(src, ctx.cancel))
    return StageResult(JobStage.EXTRACT, JobStage.TRANSCRIBE, cached, {"audio": str(audio), "source": str(src)})


def transcribe(job: Job, ctx: StageContext) -> StageResult:
    d = _job_dir(ctx, job.id)
    out = d / TRANSCRIPT
    if out.exists() and ctx.store.run(job.id, job.whisper_model) is not None:
        return StageResult(JobStage.TRANSCRIBE, JobStage.DIARIZE, True, {"transcript": str(out)})
    audio = d / AUDIO
    if not nonempty(audio):
        raise PermanentError("audio.wav missing; extract must run first")
    t = ctx.engines.transcriber
    output = ctx.with_model(
        "transcribe", t.unload, lambda: t.transcribe(audio, job.whisper_model, ctx.progress, ctx.cancel)
    )
    write_atomic(out, output.model_dump_json(indent=2))
    ctx.store.upsert_transcription(job.id, job.whisper_model, output)
    return StageResult(JobStage.TRANSCRIBE, JobStage.DIARIZE, False, {"transcript": str(out)})


def diarize(job: Job, ctx: StageContext) -> StageResult:
    d = _job_dir(ctx, job.id)
    run = ctx.store.run(job.id, job.whisper_model)
    if run is None:
        raise PermanentError(f"no transcription for {job.whisper_model}; transcribe must run first")
    out = d / DIARIZED
    if out.exists() and run.speaker_segments is not None:
        return StageResult(JobStage.DIARIZE, JobStage.MERGE, True, {"diarized": str(out)})
    audio = d / AUDIO
    if not nonempty(audio):
        raise PermanentError("audio.wav missing; extract must run first")
    segments: list[SpeakerSegment] = []
    if ctx.settings.diarizer.enabled:
        dz = ctx.engines.diarizer
        segments = ctx.with_model("diarize", dz.unload, lambda: dz.diarize(audio, ctx.progress, ctx.cancel))
    write_atomic(out, json.dumps([s.model_dump() for s in segments], indent=2))
    ctx.store.set_speakers(job.id, job.whisper_model, segments)
    return StageResult(JobStage.DIARIZE, JobStage.MERGE, False, {"diarized": str(out)})


def merge(job: Job, ctx: StageContext) -> StageResult:
    d = _job_dir(ctx, job.id)
    run = ctx.store.run(job.id, job.whisper_model)
    if run is None:
        raise PermanentError(f"no transcription for {job.whisper_model}; transcribe and diarize must run first")
    out = d / ALIGNED
    if run.aligned_segments is not None and out.exists():
        return StageResult(JobStage.MERGE, JobStage.SUMMARIZE, True, {"aligned": str(out)})
    aligned = align(run.segments, run.speaker_segments or [])
    write_atomic(out, json.dumps([a.model_dump() for a in aligned], indent=2))
    ctx.store.set_aligned(job.id, job.whisper_model, aligned)
    return StageResult(JobStage.MERGE, JobStage.SUMMARIZE, False, {"aligned": str(out)})


def summarize(job: Job, ctx: StageContext) -> StageResult:
    from vidnotes_web.llm import StructuredClient, Summarizer

    d = _job_dir(ctx, job.id)
    run = ctx.store.run(job.id, job.whisper_model)
    if run is None or run.aligned_segments is None:
        raise PermanentError(f"no aligned transcript for {job.whisper_model}; merge must run first")
    aligned: list[AlignedSegment] = run.aligned_segments
    if not aligned:
        raise PermanentError("the transcript is empty: no speech was recognised")
    summary_file, note_md = d / SUMMARY, d / NOTE
    if summary_file.exists() and note_md.exists():
        return StageResult(
            JobStage.SUMMARIZE, JobStage.PERSIST, True, {"note": str(note_md), "summary": str(summary_file)}
        )
    duration = run.duration_seconds or 0.0
    gen = ctx.engines.generator
    summarizer = Summarizer(StructuredClient(gen, ctx.store.record_llm_call), gen, ctx.settings.llm)
    summary: SummaryOutput = ctx.with_model(
        "summarize",
        gen.unload,
        lambda: summarizer.summarize(
            aligned, duration, job.summarize_prompt_version, job.summarize_model, job.id, ctx.cancel, ctx.progress
        ),
    )
    body = render_note(
        summary=summary,
        speakers=sorted_speakers(aligned),
        duration=duration,
        source_label=job.source_label,
        whisper_model=job.whisper_model,
        summarize_model=job.summarize_model,
        generated_at=iso_seconds(ctx.now()),
        prompt_version=job.summarize_prompt_version,
    )
    write_atomic(summary_file, summary.model_dump_json(indent=2))
    write_atomic(note_md, body)
    return StageResult(
        JobStage.SUMMARIZE, JobStage.PERSIST, False, {"note": str(note_md), "summary": str(summary_file)}
    )


def note_path(notes_dir: Path, when: datetime, title: str, job_id: int) -> Path:
    base = f"{when.astimezone(UTC).date().isoformat()}-{slug_for(title)}"
    candidate = notes_dir / f"{base}.md"
    return notes_dir / f"{base}-{job_id}.md" if candidate.exists() else candidate


def note_title(derived: str, job: str, job_id: int) -> str:
    """The first title that isn't blank: the model's, then the job's."""
    return next((t for t in (derived, job) if t.strip()), f"Job {job_id}")


def unrecorded_note(notes_dir: Path, body: str) -> Path | None:
    """A Markdown file identical to this note. Its generation time makes it this job's own."""
    data = body.encode("utf-8")
    for p in sorted(notes_dir.glob("*.md")):
        if p.stat().st_size == len(data) and p.read_bytes() == data:
            return p
    return None


def persist(job: Job, ctx: StageContext) -> StageResult:
    existing = ctx.store.note_for_job(job.id)
    if existing is not None:
        if note_file(ctx.paths, existing.file_path).exists():
            return StageResult(
                JobStage.PERSIST, JobStage.DONE, True, {"note_id": str(existing.id), "note_path": existing.file_path}
            )
        ctx.store.delete_note(existing.id)  # stale row whose file is gone
    d = ctx.paths.job_dir(job.id)
    summary_file, note_md = d / SUMMARY, d / NOTE
    if not summary_file.exists() or not note_md.exists():
        raise PermanentError("summary.json or note.md missing; summarize must run first")
    run = ctx.store.run(job.id, job.whisper_model)
    if run is None:
        raise PermanentError("no transcription run to attach the note to")
    summary = SummaryOutput.model_validate_json(summary_file.read_text(encoding="utf-8"))
    body = note_md.read_text(encoding="utf-8")
    title = note_title(summary.derived_title, job.title, job.id)
    ctx.paths.notes.mkdir(parents=True, exist_ok=True)
    # A crash after writing and before recording leaves our file behind: take it over.
    path = unrecorded_note(ctx.paths.notes, body) or note_path(ctx.paths.notes, ctx.now(), title, job.id)
    write_atomic(path, body)
    try:
        note = ctx.store.insert_note(
            NewNote(
                job_id=job.id,
                transcription_run_id=run.id,
                prompt_version=job.summarize_prompt_version,
                summarize_model=job.summarize_model,
                title=title,
                body_md=body,
                tldr=summary.tldr,
                key_points=summary.key_points,
                action_items=summary.action_items,
                speakers=summary.speaker_summary,
                file_path=str(path),
            )
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return StageResult(JobStage.PERSIST, JobStage.DONE, False, {"note_id": str(note.id), "note_path": str(path)})


RUNNERS: dict[JobStage, StageRunner] = {
    JobStage.QUEUED: ingest,
    JobStage.INGEST: ingest,
    JobStage.EXTRACT: extract,
    JobStage.TRANSCRIBE: transcribe,
    JobStage.DIARIZE: diarize,
    JobStage.MERGE: merge,
    JobStage.SUMMARIZE: summarize,
    JobStage.PERSIST: persist,
}
