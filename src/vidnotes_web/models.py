"""Domain types. Artifact JSON field names are stable snake_case."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class JobStage(StrEnum):
    QUEUED = "queued"
    INGEST = "ingest"
    EXTRACT = "extract"
    TRANSCRIBE = "transcribe"
    DIARIZE = "diarize"
    MERGE = "merge"
    SUMMARIZE = "summarize"
    PERSIST = "persist"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (JobStage.DONE, JobStage.FAILED)

    @property
    def next(self) -> JobStage | None:
        order = [JobStage.QUEUED, *PIPELINE, JobStage.DONE]
        if self in (JobStage.DONE, JobStage.FAILED):
            return None
        return order[order.index(self) + 1]

    @property
    def label(self) -> str:
        return STAGE_LABELS[self]


PIPELINE = [
    JobStage.INGEST,
    JobStage.EXTRACT,
    JobStage.TRANSCRIBE,
    JobStage.DIARIZE,
    JobStage.MERGE,
    JobStage.SUMMARIZE,
    JobStage.PERSIST,
]

STAGE_LABELS = {
    JobStage.QUEUED: "Queued",
    JobStage.INGEST: "Ingest",
    JobStage.EXTRACT: "Extract audio",
    JobStage.TRANSCRIBE: "Transcribe",
    JobStage.DIARIZE: "Diarize",
    JobStage.MERGE: "Merge",
    JobStage.SUMMARIZE: "Summarize",
    JobStage.PERSIST: "Persist",
    JobStage.DONE: "Done",
    JobStage.FAILED: "Failed",
}


def retry_stage(error_stage: JobStage | None) -> JobStage:
    """Restart point for Retry after a failure."""
    if error_stage in (None, JobStage.QUEUED, JobStage.INGEST, JobStage.EXTRACT):
        return JobStage.INGEST
    if error_stage == JobStage.TRANSCRIBE:
        return JobStage.TRANSCRIBE
    if error_stage in (JobStage.DIARIZE, JobStage.MERGE):
        return JobStage.DIARIZE
    return JobStage.SUMMARIZE


class SourceKind(StrEnum):
    UPLOAD = "upload"
    URL = "url"


WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
WHISPER_LABELS = {
    "tiny": "tiny (fastest, testing only)",
    "base": "base (very fast, rough)",
    "small": "small (fast, lower accuracy)",
    "medium": "medium (good accuracy)",
    "large-v3": "large-v3 (best accuracy, slower)",
}

PROMPT_VERSIONS = {"summarize_v1": "note_template_v1", "chapter_v1": "note_template_chapter_v1"}


def template_version(prompt_version: str) -> str:
    return PROMPT_VERSIONS.get(prompt_version, "note_template_v1")


def summary_style(prompt_version: str) -> str:
    return "Chapter summary" if prompt_version == "chapter_v1" else "Standard summary"


class EventType(StrEnum):
    START = "start"
    PROGRESS = "progress"
    COMPLETE = "complete"
    ERROR = "error"


# --- artifacts ---------------------------------------------------------------


class WordTiming(BaseModel):
    start: float
    end: float
    word: str
    probability: float | None = None


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class WhisperOutput(BaseModel):
    language: str
    duration_seconds: float
    segments: list[TranscriptSegment]


class SpeakerSegment(BaseModel):
    start: float
    end: float
    speaker_id: str


class AlignedSegment(BaseModel):
    start: float
    end: float
    text: str
    speaker_id: str = ""
    words: list[WordTiming] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _legacy_speaker_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "speaker_id" not in data and "speaker" in data:
            data = {**data, "speaker_id": data["speaker"]}
        return data


class KeyPoint(BaseModel):
    text: str
    timestamp: float | None = Field(
        default=None, description="Approximate seconds into the recording where this point was discussed."
    )


class ActionItem(BaseModel):
    text: str
    owner: str | None = Field(default=None, description="Speaker label (e.g. 'SPEAKER_01') if assignable.")
    due: str | None = Field(default=None, description="Free-form due text if mentioned.")


class SummaryOutput(BaseModel):
    """The structured summary the LLM must produce. `speaker_summary` keeps the model's key order."""

    derived_title: str = Field(description="Concise descriptive title (3-10 words). No quotes, no trailing period.")
    tldr: str = Field(description="One-paragraph summary of the recording.")
    key_points: list[KeyPoint] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    speaker_summary: dict[str, str] = Field(
        default_factory=dict, description="speaker_id -> one-line description of what that speaker contributed."
    )

    @field_validator("key_points", "action_items", mode="before")
    @classmethod
    def _null_list(cls, v: Any) -> Any:
        return [] if v is None else v  # a null list reads as empty

    @field_validator("speaker_summary", mode="before")
    @classmethod
    def _null_map(cls, v: Any) -> Any:
        return {} if v is None else v


# --- records ---------------------------------------------------------------


@dataclass
class Job:
    id: int
    title: str
    source_kind: SourceKind
    source_url: str | None
    source_filename: str | None
    import_path: str | None
    import_move: bool
    source_size_bytes: int | None
    duration_seconds: float | None
    stage: JobStage
    whisper_model: str
    summarize_model: str
    summarize_prompt_version: str
    claimed_at: datetime | None
    claimed_by: str | None
    note_id: int | None
    note_path: str | None
    approved_at: datetime | None
    audio_discarded_at: datetime | None
    error_message: str | None
    error_stage: JobStage | None
    retry_count: int
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None

    @property
    def is_running(self) -> bool:
        return self.claimed_at is not None and not self.stage.is_terminal

    @property
    def source_label(self) -> str:
        return self.source_filename or self.source_url or f"job-{self.id}"


@dataclass
class NewJob:
    title: str
    source_kind: SourceKind
    source_url: str | None = None
    source_filename: str | None = None
    import_path: str | None = None
    import_move: bool = False
    source_size_bytes: int | None = None
    whisper_model: str = "medium"
    summarize_model: str = "qwen3-8b-bnb-4bit"
    prompt_version: str = "summarize_v1"


@dataclass
class JobSummary:
    id: int
    title: str
    stage: JobStage
    source_kind: SourceKind
    created_at: datetime
    completed_at: datetime | None
    note_uuid: str | None
    error_message: str | None
    is_claimed: bool


@dataclass
class QueueCounts:
    active: int = 0
    done: int = 0
    failed: int = 0


@dataclass
class JobEvent:
    id: int
    job_id: int
    stage: JobStage
    type: EventType
    progress_pct: float | None
    message: str | None
    details: Any
    created_at: datetime

    @property
    def ui_name(self) -> str:
        """Event names on the SSE stream."""
        if self.type == EventType.COMPLETE:
            return "done" if self.stage == JobStage.PERSIST else "stage_complete"
        if self.type == EventType.ERROR:
            return "error_terminal"
        return "stage_start" if self.type == EventType.START else "progress"


@dataclass
class TranscriptionRun:
    id: int
    job_id: int
    whisper_model: str
    language: str | None
    duration_seconds: float | None
    segments: list[TranscriptSegment]
    speaker_segments: list[SpeakerSegment] | None
    speaker_count: int | None
    aligned_segments: list[AlignedSegment] | None
    transcribed_at: datetime
    diarized_at: datetime | None


@dataclass
class Note:
    id: int
    uuid: str
    job_id: int
    transcription_run_id: int
    template_version: str
    prompt_version: str
    summarize_model: str
    title: str
    body_md: str
    tldr: str | None
    key_points: list[KeyPoint]
    action_items: list[ActionItem]
    speakers: dict[str, str]
    file_path: str
    created_at: datetime


@dataclass
class NewNote:
    job_id: int
    transcription_run_id: int
    prompt_version: str
    summarize_model: str
    title: str
    body_md: str
    tldr: str
    key_points: list[KeyPoint]
    action_items: list[ActionItem]
    speakers: dict[str, str]
    file_path: str


@dataclass
class NoteSummary:
    uuid: str
    job_id: int
    title: str
    tldr: str | None
    created_at: datetime


@dataclass
class TranscriptMatch:
    start_seconds: float
    snippet: str


@dataclass
class SearchHit:
    note: NoteSummary
    transcript_match: TranscriptMatch | None = None


@dataclass
class LLMCall:
    purpose: str
    job_id: int | None
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int | None = None
    success: bool = False
    error: str | None = None
    request: Any = None
    response: Any = None


@dataclass
class UploadSession:
    id: str
    filename: str
    total_size: int
    received_bytes: int
    storage_path: str
    title: str | None
    whisper_model: str
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None
    job_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
