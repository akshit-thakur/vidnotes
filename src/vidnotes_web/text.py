"""Pure text logic: merge, chunking, prompts, notes, slugs, display."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, tzinfo
from importlib import resources
from typing import Any

from jinja2 import Environment, FunctionLoader, StrictUndefined
from slugify import slugify

from vidnotes_web.errors import PermanentError, TransientError
from vidnotes_web.models import AlignedSegment, SpeakerSegment, SummaryOutput, TranscriptSegment, template_version

# --- merge --------------------------------------------------------------------

FALLBACK_SPEAKER = "SPEAKER_00"


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speaker(start: float, end: float, speakers: list[SpeakerSegment]) -> str:
    """Largest temporal overlap wins (first turn on ties); else the nearest midpoint; else SPEAKER_00."""
    if not speakers:
        return FALLBACK_SPEAKER
    best, best_speaker = 0.0, speakers[0].speaker_id
    for sp in speakers:
        ov = _overlap(start, end, sp.start, sp.end)
        if ov > best:
            best, best_speaker = ov, sp.speaker_id
    if best > 0.0:
        return best_speaker
    mid = (start + end) / 2.0
    return min(speakers, key=lambda s: abs((s.start + s.end) / 2.0 - mid)).speaker_id


def align(transcript: list[TranscriptSegment], speakers: list[SpeakerSegment]) -> list[AlignedSegment]:
    return [
        AlignedSegment(
            start=s.start,
            end=s.end,
            text=s.text,
            speaker_id=assign_speaker(s.start, s.end, speakers),
            words=list(s.words),
        )
        for s in transcript
    ]


def canonical_speaker_id(label: object) -> str:
    """Map an arbitrary label (int, 'SPEAKER_3', '0') to 'SPEAKER_NN'."""
    if isinstance(label, int):
        return f"SPEAKER_{label:02d}"
    s = str(label).strip()
    if s.upper().startswith("SPEAKER_"):
        try:
            return f"SPEAKER_{int(s.split('_', 1)[1]):02d}"
        except ValueError:
            return s.upper()
    try:
        return f"SPEAKER_{int(s):02d}"
    except ValueError:
        return s.upper()


def number_by_first_appearance(turns: list[tuple[float, float, int]]) -> list[SpeakerSegment]:
    """Renumber speakers by first turn of at least 0.5 s, so the first voice is SPEAKER_00."""
    order: dict[int, int] = {}
    for start, end, spk in turns:
        if end - start >= 0.5 and spk not in order:
            order[spk] = len(order)
    for _, _, spk in turns:
        order.setdefault(spk, len(order))
    return [SpeakerSegment(start=s, end=e, speaker_id=canonical_speaker_id(order[k])) for s, e, k in turns]


# --- chunking -----------------------------------------------------------------

MAP_REDUCE_CHAR_THRESHOLD = 100_000
CHUNK_CHAR_TARGET = 32_000


def chunk_segments(segments: list[AlignedSegment], char_target: int = CHUNK_CHAR_TARGET) -> list[list[AlignedSegment]]:
    """A new chunk starts only when the target would be exceeded and the speaker changes."""
    chunks: list[list[AlignedSegment]] = []
    current: list[AlignedSegment] = []
    chars = 0
    for seg in segments:
        change = bool(current) and current[-1].speaker_id != seg.speaker_id
        if chars + len(seg.text) > char_target and change:
            chunks.append(current)
            current, chars = [], 0
        current.append(seg)
        chars += len(seg.text)
    if current:
        chunks.append(current)
    return chunks


def chunk_any_boundary(segments: list[AlignedSegment], char_target: int) -> list[list[AlignedSegment]]:
    """Splits at any segment boundary (only when one speaker turn exceeds the context)."""
    chunks: list[list[AlignedSegment]] = []
    current: list[AlignedSegment] = []
    chars = 0
    for seg in segments:
        if chars + len(seg.text) > char_target and current:
            chunks.append(current)
            current, chars = [], 0
        current.append(seg)
        chars += len(seg.text)
    if current:
        chunks.append(current)
    return chunks


def total_chars(segments: list[AlignedSegment]) -> int:
    return sum(len(s.text) for s in segments)


# --- prompts and notes (the fixed templates, verbatim) -----------------------


def _load(name: str) -> str:
    folder = "prompts" if name.endswith(".md") and not name.endswith(".md.j2") else "notes"
    return resources.files("vidnotes_web.resources").joinpath(folder, name).read_text(encoding="utf-8")


_env = Environment(
    loader=FunctionLoader(_load),
    undefined=StrictUndefined,
    trim_blocks=False,
    lstrip_blocks=False,
    keep_trailing_newline=True,
    autoescape=False,
)


def sorted_speakers(segments: list[AlignedSegment]) -> list[str]:
    return sorted({s.speaker_id for s in segments})


def render_prompt(
    segments: list[AlignedSegment], duration: float, prompt_version: str, speakers: list[str] | None = None
) -> str:
    version = prompt_version if prompt_version in ("summarize_v1", "chapter_v1") else "summarize_v1"
    return _env.get_template(f"{version}.md").render(
        segments=[s.model_dump() for s in segments],
        duration_seconds=duration,
        speakers=speakers if speakers is not None else sorted_speakers(segments),
    )


def iso_seconds(now: datetime | None = None) -> str:
    """`datetime.now(UTC).isoformat(timespec="seconds")`, e.g. 2026-11-08T12:34:56+00:00."""
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")


def render_note(
    *,
    summary: SummaryOutput,
    speakers: list[str],
    duration: float,
    source_label: str,
    whisper_model: str,
    summarize_model: str,
    generated_at: str,
    prompt_version: str,
) -> str:
    tmpl = template_version(prompt_version)
    return _env.get_template(f"{tmpl}.md.j2").render(
        summary=summary,
        segments=[],
        duration_seconds=duration,
        speakers=speakers,
        source_label=source_label,
        whisper_model=whisper_model,
        summarize_model=summarize_model,
        generated_at=generated_at,
        prompt_version=prompt_version,
        template_version=tmpl,
    )


# --- structured output ---------------------------------------------------------

# The schema in the prompt, written out by hand and checked byte for byte against the golden
# tests/fixtures/llm/output_contract.txt. Pydantic's generated schema is not used: its $defs, titles
# and defaults made the prompt longer.
_NULLABLE_NUMBER = ["number", "null"]
_NULLABLE_STRING = ["string", "null"]
SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "derived_title": {
            "type": "string",
            "description": "Concise descriptive title (3-10 words). No quotes, no trailing period.",
        },
        "tldr": {"type": "string", "description": "One-paragraph summary of the recording."},
        "key_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "timestamp": {
                        "type": _NULLABLE_NUMBER,
                        "description": "Approximate seconds into the recording where this point was discussed.",
                    },
                },
                "required": ["text"],
            },
        },
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "owner": {
                        "type": _NULLABLE_STRING,
                        "description": "Speaker label (e.g. 'SPEAKER_01') if assignable.",
                    },
                    "due": {"type": _NULLABLE_STRING, "description": "Free-form due text if mentioned."},
                },
                "required": ["text"],
            },
        },
        "speaker_summary": {
            "type": "object",
            "additionalProperties": {"type": "string"},
            "description": "speaker_id -> one-line description of what that speaker contributed.",
        },
    },
    "required": ["derived_title", "tldr"],
}


def output_contract(base: str) -> str:
    return (
        base
        + "\n## Output format\n\n"
        + "Reply with exactly one JSON object and nothing else: no prose, no markdown code fences, no comments.\n"
        + "It must conform to this JSON Schema:\n"
        + json.dumps(SUMMARY_SCHEMA, separators=(",", ":"), ensure_ascii=False)
        + "\n/no_think"
    )


def repair_prompt(base: str, reason: str, previous: str) -> str:
    return (
        output_contract(base)
        + "\n\n## Correction\n\n"
        + f"Your previous reply was not valid: {reason}\n"
        + "The first 2000 characters of that reply were:\n"
        + previous[:2000]
        + "\n\nReply again with only the corrected JSON object. /no_think"
    )


def strip_reasoning(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text[: text.index("<think>")]
    if "</think>" in text:
        text = text[text.index("</think>") + len("</think>") :]
    return text


def extract_json_object(text: str) -> dict | None:
    """First balanced `{...}` that parses as a JSON object, skipping braces inside strings."""
    i = 0
    while i < len(text):
        if text[i] == "{":
            depth, in_str, esc = 0, False, False
            for j in range(i, len(text)):
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            value = json.loads(text[i : j + 1])
                        except json.JSONDecodeError:
                            break
                        if isinstance(value, dict):
                            return value
                        break
        i += 1
    return None


# --- note files ----------------------------------------------------------------

SLUG_MAX = 80


def slug_for(title: str) -> str:
    return slugify(title or "", max_length=SLUG_MAX) or "untitled"


# --- tool output ----------------------------------------------------------------

PERMANENT_YTDLP_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"sign in to confirm your age",
        r"age[- ]restricted",
        r"private video",
        r"video unavailable",
        r"members[- ]only",
        r"removed by the uploader",
        r"copyright",
        r"this video is not available",
        r"unsupported url",
    )
]


def classify_ytdlp_failure(stderr: str, exit_code: int) -> PermanentError | TransientError:
    for pat in PERMANENT_YTDLP_PATTERNS:
        if pat.search(stderr):
            return PermanentError(f"yt-dlp permanent failure: {pat.pattern}")
    lines = stderr.strip().splitlines()
    return TransientError(f"yt-dlp transient failure: {lines[-1] if lines else f'exit {exit_code}'}")


def ytdlp_title(stdout: str) -> str | None:
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        title = obj.get("title") if isinstance(obj, dict) else None
        if isinstance(title, str) and title:
            return title
    return None


def parse_duration(stdout: str) -> float:
    text = stdout.strip()
    if not text:
        raise PermanentError("ffprobe returned empty output")
    try:
        value = float(text.splitlines()[0])
    except ValueError as exc:
        raise PermanentError(f"ffprobe returned non-numeric duration: {text!r}") from exc
    if value < 0:
        raise PermanentError(f"ffprobe returned negative duration: {value}")
    return value


def looks_like_url(s: str | None) -> bool:
    return bool(s) and s.startswith(("http://", "https://"))


def source_extension(filename: str | None) -> str:
    """`.<ext>` lowercased when it is 1 to 10 letters or digits and not a scratch ending, else `.bin`."""
    if not filename:
        return ".bin"
    dot = filename.rfind(".")
    if dot <= 0:
        return ".bin"
    ext = filename[dot + 1 :].lower()
    if not re.fullmatch(r"[a-z0-9]{1,10}", ext) or ext in ("part", "partial", "ytdl"):
        return ".bin"
    return "." + ext


def validate_source_url(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s or len(s) > 2048 or not looks_like_url(s):
        return None
    from urllib.parse import urlparse

    return s if urlparse(s).netloc else None


# --- search ------------------------------------------------------------------


def fts_query(raw: str) -> str | None:
    tokens = [t for t in re.split(r"[^\w]+", raw.lower()) if t]
    return " ".join(f'"{t}"' for t in tokens) if tokens else None


def like_pattern(raw: str) -> str:
    return "%" + raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


# --- display ------------------------------------------------------------------


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = int(float(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


def format_speaker(speaker_id: str) -> str:
    s = speaker_id.strip().upper()
    if s.startswith("SPEAKER_"):
        try:
            return f"Speaker {int(s.split('_', 1)[1]) + 1}"
        except ValueError:
            pass
    return speaker_id


def format_datetime(value: datetime | None, tz: tzinfo | None) -> str:
    if value is None:
        return ""
    return value.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S")


PROVENANCE_PREFIXES = (
    "**Source:**",
    "**Duration:**",
    "**Speakers:**",
    "**Generated:**",
    "**Models:**",
    "**Prompt version:**",
)


def display_body(body_md: str) -> str:
    """Drop the generated title, summary and provenance lines that the note page shows itself."""
    lines = body_md.splitlines()
    sep = next((i for i, line in enumerate(lines[:12]) if line.strip() == "---"), None)
    if sep is None:
        return body_md
    leading = [line.strip() for line in lines[:sep]]
    if not any(line.startswith(p) for line in leading for p in PROVENANCE_PREFIXES):
        return body_md
    return "\n".join(lines[sep + 1 :]).lstrip()


def transcript_lines(segments: list[AlignedSegment]) -> list[dict]:
    """Display rows: label blank for one speaker; colour by first appearance modulo 8."""
    single = len({s.speaker_id for s in segments}) == 1
    order: dict[str, int] = {}  # by first appearance: it numbers and colours the speaker
    rows = []
    for i, seg in enumerate(segments):
        order.setdefault(seg.speaker_id, len(order))
        rows.append(
            {
                "index": i,
                "start": seg.start,
                "end": seg.end,
                "stamp": format_timestamp(seg.start),
                "speaker": "" if single else f"Speaker {order[seg.speaker_id] + 1}",
                "color": order[seg.speaker_id] % 8,
                "text": seg.text.strip(),
            }
        )
    return rows
