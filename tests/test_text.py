"""Pure logic, checked against the vectors and goldens in tests/fixtures."""

import json

import pytest

from conftest import diarized_fixture, fixture_text, whisper_fixture
from vidnotes_web.errors import PermanentError, TransientError, classify
from vidnotes_web.models import AlignedSegment, JobStage, SummaryOutput, retry_stage
from vidnotes_web.settings import Settings
from vidnotes_web.text import (
    align,
    classify_ytdlp_failure,
    display_body,
    extract_json_object,
    format_duration,
    format_speaker,
    format_timestamp,
    fts_query,
    iso_seconds,
    like_pattern,
    number_by_first_appearance,
    parse_duration,
    render_note,
    render_prompt,
    slug_for,
    source_extension,
    strip_reasoning,
    transcript_lines,
    validate_source_url,
    ytdlp_title,
)


def seg(a, b, text="x", speaker="SPEAKER_00"):
    return AlignedSegment(start=a, end=b, text=text, speaker_id=speaker)


class TestMerge:
    def test_fixtures_alternate(self):
        aligned = align(whisper_fixture().segments, diarized_fixture())
        assert [a.speaker_id for a in aligned] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]

    def test_numbering(self):
        out = number_by_first_appearance([(0, 0.02, 0), (0.02, 7.6, 1), (7.9, 15.6, 0), (15.7, 15.8, 2)])
        assert [s.speaker_id for s in out] == ["SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]


class TestGoldens:
    @pytest.mark.parametrize("name", ["v1_full", "v1_empty", "chapter_full", "chapter_empty"])
    def test_note_matches_golden(self, name):
        data = json.loads(fixture_text(f"golden/note_{name}.json"))
        body = render_note(
            summary=SummaryOutput.model_validate(data["summary"]),
            speakers=["SPEAKER_00", "SPEAKER_01"],
            duration=data["duration"],
            source_label="meeting.mp4",
            whisper_model="medium",
            summarize_model="qwen3-8b-4bit",
            generated_at="2026-11-08T12:34:56+00:00",
            prompt_version=data["prompt_version"],
        )
        assert body == fixture_text(f"golden/note_{name}.md")

    @pytest.mark.parametrize("version", ["summarize_v1", "chapter_v1"])
    def test_prompt_matches_golden(self, version):
        labels = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
        segs = [
            AlignedSegment(start=s.start, end=s.end, text=s.text, speaker_id=labels[i])
            for i, s in enumerate(whisper_fixture().segments)
        ]
        assert render_prompt(segs, 29.96, version) == fixture_text(f"golden/prompt_{version}.txt")

    def test_slugs(self):
        for case in json.loads(fixture_text("golden/slugs.json")):
            assert slug_for(case["title"]) == case["slug"], case["title"]

    def test_iso_seconds(self):
        from datetime import UTC, datetime

        assert iso_seconds(datetime(1970, 1, 1, tzinfo=UTC)) == "1970-01-01T00:00:00+00:00"


class TestStructuredText:
    VALID = '{"derived_title":"Budget","tldr":"Under target.","key_points":[{"text":"a {b} \\"c\\"","timestamp":1}]}'

    @pytest.mark.parametrize(
        "raw",
        [
            VALID,
            f"```json\n{VALID}\n```",
            f"<think>hmm {{x}}</think>\n{VALID}",
            f"</think>\n{VALID}",
            f"Here:\n{VALID}\nBye",
            f"{{bad}} then {VALID}",
        ],
    )
    def test_extracts(self, raw):
        value = extract_json_object(strip_reasoning(raw))
        assert value["derived_title"] == "Budget"
        assert value["key_points"][0]["text"] == 'a {b} "c"'

    def test_summary_keeps_speaker_order(self):
        s = SummaryOutput.model_validate(
            {"derived_title": "T", "tldr": "D", "speaker_summary": {"SPEAKER_01": "b", "SPEAKER_00": "a"}}
        )
        assert list(s.speaker_summary) == ["SPEAKER_01", "SPEAKER_00"]
        assert list(SummaryOutput.model_validate_json(s.model_dump_json()).speaker_summary) == [
            "SPEAKER_01",
            "SPEAKER_00",
        ]


class TestHelpers:
    def test_display(self):
        assert format_duration(3723) == "1h 2m 3s"
        assert format_duration(65.9) == "1m 5s"
        assert format_timestamp(3725) == "62:05"
        assert format_speaker("SPEAKER_00") == "Speaker 1"
        assert display_body(fixture_text("golden/note_v1_full.md")).startswith("## Key points")
        plain = "# T\n\ntext\n\n---\n\nmore"
        assert display_body(plain) == plain
        rows = transcript_lines([seg(0, 1, " a "), seg(1, 2, "b")])
        assert [r["speaker"] for r in rows] == ["", ""] and rows[0]["text"] == "a"
        many = transcript_lines([seg(i, i + 1, "t", f"SPEAKER_{i % 9:02d}") for i in range(10)])
        assert [r["color"] for r in many] == [0, 1, 2, 3, 4, 5, 6, 7, 0, 0]

    def test_tool_output(self):
        assert isinstance(classify_ytdlp_failure("ERROR: Private video", 1), PermanentError)
        t = classify_ytdlp_failure("WARNING: x\nERROR: HTTP Error 503", 1)
        assert isinstance(t, TransientError) and str(t) == "yt-dlp transient failure: ERROR: HTTP Error 503"
        assert ytdlp_title('noise\n{"title":"My Talk"}\n{"title":"Two"}') == "My Talk"
        assert parse_duration("12.5\n") == 12.5
        for bad in ("", "N/A", "-1"):
            with pytest.raises(PermanentError):
                parse_duration(bad)
        assert source_extension("Talk.MP4") == ".mp4" and source_extension("noext") == ".bin"
        assert validate_source_url(" https://youtu.be/x ") == "https://youtu.be/x"
        assert validate_source_url("ftp://x") is None

    def test_search_and_retry(self):
        assert fts_query("Budget, Q3!") == '"budget" "q3"'
        assert fts_query(" ?? ") is None
        assert like_pattern("50%_off") == "%50\\%\\_off%"
        assert retry_stage(None) == JobStage.INGEST
        assert retry_stage(JobStage.MERGE) == JobStage.DIARIZE
        assert retry_stage(JobStage.PERSIST) == JobStage.SUMMARIZE
        assert JobStage.PERSIST.next == JobStage.DONE

    def test_settings(self):
        s = Settings.load(
            '{"llm":{"model_id":"qwen3-4b-bnb-4bit","context_tokens":"bad"}}',
            {"VIDNOTES_WORKER__TRANSIENT_RETRY_WAIT_S": "0", "VIDNOTES_DIARIZER__ENABLED": "false"},
        )
        assert s.llm.model_id == "qwen3-4b-bnb-4bit" and s.llm.context_tokens == 16384
        assert s.worker.transient_retry_wait_s == 0 and s.diarizer.enabled is False
        assert Settings.load("garbage", {}) == Settings()

    def test_oom_is_transient(self):
        assert classify(RuntimeError("CUDA failed with error out of memory")).transient
        assert not classify(RuntimeError("zoom room")).transient
