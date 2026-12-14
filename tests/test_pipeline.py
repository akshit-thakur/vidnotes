"""The worker on fake engines: full runs, resume at every stage, retry, cancel."""

from pathlib import Path

import pytest

from conftest import blocking_runner
from vidnotes_web.errors import PermanentError, TransientError
from vidnotes_web.models import PIPELINE, EventType, JobStage, WhisperOutput
from vidnotes_web.paths import ALIGNED, AUDIO, DIARIZED, NOTE, SUMMARY, TRANSCRIPT, source_file
from vidnotes_web.stages import StageResult


def test_file_job_runs_to_a_note(h):
    jid = h.enqueue_file()
    job = h.run_to_end(jid)
    assert job.stage == JobStage.DONE and job.completed_at and job.duration_seconds == 29.96
    note = h.store.note_for_job(jid)
    assert note.title == "Budget and Hiring Sync"
    assert list(note.speakers) == ["SPEAKER_00", "SPEAKER_01"]
    assert Path(note.file_path).exists() and Path(note.file_path).name.endswith("-budget-and-hiring-sync.md")
    assert "**Duration:** 30.0s" in note.body_md
    d = h.paths.job_dir(jid)
    for f in ["source.mp4", AUDIO, TRANSCRIPT, DIARIZED, ALIGNED, SUMMARY, NOTE]:
        assert (d / f).exists(), f
    events = h.store.events(jid)
    assert [e.stage for e in events if e.type == EventType.START] == PIPELINE
    assert [e.stage for e in events if e.type == EventType.COMPLETE] == PIPELINE
    assert events[-1].ui_name == "done"
    calls = h.store.llm_calls(jid)
    assert len(calls) == 1 and calls[0].purpose == "summarize" and calls[0].success
    run = h.store.run(jid, "medium")
    assert run.speaker_count == 2
    assert [a.speaker_id for a in run.aligned_segments] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
    ]
    assert not h.tracker.overlap and h.slot.holder is None and h.slot.acquisitions == 3
    hits = h.store.search("requisitions remain")
    assert len(hits) == 1 and hits[0].transcript_match.start_seconds == 18.6
    assert h.store.search("zebra") == []


def test_url_job_takes_title_from_ytdlp(h):
    jid = h.ops.create_url_job("https://example.com/watch?v=1", None, "small", h.settings)
    job = h.run_to_end(jid)
    assert (job.stage, job.title, job.whisper_model) == (JobStage.DONE, "Fetched Title", "small")
    assert "**Source:** https://example.com/watch?v=1" in h.store.note_for_job(jid).body_md


def test_url_job_keeps_a_user_title(h):
    jid = h.ops.create_url_job("https://example.com/v", "My title", "medium", h.settings)
    assert h.run_to_end(jid).title == "My title"


@pytest.mark.parametrize("stage", PIPELINE)
def test_resumes_at_every_stage(h, stage):
    jid = h.enqueue_file()
    first = h.worker(lambda s: blocking_runner if s == stage else None)
    first.start()
    h.wait_until(lambda: first.current is not None and first.current.stage == stage)
    first.stop()
    stopped = h.store.job(jid)
    assert stopped.stage == stage and stopped.claimed_at is not None
    last = h.store.events(jid)[-1].id
    job = h.run_to_end(jid)
    assert job.stage == JobStage.DONE
    after = h.store.events(jid, last)
    assert after[0].message == "worker restarted; resuming from last completed stage"
    assert next(e for e in after if e.type == EventType.START).stage == stage
    for engine in ("extract", "transcribe", "diarize", "generate"):
        assert h.tracker.count(engine) == 1, engine


def test_transient_failures_are_retried(h):
    h.tracker.failures["transcribe"] = [TransientError("out of memory"), TransientError("out of memory")]
    jid = h.enqueue_file()
    job = h.run_to_end(jid)
    assert job.stage == JobStage.DONE and job.retry_count == 0 and h.tracker.count("transcribe") == 3
    assert len([e for e in h.store.events(jid) if (e.message or "").startswith("Retrying")]) == 2
    assert not h.tracker.overlap


def test_exhausted_retries_fail_the_job(h):
    h.tracker.failures["transcribe"] = [TransientError("out of memory")] * 3
    job = h.run_to_end(h.enqueue_file())
    assert (job.stage, job.error_stage, job.retry_count, job.error_message) == (
        JobStage.FAILED,
        JobStage.TRANSCRIBE,
        1,
        "out of memory",
    )
    assert h.slot.holder is None


def test_permanent_failures_are_not_retried(h):
    h.tracker.failures["extract"] = [PermanentError("ffmpeg failed: Invalid data")]
    jid = h.enqueue_file()
    job = h.run_to_end(jid)
    assert job.stage == JobStage.FAILED and job.error_stage == JobStage.EXTRACT and h.tracker.count("extract") == 1
    assert not (h.paths.job_dir(jid) / "audio.partial.wav").exists()


def test_cancel_then_retry(h):
    jid = h.enqueue_file()
    w = h.worker(lambda s: blocking_runner if s == JobStage.DIARIZE else None)
    w.start()
    h.wait_until(lambda: w.current is not None and w.current.stage == JobStage.DIARIZE)
    w.cancel(jid)
    job = h.wait_terminal(jid)
    w.stop()
    assert (job.stage, job.error_message, job.error_stage) == (JobStage.FAILED, "Cancelled by user", JobStage.DIARIZE)
    h.ops.retry(jid, h.settings)
    assert h.store.job(jid).stage == JobStage.DIARIZE
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.tracker.count("transcribe") == 1


def test_cancel_a_queued_job(h):
    jid = h.enqueue_file()
    h.worker().cancel(jid)
    job = h.store.job(jid)
    assert job.stage == JobStage.FAILED and job.error_message == "Cancelled by user"


def test_diarization_off(h):
    h.settings.diarizer.enabled = False
    jid = h.enqueue_file()
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.tracker.count("diarize") == 0
    assert {a.speaker_id for a in h.store.run(jid, "medium").aligned_segments} == {"SPEAKER_00"}


def test_empty_transcript_fails_at_summarize(h):
    def empty(job, ctx):
        ctx.store.upsert_transcription(
            job.id, job.whisper_model, WhisperOutput(language="en", duration_seconds=5, segments=[])
        )
        (ctx.paths.job_dir(job.id) / TRANSCRIPT).write_text("{}")
        return StageResult(JobStage.TRANSCRIBE, JobStage.DIARIZE)

    job = h.run_to_end(h.enqueue_file(), lambda s: empty if s == JobStage.TRANSCRIBE else None)
    assert job.stage == JobStage.FAILED and job.error_stage == JobStage.SUMMARIZE and "no speech" in job.error_message


def test_move_import(h):
    src = h.media("talk.mov")
    jid = h.ops.create_file_job(str(src), "  Talk ", "tiny", True, h.settings)
    h.run_to_end(jid)
    assert not src.exists()
    assert source_file(h.paths.job_dir(jid)).name == "source.mov"
    assert h.store.job(jid).title == "Talk"


def test_cancel_between_stages_stops_the_next_stage(h):
    """A cancel that arrives after a stage finished (no stage running) still stops the job."""
    jid = h.enqueue_file()
    holder = {}

    def transcribe_then_cancel(job, ctx):
        from vidnotes_web.stages import RUNNERS

        result = RUNNERS[JobStage.TRANSCRIBE](job, ctx)
        holder["w"].cancel(job.id)  # lands while the stage is returning
        return result

    w = h.worker(lambda s: transcribe_then_cancel if s == JobStage.TRANSCRIBE else None)
    holder["w"] = w
    w.start()
    job = h.wait_terminal(jid)
    w.stop()
    assert (job.stage, job.error_stage, job.error_message) == (JobStage.FAILED, JobStage.DIARIZE, "Cancelled by user")
    assert h.tracker.count("diarize") == 0


def test_cancel_of_a_claimed_job_never_fails_it_behind_the_workers_back(h):
    jid = h.enqueue_file()
    claimed = h.store.claim_next("someone-else")
    assert claimed.id == jid
    h.worker().cancel(jid)  # not this worker's job: must not touch it
    job = h.store.job(jid)
    assert job.stage == JobStage.INGEST and job.claimed_at is not None


def test_worker_survives_a_loop_error(h):
    from vidnotes_web.worker import Worker

    calls = {"n": 0}

    def flaky_settings():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("settings unreadable")
        return h.settings

    w = Worker(h.store, h.engines, h.paths, flaky_settings, slot=h.slot, worker_id="flaky")
    w.error_backoff_s = 0.01
    w.start()
    try:
        h.wait_until(lambda: calls["n"] >= 2)
        assert w.running
        jid = h.enqueue_file()
        w.poke()
        assert h.wait_terminal(jid).stage == JobStage.DONE
    finally:
        w.stop()


def test_scratch_files_are_not_sources(h):
    jid = h.ops.create_url_job("https://example.com/watch?v=1", None, "small", h.settings)
    d = h.paths.job_dir(jid)
    d.mkdir(parents=True)
    for name in ("source.webm.ytdl", "source.webm.part-Frag3", "source.f251.webm", "source.webm.part"):
        (d / name).write_bytes(b"\x00" * 16)
    assert source_file(d) is None
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.tracker.count("fetch") == 1


def test_url_job_with_two_sources_fetches_again(h):
    jid = h.ops.create_url_job("https://example.com/watch?v=2", None, "small", h.settings)
    d = h.paths.job_dir(jid)
    d.mkdir(parents=True)
    (d / "source.webm").write_bytes(b"\x00" * 16)  # an orphaned post-processor left both
    (d / "source.opus").write_bytes(b"\x00" * 16)
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.tracker.count("fetch") == 1
    assert sorted(p.name for p in d.iterdir() if p.name.startswith("source")) == ["source.opus"]


def test_upload_job_with_two_sources_still_fails(h):
    jid = h.enqueue_file()
    d = h.paths.job_dir(jid)
    d.mkdir(parents=True)
    (d / "source.mp4").write_bytes(b"\x00" * 16)
    (d / "source.mov").write_bytes(b"\x00" * 16)
    job = h.run_to_end(jid)
    assert job.stage == JobStage.FAILED and "more than one source file" in job.error_message
