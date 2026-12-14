"""Approve, rerun, retry, delete."""

from pathlib import Path

import pytest

from vidnotes_web.errors import PermanentError
from vidnotes_web.models import JobStage
from vidnotes_web.operations import OperationError
from vidnotes_web.paths import ALIGNED, source_file


def finished(h):
    jid = h.enqueue_file()
    h.run_to_end(jid)
    return jid


def test_approve_keep_and_discard(h):
    jid = finished(h)
    h.ops.approve(jid, keep_audio=True)
    j = h.store.job(jid)
    assert j.approved_at and j.audio_discarded_at is None and h.ops.audio_path(jid)
    h.ops.approve(jid, keep_audio=False)
    assert h.store.job(jid).audio_discarded_at and h.ops.audio_path(jid) is None
    assert source_file(h.paths.job_dir(jid)) is None and (h.paths.job_dir(jid) / ALIGNED).exists()


def test_approve_requires_done(h):
    with pytest.raises(OperationError):
        h.ops.approve(h.enqueue_file(), keep_audio=True)


def test_rerun_transcribe_same_model_replaces_the_note(h):
    jid = finished(h)
    old = h.store.note_for_job(jid)
    h.ops.rerun(jid, JobStage.TRANSCRIBE, h.settings)
    assert h.store.note_for_job(jid) is None and not Path(old.file_path).exists()
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.tracker.count("transcribe") == 2 and h.tracker.count("diarize") == 2
    assert h.store.note_for_job(jid).uuid != old.uuid
    assert len(h.store.recent_notes()) == 1


def test_rerun_transcribe_other_model(h):
    jid = finished(h)
    h.ops.rerun(jid, JobStage.TRANSCRIBE, h.settings, whisper_model="large-v3")
    job = h.run_to_end(jid)
    assert job.whisper_model == "large-v3" and "transcription=large-v3" in h.store.note_for_job(jid).body_md


def test_chapter_rerun_after_discarding_audio(h):
    jid = finished(h)
    h.ops.approve(jid, keep_audio=False)
    with pytest.raises(OperationError):
        h.ops.rerun(jid, JobStage.TRANSCRIBE, h.settings)
    h.ops.rerun(jid, JobStage.SUMMARIZE, h.settings, prompt_version="chapter_v1")
    assert h.run_to_end(jid).stage == JobStage.DONE
    note = h.store.note_for_job(jid)
    assert (note.prompt_version, note.template_version) == ("chapter_v1", "note_template_chapter_v1")
    assert "## Decisions & next steps" in note.body_md
    assert h.tracker.count("transcribe") == 1 and len(h.store.llm_calls(jid)) == 2


def test_rerun_refused_while_running(h):
    with pytest.raises(OperationError):
        h.ops.rerun(h.enqueue_file(), JobStage.SUMMARIZE, h.settings)


def test_retry_mapping(h):
    h.tracker.failures["extract"] = [PermanentError("bad media")]
    jid = finished(h)
    assert h.store.job(jid).stage == JobStage.FAILED
    h.ops.retry(jid, h.settings)
    j = h.store.job(jid)
    assert j.stage == JobStage.INGEST and j.error_message is None and j.retry_count == 1
    assert h.run_to_end(jid).stage == JobStage.DONE
    with pytest.raises(OperationError):
        h.ops.retry(jid, h.settings)


def test_delete_job_removes_everything(h):
    jid = finished(h)
    note = h.store.note_for_job(jid)
    h.ops.delete_job(jid)
    assert h.store.job(jid) is None and h.store.note(note.uuid) is None and h.store.run(jid, "medium") is None
    assert h.store.events(jid) == [] and not Path(note.file_path).exists() and not h.paths.job_dir(jid).exists()
    assert h.store.search("requisitions") == []


def test_delete_refused_while_running(h):
    from conftest import blocking_runner

    jid = h.enqueue_file()
    w = h.worker(lambda s: blocking_runner if s == JobStage.EXTRACT else None)
    w.start()
    h.wait_until(lambda: w.current is not None)
    with pytest.raises(OperationError):
        h.ops.delete_job(jid)
    w.stop()


def test_delete_note_keeps_job_and_transcript(h):
    jid = finished(h)
    note = h.store.note_for_job(jid)
    h.ops.delete_note(note.uuid)
    j = h.store.job(jid)
    assert j.stage == JobStage.DONE and j.note_id is None and not Path(note.file_path).exists()
    assert len(h.ops.transcript(jid)) == 5
    h.ops.rerun(jid, JobStage.SUMMARIZE, h.settings)
    assert h.run_to_end(jid).stage == JobStage.DONE and h.store.note_for_job(jid)


def test_create_validation(h):
    with pytest.raises(OperationError):
        h.ops.create_url_job("not a url", None, "medium", h.settings)
    with pytest.raises(OperationError):
        h.ops.create_url_job("https://x.com/v", None, "huge", h.settings)
    with pytest.raises(OperationError):
        h.ops.create_file_job(str(h.root / "missing.mp4"), None, "medium", False, h.settings)


def test_uploads_sequential_resumable(h):
    data = bytes(range(256)) * 100
    s = h.ops.upload_init("C:\\Users\\me\\Videos\\Team sync.m4a", len(data), "Sync", "small")
    sid = s["session_id"]
    h.ops.upload_chunk(sid, 0, data[:10_000])
    with pytest.raises(OperationError):
        h.ops.upload_chunk(sid, 0, data[:10_000])  # duplicate offset
    with pytest.raises(OperationError):
        h.ops.upload_chunk(sid, 20_000, data[20_000:])  # out of order
    with pytest.raises(OperationError):
        h.ops.upload_complete(sid, h.settings)  # incomplete
    assert h.ops.upload_status(sid)["received_bytes"] == 10_000  # client resumes from here
    h.ops.upload_chunk(sid, 10_000, data[10_000:])
    jid = h.ops.upload_complete(sid, h.settings)
    assert h.ops.upload_complete(sid, h.settings) == jid  # idempotent
    job = h.store.job(jid)
    assert (job.title, job.source_filename, job.whisper_model, job.import_move) == (
        "Sync",
        "Team sync.m4a",
        "small",
        True,
    )
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert (h.paths.job_dir(jid) / "source.m4a").read_bytes() == data
    h.ops.cleanup_uploads()
    assert not any(h.paths.uploads.iterdir())


def test_expired_uploads_are_cleaned(h):
    from datetime import UTC, datetime, timedelta

    sid = h.ops.upload_init("a.mp4", 100, None, "medium")["session_id"]
    assert h.ops.cleanup_uploads(datetime.now(UTC)) == 0
    assert h.ops.cleanup_uploads(datetime.now(UTC) + timedelta(hours=25)) == 1
    assert h.store.upload(sid) is None


def test_library_moved_between_machines(h):
    """Absolute paths from the old machine fall back to Notes/<name> (Windows → Linux move)."""
    from vidnotes_web.paths import note_file

    jid = finished(h)
    note = h.store.note_for_job(jid)
    real = Path(note.file_path)
    windows_path = "C:\\Users\\me\\AppData\\Local\\VidNotes\\Notes\\" + real.name
    assert note_file(h.paths, windows_path) == h.paths.notes / real.name
    with h.store._tx() as c:
        c.execute("UPDATE notes SET file_path = ? WHERE id = ?", (windows_path, note.id))
    h.ops.rerun(jid, JobStage.SUMMARIZE, h.settings)  # removes the old note file through the fallback
    assert not real.exists()
    assert h.run_to_end(jid).stage == JobStage.DONE


def test_upload_complete_is_idempotent_and_checks_the_file(h):
    data = b"\x07" * 1000
    sid = h.ops.upload_init("a.mp4", len(data), None, "small")["session_id"]
    h.ops.upload_chunk(sid, 0, data)
    s = h.store.upload(sid)
    Path(s.storage_path).write_bytes(data[:10])  # truncated on disk behind the counter's back
    with pytest.raises(OperationError) as e:
        h.ops.upload_complete(sid, h.settings)
    assert e.value.status == 400
    Path(s.storage_path).write_bytes(data)
    first = h.ops.upload_complete(sid, h.settings)
    # A second (or concurrent) completion never creates a second job.
    assert h.store.complete_upload(sid, None) == first
    assert h.ops.upload_complete(sid, h.settings) == first
    assert h.store.queue_counts().active == 1


def test_deleting_an_upload_job_before_ingest_removes_the_upload(h):
    data = b"\x07" * 500
    sid = h.ops.upload_init("a.mp4", len(data), None, "small")["session_id"]
    h.ops.upload_chunk(sid, 0, data)
    jid = h.ops.upload_complete(sid, h.settings)
    folder = Path(h.store.upload(sid).storage_path).parent
    assert folder.is_dir()
    h.ops.delete_job(jid)
    assert not folder.exists()
    with pytest.raises(OperationError) as e:
        h.ops.upload_complete(sid, h.settings)  # its job is gone: don't enqueue a missing file
    assert e.value.status == 410


def test_finished_uploads_are_cleaned_after_ingest(h):
    from datetime import UTC, datetime, timedelta

    data = b"\x07" * 500
    sid = h.ops.upload_init("a.mp4", len(data), None, "small")["session_id"]
    h.ops.upload_chunk(sid, 0, data)
    jid = h.ops.upload_complete(sid, h.settings)
    later = datetime.now(UTC) + timedelta(hours=25)
    assert h.ops.cleanup_uploads(later) == 0  # still queued for ingest: kept
    assert h.run_to_end(jid).stage == JobStage.DONE
    assert h.ops.cleanup_uploads(later) == 1
    assert h.store.upload(sid) is None and not any(h.paths.uploads.iterdir())
