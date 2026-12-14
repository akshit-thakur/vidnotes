import sqlite3

import pytest

from vidnotes_web.models import KeyPoint, NewJob, NewNote, SourceKind, TranscriptSegment, WhisperOutput
from vidnotes_web.settings import Settings
from vidnotes_web.store import NewerDatabaseError, Store


def test_schema_and_checks():
    s = Store(":memory:")
    names = {r[0] for r in s._all("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "jobs",
        "job_events",
        "transcription_runs",
        "notes",
        "notes_fts",
        "transcript_fts",
        "llm_calls",
        "settings",
        "upload_sessions",
    } <= names
    jid = s.enqueue(NewJob(title="t", source_kind=SourceKind.UPLOAD))
    with pytest.raises(sqlite3.IntegrityError), s._tx() as c:
        c.execute("UPDATE jobs SET stage = 'bogus' WHERE id = ?", (jid,))


def test_claim_fifo_and_reclaim():
    s = Store(":memory:")
    a = s.enqueue(NewJob(title="a", source_kind=SourceKind.UPLOAD))
    b = s.enqueue(NewJob(title="b", source_kind=SourceKind.UPLOAD))
    assert s.claim_next("w1").id == a
    assert s.claim_next("w2").id == b
    assert s.claim_next("w3") is None
    assert {j.id for j in s.reclaim_abandoned()} == {a, b}
    assert s.queue_counts().active == 2


def test_fail_and_complete():
    s = Store(":memory:")
    jid = s.enqueue(NewJob(title="a", source_kind=SourceKind.UPLOAD))
    s.claim_next("w")
    e = s.complete_stage(jid, "ingest", "extract", {"cached": False})
    assert e.details == {"cached": False} and s.job(jid).stage == "extract"
    s.fail_stage(jid, "extract", "boom")
    j = s.job(jid)
    assert (j.stage, j.error_stage, j.error_message, j.retry_count, j.claimed_at) == (
        "failed",
        "extract",
        "boom",
        1,
        None,
    )


def test_notes_fts_and_search():
    s = Store(":memory:")
    jid = s.enqueue(NewJob(title="a", source_kind=SourceKind.UPLOAD))
    s.upsert_transcription(
        jid,
        "medium",
        WhisperOutput(language="en", duration_seconds=1, segments=[TranscriptSegment(start=0, end=1, text="x")]),
    )
    run = s.run(jid, "medium")
    note = s.insert_note(NewNote(jid, run.id, "summarize_v1", "m", "Quarterly 50% Review", "Margins improved considerably.", "Good quarter",
                                 [KeyPoint(text="k", timestamp=1)], [], {"SPEAKER_01": "d"}, "/tmp/x.md"))  # fmt: skip
    assert note.template_version == "note_template_v1" and s.job(jid).note_id == note.id
    assert len(s.search("margins")) == 1 and len(s.search("improve")) == 1
    assert len(s.search("50%")) == 1 and len(s.search("good quarter")) == 1
    s.delete_note(note.id)
    assert s.search("margins") == [] and s.job(jid).note_id is None


def test_settings_roundtrip():
    s = Store(":memory:")
    cfg = s.load_settings()
    cfg.llm.model_id = "qwen3-4b-bnb-4bit"
    s.save_settings(cfg)
    assert s.load_settings().llm.model_id == "qwen3-4b-bnb-4bit"
    assert isinstance(cfg, Settings)


def test_newer_database_refused(tmp_path):
    path = str(tmp_path / "x.sqlite")
    Store(path).close()
    c = sqlite3.connect(path)
    c.execute("INSERT INTO schema_migrations VALUES ('v99-future')")
    c.commit()
    c.close()
    with pytest.raises(NewerDatabaseError):
        Store(path)


def test_fail_if_unclaimed_and_done_releases_the_claim():
    s = Store(":memory:")
    a = s.enqueue(NewJob(title="a", source_kind=SourceKind.UPLOAD))
    b = s.enqueue(NewJob(title="b", source_kind=SourceKind.UPLOAD))
    assert s.claim_next("w").id == a
    assert s.fail_if_unclaimed(a, "Cancelled by user") is None  # claimed: left alone
    assert s.job(a).stage == "ingest"
    assert s.fail_if_unclaimed(b, "Cancelled by user") is not None
    assert (s.job(b).stage, s.job(b).error_stage) == ("failed", "ingest")
    assert s.fail_if_unclaimed(b, "again") is None  # already terminal
    s.complete_stage(a, "persist", "done", None)
    job = s.job(a)
    assert job.stage == "done" and job.claimed_at is None and job.completed_at is not None


def test_reclaim_clears_stale_claims_on_finished_jobs():
    s = Store(":memory:")
    a = s.enqueue(NewJob(title="a", source_kind=SourceKind.UPLOAD))
    s.claim_next("w")
    s._conn.execute("UPDATE jobs SET stage = 'done' WHERE id = ?", (a,))  # crash before the claim was released
    assert s.reclaim_abandoned() == []
    job = s.job(a)
    assert job.claimed_at is None and job.completed_at is not None
