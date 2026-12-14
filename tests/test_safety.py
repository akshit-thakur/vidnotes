"""Data loss and security: one process per library, files and claims, machine settings."""

import shutil
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from conftest import Harness
from vidnotes_web.lock import HELD_MESSAGE, LibraryLock, LibraryLocked
from vidnotes_web.models import JobStage
from vidnotes_web.operations import OperationError
from vidnotes_web.paths import DataPaths, note_file
from vidnotes_web.store import Store
from vidnotes_web.tools import tool_path_problem


@pytest.fixture
def h(tmp_path):
    return Harness(tmp_path)


def finish(h, job_id):
    w = h.worker()
    w.start()
    try:
        return h.wait_terminal(job_id)
    finally:
        w.stop()


def test_library_lock_has_one_holder(tmp_path):
    first = LibraryLock(tmp_path)
    with pytest.raises(LibraryLocked):
        LibraryLock(tmp_path)
    first.release()
    LibraryLock(tmp_path).release()


def test_second_serve_exits_without_touching_a_claim(tmp_path):
    paths = DataPaths(tmp_path)
    paths.create()
    store = Store(str(paths.database))
    media = tmp_path / "a.mp3"
    media.write_bytes(b"x")
    from vidnotes_web.operations import Operations
    from vidnotes_web.settings import Settings

    job_id = Operations(store, paths).create_file_job(str(media), None, "tiny", False, Settings())
    store.claim_next("first-instance")
    lock = LibraryLock(paths.root)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "vidnotes_web", "serve", "--data-dir", str(paths.root), "--port", "8111"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        lock.release()
    assert r.returncode != 0 and HELD_MESSAGE in r.stdout
    assert store.job(job_id).claimed_by == "first-instance"
    store.close()


def test_delete_job_racing_a_claim_deletes_nothing(h, monkeypatch):
    job_id = h.enqueue_file()
    folder = h.paths.job_dir(job_id)
    folder.mkdir(parents=True)
    (folder / "source.mp4").write_bytes(b"x")
    real = h.store.note_for_job

    def claim_then_read(jid):  # the worker claims between the check and the delete
        h.store.claim_next("worker")
        return real(jid)

    monkeypatch.setattr(h.store, "note_for_job", claim_then_read)
    with pytest.raises(OperationError):
        h.ops.delete_job(job_id)
    assert h.store.job(job_id) is not None and (folder / "source.mp4").exists()


def test_a_second_retry_changes_nothing(h):
    job_id = h.enqueue_file()
    h.store.fail_stage(job_id, JobStage.EXTRACT, "bad")
    h.ops.retry(job_id, h.settings)
    h.store.claim_next("worker")
    with pytest.raises(OperationError):
        h.ops.retry(job_id, h.settings)
    assert h.store.job(job_id).claimed_by == "worker"
    assert not h.store.reset_for_retry(job_id, JobStage.INGEST)
    assert h.store.reset_for_rerun(job_id, JobStage.SUMMARIZE, None, None) == (False, None)


def test_ingest_resumes_from_a_stranded_partial(h):
    media = h.media("talk.mp4")
    job_id = h.ops.create_file_job(str(media), None, "medium", True, h.settings)
    folder = h.paths.job_dir(job_id)
    folder.mkdir(parents=True)
    shutil.move(str(media), folder / "source.mp4.partial")
    job = finish(h, job_id)
    assert job.stage == JobStage.DONE, job.error_message
    assert (folder / "source.mp4").exists()


def test_deleting_a_note_in_a_copied_library_leaves_the_original(h, tmp_path):
    job_id = h.enqueue_file()
    finish(h, job_id)
    note = h.store.note_for_job(job_id)
    original = note_file(h.paths, note.file_path)
    copy = DataPaths(tmp_path / "copy")
    shutil.copytree(h.paths.root, copy.root)
    h.ops.paths = copy  # same database rows, which still hold the original's absolute paths
    h.ops.delete_note(note.uuid)
    assert original.exists() and not (copy.notes / original.name).exists()


def test_tool_paths_must_be_the_named_tool_outside_the_library(tmp_path):
    library = tmp_path / "lib"
    library.mkdir()
    good = tmp_path / "ffmpeg"
    good.write_text("x")
    assert tool_path_problem("ffmpeg", str(good), library) is None
    assert tool_path_problem("ffmpeg", "", library) is None
    assert tool_path_problem("ffmpeg", "/bin/sh", library)
    assert tool_path_problem("ffmpeg", str(tmp_path / "missing" / "ffmpeg"), library)
    inside = library / "ffmpeg"
    inside.write_text("x")
    assert tool_path_problem("ffmpeg", str(inside), library)


class _Generator:
    def __init__(self, inner):
        self.inner = inner

    def status(self, model):
        return True, "ok"

    def __getattr__(self, name):
        return getattr(self.inner, name)


def client(tmp_path, address):
    from vidnotes_web.app import Services, create_app
    from vidnotes_web.catalog import ModelLifecycle
    from vidnotes_web.speech import SpeechModels

    h = Harness(tmp_path)
    h.store.save_settings(h.settings)
    s = Services(
        h.paths, h.store, h.ops, h.worker(), SpeechModels(h.paths), _Generator(h.generator), ModelLifecycle(h.paths)
    )
    c = TestClient(
        create_app(s, start_worker=False), base_url="http://127.0.0.1:8800", client=(address, 50000),
        follow_redirects=False,
    )  # fmt: skip
    return h, c


def test_another_device_cannot_change_the_pcs_settings(tmp_path):
    h, c = client(tmp_path, "192.168.1.5")
    assert c.post("/settings", data={"tools.ffmpeg_path": "/tmp/evil"}).status_code == 403
    assert h.store.load_settings().tools.ffmpeg_path == ""
    for kind, data in (
        ("llm", {"action": "import", "folder": "/tmp"}),
        ("whisper", {"action": "remove", "size": "tiny"}),
    ):
        assert c.post(f"/settings/models/{kind}", data=data).status_code == 403
    page = c.get("/settings").text
    assert 'name="tools.ffmpeg_path" disabled' in page and 'name="folder"' not in page
    # Everything else still saves from there.
    assert c.post("/settings", data={"whisper.default_model": "small"}).status_code == 303
    assert h.store.load_settings().whisper.default_model == "small"


def test_a_local_post_cannot_name_another_program(tmp_path):
    h, c = client(tmp_path, "127.0.0.1")
    r = c.post("/settings", data={"tools.ffmpeg_path": "/bin/sh"})
    assert r.status_code == 303 and "error=" in r.headers["location"]
    assert h.store.load_settings().tools.ffmpeg_path == ""


def test_upload_extensions_are_limited(h):
    from vidnotes_web.text import source_extension

    assert source_extension("x.exe ") == ".bin" and source_extension("x." + "a" * 20) == ".bin"


# --- logic edge cases -----------------------------------------------------------------------------


def test_cancel_while_claiming_is_kept(h):
    import threading

    job_id = h.enqueue_file()
    real = h.store.claim_next
    claimed = threading.Event()

    def slow_claim(worker_id):
        job = real(worker_id)
        if job:
            claimed.set()
            threading.Event().wait(0.3)  # the cancel arrives while the claim is still being published
        return job

    h.store.claim_next = slow_claim
    w = h.worker()
    w.start()
    try:
        assert claimed.wait(5)
        w.cancel(job_id)
        job = h.wait_terminal(job_id)
    finally:
        w.stop()
    assert job.stage == JobStage.FAILED and job.error_message == "Cancelled by user"


def test_persist_takes_over_the_file_a_crash_left(h):
    job_id = h.enqueue_file()
    finish(h, job_id)
    note = h.store.note_for_job(job_id)
    h.store.delete_note(note.id)  # as if the app died before recording it
    h.store.fail_stage(job_id, JobStage.PERSIST, "crash")
    h.store.reset_for_retry(job_id, JobStage.PERSIST)
    finish(h, job_id)
    assert [p.name for p in h.paths.notes.iterdir()] == [note_file(h.paths, note.file_path).name]


def test_rerun_uses_the_model_chosen_now_and_needs_it_imported(h):
    job_id = h.enqueue_file()
    finish(h, job_id)
    h.settings.llm.model_id = "qwen3-4b-bnb-4bit"
    h.ops.model_problem = lambda _: "The summary model isn't imported"
    with pytest.raises(OperationError, match="isn't imported"):
        h.ops.rerun(job_id, JobStage.SUMMARIZE, h.settings)
    assert h.store.note_for_job(job_id) is not None
    h.ops.model_problem = lambda _: None
    h.ops.rerun(job_id, JobStage.SUMMARIZE, h.settings)
    assert h.store.job(job_id).summarize_model == "qwen3-4b-bnb-4bit"


def test_transcribe_again_needs_audio(h):
    h.tracker.failures["extract"] = [RuntimeError("bad media")]
    job_id = h.enqueue_file()
    finish(h, job_id)
    with pytest.raises(OperationError, match="no audio"):
        h.ops.rerun(job_id, JobStage.TRANSCRIBE, h.settings)


def test_the_repair_prompt_stays_in_the_context(h):
    from vidnotes_web.llm import StructuredClient
    from vidnotes_web.text import output_contract

    client = StructuredClient(h.generator, h.store.record_llm_call)
    client.prompt_limit = 1000
    prompt = client.repair_within_limit("Summarize.", "bad", "x" * 40_000, "m")
    assert h.generator.count_tokens(prompt, "m") <= 1000
    client.prompt_limit = 1
    assert client.repair_within_limit("Summarize.", "bad", "x" * 40_000, "m") == output_contract("Summarize.")


def test_import_recovery(tmp_path):
    from vidnotes_web.catalog import ModelLifecycle

    life = ModelLifecycle(DataPaths(tmp_path))
    for name in (".import-abc", ".old~qwen3-4b-bnb-4bit~1", ".old~qwen3-8b-bnb-4bit~2", "qwen3-8b-bnb-4bit"):
        (life.root / name).mkdir(parents=True)
    life.recover()
    assert sorted(p.name for p in life.root.iterdir()) == ["qwen3-4b-bnb-4bit", "qwen3-8b-bnb-4bit"]


def test_environment_overrides_are_not_stored(h, monkeypatch):
    from vidnotes_web.settings import Settings

    h.store.save_settings(Settings())
    monkeypatch.setenv("VIDNOTES_WORKER__TRANSIENT_RETRY_ATTEMPTS", "9")
    loaded = h.store.load_settings()
    assert loaded.worker.transient_retry_attempts == 9
    loaded.whisper.default_model = "small"
    h.store.save_settings(loaded)
    monkeypatch.delenv("VIDNOTES_WORKER__TRANSIENT_RETRY_ATTEMPTS")
    stored = h.store.load_settings()
    assert stored.worker.transient_retry_attempts == 3 and stored.whisper.default_model == "small"


def test_speakers_are_numbered_by_first_appearance():
    from vidnotes_web.models import AlignedSegment
    from vidnotes_web.text import transcript_lines

    rows = transcript_lines(
        [AlignedSegment(start=i, end=i + 1, text="x", speaker_id=s) for i, s in enumerate(["SPEAKER_02", "SPEAKER_00"])]
    )
    assert [(r["speaker"], r["color"]) for r in rows] == [("Speaker 1", 0), ("Speaker 2", 1)]


def test_the_model_is_released_before_an_out_of_memory_retry(h):
    import weakref

    from vidnotes_web.errors import classify
    from vidnotes_web.stages import StageResult

    refs, released = [], []

    class Model:
        pass

    def runner(job, ctx):
        if refs:
            released.append(refs[0]() is None)
            return StageResult(JobStage.INGEST, JobStage.DONE)
        model = Model()
        refs.append(weakref.ref(model))
        try:
            raise RuntimeError("CUDA out of memory")
        except RuntimeError as exc:
            raise classify(exc) from exc  # as the engines do

    job_id = h.enqueue_file()
    w = h.worker(lambda _: runner)
    w.start()
    try:
        h.wait_terminal(job_id)
    finally:
        w.stop()
    assert released == [True]


def test_stop_waits_at_most_ten_seconds():
    import inspect

    from vidnotes_web.worker import Worker

    assert inspect.signature(Worker.stop).parameters["timeout"].default == 10.0


def test_transcript_falls_back_to_the_latest_run(h):
    job_id = h.enqueue_file()
    finish(h, job_id)
    h.store.upsert_transcription(job_id, "tiny", h.engines.transcriber.transcribe(None, "tiny", lambda *a: None, None))
    h.store._conn.execute("UPDATE jobs SET whisper_model = 'tiny' WHERE id = ?", (job_id,))
    # The current model's run has no aligned text yet and is older than the finished one.
    h.store._conn.execute(
        "UPDATE transcription_runs SET transcribed_at = '2000-01-01T00:00:00.000Z' WHERE whisper_model = 'tiny'"
    )
    assert h.ops.transcript(job_id)


def test_a_locked_file_is_deleted_later(h):
    job_id = h.enqueue_file()
    finish(h, job_id)
    audio = h.paths.job_dir(job_id) / "audio.wav"
    real, failures = h.ops.unlink, [True]

    def locked_once(path):
        if path.name == "audio.wav" and failures:
            failures.pop()
            raise PermissionError("in use")
        real(path)

    h.ops.unlink = locked_once
    h.ops.approve(job_id, keep_audio=False)
    assert h.store.job(job_id).audio_discarded_at is not None and audio.exists()
    h.ops.retry_deletes()
    assert not audio.exists()


def test_a_locked_note_file_is_deleted_later_unless_the_name_is_reused(h):
    job_id = h.enqueue_file()
    finish(h, job_id)
    note = h.store.note_for_job(job_id)
    path = note_file(h.paths, note.file_path)
    real = h.ops.unlink

    def locked(_):
        raise PermissionError("in use")

    h.ops.unlink = locked
    h.ops.delete_note(note.uuid)
    assert path.exists()
    h.ops.unlink = real
    h.ops.retry_deletes()
    assert not path.exists()


def test_uploads_need_free_space(h, monkeypatch):
    import collections
    import shutil as sh

    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(sh, "disk_usage", lambda _: usage(10, 10, 1024**3))
    with pytest.raises(OperationError, match="free disk space"):
        h.ops.upload_init("a.mp3", 10, None, "tiny")


def test_pages_cannot_be_framed_or_load_remote_images(tmp_path):
    _, c = client(tmp_path, "127.0.0.1")
    r = c.get("/")
    assert r.headers["x-frame-options"] == "DENY"
    policy = r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in policy and "img-src 'self' data:" in policy


def test_note_bodies_keep_only_web_links():
    from vidnotes_web.app import _md

    html = _md.render(
        "[a](https://x.example) [b](shortcuts://run) [c](file:///etc/hosts) ![pic](https://x.example/i.png) <myapp://go>"
    )
    assert html.count("<a ") == 1 and 'href="https://x.example"' in html
    assert "<img" not in html and "pic" in html and "shortcuts://" not in html


def test_the_sign_in_task_has_no_time_limit_and_units_find_user_tools(monkeypatch):
    from vidnotes_web.cli import _serve_command, quiet_without_console, systemd_unit, task_xml

    xml = task_xml(["C:\\py\\pythonw.exe", "-m", "vidnotes_web", "serve"], "PC\\me")
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml and "PC\\me" in xml
    import argparse
    import xml.etree.ElementTree as ET

    ET.fromstring(xml.encode("utf-16"))
    monkeypatch.setenv("VIDNOTES_ALLOWED_HOSTS", "nas.home")
    command = _serve_command(argparse.Namespace(host="0.0.0.0", port=8800, data_dir=None), windowless=False)
    assert command[-2:] == ["--allowed-hosts", "nas.home"]
    unit = systemd_unit(command)
    assert "%h/.local/bin" in unit and "--allowed-hosts nas.home" in unit
    env: dict[str, str] = {}
    quiet_without_console(None, env)
    assert env["TQDM_DISABLE"] == "1"


def test_start_at_login_writes_nothing_on_a_mac(monkeypatch, tmp_path, capsys):
    """On a Mac `startup` writes nothing and says to run `serve`."""
    import argparse

    from vidnotes_web import cli

    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli.Path, "home", staticmethod(lambda: tmp_path))
    args = argparse.Namespace(action="install", host="127.0.0.1", port=8800, data_dir=None)
    assert cli.cmd_startup(args) == 1
    assert not any(tmp_path.rglob("*"))
    assert "vidnotes-web serve" in capsys.readouterr().out


def test_the_linux_library_follows_xdg(monkeypatch, tmp_path):
    from vidnotes_web import paths

    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setattr(paths.Path, "home", staticmethod(lambda: tmp_path))
    assert paths.default_root({}) == tmp_path / ".local" / "share" / "vidnotes"
    assert paths.default_root({"XDG_DATA_HOME": str(tmp_path / "data")}) == tmp_path / "data" / "vidnotes"


def test_a_speaker_unpack_an_older_version_cut_off_is_downloaded_again(tmp_path, monkeypatch):
    """Older versions unpacked an archive and removed it last, so a leftover archive means the model
    beside it may be cut off."""
    from vidnotes_web import speech

    models = speech.SpeechModels(DataPaths(tmp_path))
    models.segmentation_model.parent.mkdir(parents=True)
    models.segmentation_model.write_bytes(b"half")
    models.embedding_model.write_bytes(b"x")
    archive = models.paths.speaker_models / "segmentation.tar.bz2"
    archive.write_bytes(b"old")
    assert not models.speaker_present

    fetched = []

    def download(url, sha256, dest, progress, message):
        fetched.append(dest.name)
        dest.write_bytes(b"whole")

    monkeypatch.setattr(speech, "_download", download)
    models.ensure_speaker()
    assert fetched == ["model.onnx", "wespeaker_en_voxceleb_resnet34_LM.onnx"]
    assert not archive.exists()
    assert models.speaker_present and models.segmentation_model.read_bytes() == b"whole"
