"""The web app through FastAPI's test client, on fake engines."""

import re

import pytest
from fastapi.testclient import TestClient

from conftest import Harness
from vidnotes_web.app import Services, create_app
from vidnotes_web.models import JobStage


class FakeStatusGenerator:
    """Wraps the fake generator with the status call the pages use."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.ready = True

    def status(self, model):
        return (
            (True, f"test model {model}")
            if self.ready
            else (False, "The summary model Qwen3 8B (4-bit) isn't imported")
        )

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.fixture
def env(tmp_path):
    h = Harness(tmp_path)
    h.store.save_settings(h.settings)
    from vidnotes_web.speech import SpeechModels

    gen = FakeStatusGenerator(h.generator)
    engines = h.engines
    engines.generator = gen
    from vidnotes_web.worker import Worker

    worker = Worker(h.store, engines, h.paths, h.store.load_settings, slot=h.slot, worker_id="app-test")
    from vidnotes_web.catalog import ModelLifecycle

    services = Services(h.paths, h.store, h.ops, worker, SpeechModels(h.paths), gen, ModelLifecycle(h.paths))
    with TestClient(create_app(services), base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
        yield h, client, services


def finish(h, client, job_id):
    return h.wait_terminal(job_id)


def test_empty_pages_render(env):
    _, c, _ = env
    for url in ["/", "/new", "/jobs", "/jobs?filter=failed", "/search", "/search?q=zebra", "/settings", "/healthz"]:
        r = c.get(url)
        assert r.status_code == 200, url
    assert "No notes yet" in c.get("/").text
    page = c.get("/settings").text
    assert "test model qwen3-8b-bnb-4bit" in page and "unsloth/Qwen3-8B-bnb-4bit" in page


def test_upload_flow_to_note_page(env):
    h, c, _ = env
    data = b"\x07" * 20_000
    s = c.post(
        "/api/uploads",
        json={"filename": "Team sync.m4a", "total_size": len(data), "title": "", "whisper_model": "small"},
    ).json()
    sid = s["session_id"]
    assert c.put(f"/api/uploads/{sid}?offset=0", content=data[:8000]).status_code == 200
    r = c.put(f"/api/uploads/{sid}?offset=0", content=data[:8000])
    assert r.status_code == 409 and "expected offset 8000" in r.json()["detail"]
    assert c.get(f"/api/uploads/{sid}").json()["received_bytes"] == 8000
    assert c.post(f"/api/uploads/{sid}/complete").status_code == 400
    assert c.put(f"/api/uploads/{sid}?offset=8000", content=data[8000:]).json()["received_bytes"] == len(data)
    job_id = c.post(f"/api/uploads/{sid}/complete").json()["job_id"]
    job = finish(h, c, job_id)
    assert job.stage == JobStage.DONE and job.whisper_model == "small"

    jobs = c.get("/jobs").text
    assert "Team sync.m4a" in jobs and "note" in jobs
    page = c.get(f"/jobs/{job_id}").text
    assert "Note ready" in page and page.count('class="step done"') == 7
    uuid = h.store.note_for_job(job_id).uuid
    note = c.get(f"/notes/{uuid}").text
    assert "Budget and Hiring Sync" in note and "AI summary" in note
    assert "## Key points" not in note and "<h2>Key points</h2>" in note  # provenance stripped, Markdown rendered
    assert note.count('class="line spk-') == 5 and "Speaker 1" in note and "Speaker 2" in note
    assert 'id="player"' in note
    assert "Recent notes" in c.get("/").text and "Budget and Hiring Sync" in c.get("/").text

    audio = c.get(f"/notes/{uuid}/audio", headers={"Range": "bytes=10-19"})
    assert (
        audio.status_code == 206
        and audio.headers["content-range"].startswith("bytes 10-19/")
        and len(audio.content) == 10
    )
    md = c.get(f"/notes/{uuid}/markdown")
    assert (
        md.status_code == 200
        and md.text.startswith("# Budget and Hiring Sync")
        and "attachment" in md.headers["content-disposition"]
    )

    hits = c.get("/search?q=requisitions").text
    assert "Transcript at 0:18" in hits


def test_actions_redirect_instead_of_showing_json(env):
    h, c, _ = env
    job_id = h.enqueue_file()
    finish(h, c, job_id)
    uuid = h.store.note_for_job(job_id).uuid
    r = c.post(f"/jobs/{job_id}/approve", data={"keep_audio": "true", "next": f"/notes/{uuid}"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/notes/{uuid}"
    assert h.store.job(job_id).approved_at
    c.post(f"/jobs/{job_id}/approve", data={"keep_audio": "false", "next": f"/notes/{uuid}"})
    assert c.get(f"/notes/{uuid}/audio").status_code == 410
    assert "Audio discarded." in c.get(f"/notes/{uuid}").text

    r = c.post(
        f"/jobs/{job_id}/rerun",
        data={"from_stage": "summarize", "prompt_version": "chapter_v1"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    finish(h, c, job_id)
    note = h.store.note_for_job(job_id)
    assert note.prompt_version == "chapter_v1"
    assert "Chapter summary" in c.get(f"/notes/{note.uuid}").text

    r = c.post(
        f"/jobs/{job_id}/rerun", data={"from_stage": "transcribe", "whisper_model": "tiny"}, follow_redirects=False
    )
    assert "error=" in r.headers["location"]  # audio discarded

    r = c.post(f"/notes/{note.uuid}/delete", follow_redirects=False)
    assert r.headers["location"].startswith("/?msg=")
    r = c.post(f"/jobs/{job_id}/delete", follow_redirects=False)
    assert r.headers["location"].startswith("/jobs?msg=") and h.store.job(job_id) is None


def test_url_form_and_validation(env):
    h, c, _ = env
    r = c.post("/jobs", data={"url": "ftp://nope", "title": "", "whisper_model": "medium"}, follow_redirects=False)
    assert r.headers["location"].startswith("/new?error=")
    r = c.post(
        "/jobs", data={"url": "https://example.com/v", "title": "", "whisper_model": "medium"}, follow_redirects=False
    )
    job_id = int(re.search(r"/jobs/(\d+)", r.headers["location"]).group(1))
    assert finish(h, c, job_id).title == "Fetched Title"


def test_failed_job_page_and_retry(env):
    h, c, _ = env
    from vidnotes_web.errors import PermanentError

    h.tracker.failures["extract"] = [PermanentError("ffmpeg failed: bad data")]
    job_id = h.enqueue_file()
    finish(h, c, job_id)
    page = c.get(f"/jobs/{job_id}").text
    assert "Failed at extract audio: ffmpeg failed: bad data" in page and "Retry job" in page
    assert 'class="step failed"' in page
    assert "1 failed" in c.get("/").text or "failed" in c.get("/").text
    c.post(f"/jobs/{job_id}/retry")
    assert finish(h, c, job_id).stage == JobStage.DONE


def test_settings_form(env):
    h, c, _ = env
    r = c.post("/settings", data={"llm.model_id": "qwen3-4b-bnb-4bit", "llm.context_tokens": "12288", "whisper.default_model": "large-v3",
                                  "diarizer.threshold": "0.7", "display.timezone": "UTC"}, follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith("/settings?msg=")
    s = h.store.load_settings()
    assert (
        s.llm.model_id,
        s.llm.context_tokens,
        s.whisper.default_model,
        s.diarizer.threshold,
        s.diarizer.enabled,
    ) == (
        "qwen3-4b-bnb-4bit",
        12288,
        "large-v3",
        0.7,
        False,
    )
    r = c.post("/settings", data={"llm.context_tokens": "lots"}, follow_redirects=False)
    assert "error=" in r.headers["location"]


def test_event_stream(env):
    h, c, services = env
    services.worker.stop()  # deterministic: append events by hand
    job_id = h.store.enqueue(
        __import__("vidnotes_web.models", fromlist=["NewJob"]).NewJob(title="t", source_kind="upload")
    )
    from vidnotes_web.models import EventType

    h.store.append_event(job_id, JobStage.INGEST, EventType.START)
    h.store.append_event(job_id, JobStage.INGEST, EventType.PROGRESS, 50.0, "Halfway")
    h.store.complete_stage(job_id, JobStage.PERSIST, JobStage.DONE, {"cached": False})
    with c.stream("GET", "/api/events?after=0") as r:
        lines = []
        for line in r.iter_lines():
            lines.append(line)
            if line.startswith("event: done"):
                break
    text = "\n".join(lines)
    assert (
        "event: stage_start" in text
        and "event: progress" in text
        and '"message": "Halfway"' in text
        and "event: done" in text
    )
    assert re.search(r"^id: \d+$", text, re.M)


def test_model_import_form_rejects_wrong_folders(env):
    h, c, services = env
    r = c.post("/settings/models/llm", data={"action": "import", "folder": str(h.root)}, follow_redirects=False)
    assert "error=" in r.headers["location"] and "config.json" in r.headers["location"]
    (h.root / "config.json").write_text('{"model_type":"llama"}')
    r = c.post("/settings/models/llm", data={"action": "import", "folder": str(h.root)}, follow_redirects=False)
    assert "support" in r.headers["location"]
    assert "Summaries can" not in c.get("/new").text
    services.generator.ready = False
    page = c.get("/new").text
    assert "isn&#39;t imported" in page and "Summaries can" in page and "data-blocked=1" in page


# --- request guard, model ids, settings validation ------------------------------------------------


def test_cross_site_posts_are_refused(env):
    h, c, _ = env
    jid = h.enqueue_file()
    h.wait_terminal(jid)
    for headers in (
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Referer": "https://evil.example/page"},
    ):
        r = c.post(f"/jobs/{jid}/delete", headers=headers, follow_redirects=False)
        assert r.status_code == 403, headers
    assert h.store.job(jid) is not None
    ok = {"Origin": "http://127.0.0.1:8800", "Sec-Fetch-Site": "same-origin"}
    assert c.post(f"/jobs/{jid}/delete", headers=ok, follow_redirects=False).status_code == 303
    assert h.store.job(jid) is None


def test_unknown_host_names_are_refused(env):
    _, c, _ = env
    assert c.get("/", headers={"Host": "evil.example"}).status_code == 400
    for host in ("localhost:8800", "192.168.1.20:8800", "[::1]:8800", "100.101.102.103"):
        assert c.get("/healthz", headers={"Host": host}).status_code == 200, host


def test_allowed_hosts_from_the_environment():
    from vidnotes_web.guard import default_allowed_hosts, host_allowed

    allowed = default_allowed_hosts({"VIDNOTES_ALLOWED_HOSTS": "vidnotes.home, Studio.lan"})
    assert host_allowed("vidnotes.home:8800", allowed) and host_allowed("studio.lan", allowed)
    assert not host_allowed("8.8.8.8", allowed) and not host_allowed("", allowed)


def test_model_remove_rejects_paths(env, tmp_path):
    h, c, _ = env
    victim = h.paths.root / "victim"
    victim.mkdir()
    for model_id in ("../../victim", str(victim), "../llm"):
        r = c.post("/settings/models/llm", data={"action": "remove", "model_id": model_id}, follow_redirects=False)
        assert "error=" in r.headers["location"], model_id
    assert victim.is_dir()
    from vidnotes_web.catalog import ModelImportError, ModelLifecycle

    with pytest.raises(ModelImportError):
        ModelLifecycle(h.paths).folder("../victim")
    r = c.post("/settings/models/llm", data={"action": "remove", "model_id": "qwen3-1.7b"}, follow_redirects=False)
    assert "error=" not in r.headers["location"]  # a catalog model that isn't installed: nothing to do


def test_model_remove_refused_while_a_job_runs(env):
    _, c, services = env
    from datetime import UTC, datetime

    from vidnotes_web.worker import CurrentStage

    services.worker.current = CurrentStage(1, JobStage.SUMMARIZE, datetime.now(UTC))
    try:
        r = c.post("/settings/models/speaker", data={"action": "remove"}, follow_redirects=False)
        assert "error=" in r.headers["location"]
    finally:
        services.worker.current = None


def test_settings_reject_out_of_range_values(env):
    h, c, _ = env
    before = h.store.load_settings()
    for field, value in (
        ("llm.model_id", "../../somewhere"),
        ("whisper.default_model", "huge"),
        ("worker.poll_interval_s", "0"),
        ("llm.context_tokens", "100"),
        ("display.timezone", "Mars/Olympus"),
        ("whisper.device", "tpu"),
    ):
        r = c.post("/settings", data={field: value}, follow_redirects=False)
        assert "error=" in r.headers["location"], field
    assert h.store.load_settings() == before


def test_approve_redirect_stays_on_site(env):
    h, c, _ = env
    jid = h.enqueue_file()
    h.wait_terminal(jid)
    for target in ("//evil.example/x", "/\\evil.example", "https://evil.example"):
        r = c.post(f"/jobs/{jid}/approve", data={"keep_audio": "true", "next": target}, follow_redirects=False)
        assert r.headers["location"].startswith(f"/jobs/{jid}"), target
    r = c.post(f"/jobs/{jid}/approve", data={"keep_audio": "true", "next": "/"}, follow_redirects=False)
    assert r.headers["location"] == "/"


def test_upload_api_validates_input(env):
    h, c, _ = env
    assert c.post("/api/uploads", json=["not", "an", "object"]).status_code == 422
    assert c.post("/api/uploads", json={"filename": "a.mp4", "total_size": "lots"}).status_code == 422
    sid = c.post("/api/uploads", json={"filename": "a.mp4", "total_size": 20 * 1024 * 1024}).json()["session_id"]
    big = b"\x00" * (8 * 1024 * 1024 + 1)
    assert c.put(f"/api/uploads/{sid}?offset=0", content=big).status_code == 413
    assert h.store.upload(sid).received_bytes == 0
