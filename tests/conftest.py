"""Test fixtures (tests/fixtures) and fake engines."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from vidnotes_web.errors import Cancelled, PipelineError
from vidnotes_web.llm import Generation
from vidnotes_web.models import JobStage, SpeakerSegment, WhisperOutput
from vidnotes_web.operations import Operations
from vidnotes_web.paths import DataPaths
from vidnotes_web.settings import Settings
from vidnotes_web.stages import Engines, ModelSlot
from vidnotes_web.store import Store
from vidnotes_web.worker import Worker

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture_text(path: str) -> str:
    return (FIXTURES / path).read_text(encoding="utf-8")


def whisper_fixture(name: str = "30s_two_speakers") -> WhisperOutput:
    return WhisperOutput.model_validate_json(fixture_text(f"whisper/{name}.json"))


def diarized_fixture(name: str = "30s_two_speakers") -> list[SpeakerSegment]:
    return [SpeakerSegment.model_validate(x) for x in json.loads(fixture_text(f"diarized/{name}.json"))]


DEFAULT_REPLY = json.dumps(
    {
        "derived_title": "Budget and Hiring Sync",
        "tldr": "The team covered the budget and hiring.",
        "key_points": [
            {"text": "Budget is under target.", "timestamp": 12.6},
            {"text": "Two requisitions remain open.", "timestamp": None},
        ],
        "action_items": [{"text": "Close the open requisitions.", "owner": "SPEAKER_01", "due": None}],
        "speaker_summary": {"SPEAKER_00": "Ran the meeting.", "SPEAKER_01": "Covered the agenda."},
    }
)


@pytest.fixture(autouse=True)
def nvidia_machine(request, monkeypatch):
    """Tests exercise the NVIDIA paths wherever they run; the MLX tests switch this back on.
    Live tests use the machine as it is."""
    if request.node.get_closest_marker("live"):
        return
    for module in ("hardware", "catalog", "llm", "speech", "app"):
        monkeypatch.setattr(f"vidnotes_web.{module}.apple_silicon", lambda: False)


class Tracker:
    """Counts engine calls and detects two models resident at once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.counts: dict[str, int] = {}
        self.resident: set[str] = set()
        self.overlap = False
        self.failures: dict[str, list[Exception]] = {}

    def call(self, name: str) -> None:
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + 1
            if self.failures.get(name):
                raise self.failures[name].pop(0)

    def load(self, name: str) -> None:
        with self.lock:
            if self.resident:
                self.overlap = True
            self.resident.add(name)

    def unload(self, name: str) -> None:
        with self.lock:
            self.resident.discard(name)

    def count(self, name: str) -> int:
        return self.counts.get(name, 0)


class FakeExtractor:
    def __init__(self, t: Tracker) -> None:
        self.t = t

    def extract_audio(self, src, dst, cancel) -> None:
        self.t.call("extract")
        Path(dst).write_bytes(b"\x01" * 64)

    def probe_duration(self, src, cancel) -> float:
        return 29.96


class FakeFetcher:
    def __init__(self, t: Tracker) -> None:
        self.t = t

    def fetch_audio(self, url, directory, cancel):
        self.t.call("fetch")
        p = Path(directory) / "source.opus"
        p.write_bytes(b"\x02" * 32)
        return p, "Fetched Title"


class FakeTranscriber:
    def __init__(self, t: Tracker) -> None:
        self.t = t

    def transcribe(self, audio, size, progress, cancel) -> WhisperOutput:
        self.t.load("whisper")
        progress(0.5, "Transcribing")
        self.t.call("transcribe")
        return whisper_fixture()

    def unload(self) -> None:
        self.t.unload("whisper")


class FakeDiarizer:
    def __init__(self, t: Tracker) -> None:
        self.t = t

    def diarize(self, audio, progress, cancel):
        self.t.load("speaker")
        self.t.call("diarize")
        return diarized_fixture()

    def unload(self) -> None:
        self.t.unload("speaker")


class FakeGenerator:
    """Queued replies (str or Exception), then a valid default summary. ~4 characters per token."""

    def __init__(self, t: Tracker, replies: list | None = None, window: int = 40960) -> None:
        self.t, self.replies, self.window, self.prompts = t, list(replies or []), window, []

    def context_window(self, model: str) -> int:
        return self.window

    def count_tokens(self, text: str, model: str) -> int:
        return len(text) // 4

    def generate(self, prompt, model, max_tokens, cancel) -> Generation:
        self.t.load("llm")
        self.t.call("generate")
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else DEFAULT_REPLY
        if isinstance(reply, Exception):
            raise reply
        return Generation(reply, len(prompt) // 4, len(reply) // 4, 5, "stop")

    def unload(self) -> None:
        self.t.unload("llm")


def blocking_runner(job, ctx):
    while not ctx.cancel.is_set:
        time.sleep(0.02)
    raise Cancelled()


class Harness:
    def __init__(self, root: Path, replies: list | None = None) -> None:
        self.root = root
        self.paths = DataPaths(root / "lib")
        self.paths.create()
        self.store = Store(":memory:")
        self.tracker = Tracker()
        self.generator = FakeGenerator(self.tracker, replies)
        self.slot = ModelSlot()
        self.settings = Settings()
        self.settings.worker.poll_interval_s = 0.05
        self.settings.worker.transient_retry_wait_s = 0.01
        self.ops = Operations(self.store, self.paths)
        self._n = 0

    @property
    def engines(self) -> Engines:
        t = self.tracker
        return Engines(FakeExtractor(t), FakeFetcher(t), FakeTranscriber(t), FakeDiarizer(t), self.generator)

    def worker(self, override=None) -> Worker:
        return Worker(self.store, self.engines, self.paths, lambda: self.settings, slot=self.slot,
                      worker_id=f"test:{id(self)}", runner_override=override)  # fmt: skip

    def media(self, name: str = "meeting.mp4") -> Path:
        self._n += 1
        p = self.root / f"import-{self._n}-{name}"
        p.write_bytes(b"\x07" * 128)
        return p

    def enqueue_file(self, name: str = "meeting.mp4", **kw) -> int:
        return self.ops.create_file_job(
            str(self.media(name)), kw.get("title"), kw.get("model", "medium"), kw.get("move", False), self.settings
        )

    def wait_terminal(self, job_id: int, timeout: float = 10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.store.job(job_id)
            if job and job.stage.is_terminal and job.claimed_at is None:
                return job
            time.sleep(0.02)
        raise TimeoutError(f"job {job_id} did not finish")

    def wait_until(self, cond, timeout: float = 10) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cond():
                return
            time.sleep(0.01)
        raise TimeoutError("condition not met")

    def run_to_end(self, job_id: int, override=None):
        w = self.worker(override)
        w.start()
        try:
            return self.wait_terminal(job_id)
        finally:
            w.stop()


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


__all__ = [
    "FIXTURES",
    "Harness",
    "JobStage",
    "PipelineError",
    "blocking_runner",
    "diarized_fixture",
    "fixture_text",
    "whisper_fixture",
]
