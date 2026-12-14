"""Real engines: ffmpeg, faster-whisper, sherpa-onnx speaker models, the in-app Qwen3 summary model. Opt-in:

    VIDNOTES_LIVE_TESTS=1 uv run pytest tests/test_live.py -s
    VIDNOTES_LIVE_TESTS=1 VIDNOTES_LIVE_WHISPER=medium VIDNOTES_LIVE_MEDIA=C:\\path\\meeting.m4a uv run pytest tests/test_live.py -s

Without VIDNOTES_LIVE_MEDIA a two-voice recording is made with macOS `say` (skipped elsewhere).
The end-to-end test needs a summary model folder: VIDNOTES_LIVE_LLM_DIR (any catalog download, e.g.
models/Qwen3-1.7B, which also runs without an NVIDIA GPU). On an Apple-silicon Mac use a 4-bit MLX
folder such as models/Qwen3-8B-4bit.
Models download into VIDNOTES_LIVE_MODELS (default: the normal library), so later runs reuse them.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from vidnotes_web.hardware import apple_silicon
from vidnotes_web.models import JobStage
from vidnotes_web.paths import DataPaths, default_root
from vidnotes_web.settings import Settings
from vidnotes_web.speech import (
    MlxWhisperTranscriber,
    SherpaDiarizer,
    SpeechModels,
    WhisperTranscriber,
    resolve_device,
)
from vidnotes_web.tools import CancelToken, FFmpegExtractor, ToolSet, run

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("VIDNOTES_LIVE_TESTS") != "1", reason="live tests are opt-in"),
]

LINES = [
    (
        "Samantha",
        "Good morning everyone. Let's start with the budget. We are tracking eight percent under target this quarter.",
    ),
    (
        "Daniel",
        "Thanks Samantha. On hiring, we still have two open roles, and I will send the job descriptions by Friday.",
    ),
    ("Samantha", "Great. Please also book the offsite venue. Travel spending was cut, so keep it local."),
    ("Daniel", "Understood. I will book the venue this week and share the budget forecast with the team."),
]


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> Path:
    if os.environ.get("VIDNOTES_LIVE_MEDIA"):
        return Path(os.environ["VIDNOTES_LIVE_MEDIA"])
    if sys.platform != "darwin" or not shutil.which("say"):
        pytest.skip("set VIDNOTES_LIVE_MEDIA to a recording with two speakers")
    d = tmp_path_factory.mktemp("media")
    tools = ToolSet.find(Settings().tools)
    parts = []
    for i, (voice, text) in enumerate(LINES):
        out = d / f"p{i}.aiff"
        assert run(["say", "-v", voice, "-o", str(out), text], timeout=60).exit_code == 0
        parts.append(out)
    listing = d / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    target = d / "meeting.m4a"
    assert (
        run(
            [
                tools.ffmpeg,
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c:a",
                "aac",
                str(target),
            ],
            timeout=120,
        ).exit_code
        == 0
    )
    return target


@pytest.fixture(scope="module")
def models() -> SpeechModels:
    root = os.environ.get("VIDNOTES_LIVE_MODELS")
    return SpeechModels(DataPaths(Path(root) if root else default_root()), apple_silicon)


def test_extract_transcribe_diarize(media, models, tmp_path):
    settings = Settings()
    tools = ToolSet.find(settings.tools)
    ex = FFmpegExtractor(lambda: tools)
    wav = tmp_path / "audio.wav"
    t = time.monotonic()
    ex.extract_audio(media, wav, CancelToken())
    duration = ex.probe_duration(media, CancelToken())
    print(f"\nLIVE extract {time.monotonic() - t:.2f}s, {duration:.1f}s of audio")

    size = os.environ.get("VIDNOTES_LIVE_WHISPER", "tiny")
    device, compute = resolve_device(settings)
    tr = (MlxWhisperTranscriber if device == "mlx" else WhisperTranscriber)(models, lambda: settings)
    t = time.monotonic()
    out = tr.transcribe(wav, size, lambda f, m: None, CancelToken())
    elapsed = time.monotonic() - t
    tr.unload()
    text = " ".join(s.text for s in out.segments)
    print(
        f"LIVE whisper {size} on {device}/{compute}: {elapsed:.1f}s (RTF {elapsed / max(duration, 0.1):.2f}), {out.language}, {len(out.segments)} segments"
    )
    print(f"LIVE text: {text[:200]}")
    assert out.segments and out.language == "en"
    assert all(a.start <= b.start + 0.01 for a, b in zip(out.segments, out.segments[1:], strict=False))
    if not os.environ.get("VIDNOTES_LIVE_MEDIA"):
        assert "budget" in text.lower()

    dz = SherpaDiarizer(models, lambda: settings)
    t = time.monotonic()
    speakers = dz.diarize(wav, lambda f, m: None, CancelToken())
    dz.unload()
    ids = sorted({s.speaker_id for s in speakers})
    print(f"LIVE speakers: {time.monotonic() - t:.1f}s, {ids}")
    for s in speakers:
        print(f"LIVE   {s.start:6.1f}–{s.end:6.1f} {s.speaker_id}")
    assert len(ids) >= 2
    assert speakers[0].speaker_id == "SPEAKER_00"


def test_pipeline_end_to_end(media, models, tmp_path):
    """Every real engine through the worker, the in-app summary model included."""
    from vidnotes_web.app import build_services

    paths = DataPaths(tmp_path / "lib")
    services = build_services(paths)
    settings = services.store.load_settings()
    settings.worker.poll_interval_s = 0.2
    llm_dir = os.environ.get("VIDNOTES_LIVE_LLM_DIR")
    if not llm_dir:
        pytest.skip("set VIDNOTES_LIVE_LLM_DIR to a downloaded summary model folder")
    settings.llm.model_id = services.lifecycle.identify(Path(llm_dir)).id
    services.store.save_settings(settings)
    services.generator.override_folder = Path(llm_dir)
    ready, msg = services.generator.status(settings.llm.model_id)
    if not ready:
        pytest.skip(msg)
    # Reuse downloaded speech models instead of downloading into the temporary library.
    services.worker.engines.transcriber.models = models
    services.worker.engines.diarizer.real.models = models
    job_id = services.ops.create_file_job(
        str(media), None, os.environ.get("VIDNOTES_LIVE_WHISPER", "tiny"), False, settings
    )
    t = time.monotonic()
    services.worker.start()
    try:
        while True:
            job = services.store.job(job_id)
            if job.stage.is_terminal and job.claimed_at is None:
                break
            assert time.monotonic() - t < 1200, "timed out"
            time.sleep(0.5)
    finally:
        services.worker.stop()
    assert job.stage == JobStage.DONE, job.error_message
    note = services.store.note_for_job(job_id)
    calls = services.store.llm_calls(job_id)
    print(f"\nLIVE end to end {time.monotonic() - t:.1f}s; note: {note.title}")
    print(
        f"LIVE llm calls: {[(c.purpose, c.success, c.prompt_tokens, c.completion_tokens, c.latency_ms) for c in calls]}"
    )
    print(note.body_md)
    assert services.worker.slot.holder is None and services.worker.slot.acquisitions == 3
    assert services.store.search("budget")


@pytest.fixture(scope="module")
def llm_dir() -> Path:
    if not os.environ.get("VIDNOTES_LIVE_LLM_DIR"):
        pytest.skip("set VIDNOTES_LIVE_LLM_DIR to a downloaded summary model folder")
    return Path(os.environ["VIDNOTES_LIVE_LLM_DIR"])


def test_generator_loads_answers_and_summarizes(llm_dir, tmp_path):
    """The in-app model: loading, thinking off, exact token counts, a valid summary, unload."""
    from conftest import whisper_fixture
    from vidnotes_web.catalog import ModelLifecycle
    from vidnotes_web.llm import StructuredClient, Summarizer, SummaryGenerator, best_device
    from vidnotes_web.models import AlignedSegment, NewJob, SourceKind
    from vidnotes_web.settings import LLMSettings
    from vidnotes_web.store import Store

    lifecycle = ModelLifecycle(DataPaths(tmp_path))
    model_id = lifecycle.identify(llm_dir).id
    settings = LLMSettings(model_id=model_id)
    gen = SummaryGenerator(lifecycle, lambda: settings, override_folder=llm_dir)
    assert gen.context_window(model_id) == 40960
    n = gen.count_tokens("hello world", model_id)
    assert 2 < n < 40
    t = time.monotonic()
    out = gen.generate("What is 17 + 25? Reply with only the number.", model_id, 32, CancelToken())
    print(
        f"\nLIVE {model_id} on {best_device()}: '{out.text.strip()}' in {time.monotonic() - t:.1f}s (load included), prompt {out.prompt_tokens} tokens, {out.completion_tokens} generated"
    )
    assert "42" in out.text and "<think>" not in out.text

    store = Store(":memory:")
    job_id = store.enqueue(NewJob(title="t", source_kind=SourceKind.UPLOAD))
    labels = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    segs = [
        AlignedSegment(start=s.start, end=s.end, text=s.text, speaker_id=labels[i])
        for i, s in enumerate(whisper_fixture().segments)
    ]
    t = time.monotonic()
    summary = Summarizer(StructuredClient(gen, store.record_llm_call), gen, settings).summarize(
        segs, 30, "summarize_v1", model_id, job_id, CancelToken()
    )
    calls = store.llm_calls(job_id)
    print(f"LIVE summary in {time.monotonic() - t:.1f}s: {summary.derived_title} | {summary.tldr}")
    print(f"LIVE calls: {[(c.purpose, c.success, c.prompt_tokens, c.completion_tokens, c.latency_ms) for c in calls]}")
    assert calls[-1].success and summary.derived_title
    gen.unload()
    assert gen.torch._model is None and gen.mlx._model is None
