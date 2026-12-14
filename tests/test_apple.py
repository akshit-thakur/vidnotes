"""The Apple GPU paths, on fakes."""

import wave
from pathlib import Path

import numpy as np
import pytest

from vidnotes_web.catalog import default_model_id, loadable_models
from vidnotes_web.errors import Cancelled, TransientError
from vidnotes_web.llm import MlxGenerator, SummaryGenerator, TransformersGenerator
from vidnotes_web.paths import DataPaths
from vidnotes_web.settings import Settings
from vidnotes_web.speech import MlxWhisperTranscriber, SpeechModels, resolve_device
from vidnotes_web.tools import CancelToken


@pytest.fixture
def apple(monkeypatch):
    for module in ("hardware", "catalog", "llm", "speech", "app"):
        monkeypatch.setattr(f"vidnotes_web.{module}.apple_silicon", lambda: True)


def test_the_default_and_the_list_follow_the_machine(apple):
    assert default_model_id() == "qwen3-8b-4bit"
    assert Settings().llm.model_id == "qwen3-8b-4bit"
    assert {m.runtime for m in loadable_models()} == {"mlx", "plain"}
    assert resolve_device(Settings()) == ("mlx", "float16")


def test_other_machines_keep_the_nvidia_models():
    assert default_model_id() == "qwen3-8b-bnb-4bit"
    assert {m.runtime for m in loadable_models()} == {"bnb", "plain"}


def test_each_model_goes_to_its_engine(tmp_path):
    from vidnotes_web.catalog import ModelLifecycle

    gen = SummaryGenerator(ModelLifecycle(DataPaths(tmp_path)), lambda: Settings().llm)
    assert isinstance(gen.engine("qwen3-8b-4bit"), MlxGenerator)
    assert type(gen.engine("qwen3-1.7b")) is TransformersGenerator
    assert type(gen.engine("qwen3-8b-bnb-4bit")) is TransformersGenerator
    gen.override_folder = tmp_path
    assert gen.mlx.override_folder == gen.torch.override_folder == tmp_path


def write_wav(path: Path, seconds: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000 * seconds, dtype=np.int16).tobytes())


class _Models(SpeechModels):
    def ensure_whisper(self, size, progress=None):
        return "folder"


def transcriber(tmp_path, run, chunks):
    return MlxWhisperTranscriber(_Models(DataPaths(tmp_path)), Settings, chunker=lambda _: chunks, run=run)


def test_chunks_are_offset_clamped_and_keep_the_first_language(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, 20)
    languages = []

    def run(samples, path, language):
        languages.append(language)
        length = len(samples) / 16000
        return {
            "language": "de" if language is None else language,
            "segments": [
                {"start": 1.0, "end": length + 5, "text": " hallo",
                 "words": [{"start": 1.0, "end": 1.5, "word": " hallo", "probability": 0.9}]},
                {"start": 2.0, "end": 3.0, "text": "  ", "words": []},
            ],
        }  # fmt: skip

    seen = []
    out = transcriber(tmp_path, run, [(0, 8 * 16000), (10 * 16000, 18 * 16000)]).transcribe(
        wav, "tiny", lambda f, m: seen.append(f), CancelToken()
    )
    assert languages == [None, "de"] and out.language == "de" and out.duration_seconds == 20
    assert [(s.start, s.end) for s in out.segments] == [(1.0, 8.0), (11.0, 18.0)]
    assert out.segments[1].words[0].start == 11.0
    assert seen[-1] == pytest.approx(0.9)


def test_cancel_is_honoured_between_chunks(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, 20)
    token = CancelToken()
    calls = []

    def run(samples, path, language):
        calls.append(1)
        token.cancel()
        return {"language": "en", "segments": []}

    with pytest.raises(Cancelled):
        transcriber(tmp_path, run, [(0, 16000), (32000, 48000)]).transcribe(wav, "tiny", lambda *_: None, token)
    assert len(calls) == 1


def test_out_of_memory_is_transient(tmp_path):
    wav = tmp_path / "a.wav"
    write_wav(wav, 2)

    def run(*_):
        raise RuntimeError("[metal::malloc] insufficient memory")

    with pytest.raises(TransientError):
        transcriber(tmp_path, run, [(0, 16000)]).transcribe(wav, "tiny", lambda *_: None, CancelToken())


def test_mlx_whisper_presence_needs_every_file(tmp_path):
    models = SpeechModels(DataPaths(tmp_path), lambda: True)
    folder = models.mlx_whisper_dir("tiny")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert not models.whisper_present("tiny")
    (folder / "weights.npz").write_bytes(b"x")
    assert models.whisper_present("tiny") and models.whisper_dir("tiny") == folder
