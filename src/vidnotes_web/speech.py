"""Transcription (faster-whisper) and speaker diarization (sherpa-onnx), plus their model files."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import glob
import hashlib
import importlib
import os
import shutil
import sys
import sysconfig
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np

from vidnotes_web.errors import Cancelled, PermanentError, TransientError, classify
from vidnotes_web.hardware import apple_silicon
from vidnotes_web.models import SpeakerSegment, TranscriptSegment, WhisperOutput, WordTiming
from vidnotes_web.paths import DataPaths
from vidnotes_web.settings import Settings
from vidnotes_web.text import number_by_first_appearance
from vidnotes_web.tools import CancelToken

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

Progress = Callable[[float | None, str | None], None]

_cuda_prepared = False


def prepare_cuda() -> None:
    """Makes the pip-installed CUDA libraries (cuBLAS, cuDNN) loadable before CTranslate2 needs them.

    Windows: add their `bin` folders to the DLL search path and PATH. Linux: preload them, because
    LD_LIBRARY_PATH can't be changed after the process starts.
    """
    global _cuda_prepared
    if _cuda_prepared:
        return
    _cuda_prepared = True
    root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not root.is_dir():
        return
    if sys.platform == "win32":
        dirs = [str(p) for p in root.glob("*/bin") if p.is_dir()]
        for d in dirs:
            with contextlib.suppress(OSError):
                os.add_dll_directory(d)
        os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])
    elif sys.platform.startswith("linux"):
        for pattern in ("cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*", "cudnn/lib/libcudnn*.so.*"):
            for lib in sorted(glob.glob(str(root / pattern))):
                with contextlib.suppress(OSError):
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)


def cuda_devices() -> int:
    prepare_cuda()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


def resolve_device(settings: Settings) -> tuple[str, str]:
    device = settings.whisper.device
    if device == "auto":
        device = "mlx" if apple_silicon() else "cuda" if cuda_devices() > 0 else "cpu"
    compute = settings.whisper.compute_type
    if device == "mlx":
        compute = "float16"
    elif compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


# --- model files ------------------------------------------------------------------

WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}

LEFTOVER_ARCHIVE = "segmentation.tar.bz2"

SPEAKER_FILES = {
    # Fixed Hugging Face revisions: a release asset can be replaced under its pin.
    "segmentation": (
        # The model.onnx of the sherpa-onnx release archive, byte for byte.
        "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/"
        "9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx",
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    ),
    "embedding": (
        # The same bytes the sherpa-onnx release asset had until it was replaced on 7 Dec 2026.
        "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/"
        "a8055d6daef723a6a4ecf4de233708575bf4994f/wespeaker_en_voxceleb_resnet34_LM.onnx",
        "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012",
    ),
}


# mlx-whisper's checkpoints, pinned by revision.
MLX_WHISPER_REPOS = {
    "tiny": ("mlx-community/whisper-tiny-mlx", "6caf9c55601caafbe6508a8b0d216bdf4783c4e8"),
    "base": ("mlx-community/whisper-base-mlx", "1e3e249fb8d01c655324bd6841b1deadffd6d04c"),
    "small": ("mlx-community/whisper-small-mlx", "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e"),
    "medium": ("mlx-community/whisper-medium-mlx", "7fc08c4eac4c316526498f147dfdee6f6303f975"),
    "large-v3": ("mlx-community/whisper-large-v3-mlx", "49e6aa286ad60c14352c404340ded53710378a11"),
}


class SpeechModels:
    """Presence checks and downloads. Whisper comes from Hugging Face (ungated); speaker models from
    fixed Hugging Face revisions, verified by SHA-256."""

    def __init__(self, paths: DataPaths, mlx: Callable[[], bool] = lambda: False) -> None:
        self.paths = paths
        self.mlx = mlx  # whether Whisper runs through MLX, which has its own checkpoints
        self._lock = threading.Lock()

    def mlx_whisper_dir(self, size: str) -> Path:
        return self.paths.models / "whisper-mlx" / size

    def _mlx_present(self, size: str) -> bool:
        folder = self.mlx_whisper_dir(size)
        # Hugging Face moves a file into place only once it is whole.
        return all((folder / name).is_file() for name in ("config.json", "weights.npz"))

    def whisper_present(self, size: str) -> bool:
        if self.mlx():
            return self._mlx_present(size)
        try:
            from faster_whisper.utils import download_model

            download_model(size, local_files_only=True, cache_dir=str(self.paths.whisper_models))
            return True
        except Exception:
            return False

    def ensure_whisper(self, size: str, progress: Progress | None = None) -> str:
        from faster_whisper.utils import download_model

        if size not in WHISPER_REPOS:
            raise PermanentError(f"unknown Whisper model {size!r}")
        if self.mlx():
            return self._ensure_mlx(size, progress)
        if not self.whisper_present(size) and progress:
            progress(None, f"Downloading Whisper {size}")
        try:
            return download_model(size, cache_dir=str(self.paths.whisper_models))
        except Exception as exc:
            raise TransientError(f"Couldn't download Whisper {size}: {exc}") from exc

    def _ensure_mlx(self, size: str, progress: Progress | None) -> str:
        folder = self.mlx_whisper_dir(size)
        if not self._mlx_present(size):
            if progress:
                progress(None, f"Downloading Whisper {size}")
            repo, revision = MLX_WHISPER_REPOS[size]
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(repo, revision=revision, local_dir=folder)
            except Exception as exc:
                raise TransientError(f"Couldn't download Whisper {size}: {exc}") from exc
        return str(folder)

    def whisper_dir(self, size: str) -> Path:
        if self.mlx():
            return self.mlx_whisper_dir(size)
        return self.paths.whisper_models / ("models--" + WHISPER_REPOS[size].replace("/", "--"))

    def remove_whisper(self, size: str) -> None:
        shutil.rmtree(self.whisper_dir(size), ignore_errors=True)

    @property
    def segmentation_model(self) -> Path:
        return self.paths.speaker_models / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"

    @property
    def embedding_model(self) -> Path:
        return self.paths.speaker_models / "wespeaker_en_voxceleb_resnet34_LM.onnx"

    @property
    def speaker_present(self) -> bool:
        # Older versions unpacked an archive and removed it last: one still there means it was cut off.
        interrupted = (self.paths.speaker_models / LEFTOVER_ARCHIVE).exists()
        return not interrupted and self.segmentation_model.is_file() and self.embedding_model.is_file()

    def ensure_speaker(self, progress: Progress | None = None) -> None:
        with self._lock:
            if self.speaker_present:
                return
            self.paths.speaker_models.mkdir(parents=True, exist_ok=True)
            try:
                url, sha = SPEAKER_FILES["segmentation"]
                self.segmentation_model.parent.mkdir(parents=True, exist_ok=True)
                _download(url, sha, self.segmentation_model, progress, "Downloading speaker models (1/2)")
                url, sha = SPEAKER_FILES["embedding"]
                _download(url, sha, self.embedding_model, progress, "Downloading speaker models (2/2)")
                (self.paths.speaker_models / LEFTOVER_ARCHIVE).unlink(missing_ok=True)
            except PermanentError:
                raise
            except Exception as exc:
                raise TransientError(f"Couldn't download speaker models: {exc}") from exc

    def remove_speaker(self) -> None:
        shutil.rmtree(self.paths.speaker_models, ignore_errors=True)
        self.paths.speaker_models.mkdir(parents=True, exist_ok=True)

    def size_of(self, path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def _download(url: str, sha256: str, dest: Path, progress: Progress | None, message: str) -> None:
    tmp = dest.with_name(dest.name + ".partial")
    digest = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress and total:
                    progress(done / total, message)
    if digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise PermanentError(f"{dest.name} doesn't match its published checksum")
    os.replace(tmp, dest)


# --- engines --------------------------------------------------------------------


class WhisperTranscriber:
    """faster-whisper with word timestamps and VAD. Unloads after each job."""

    def __init__(self, models: SpeechModels, settings: Callable[[], Settings]) -> None:
        self.models = models
        self.settings = settings
        self._model = None
        self._key: tuple[str, str, str] | None = None

    def transcribe(self, audio: Path, size: str, progress: Progress, cancel: CancelToken) -> WhisperOutput:
        prepare_cuda()
        from faster_whisper import WhisperModel

        path = self.models.ensure_whisper(size, progress)
        device, compute = resolve_device(self.settings())
        key = (size, device, compute)
        if self._model is None or self._key != key:
            self.unload()
            progress(None, f"Loading Whisper {size} ({device})")
            try:
                self._model = WhisperModel(path, device=device, compute_type=compute)
            except Exception as exc:
                raise classify(exc) from exc
            self._key = key
        cancel.check()
        progress(0.0, "Transcribing")
        try:
            # audio.wav is already 16 kHz mono PCM; passing samples avoids faster-whisper's PyAV decoder,
            # whose arguments break with newer PyAV releases.
            samples, rate = read_wav(audio)
            if rate != 16000:
                raise PermanentError(f"audio.wav is {rate} Hz; expected 16000")
            segments_iter, info = self._model.transcribe(samples, word_timestamps=True, vad_filter=True)
            duration = float(info.duration or 0.0)
            segments: list[TranscriptSegment] = []
            for seg in segments_iter:  # decoding happens lazily, segment by segment
                cancel.check()
                segments.append(
                    TranscriptSegment(
                        start=float(seg.start),
                        end=float(seg.end),
                        text=seg.text,
                        words=[
                            WordTiming(
                                start=float(w.start), end=float(w.end), word=w.word, probability=float(w.probability)
                            )
                            for w in (seg.words or [])
                        ],
                    )
                )
                if duration > 0:
                    progress(min(0.99, seg.end / duration), "Transcribing")
        except Cancelled:
            raise
        except Exception as exc:
            raise classify(exc) from exc
        return WhisperOutput(language=info.language or "unknown", duration_seconds=duration, segments=segments)

    def unload(self) -> None:
        self._model = None
        self._key = None
        gc.collect()


def speech_chunks(samples: np.ndarray, rate: int = 16000, limit_s: float = 30.0) -> list[tuple[int, int]]:
    """Silero speech spans (the filter inside faster-whisper) grouped into slices of at most `limit_s`.
    Silence is skipped, and each slice is one call: a point to report progress and to cancel."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(samples, VadOptions(max_speech_duration_s=limit_s, min_silence_duration_ms=2000))
    chunks: list[tuple[int, int]] = []
    for span in spans:
        if chunks and span["end"] - chunks[-1][0] <= limit_s * rate:
            chunks[-1] = (chunks[-1][0], span["end"])
        else:
            chunks.append((span["start"], span["end"]))
    return chunks


class MlxWhisperTranscriber:
    """Whisper on the Apple GPU with mlx-whisper, the same interface as `WhisperTranscriber`."""

    def __init__(
        self,
        models: SpeechModels,
        settings: Callable[[], Settings],
        chunker: Callable[[np.ndarray], list[tuple[int, int]]] = speech_chunks,
        run: Callable[..., dict] | None = None,
    ) -> None:
        self.models, self.settings, self.chunker, self._run = models, settings, chunker, run

    def transcribe(self, audio: Path, size: str, progress: Progress, cancel: CancelToken) -> WhisperOutput:
        path = self.models.ensure_whisper(size, progress)
        samples, rate = read_wav(audio)
        if rate != 16000:
            raise PermanentError(f"audio.wav is {rate} Hz; expected 16000")
        duration = len(samples) / rate
        progress(None, f"Loading Whisper {size} (Apple GPU)")
        cancel.check()
        chunks = self.chunker(samples)
        progress(0.0, "Transcribing")
        language: str | None = None
        segments: list[TranscriptSegment] = []
        for start, end in chunks:
            cancel.check()
            try:
                out = self._transcribe_chunk(samples[start:end], path, language)
            except Exception as exc:
                raise classify(exc) from exc
            language = out.get("language") or language
            offset, limit = start / rate, end / rate
            for seg in out["segments"]:
                if not seg["text"].strip():
                    continue
                segments.append(
                    TranscriptSegment(
                        start=min(offset + float(seg["start"]), limit),
                        end=min(offset + float(seg["end"]), limit),
                        text=seg["text"],
                        words=[
                            WordTiming(
                                start=min(offset + float(w["start"]), limit),
                                end=min(offset + float(w["end"]), limit),
                                word=w["word"],
                                probability=float(w.get("probability", 0.0)),
                            )
                            for w in seg.get("words", [])
                        ],
                    )
                )
            if duration > 0:
                progress(min(0.99, limit / duration), "Transcribing")
        return WhisperOutput(language=language or "unknown", duration_seconds=duration, segments=segments)

    def _transcribe_chunk(self, samples: np.ndarray, path: str, language: str | None) -> dict:
        if self._run is not None:
            return self._run(samples, path, language)
        import mlx_whisper

        return mlx_whisper.transcribe(samples, path_or_hf_repo=path, word_timestamps=True, language=language)

    def unload(self) -> None:
        if "mlx_whisper" not in sys.modules:
            return
        import mlx.core as mx

        holder = importlib.import_module("mlx_whisper.transcribe").ModelHolder
        holder.model = holder.model_path = None  # mlx-whisper keeps the last model on the class
        gc.collect()
        mx.clear_cache()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise PermanentError("audio.wav must be 16-bit PCM")
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
        channels = w.getnchannels()
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


class SherpaDiarizer:
    """Pyannote segmentation 3.0 + WeSpeaker embeddings on ONNX Runtime (CPU). Speaker count is automatic."""

    def __init__(self, models: SpeechModels, settings: Callable[[], Settings]) -> None:
        self.models = models
        self.settings = settings
        self._sd = None

    def diarize(self, audio: Path, progress: Progress, cancel: CancelToken) -> list[SpeakerSegment]:
        import sherpa_onnx

        if not self.models.speaker_present:
            self.models.ensure_speaker(progress)
        if self._sd is None:
            progress(None, "Loading speaker models")
            threads = max(1, min(4, os.cpu_count() or 1))
            config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(self.models.segmentation_model)
                    ),
                    num_threads=threads,
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self.models.embedding_model), num_threads=threads
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=-1, threshold=self.settings().diarizer.threshold
                ),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            if not config.validate():
                raise PermanentError("the speaker model files are invalid; remove and download them again in Settings")
            self._sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        samples, rate = read_wav(audio)
        if rate != self._sd.sample_rate:
            raise PermanentError(f"audio.wav is {rate} Hz; expected {self._sd.sample_rate}")
        progress(0.0, "Finding speakers")

        def callback(done: int, total: int) -> int:
            if total:
                progress(done / total, "Finding speakers")
            return 1 if cancel.is_set else 0

        try:
            result = self._sd.process(samples, callback=callback).sort_by_start_time()
        except Exception as exc:
            raise classify(exc) from exc
        cancel.check()
        turns = [(float(r.start), float(r.end), int(r.speaker)) for r in result if r.end > r.start]
        return number_by_first_appearance(sorted(turns))

    def unload(self) -> None:
        self._sd = None
        gc.collect()


class NoDiarizer:
    def diarize(self, audio: Path, progress: Progress, cancel: CancelToken) -> list[SpeakerSegment]:
        return []

    def unload(self) -> None:
        pass
