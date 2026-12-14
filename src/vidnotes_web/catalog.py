"""Summary models: an allowlisted catalog, pinned by revision and per-file SHA-256, imported from a folder.

The app never downloads these models (SPEC §2, §9). Download one
with the command shown in Settings, then import its folder; every file is checked before use.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from vidnotes_web.hardware import apple_silicon
from vidnotes_web.paths import DataPaths


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelDescriptor:
    id: str
    display_name: str
    repo: str
    revision: str
    note: str
    runtime: str  # "bnb" (4-bit bitsandbytes, NVIDIA only), "plain" (PyTorch, any), "mlx" (Apple silicon)
    context_tokens: int
    files: tuple[ModelFile, ...]

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def download_command(self) -> str:
        folder = self.repo.split("/")[-1]
        return f"uv run hf download {self.repo} --revision {self.revision} --local-dir models/{folder}"


REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")

_SHARED = (
    ModelFile("merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    ModelFile("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    ModelFile("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
)
_UNSLOTH = (
    ModelFile("added_tokens.json", 707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
    ModelFile("chat_template.jinja", 4673, "96fd16d36fb085260f9eb1e717b2c4e6e8b9e75a5e6504f66c8d6b128d82784d"),
    ModelFile("generation_config.json", 237, "7995f74dd367a291e8a6209c8e8bd44653b3582f43908a5a113551fc18515105"),
    ModelFile("special_tokens_map.json", 614, "b5acd1507cb3a3539e63369cb4a2b675a599cf13afe62282d371518288967797"),
    ModelFile("tokenizer_config.json", 10534, "5f95699c6cf42ee1e3ea6c468d6a1ad61fef4aadf5802b1b56fddbf68370a192"),
    *_SHARED,
)

MODELS: tuple[ModelDescriptor, ...] = (
    ModelDescriptor(
        id="qwen3-8b-bnb-4bit",
        display_name="Qwen3 8B (4-bit)",
        repo="unsloth/Qwen3-8B-bnb-4bit",
        revision="1deaf68f694c40dbce295da300851729d759b21a",
        note="Default. Best notes; about 9 GB of GPU memory while summarizing.",
        runtime="bnb",
        context_tokens=40960,
        files=(
            ModelFile("config.json", 1330, "7966637bd4d5ec4ff6623f4b409a76c4a6550e5a044a4cef828567b002e993ee"),
            ModelFile(
                "model.safetensors", 6073558089, "2d7930212c1a43efade360fa2d66cc0188ebda793b08fb4f8ec1143299147381"
            ),
            *_UNSLOTH,
        ),
    ),
    ModelDescriptor(
        id="qwen3-4b-bnb-4bit",
        display_name="Qwen3 4B (4-bit)",
        repo="unsloth/Qwen3-4B-bnb-4bit",
        revision="cad0bedfdd862093a12af478cb974ab2addd0e0a",
        note="Less GPU memory; slightly thinner notes.",
        runtime="bnb",
        context_tokens=40960,
        files=(
            ModelFile("config.json", 1328, "131ad2a5941d6b7b6b44838ff5a66b9e9d78c171b56fcaab36024095b54bc1c9"),
            ModelFile(
                "model.safetensors", 2653133895, "c967a5a3e4a45fbcbf8f56bfe725accce40676ee869f7ee49cde66ebf286202c"
            ),
            *_UNSLOTH,
        ),
    ),
    ModelDescriptor(
        id="qwen3-1.7b",
        display_name="Qwen3 1.7B",
        repo="Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        note="Small; also runs without a GPU (slowly). For testing.",
        runtime="plain",
        context_tokens=40960,
        files=(
            ModelFile("config.json", 726, "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"),
            ModelFile(
                "generation_config.json", 239, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"
            ),
            ModelFile(
                "model-00001-of-00002.safetensors",
                3441185608,
                "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            ),
            ModelFile(
                "model-00002-of-00002.safetensors",
                622329984,
                "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
            ),
            ModelFile(
                "model.safetensors.index.json",
                25605,
                "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
            ),
            ModelFile(
                "tokenizer_config.json", 9732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
            ),
            *_SHARED,
        ),
    ),
    # The Apple GPU (MLX) folders.
    ModelDescriptor(
        id="qwen3-8b-4bit",
        display_name="Qwen3 8B (4-bit)",
        repo="mlx-community/Qwen3-8B-4bit",
        revision="545dc4251c05440727734bcd94334791f6ab0192",
        note="Default. Best notes; needs about 9 GB of memory on the Mac while summarizing.",
        runtime="mlx",
        context_tokens=40960,
        files=(
            ModelFile("added_tokens.json", 707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
            ModelFile("config.json", 939, "e5485285fd7e289e76e9cffa112f6dc2e3426519082f7db9b69041589f81a218"),
            ModelFile("merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
            ModelFile(
                "model.safetensors", 4607835174, "f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8"
            ),
            ModelFile(
                "model.safetensors.index.json",
                64065,
                "3fb25463b4078b1fc27159daa605190029c2e965f533bf0b1b594f96cbfceb8a",
            ),
            ModelFile(
                "special_tokens_map.json", 613, "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"
            ),
            ModelFile("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ModelFile(
                "tokenizer_config.json", 9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"
            ),
            ModelFile("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        ),
    ),
    ModelDescriptor(
        id="qwen3-4b-4bit",
        display_name="Qwen3 4B (4-bit)",
        repo="mlx-community/Qwen3-4B-4bit",
        revision="4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
        note="Lower memory; slightly thinner notes.",
        runtime="mlx",
        context_tokens=40960,
        files=(
            ModelFile("added_tokens.json", 707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
            ModelFile("config.json", 937, "b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b"),
            ModelFile("merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
            ModelFile(
                "model.safetensors", 2263022529, "e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d"
            ),
            ModelFile(
                "model.safetensors.index.json",
                63924,
                "f7825defe5865d179c3b593173d37056be5f202dcb7153985cf74e75ecf1628b",
            ),
            ModelFile(
                "special_tokens_map.json", 613, "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"
            ),
            ModelFile("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ModelFile(
                "tokenizer_config.json", 9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"
            ),
            ModelFile("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        ),
    ),
    ModelDescriptor(
        id="qwen3-1.7b-4bit",
        display_name="Qwen3 1.7B (4-bit)",
        repo="mlx-community/Qwen3-1.7B-4bit",
        revision="3b1b1768f8f8cf8351c712464f906e86c2b8269e",
        note="Fast and small; for testing.",
        runtime="mlx",
        context_tokens=40960,
        files=(
            ModelFile("added_tokens.json", 707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
            ModelFile("config.json", 937, "507a6701220524eb8b283425bf0856a9ae4f21f4052e563896ddd668994b1dc7"),
            ModelFile("merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
            ModelFile(
                "model.safetensors", 968080210, "0e86d9677e519323849eac1bc272caae88567a481ff188c431f70be543d9995f"
            ),
            ModelFile(
                "model.safetensors.index.json",
                49731,
                "1e3058d4ba4b04e4de35b74467725cbef90ff022198404218e48f21adc9cfa15",
            ),
            ModelFile(
                "special_tokens_map.json", 613, "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"
            ),
            ModelFile("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ModelFile(
                "tokenizer_config.json", 9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"
            ),
            ModelFile("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        ),
    ),
)


def default_model_id() -> str:
    return "qwen3-8b-4bit" if apple_silicon() else "qwen3-8b-bnb-4bit"


def loadable_models() -> tuple[ModelDescriptor, ...]:
    """The catalog entries this machine can load, for Settings."""
    usable = ("mlx", "plain") if apple_silicon() else ("bnb", "plain")
    return tuple(m for m in MODELS if m.runtime in usable)


def model(model_id: str) -> ModelDescriptor | None:
    return next((m for m in MODELS if m.id == model_id), None)


def display_name(model_id: str) -> str:
    m = model(model_id)
    return m.display_name if m else model_id


class ModelImportError(Exception):
    pass


MARKER = ".vidnotes-model.json"


class ModelLifecycle:
    """Verified import: identify by config.json hash, check sizes, copy through a
    staging folder while hashing, compare with the pinned SHA-256, write a marker, swap in."""

    def __init__(self, paths: DataPaths, catalog: tuple[ModelDescriptor, ...] = MODELS) -> None:
        self.paths, self.catalog = paths, catalog

    @property
    def root(self) -> Path:
        return self.paths.models / "llm"

    def folder(self, model_id: str) -> Path:
        """The library folder of a catalog model. Only catalog ids are accepted, so a request value can
        never point outside `Models/llm`."""
        if not any(m.id == model_id for m in self.catalog):
            raise ModelImportError(f"Unknown summary model {model_id!r}.")
        return self.root / model_id

    def installed(self, model_id: str) -> dict | None:
        if not any(m.id == model_id for m in self.catalog):
            return None
        try:
            return json.loads((self.folder(model_id) / MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def identify(self, source: Path) -> ModelDescriptor:
        config = source / "config.json"
        if not config.is_file():
            raise ModelImportError("That folder isn't a model folder: no config.json.")
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        for m in self.catalog:
            if any(f.name == "config.json" and f.sha256 == digest for f in m.files):
                return m
        names = ", ".join(m.repo for m in self.catalog)
        raise ModelImportError(f"That folder holds a model VidNotes doesn't support. Supported: {names}.")

    def import_folder(self, source: Path, progress: Callable[[float], None] | None = None) -> ModelDescriptor:
        source = Path(source).expanduser()
        m = self.identify(source)
        for f in m.files:
            p = (source / f.name).resolve()
            if not p.is_file():
                raise ModelImportError(f"The model folder is incomplete: {f.name} is missing.")
            if p.stat().st_size != f.size:
                raise ModelImportError(f"{f.name} has the wrong size; the download may be incomplete.")
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self.root / f".import-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            done, total = 0, m.total_bytes
            for f in m.files:
                h = hashlib.sha256()
                with (source / f.name).resolve().open("rb") as src, (staging / f.name).open("wb") as dst:
                    while chunk := src.read(8 << 20):
                        h.update(chunk)
                        dst.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done / total)
                if h.hexdigest() != f.sha256:
                    raise ModelImportError(f"{f.name} doesn't match its published checksum. Download the model again.")
            marker = {
                "model_id": m.id,
                "repo": m.repo,
                "revision": m.revision,
                "verified_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "verification": "pinned",
            }
            (staging / MARKER).write_text(json.dumps(marker, indent=2), encoding="utf-8")
            # The old copy goes only once the new one is in place.
            dest = self.folder(m.id)
            old = self.root / f".old~{m.id}~{uuid.uuid4().hex}"
            replacing = dest.exists()
            if replacing:
                os.replace(dest, old)
            try:
                os.replace(staging, dest)
            except BaseException:
                if replacing:
                    os.replace(old, dest)
                raise
            shutil.rmtree(old, ignore_errors=True)
            return m
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def recover(self) -> None:
        """Clears what a quit or crash during an import left behind. Run before any import starts."""
        if not self.root.is_dir():
            return
        for p in self.root.iterdir():
            if p.name.startswith(".import-"):
                shutil.rmtree(p, ignore_errors=True)
            elif p.name.startswith(".old~"):
                parts = p.name.split("~")
                dest = self.root / parts[1] if len(parts) == 3 else None
                if dest is not None and not dest.exists():
                    os.replace(p, dest)
                else:
                    shutil.rmtree(p, ignore_errors=True)

    def remove(self, model_id: str) -> None:
        shutil.rmtree(self.folder(model_id), ignore_errors=True)
