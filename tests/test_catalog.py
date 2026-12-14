"""Summary model catalog and verified import."""

import hashlib
from pathlib import Path

import pytest

from vidnotes_web.catalog import MODELS, ModelDescriptor, ModelFile, ModelImportError, ModelLifecycle, model
from vidnotes_web.paths import DataPaths

CONTENTS = {
    "config.json": b'{"model_type":"qwen3"}',
    "tokenizer.json": b"{}",
    "tokenizer_config.json": b"{}",
    "model.safetensors": b"weights",
}


def setup(tmp_path: Path, corrupt: str | None = None, omit: str | None = None):
    src = tmp_path / "download"
    src.mkdir()
    files = []
    for name, data in CONTENTS.items():
        files.append(ModelFile(name, len(data), hashlib.sha256(data).hexdigest()))
        if name == omit:
            continue
        (src / name).write_bytes(b"x" * len(data) if name == corrupt else data)
    desc = ModelDescriptor("test-model", "Test", "x/test", "r", "", False, 4096, tuple(files))
    return src, ModelLifecycle(DataPaths(tmp_path / "lib"), (desc,))


def test_import_verifies_and_installs(tmp_path):
    src, lc = setup(tmp_path)
    progress = []
    assert lc.import_folder(src, progress.append).id == "test-model"
    marker = lc.installed("test-model")
    assert marker["verification"] == "pinned" and progress[-1] == 1.0
    assert (lc.folder("test-model") / "model.safetensors").read_bytes() == b"weights"
    assert not [p for p in lc.root.iterdir() if p.name.startswith(".import-")]
    lc.remove("test-model")
    assert lc.installed("test-model") is None


def test_import_follows_symlinks(tmp_path):
    src, lc = setup(tmp_path)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (src / "model.safetensors").rename(blobs / "abc")
    (src / "model.safetensors").symlink_to(blobs / "abc")
    assert lc.import_folder(src).id == "test-model"


@pytest.mark.parametrize(
    ("corrupt", "omit", "message"), [("model.safetensors", None, "checksum"), (None, "tokenizer.json", "missing")]
)
def test_bad_folders_are_rejected(tmp_path, corrupt, omit, message):
    src, lc = setup(tmp_path, corrupt, omit)
    with pytest.raises(ModelImportError, match=message):
        lc.import_folder(src)
    assert lc.installed("test-model") is None


def test_unknown_model(tmp_path):
    src, lc = setup(tmp_path)
    (src / "config.json").write_bytes(b'{"model_type":"llama"}')
    with pytest.raises(ModelImportError, match="doesn't support"):
        lc.import_folder(src)
    with pytest.raises(ModelImportError, match=r"config\.json"):
        lc.import_folder(tmp_path / "nothing")


def test_catalog_integrity():
    assert model("qwen3-8b-bnb-4bit") is not None
    assert len({next(f.sha256 for f in m.files if f.name == "config.json") for m in MODELS}) == len(MODELS)
    for m in MODELS:
        names = {f.name for f in m.files}
        assert {"config.json", "tokenizer.json", "tokenizer_config.json"} <= names
        assert any(n.endswith(".safetensors") for n in names)
        assert m.revision in m.download_command


def test_real_download_is_identified():
    folder = Path(__file__).resolve().parents[1] / "models" / "Qwen3-1.7B"
    if not (folder / "config.json").exists():
        pytest.skip("no local Qwen3-1.7B download")
    assert ModelLifecycle(DataPaths(folder.parent / "_unused")).identify(folder).id == "qwen3-1.7b"
