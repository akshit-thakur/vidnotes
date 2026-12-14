"""Rule cases kept as data (tests/fixtures/vectors)."""

import json

import pytest

from conftest import Harness, fixture_text
from vidnotes_web.errors import classify
from vidnotes_web.llm import sanitize
from vidnotes_web.models import ActionItem, AlignedSegment, JobStage, SpeakerSegment, SummaryOutput, retry_stage
from vidnotes_web.operations import OperationError
from vidnotes_web.paths import DataPaths, note_file
from vidnotes_web.settings import Settings
from vidnotes_web.stages import note_title
from vidnotes_web.text import assign_speaker, canonical_speaker_id, chunk_any_boundary, chunk_segments, source_extension


def cases(name, key):
    return json.loads(fixture_text(f"vectors/{name}.json"))[key]


def test_merge():
    for c in cases("merge", "assign"):
        turns = [SpeakerSegment(start=a, end=b, speaker_id=s) for a, b, s in c["speakers"]]
        assert assign_speaker(c["start"], c["end"], turns) == c["expect"], c["id"]
    for c in cases("merge", "canonical"):
        assert canonical_speaker_id(c["label"]) == c["expect"], c["id"]


def test_chunking():
    for c in cases("chunking", "cases"):
        segs = [
            AlignedSegment(start=i, end=i + 1, text="a" * s["chars"], speaker_id=s["speaker"])
            for i, s in enumerate(c["segments"])
        ]
        fn = chunk_any_boundary if c["mode"] == "any" else chunk_segments
        assert fn(segs, c["target"]) == [[segs[i] for i in group] for group in c["expect"]], c["id"]


@pytest.mark.parametrize("c", cases("source_names", "extension"), ids=lambda c: c["id"])
def test_source_extensions(c):
    assert source_extension(c["name"]) == c["expect"]


@pytest.mark.parametrize("c", cases("owners", "cases"), ids=lambda c: c["id"])
def test_reduce_owners(c):
    reduced = SummaryOutput(derived_title="t", tldr="d", action_items=[ActionItem(text="a", owner=c["owner"])])
    out = sanitize(reduced, ["SPEAKER_00", "SPEAKER_01"], [])
    assert out.action_items[0].owner == c["expect"]


@pytest.mark.parametrize("c", cases("overrides", "cases"), ids=lambda c: c["id"])
def test_settings_overrides(c):
    settings = Settings.load(json.dumps(c["stored"]), c["env"]).model_dump()
    for path, expect in c["expect"].items():
        section, field = path.split(".")
        assert settings[section][field] == expect, path


def test_retry_mapping():
    for c in cases("retry", "restart"):
        after = JobStage(c["after"]) if c["after"] else None
        assert retry_stage(after) == JobStage(c["expect"])
    for c in cases("retry", "errors"):
        assert classify(RuntimeError(c["message"])).transient == c["transient"], c["message"]


@pytest.mark.parametrize("c", cases("note_paths", "cases"), ids=lambda c: c["id"])
def test_note_paths(c, tmp_path):
    paths = DataPaths(tmp_path)
    assert note_file(paths, c["stored"]) == paths.notes / c["name"]


@pytest.mark.parametrize("c", cases("source_names", "recording"), ids=lambda c: c["id"])
def test_only_a_file_is_a_recording(c, tmp_path):
    h = Harness(tmp_path)
    p = tmp_path / c["name"]
    if c["kind"] == "folder":
        p.mkdir()
        (p / "inside").write_bytes(b"x")
        with pytest.raises(OperationError):
            h.ops.create_file_job(str(p), None, "medium", False, h.settings)
    else:
        p.write_bytes(b"x")
        assert h.ops.create_file_job(str(p), None, "medium", False, h.settings)


@pytest.mark.parametrize("c", cases("titles", "cases"), ids=lambda c: c["id"])
def test_blank_titles(c):
    assert note_title(c["derived"], c["job"], 7) == c["expect"]
