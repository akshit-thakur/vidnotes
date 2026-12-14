"""Structured output repair, audit rows, map-reduce and the context budget."""

import pytest

from conftest import FakeGenerator, Tracker
from vidnotes_web.errors import PermanentError, TransientError
from vidnotes_web.llm import StructuredClient, Summarizer, decode, sanitize, synthetic_segments
from vidnotes_web.models import ActionItem, AlignedSegment, KeyPoint, NewJob, SourceKind, SummaryOutput
from vidnotes_web.settings import LLMSettings
from vidnotes_web.store import Store
from vidnotes_web.tools import CancelToken


def setup(replies=None, window=40960):
    store = Store(":memory:")
    jid = store.enqueue(NewJob(title="t", source_kind=SourceKind.UPLOAD))
    gen = FakeGenerator(Tracker(), replies, window)
    return store, jid, gen, StructuredClient(gen, store.record_llm_call)


def test_invalid_reply_is_repaired_once():
    store, jid, gen, client = setup(["Sure! No JSON here."])
    s = client.summarize("P\n", "m", 100, "summarize", jid, "summarize_v1", CancelToken())
    assert s.derived_title == "Budget and Hiring Sync"
    calls = store.llm_calls(jid)
    assert [c.purpose for c in calls] == ["summarize", "summarize_repair"]
    assert [c.success for c in calls] == [False, True]
    assert calls[0].error.startswith("no_json:") and calls[0].response["text"] == "Sure! No JSON here."
    assert "## Correction" in gen.prompts[1] and gen.prompts[0].endswith("/no_think")


def test_two_invalid_replies_are_permanent():
    store, jid, _, client = setup(['{"tldr":"x"}', '{"tldr":"x"}'])
    with pytest.raises(PermanentError):
        client.summarize("P", "m", 10, "summarize", jid, "summarize_v1", CancelToken())
    calls = store.llm_calls(jid)
    assert len(calls) == 2 and all(not c.success and c.error.startswith("schema_validation:") for c in calls)


def test_generation_errors_are_audited():
    store, jid, _, client = setup([TransientError("out of memory")])
    with pytest.raises(TransientError):
        client.summarize("P", "m", 10, "summarize", jid, "summarize_v1", CancelToken())
    assert store.llm_calls(jid)[0].error == "generation: out of memory"


def test_map_reduce_over_100k_chars():
    store, jid, gen, client = setup()
    text = "word " * 2000
    segs = [AlignedSegment(start=i * 10, end=i * 10 + 9, text=text, speaker_id=f"SPEAKER_0{i % 2}") for i in range(12)]
    Summarizer(client, gen, LLMSettings(context_tokens=32768)).summarize(
        segs, 120, "summarize_v1", "m", jid, CancelToken()
    )
    purposes = [c.purpose for c in store.llm_calls(jid)]
    assert len([p for p in purposes if p.startswith("summarize_chunk_")]) >= 4 and purposes[-1] == "summarize_reduce"
    assert "Speakers detected: SPEAKER_00, SPEAKER_01." in gen.prompts[-1] and "CHUNK_00:" in gen.prompts[-1]


def test_prompts_stay_inside_the_context_window():
    store, jid, gen, client = setup(window=8192)
    segs = [AlignedSegment(start=i, end=i + 1, text="a" * 5000, speaker_id=f"SPEAKER_0{i % 2}") for i in range(8)]
    settings = LLMSettings(context_tokens=32768)
    Summarizer(client, gen, settings).summarize(segs, 8, "summarize_v1", "m", jid, CancelToken())
    budget = 8192 - settings.max_output_tokens - Summarizer.CONTRACT_TOKENS
    assert all(len(p) // 4 <= budget + 700 for p in gen.prompts)
    assert len(store.llm_calls(jid)) > 1


def test_reduce_sanitising():
    reduced = SummaryOutput(derived_title="t", tldr="d", key_points=[KeyPoint(text="k", timestamp=3)],
                            action_items=[ActionItem(text="a", owner="CHUNK_01"), ActionItem(text="b", owner="SPEAKER_01")],
                            speaker_summary={"CHUNK_00": "x"})  # fmt: skip
    parts = [SummaryOutput(derived_title="t", tldr="d", speaker_summary={"SPEAKER_01": "real"})]
    out = sanitize(reduced, ["SPEAKER_00", "SPEAKER_01"], parts)
    assert [a.owner for a in out.action_items] == [None, "SPEAKER_01"]
    assert out.speaker_summary == {"SPEAKER_01": "real"} and out.key_points[0].timestamp is None
    syn = synthetic_segments(
        [
            SummaryOutput(derived_title="t", tldr="First.", key_points=[KeyPoint(text="a")]),
            SummaryOutput(derived_title="t", tldr="Two."),
        ]
    )
    assert [s.speaker_id for s in syn] == ["CHUNK_00", "CHUNK_01"] and syn[0].text == "First. Key points: a"


def test_decode_failures():
    from vidnotes_web.llm import AttemptFailure

    for raw in ["", "nothing", '{"derived_title":"","tldr":"y"}', '<think>{"derived_title":"x","tldr":"y"}']:
        with pytest.raises(AttemptFailure):
            decode(raw)
    assert (
        decode('{"derived_title":"x","tldr":"y","key_points":[{"text":"k","timestamp":"12.5"}]}')
        .key_points[0]
        .timestamp
        == 12.5
    )


def test_contract_matches_the_mac_golden():
    from conftest import fixture_text
    from vidnotes_web.text import output_contract, repair_prompt

    assert output_contract("") == fixture_text("llm/output_contract.txt")
    assert repair_prompt("", "r", "p") == fixture_text("llm/repair_contract.txt")


def test_null_lists_read_as_empty():
    from vidnotes_web.models import SummaryOutput

    s = SummaryOutput.model_validate(
        {"derived_title": "x", "tldr": "y", "key_points": None, "action_items": None, "speaker_summary": None}
    )
    assert (s.key_points, s.action_items, s.speaker_summary) == ([], [], {})
