"""Summaries with Qwen3 loaded in-process from Hugging Face: the generators, the structured client and the budget."""

from __future__ import annotations

import gc
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from vidnotes_web.catalog import ModelLifecycle, display_name
from vidnotes_web.catalog import model as catalog_model
from vidnotes_web.errors import Cancelled, PermanentError, TransientError, classify
from vidnotes_web.hardware import apple_silicon
from vidnotes_web.models import AlignedSegment, KeyPoint, LLMCall, SummaryOutput
from vidnotes_web.settings import LLMSettings
from vidnotes_web.text import (
    CHUNK_CHAR_TARGET,
    MAP_REDUCE_CHAR_THRESHOLD,
    SUMMARY_SCHEMA,
    chunk_any_boundary,
    chunk_segments,
    extract_json_object,
    output_contract,
    render_prompt,
    repair_prompt,
    sorted_speakers,
    strip_reasoning,
    total_chars,
)
from vidnotes_web.tools import CancelToken


@dataclass
class Generation:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    finish_reason: str  # stop | length


class TransformersGenerator:
    """Qwen3 from an imported Hugging Face folder, loaded in this process with `transformers`
    (PyTorch).

    4-bit checkpoints load with bitsandbytes on an NVIDIA GPU; the 1.7B model also runs on the CPU
    (or Apple GPU during development). Thinking is switched off through Qwen3's chat template, the
    tokenizer gives exact counts for the context budget, and `unload()` frees the GPU after the stage.
    """

    def __init__(
        self, lifecycle: ModelLifecycle, settings: Callable[[], LLMSettings], override_folder: Path | None = None
    ) -> None:
        self.lifecycle = lifecycle
        self.settings = settings
        self.override_folder = override_folder
        self._model = None
        self._tokenizer = None
        self._loaded: str | None = None
        self._device = "cpu"

    # --- files ------------------------------------------------------------------

    def folder(self, model_id: str) -> Path:
        if self.override_folder is not None:
            return self.override_folder
        if self.lifecycle.installed(model_id) is None:
            raise PermanentError(
                f"The summary model {display_name(model_id)} isn't imported. Open Settings ▸ Models to import it."
            )
        return self.lifecycle.folder(model_id)

    def context_window(self, model_id: str) -> int:
        try:
            config = json.loads((self.folder(model_id) / "config.json").read_text(encoding="utf-8"))
            return int(config.get("max_position_embeddings") or 32768)
        except (OSError, ValueError):
            return 32768

    def status(self, model_id: str) -> tuple[bool, str]:
        """(ready, message) for the New Job page, Settings and the doctor."""
        desc = catalog_model(model_id)
        if desc is None and self.override_folder is None:
            return False, f"Unknown summary model {model_id!r}; choose one in Settings."
        if self.override_folder is None and self.lifecycle.installed(model_id) is None:
            return False, f"The summary model {display_name(model_id)} isn't imported (Settings ▸ Models)"
        device = best_device()
        if desc is not None and desc.runtime == "bnb" and device != "cuda":
            return False, f"{desc.display_name} needs an NVIDIA GPU; choose Qwen3 1.7B to run without one"
        return True, f"{display_name(model_id)} on {device}"

    # --- loading ----------------------------------------------------------------

    def _tokenizer_for(self, model_id: str):
        if self._tokenizer is None or self._loaded != model_id:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.folder(model_id))
            self._loaded = model_id
            self._model = None
        return self._tokenizer

    def _model_for(self, model_id: str):
        tokenizer = self._tokenizer_for(model_id)
        if self._model is not None:
            return self._model, tokenizer
        import torch
        from transformers import AutoModelForCausalLM

        desc = catalog_model(model_id)
        device = best_device()
        if desc is not None and desc.runtime == "bnb" and device != "cuda":
            raise PermanentError(
                f"{desc.display_name} needs an NVIDIA GPU. Choose Qwen3 1.7B in Settings to run without one."
            )
        folder = self.folder(model_id)
        try:
            if desc is not None and desc.runtime == "bnb":
                # The checkpoint's config.json carries its bitsandbytes 4-bit settings.
                model = AutoModelForCausalLM.from_pretrained(folder, device_map={"": 0}, dtype=torch.bfloat16)
            else:
                dtype = torch.float32 if device == "cpu" else torch.bfloat16
                model = AutoModelForCausalLM.from_pretrained(folder, dtype=dtype).to(device)
        except Exception as exc:
            raise classify(exc) from exc
        model.eval()
        self._model, self._device = model, device
        return model, tokenizer

    def _chat(self, tokenizer, prompt: str, **kw):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, **kw
        )

    # --- generation ---------------------------------------------------------------

    def count_tokens(self, text: str, model_id: str) -> int:
        """Exact prompt length with the chat template, as the model will see it."""
        tokenizer = self._tokenizer_for(model_id)
        ids = self._chat(tokenizer, text, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return len(ids)

    def generate(self, prompt: str, model_id: str, max_tokens: int, cancel: CancelToken) -> Generation:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class StopOnCancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancel.is_set

        model, tokenizer = self._model_for(model_id)
        started = time.monotonic()
        inputs = self._chat(tokenizer, prompt, tokenize=True, return_tensors="pt", return_dict=True).to(self._device)
        temperature = self.settings().temperature
        sampling = (
            {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": None}
            if temperature > 0
            else {"do_sample": False}
        )
        try:
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    stopping_criteria=StoppingCriteriaList([StopOnCancel()]),
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    **sampling,
                )
        except Exception as exc:
            raise classify(exc) from exc
        if cancel.is_set:
            raise Cancelled()
        prompt_len = int(inputs["input_ids"].shape[1])
        new_tokens = out[0, prompt_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        finish = "length" if len(new_tokens) >= max_tokens else "stop"
        return Generation(text, prompt_len, len(new_tokens), int((time.monotonic() - started) * 1000), finish)

    def unload(self) -> None:
        had_model = self._model is not None
        self._model = None
        gc.collect()
        if had_model:
            free_accelerator_memory()


class MlxGenerator(TransformersGenerator):
    """Qwen3 on the Apple GPU through mlx-lm. The buffer cache is capped at 256 MB and prompts are
    processed 512 tokens at a time (uncapped, a 22k-token prompt peaked at 13 GB on the 1.7B model)."""

    CACHE_LIMIT = 256 << 20
    PREFILL_STEP = 512

    def status(self, model_id: str) -> tuple[bool, str]:
        if not apple_silicon():
            return False, f"{display_name(model_id)} needs an Apple-silicon Mac"
        if self.override_folder is None and self.lifecycle.installed(model_id) is None:
            return False, f"The summary model {display_name(model_id)} isn't imported (Settings ▸ Models)"
        return True, f"{display_name(model_id)} on the Apple GPU"

    def _model_for(self, model_id: str):
        tokenizer = self._tokenizer_for(model_id)
        if self._model is None:
            import mlx.core as mx
            from mlx_lm import load

            mx.set_cache_limit(self.CACHE_LIMIT)
            try:
                self._model = load(str(self.folder(model_id)))  # (model, mlx-lm's tokenizer)
            except Exception as exc:
                raise classify(exc) from exc
        return self._model, tokenizer

    def generate(self, prompt: str, model_id: str, max_tokens: int, cancel: CancelToken) -> Generation:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        (model, tokenizer), counter = self._model_for(model_id)
        ids = self._chat(counter, prompt, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        started = time.monotonic()
        text, last = "", None
        try:
            for response in stream_generate(
                model,
                tokenizer,
                list(ids),
                max_tokens=max_tokens,
                sampler=make_sampler(temp=self.settings().temperature),
                prefill_step_size=self.PREFILL_STEP,
                prompt_progress_callback=lambda *_: cancel.check(),
            ):
                cancel.check()
                text += response.text
                last = response
        except Cancelled:
            raise
        except Exception as exc:
            raise classify(exc) from exc
        produced = last.generation_tokens if last else 0
        finish = "length" if produced >= max_tokens else "stop"
        return Generation(text, len(ids), produced, int((time.monotonic() - started) * 1000), finish)

    def unload(self) -> None:
        had_model = self._model is not None
        self._model = None
        gc.collect()
        if had_model:
            import mlx.core as mx

            mx.clear_cache()


class SummaryGenerator:
    """Sends each call to the engine the model's catalog entry names."""

    def __init__(
        self, lifecycle: ModelLifecycle, settings: Callable[[], LLMSettings], override_folder: Path | None = None
    ) -> None:
        self.torch = TransformersGenerator(lifecycle, settings, override_folder)
        self.mlx = MlxGenerator(lifecycle, settings, override_folder)

    @property
    def override_folder(self) -> Path | None:
        return self.torch.override_folder

    @override_folder.setter
    def override_folder(self, folder: Path | None) -> None:
        self.torch.override_folder = self.mlx.override_folder = folder

    def engine(self, model_id: str) -> TransformersGenerator:
        desc = catalog_model(model_id)
        return self.mlx if desc is not None and desc.runtime == "mlx" else self.torch

    def context_window(self, model_id: str) -> int:
        return self.engine(model_id).context_window(model_id)

    def status(self, model_id: str) -> tuple[bool, str]:
        return self.engine(model_id).status(model_id)

    def count_tokens(self, text: str, model_id: str) -> int:
        return self.engine(model_id).count_tokens(text, model_id)

    def generate(self, prompt: str, model_id: str, max_tokens: int, cancel: CancelToken) -> Generation:
        return self.engine(model_id).generate(prompt, model_id, max_tokens, cancel)

    def unload(self) -> None:
        self.torch.unload()
        self.mlx.unload()


def best_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_accelerator_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


class StructuredClient:
    """Structured generation: contract in the prompt, extract, validate, one repair, audit every attempt."""

    def __init__(self, generator: TransformersGenerator, record: Callable[[LLMCall], None]) -> None:
        self.generator = generator
        self.record = record
        self.prompt_limit: int | None = None  # the largest prompt the context allows, in tokens

    def summarize(
        self,
        base: str,
        model: str,
        max_tokens: int,
        purpose: str,
        job_id: int,
        prompt_version: str,
        cancel: CancelToken,
    ) -> SummaryOutput:
        prompt = output_contract(base)
        attempt_purpose = purpose
        for attempt in range(2):
            request = {
                "messages": [{"role": "user", "content": prompt}],
                "schema": SUMMARY_SCHEMA,
                "parameters": {"max_tokens": max_tokens},
                "prompt_version": prompt_version,
            }
            started = time.monotonic()
            try:
                out = self.generator.generate(prompt, model, max_tokens, cancel)
            except Cancelled:
                raise
            except (PermanentError, TransientError) as exc:
                self.record(
                    LLMCall(attempt_purpose, job_id, model, latency_ms=int((time.monotonic() - started) * 1000),
                            success=False, error=f"generation: {exc}", request=request)
                )  # fmt: skip
                raise
            response = {"text": out.text, "finish_reason": out.finish_reason}
            try:
                summary = decode(out.text)
                self.record(
                    LLMCall(attempt_purpose, job_id, model, out.prompt_tokens, out.completion_tokens, out.latency_ms,
                            True, None, request, response)
                )  # fmt: skip
                return summary
            except AttemptFailure as failure:
                self.record(
                    LLMCall(attempt_purpose, job_id, model, out.prompt_tokens, out.completion_tokens, out.latency_ms,
                            False, f"{failure.code}: {failure.reason}", request, response)
                )  # fmt: skip
                if attempt == 1:
                    raise PermanentError(f"model output did not match SummaryOutput: {failure.reason}") from None
                prompt = self.repair_within_limit(base, failure.reason, out.text, model)
                attempt_purpose = purpose + "_repair"
        raise PermanentError("unreachable")

    def repair_within_limit(self, base: str, reason: str, previous: str, model: str) -> str:
        """The repair prompt, with the failed reply shortened until it fits the context. When even an
        empty reply doesn't fit, the first prompt is sent again."""
        reason = reason[:500]
        while True:
            prompt = repair_prompt(base, reason, previous)
            if self.prompt_limit is None or self.generator.count_tokens(prompt, model) <= self.prompt_limit:
                return prompt
            if not previous:
                return output_contract(base)
            previous = previous[: len(previous) // 2]


class AttemptFailure(Exception):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code, self.reason = code, reason


def decode(raw: str) -> SummaryOutput:
    text = strip_reasoning(raw)
    if not text.strip():
        raise AttemptFailure("no_json", "empty content")
    value = extract_json_object(text)
    if value is None:
        raise AttemptFailure("no_json", "no JSON object found in the reply")
    try:
        summary = SummaryOutput.model_validate(value)
    except ValidationError as exc:
        issues = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])
        raise AttemptFailure("schema_validation", issues) from None
    if not summary.derived_title.strip() or not summary.tldr.strip():
        raise AttemptFailure("schema_validation", "derived_title and tldr must not be empty")
    return summary


class Summarizer:
    """Single pass when the transcript fits the context; otherwise map-reduce at speaker boundaries."""

    CONTRACT_TOKENS = 700

    def __init__(self, client: StructuredClient, generator: TransformersGenerator, settings: LLMSettings) -> None:
        self.client, self.generator, self.settings = client, generator, settings

    def summarize(
        self,
        segments: list[AlignedSegment],
        duration: float,
        version: str,
        model: str,
        job_id: int,
        cancel: CancelToken,
        progress: Callable[[float | None, str | None], None] | None = None,
    ) -> SummaryOutput:
        context = min(self.settings.context_tokens, self.generator.context_window(model))
        max_out = self.settings.max_output_tokens
        budget = context - max_out - self.CONTRACT_TOKENS
        if budget <= 1000:
            raise PermanentError(f"context_tokens ({context}) is too small for max_output_tokens ({max_out})")
        self.client.prompt_limit = context - max_out
        speakers = sorted_speakers(segments)
        single = render_prompt(segments, duration, version)
        if total_chars(segments) <= MAP_REDUCE_CHAR_THRESHOLD and self.generator.count_tokens(single, model) <= budget:
            if progress:
                progress(None, "Summarizing")
            return self.client.summarize(single, model, max_out, "summarize", job_id, version, cancel)

        chunks = self.plan(segments, version, model, budget)
        parts: list[SummaryOutput] = []
        for idx, chunk in enumerate(chunks):
            cancel.check()
            if progress:
                progress(idx / (len(chunks) + 1), f"Summarizing part {idx + 1} of {len(chunks)}")
            prompt = render_prompt(chunk, chunk[-1].end - chunk[0].start, version)
            parts.append(
                self.client.summarize(prompt, model, max_out, f"summarize_chunk_{idx}", job_id, version, cancel)
            )
        if progress:
            progress(len(chunks) / (len(chunks) + 1), f"Combining {len(chunks)} parts")
        reduce_prompt = render_prompt(synthetic_segments(parts), duration, version, speakers=speakers)
        if self.generator.count_tokens(reduce_prompt, model) > budget:
            raise PermanentError("the combined part summaries do not fit the model's context")
        reduced = self.client.summarize(reduce_prompt, model, max_out, "summarize_reduce", job_id, version, cancel)
        return sanitize(reduced, speakers, parts)

    def plan(self, segments: list[AlignedSegment], version: str, model: str, budget: int) -> list[list[AlignedSegment]]:
        target = min(CHUNK_CHAR_TARGET, max(2000, int((budget - 600) * 3.2)))
        queue = chunk_segments(segments, target)
        result: list[list[AlignedSegment]] = []
        while queue:
            chunk = queue.pop(0)
            prompt = render_prompt(chunk, chunk[-1].end - chunk[0].start, version)
            if self.generator.count_tokens(prompt, model) <= budget:
                result.append(chunk)
                continue
            half = max(1, total_chars(chunk) // 2)
            split = chunk_segments(chunk, half)
            if len(split) < 2:
                split = chunk_any_boundary(chunk, half)
            if len(split) < 2:
                raise PermanentError("one transcript segment is longer than the model's context")
            queue[:0] = split
        return result


def synthetic_segments(parts: list[SummaryOutput]) -> list[AlignedSegment]:
    """The reduce pass input: one CHUNK_NN pseudo-segment per part."""
    out, cursor = [], 0.0
    for idx, part in enumerate(parts):
        body = part.tldr
        if part.key_points:
            body += " Key points: " + "; ".join(k.text for k in part.key_points)
        if part.action_items:
            body += " Actions: " + "; ".join(a.text for a in part.action_items)
        end = cursor + max(1.0, len(body) / 20.0)
        out.append(AlignedSegment(start=cursor, end=end, text=body, speaker_id=f"CHUNK_{idx:02d}"))
        cursor = end
    return out


def without_chunk_labels(owner: str) -> str | None:
    """Drops `CHUNK_NN` labels from an owner such as "chunk_01, SPEAKER_00"; other owners are unchanged."""
    names = [n.strip() for n in re.split(r"\s+and\s+|[,/&;]", owner) if n.strip()]
    real = [n for n in names if not re.fullmatch(r"chunk_\d+", n, re.IGNORECASE)]
    if len(real) == len(names):
        return owner
    return ", ".join(real) or None


def sanitize(summary: SummaryOutput, real_speakers: list[str], parts: list[SummaryOutput]) -> SummaryOutput:
    """Keeps the reduce output's references real: no CHUNK_NN owners, speakers or synthetic timestamps."""
    real = set(real_speakers)
    speakers = {k: v for k, v in summary.speaker_summary.items() if k in real}
    if not speakers:
        for part in parts:
            for k, v in part.speaker_summary.items():
                if k in real:
                    speakers.setdefault(k, v)
    actions = [
        a.model_copy(update={"owner": without_chunk_labels(a.owner)}) if a.owner else a for a in summary.action_items
    ]
    points = [KeyPoint(text=k.text, timestamp=None) for k in summary.key_points]
    return summary.model_copy(update={"speaker_summary": speakers, "action_items": actions, "key_points": points})
