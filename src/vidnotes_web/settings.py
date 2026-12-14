"""User settings: one JSON document in the `settings` table, with environment overrides."""

from __future__ import annotations

import json
import os
from datetime import tzinfo
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator


def _default_model_id() -> str:
    from vidnotes_web.catalog import default_model_id

    return default_model_id()


class LLMSettings(BaseModel):
    model_id: str = Field(default_factory=lambda: _default_model_id())  # catalog id (catalog.py)
    # 16k leaves headroom on a 12 GB GPU; longer transcripts are summarized in parts.
    context_tokens: int = Field(16384, ge=4096, le=40960)
    max_output_tokens: int = Field(2048, ge=256, le=8192)
    temperature: float = Field(0.2, ge=0.0, le=2.0)

    @field_validator("model_id")
    @classmethod
    def _catalog_model(cls, v: str) -> str:
        from vidnotes_web.catalog import MODELS

        if not any(m.id == v for m in MODELS):
            raise ValueError(f"unknown summary model {v!r}")
        return v


class WhisperSettings(BaseModel):
    default_model: Literal["tiny", "base", "small", "medium", "large-v3"] = "medium"
    device: Literal["auto", "cuda", "cpu", "mlx"] = "auto"
    compute_type: Literal["auto", "float16", "int8_float16", "int8", "float32"] = "auto"


class DiarizerSettings(BaseModel):
    enabled: bool = True
    threshold: float = Field(0.5, ge=0.1, le=1.5)  # clustering distance; higher merges more voices


class WorkerSettings(BaseModel):
    poll_interval_s: float = Field(2.0, gt=0, le=60)
    transient_retry_attempts: int = Field(3, ge=1, le=10)
    transient_retry_wait_s: float = Field(30.0, ge=0, le=3600)


class ToolSettings(BaseModel):
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    ytdlp_path: str = ""


class DisplaySettings(BaseModel):
    timezone: str = ""  # empty = this computer's time zone

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, v: str) -> str:
        v = v.strip()
        if v:
            from zoneinfo import ZoneInfo

            try:
                ZoneInfo(v)
            except Exception as exc:
                raise ValueError(f"unknown time zone {v!r}") from exc
        return v

    def tz(self) -> tzinfo | None:
        if not self.timezone:
            return None
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(self.timezone)
        except Exception:
            return None


def _override(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False,
                "off": False}.get(raw.lower())  # fmt: skip
    if isinstance(current, str):
        return raw
    try:
        return int(raw) if isinstance(current, int) else float(raw)
    except ValueError:
        return None


class Settings(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)  # read when used: it depends on the machine
    whisper: WhisperSettings = WhisperSettings()
    diarizer: DiarizerSettings = DiarizerSettings()
    worker: WorkerSettings = WorkerSettings()
    tools: ToolSettings = ToolSettings()
    display: DisplaySettings = DisplaySettings()

    def stored_over(self, stored: str | None, environ: dict[str, str] | None = None) -> str:
        """The document to store: settings an environment override is supplying keep their stored values,
        so a run with overrides never writes them into the library."""
        env = os.environ if environ is None else environ
        try:
            previous = json.loads(stored) if stored else {}
        except json.JSONDecodeError:
            previous = {}
        data = self.model_dump()
        for key in env:
            parts = key[len("VIDNOTES_") :].split("__") if key.startswith("VIDNOTES_") else []
            if len(parts) != 2:
                continue
            section, field = parts[0].lower(), parts[1].lower()
            if field not in data.get(section, {}):
                continue
            old = previous.get(section, {}) if isinstance(previous, dict) else {}
            if field in old:
                data[section][field] = old[field]
            else:
                del data[section][field]
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    @classmethod
    def load(cls, stored: str | None, environ: dict[str, str] | None = None) -> Settings:
        """Decodes a stored document tolerantly, then applies `VIDNOTES_<SECTION>__<KEY>` overrides."""
        env = os.environ if environ is None else environ
        try:
            root: dict[str, Any] = json.loads(stored) if stored else {}
            if not isinstance(root, dict):
                root = {}
        except json.JSONDecodeError:
            root = {}
        for key, raw in env.items():
            if not key.startswith("VIDNOTES_") or "__" not in key:
                continue
            parts = key[len("VIDNOTES_") :].split("__")
            if len(parts) != 2:
                continue
            section, field = parts[0].lower(), parts[1].lower()
            # Each value is read as the type of its own setting; one that doesn't parse is ignored.
            value = _override(raw, getattr(getattr(cls(), section, None), field, None))
            if value is None:
                continue
            root.setdefault(section, {})
            if isinstance(root[section], dict):
                root[section][field] = value
        clean: dict[str, Any] = {}
        defaults = cls()
        for name in cls.model_fields:
            section = root.get(name)
            if not isinstance(section, dict):
                continue
            model = type(getattr(defaults, name))
            merged = getattr(defaults, name).model_dump()
            for k, v in section.items():
                if k in merged:
                    try:
                        model(**{**merged, k: v})
                        merged[k] = v
                    except ValidationError:
                        pass
            clean[name] = merged
        return cls(**clean)
