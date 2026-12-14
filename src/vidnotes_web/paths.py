"""Where the library lives: database, job folders, notes, uploads, models, logs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

AUDIO = "audio.wav"
TRANSCRIPT = "transcript.json"
DIARIZED = "diarized.json"
ALIGNED = "aligned.json"
SUMMARY = "summary.json"
NOTE = "note.md"
SOURCE_PREFIX = "source."


def default_root(environ: dict[str, str] | None = None) -> Path:
    """`%LOCALAPPDATA%\\VidNotes` on Windows, `~/Library/Application Support/VidNotes Web` on a Mac,
    `$XDG_DATA_HOME/vidnotes` (default `~/.local/share/vidnotes`) on Linux. `VIDNOTES_DATA_DIRECTORY`
    overrides it.
    """
    env = os.environ if environ is None else environ
    if env.get("VIDNOTES_DATA_DIRECTORY"):
        return Path(env["VIDNOTES_DATA_DIRECTORY"]).expanduser()
    if sys.platform == "win32":
        base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "VidNotes"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "VidNotes Web"
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "vidnotes"


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def database(self) -> Path:
        return self.root / "vidnotes.sqlite"

    @property
    def jobs(self) -> Path:
        return self.root / "Jobs"

    @property
    def notes(self) -> Path:
        return self.root / "Notes"

    @property
    def uploads(self) -> Path:
        return self.root / "Uploads"

    @property
    def models(self) -> Path:
        return self.root / "Models"

    @property
    def whisper_models(self) -> Path:
        return self.models / "whisper"

    @property
    def speaker_models(self) -> Path:
        return self.models / "speaker"

    @property
    def logs(self) -> Path:
        return self.root / "Logs"

    def job_dir(self, job_id: int) -> Path:
        return self.jobs / str(job_id)

    def create(self) -> None:
        for d in (self.root, self.jobs, self.notes, self.uploads, self.whisper_models, self.speaker_models, self.logs):
            d.mkdir(parents=True, exist_ok=True)


_SCRATCH_EXTENSIONS = frozenset({"partial", "part", "ytdl"})


def is_source_name(name: str) -> bool:
    """`source.<ext>` with a single plain extension. yt-dlp's scratch files (`source.webm.ytdl`,
    `source.webm.part-Frag3`, `source.f251.webm.part`) and our own `.partial` files don't count."""
    if not name.startswith(SOURCE_PREFIX):
        return False
    ext = name[len(SOURCE_PREFIX) :]
    return bool(ext) and "." not in ext and ext.lower() not in _SCRATCH_EXTENSIONS and "-frag" not in ext.lower()


def source_candidates(job_dir: Path) -> list[Path]:
    if not job_dir.is_dir():
        return []
    return sorted(p for p in job_dir.iterdir() if is_source_name(p.name) and p.is_file() and p.stat().st_size > 0)


def source_file(job_dir: Path) -> Path | None:
    """The single non-empty `source.*` file in a job folder (scratch and partial files excluded)."""
    matches = source_candidates(job_dir)
    if len(matches) > 1:
        from vidnotes_web.errors import PermanentError

        raise PermanentError(f"more than one source file in {job_dir.name}")
    return matches[0] if matches else None


def clear_sources(job_dir: Path) -> None:
    """Removes every `source*` file, scratch files included, so a download starts clean."""
    if job_dir.is_dir():
        for p in job_dir.iterdir():
            if p.name.startswith("source") and p.is_file():
                p.unlink(missing_ok=True)


def note_file(paths: DataPaths, stored: str) -> Path:
    """A note's Markdown file: always `Notes/<name>`, whatever path the database holds, so a copied
    or moved library never reaches another one's files."""
    name = PureWindowsPath(stored).name  # splits on both / and \
    return paths.notes / (name if name not in ("", ".", "..") else "_invalid")


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def write_atomic(path: Path, data: str | bytes) -> None:
    """Writes to a partial name, then replaces the target (also on Windows)."""
    tmp = path.with_name(path.name + ".partial")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8", newline="\n")
    else:
        tmp.write_bytes(data)
    os.replace(tmp, path)
