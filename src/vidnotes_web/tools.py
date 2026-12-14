"""External command-line tools: ffmpeg, ffprobe and yt-dlp, run with fixed arguments."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from vidnotes_web.errors import Cancelled, PermanentError, TransientError
from vidnotes_web.paths import source_file
from vidnotes_web.settings import ToolSettings
from vidnotes_web.text import classify_ytdlp_failure, parse_duration, ytdlp_title


class CancelToken:
    """Set by the worker to stop the running stage (user cancel or shutdown)."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_set(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled()

    def wait(self, seconds: float) -> bool:
        """Sleeps up to `seconds`; True if cancelled meanwhile."""
        return self._event.wait(seconds)


@dataclass
class Result:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


def run(
    cmd: list[str], *, timeout: float, cancel: CancelToken | None = None, env: dict[str, str] | None = None
) -> Result:
    """Runs a command, killing it and everything it started on timeout or cancel. Output is read
    continuously, so it never blocks."""
    if sys.platform == "win32":
        kwargs: dict = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        kwargs = {"start_new_session": True}  # its own process group, so children die with it
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        **kwargs,
    )
    deadline = time.monotonic() + timeout
    out, err = b"", b""
    timed_out = False
    while True:
        try:
            o, e = proc.communicate(timeout=0.2)
            out += o or b""
            err += e or b""
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_set:
                _kill_tree(proc)
                _drain(proc)
                raise Cancelled() from None
            if time.monotonic() > deadline:
                timed_out = True
                _kill_tree(proc)
                o, e = _drain(proc)
                out += o
                err += e
                break
    return Result(proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), timed_out)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kills the process and its children (yt-dlp starts ffmpeg for post-processing)."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=10,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    if proc.poll() is None:
        proc.kill()


def _drain(proc: subprocess.Popen) -> tuple[bytes, bytes]:
    """Collects what's left of the output, without hanging on a pipe a stray child still holds."""
    try:
        o, e = proc.communicate(timeout=5)
        return o or b"", e or b""
    except subprocess.TimeoutExpired:
        for stream in (proc.stdout, proc.stderr):
            if stream:
                stream.close()
        proc.wait(timeout=5)
        return b"", b""


def _search_dirs() -> list[str]:
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
        return [os.path.join(local, "Microsoft", "WinGet", "Links"), r"C:\ffmpeg\bin"]
    return ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", str(Path.home() / ".local" / "bin")]


def _named(path: str, name: str) -> bool:
    base = PureWindowsPath(path).name if sys.platform == "win32" else os.path.basename(path)
    if sys.platform == "win32":
        base = base.lower()
        return base in (name, name + ".exe")
    return base == name


def tool_path_problem(name: str, value: str, library: Path) -> str | None:
    """Why `value` can't be the configured path of `name`, or None. A job runs whatever it names, so
    it must be a regular file called after the tool and outside the library."""
    if not value.strip():
        return None
    path = os.path.expanduser(value.strip())
    if not _named(path, name):
        return f"The {name} path must name a file called {name}."
    if not os.path.isfile(path):
        return f"There is no file at the {name} path."
    if Path(path).resolve().is_relative_to(library.resolve()):
        return f"The {name} path can't be inside the library."
    return None


def locate(name: str, configured: str = "") -> str | None:
    """A configured path wins when it exists; otherwise PATH, then the usual install folders."""
    if configured.strip():
        path = os.path.expanduser(configured.strip())
        return path if os.path.isfile(path) and _named(path, name) else None
    found = shutil.which(name)
    if found:
        return found
    for d in _search_dirs():
        found = shutil.which(name, path=d)
        if found:
            return found
    return None


@dataclass
class ToolSet:
    ffmpeg: str | None
    ffprobe: str | None
    ytdlp: str | None

    @classmethod
    def find(cls, settings: ToolSettings) -> ToolSet:
        return cls(
            locate("ffmpeg", settings.ffmpeg_path),
            locate("ffprobe", settings.ffprobe_path),
            locate("yt-dlp", settings.ytdlp_path),
        )

    def env(self) -> dict[str, str]:
        """PATH with the tools' folders first, so yt-dlp finds ffmpeg when started at login."""
        env = dict(os.environ)
        dirs = [os.path.dirname(p) for p in (self.ffmpeg, self.ffprobe, self.ytdlp) if p]
        env["PATH"] = os.pathsep.join([*dirs, env.get("PATH", "")])
        return env

    @property
    def missing(self) -> list[str]:
        return [n for n, p in (("ffmpeg", self.ffmpeg), ("ffprobe", self.ffprobe), ("yt-dlp", self.ytdlp)) if not p]


def install_command() -> str:
    """How to install the tools on this system (the install scripts do it too)."""
    if sys.platform == "win32":
        return "winget install Gyan.FFmpeg yt-dlp.yt-dlp"
    if sys.platform == "darwin":
        return "brew install ffmpeg yt-dlp"
    return "ffmpeg from your package manager, then uv tool install yt-dlp"


INSTALL_HINT = f"Install it with {install_command()}, or set its path in Settings."


class FFmpegExtractor:
    def __init__(self, tools: callable) -> None:
        self.tools = tools

    @staticmethod
    def extract_args(ffmpeg: str, src: Path, dst: Path) -> list[str]:
        return [
            ffmpeg,
            "-nostdin",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]

    @staticmethod
    def probe_args(ffprobe: str, src: Path) -> list[str]:
        return [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(src),
        ]

    def extract_audio(self, src: Path, dst: Path, cancel: CancelToken) -> None:
        t: ToolSet = self.tools()
        if not t.ffmpeg:
            raise PermanentError(f"ffmpeg not found. {INSTALL_HINT}")
        r = run(self.extract_args(t.ffmpeg, src, dst), timeout=1800, cancel=cancel, env=t.env())
        if r.timed_out:
            raise PermanentError("ffmpeg timed out after 30 minutes")
        if r.exit_code != 0:
            lines = r.stderr.strip().splitlines()
            raise PermanentError(f"ffmpeg failed: {lines[-1] if lines else f'exit {r.exit_code}'}")

    def probe_duration(self, src: Path, cancel: CancelToken) -> float:
        t: ToolSet = self.tools()
        if not t.ffprobe:
            raise PermanentError(f"ffprobe not found. {INSTALL_HINT}")
        r = run(self.probe_args(t.ffprobe, src), timeout=60, cancel=cancel, env=t.env())
        if r.timed_out:
            raise PermanentError("ffprobe timed out")
        if r.exit_code != 0:
            raise PermanentError(f"ffprobe failed: {r.stderr.strip()}")
        return parse_duration(r.stdout)


class YtDlpFetcher:
    """Best audio as Opus; 10-minute attempts; 3 attempts with backoff for transient failures."""

    def __init__(self, tools: callable, attempts: int = 3, timeout: float = 600) -> None:
        self.tools = tools
        self.attempts = attempts
        self.timeout = timeout

    @staticmethod
    def args(ytdlp: str, url: str, directory: Path) -> list[str]:
        return [
            ytdlp, "-f", "bestaudio", "--extract-audio", "--audio-format", "opus", "--no-playlist", "--no-progress",
            "--print-json", "--no-simulate", "-o", str(directory / "source.%(ext)s"), "--", url,
        ]  # fmt: skip

    def fetch_audio(self, url: str, directory: Path, cancel: CancelToken) -> tuple[Path, str | None]:
        t: ToolSet = self.tools()
        if not t.ytdlp:
            raise PermanentError(f"yt-dlp not found. {INSTALL_HINT}")
        last: Exception = TransientError("yt-dlp did not run")
        for attempt in range(1, self.attempts + 1):
            cancel.check()
            r = run(self.args(t.ytdlp, url, directory), timeout=self.timeout, cancel=cancel, env=t.env())
            src = source_file(directory)
            if r.exit_code == 0 and not r.timed_out and src is not None:
                return src, ytdlp_title(r.stdout)
            if r.timed_out:
                last = TransientError(f"yt-dlp timed out after {int(self.timeout // 60)} minutes")
            elif r.exit_code == 0:
                last = PermanentError("yt-dlp finished but wrote no audio file")
            else:
                last = classify_ytdlp_failure(r.stderr, r.exit_code)
            if isinstance(last, PermanentError) or attempt == self.attempts:
                raise last
            if cancel.wait(min(30.0, 2.0 * 2 ** (attempt - 1))):
                raise Cancelled()
        raise last
