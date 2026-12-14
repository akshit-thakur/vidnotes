import os
import sys
import threading
import time

import pytest

from vidnotes_web.errors import Cancelled, PermanentError, TransientError
from vidnotes_web.tools import CancelToken, FFmpegExtractor, ToolSet, YtDlpFetcher, locate, run

PY = sys.executable


def test_run_captures_output():
    r = run([PY, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"], timeout=30)
    assert (r.exit_code, r.stdout.strip(), r.stderr.strip(), r.timed_out) == (3, "out", "err", False)


def test_run_large_output():
    r = run([PY, "-c", "print('a' * 1_000_000)"], timeout=30)
    assert len(r.stdout.strip()) == 1_000_000


def test_run_timeout():
    start = time.monotonic()
    assert run([PY, "-c", "import time; time.sleep(10)"], timeout=0.5).timed_out
    assert time.monotonic() - start < 5


def test_run_cancel():
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    start = time.monotonic()
    with pytest.raises(Cancelled):
        run([PY, "-c", "import time; time.sleep(10)"], timeout=30, cancel=token)
    assert time.monotonic() - start < 5


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_run_timeout_kills_children():
    """yt-dlp starts ffmpeg; killing only yt-dlp would leave ffmpeg writing into the job folder."""
    r = run(["/bin/sh", "-c", "sleep 30 & echo $!; wait"], timeout=0.5)
    assert r.timed_out
    child = int(r.stdout.split()[0])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("the child process survived")


def fake_ytdlp(tmp_path, body: str) -> str:
    script = tmp_path / "fake_ytdlp.py"
    script.write_text(body)
    if os.name == "nt":
        launcher = tmp_path / "yt-dlp.bat"
        launcher.write_text(f'@"{PY}" "{script}" %*\n')
    else:
        launcher = tmp_path / "yt-dlp"
        launcher.write_text(f'#!/bin/sh\nexec "{PY}" "{script}" "$@"\n')
        launcher.chmod(0o755)
    return str(launcher)


def test_ytdlp_success(tmp_path):
    tool = fake_ytdlp(
        tmp_path,
        "import sys, json\nout = sys.argv[sys.argv.index('-o') + 1].replace('%(ext)s', 'opus')\nopen(out, 'wb').write(b'audio')\nprint(json.dumps({'title': 'A Talk'}))\n",
    )
    job = tmp_path / "job"
    job.mkdir()
    path, title = YtDlpFetcher(lambda: ToolSet(None, None, tool)).fetch_audio("https://x/v", job, CancelToken())
    assert (path.name, title) == ("source.opus", "A Talk")


def test_ytdlp_permanent_and_transient(tmp_path):
    count = tmp_path / "count"
    perm = fake_ytdlp(
        tmp_path,
        f"import sys\nopen(r'{count}', 'a').write('x')\nprint('ERROR: Private video', file=sys.stderr)\nsys.exit(1)\n",
    )
    f = YtDlpFetcher(lambda: ToolSet(None, None, perm))
    with pytest.raises(PermanentError):
        f.fetch_audio("https://x/v", tmp_path, CancelToken())
    assert count.read_text() == "x"
    count.write_text("")
    trans = fake_ytdlp(
        tmp_path,
        f"import sys\nopen(r'{count}', 'a').write('x')\nprint('ERROR: HTTP Error 503', file=sys.stderr)\nsys.exit(1)\n",
    )
    f = YtDlpFetcher(lambda: ToolSet(None, None, trans))
    f.fetch_audio.__func__  # noqa: B018
    import vidnotes_web.tools as tools

    orig = CancelToken.wait
    CancelToken.wait = lambda self, s: False  # no backoff sleeps in tests
    try:
        with pytest.raises(TransientError):
            f.fetch_audio("https://x/v", tmp_path, CancelToken())
    finally:
        CancelToken.wait = orig
    assert count.read_text() == "xxx"
    assert tools


def test_python_arguments():
    from pathlib import Path

    assert FFmpegExtractor.extract_args("ffmpeg", Path("s.mp4"), Path("a.wav")) == [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        "s.mp4",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "a.wav",
    ]
    args = YtDlpFetcher.args("yt-dlp", "https://x", Path("j"))
    assert args[1:9] == [
        "-f",
        "bestaudio",
        "--extract-audio",
        "--audio-format",
        "opus",
        "--no-playlist",
        "--no-progress",
        "--print-json",
    ]
    assert args[-2:] == ["--", "https://x"]


def test_locate_configured(tmp_path):
    tool = tmp_path / "ffmpeg"
    tool.write_text("x")
    assert locate("ffmpeg", str(tool)) == str(tool)
    assert locate("ffmpeg", str(tmp_path / "nope")) is None
    with pytest.raises(PermanentError):
        FFmpegExtractor(lambda: ToolSet(None, None, None)).extract_audio(tmp_path / "a", tmp_path / "b", CancelToken())


def test_the_install_hint_follows_the_system(monkeypatch):
    from vidnotes_web import tools

    cases = (("win32", "winget install"), ("darwin", "brew install"), ("linux", "uv tool install yt-dlp"))
    for platform, expect in cases:
        monkeypatch.setattr(tools.sys, "platform", platform)
        assert expect in tools.install_command()
