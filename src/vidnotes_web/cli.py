"""`vidnotes-web`: serve the app, check the setup, register it to start at login (Windows and Linux)."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import MutableMapping
from pathlib import Path
from xml.sax.saxutils import escape

from vidnotes_web import __version__
from vidnotes_web.paths import DataPaths, default_root

TASK_NAME = "VidNotes"
UNIT_NAME = "vidnotes-web.service"


def _setup_logging(paths: DataPaths, verbose: bool) -> None:
    paths.logs.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.handlers.RotatingFileHandler(
            paths.logs / "vidnotes-web.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
    ]
    if sys.stderr is not None:  # pythonw (Task Scheduler) has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def quiet_without_console(stderr: object, environ: MutableMapping[str, str]) -> None:
    """pythonw (the Windows sign-in task) has no console; a progress bar writing to it would fail."""
    if stderr is None:
        environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        environ["TQDM_DISABLE"] = "1"


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    quiet_without_console(sys.stderr, os.environ)  # before any library that draws a progress bar loads
    if args.allowed_hosts:
        os.environ["VIDNOTES_ALLOWED_HOSTS"] = args.allowed_hosts

    from vidnotes_web.app import build_services, create_app
    from vidnotes_web.lock import LibraryLock, LibraryLocked
    from vidnotes_web.speech import prepare_cuda

    paths = DataPaths(Path(args.data_dir) if args.data_dir else default_root())
    # Before anything opens the library: a second copy must not clear the first one's claims.
    try:
        lock = LibraryLock(paths.root)
    except LibraryLocked as exc:
        print(exc)
        return 1
    _setup_logging(paths, args.verbose)
    prepare_cuda()
    services = build_services(paths)
    log = logging.getLogger("vidnotes")
    log.info("VidNotes %s, library %s, http://%s:%s", __version__, paths.root, args.host, args.port)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("Listening on %s: anyone on this network can use VidNotes (there is no login).", args.host)
    app = create_app(services)
    try:
        # Open browser tabs hold the event stream; don't let them delay stopping the worker.
        uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False, timeout_graceful_shutdown=5)
    finally:
        services.store.close()
        lock.release()
    return 0


def checks(paths: DataPaths) -> list[tuple[str, bool, str]]:
    """(name, ok, detail) for every prerequisite."""
    from vidnotes_web.catalog import ModelLifecycle
    from vidnotes_web.hardware import apple_silicon
    from vidnotes_web.llm import SummaryGenerator, best_device
    from vidnotes_web.speech import SpeechModels, cuda_devices, resolve_device
    from vidnotes_web.store import Store
    from vidnotes_web.tools import ToolSet, install_command, run

    out: list[tuple[str, bool, str]] = []
    out.append(("Python", sys.version_info[:2] == (3, 12), sys.version.split()[0]))
    try:
        c = sqlite3.connect(":memory:")
        c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        out.append(("SQLite FTS5", True, sqlite3.sqlite_version))
    except sqlite3.Error as exc:
        out.append(("SQLite FTS5", False, str(exc)))
    try:
        paths.create()
        store = Store(str(paths.database))
        settings = store.load_settings()
        store.close()
        out.append(("Library", True, str(paths.root)))
    except Exception as exc:
        out.append(("Library", False, f"{paths.root}: {exc}"))
        from vidnotes_web.settings import Settings

        settings = Settings()
    tools = ToolSet.find(settings.tools)
    for name, path, flag in (
        ("ffmpeg", tools.ffmpeg, "-version"),
        ("ffprobe", tools.ffprobe, "-version"),
        ("yt-dlp", tools.ytdlp, "--version"),
    ):
        if not path:
            out.append((name, False, f"not found: {install_command()}"))
            continue
        try:
            r = run([path, flag], timeout=15)
            out.append((name, r.exit_code == 0, f"{path} · {(r.stdout.splitlines() or [''])[0][:70]}"))
        except Exception as exc:
            out.append((name, False, f"{path}: {exc}"))
    gpus = cuda_devices()
    device, compute = resolve_device(settings)
    if apple_silicon():
        out.append(("Apple GPU", *_apple_gpu(device)))
    out.append(
        (
            "CUDA GPU",
            gpus > 0,
            f"{gpus} device(s); Whisper runs on {device} ({compute})"
            if gpus
            else "none found; Whisper will use the CPU (slow)",
        )
    )
    if apple_silicon():
        out = [row for row in out if row[0] != "CUDA GPU"]  # there is none to find on a Mac
    if gpus:
        out.append(("CUDA libraries", *_cuda_libraries()))
    try:
        import torch

        torch_info = f"PyTorch {torch.__version__}, " + (
            f"CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else f"no CUDA ({best_device()})"
        )
        out.append(("PyTorch", True, torch_info))
    except Exception as exc:
        out.append(("PyTorch", False, str(exc)))
    ready, message = SummaryGenerator(ModelLifecycle(paths), lambda: settings.llm).status(settings.llm.model_id)
    out.append(("Summary model", ready, message))
    models = SpeechModels(paths, lambda: resolve_device(settings)[0] == "mlx")
    out.append(
        (
            f"Whisper {settings.whisper.default_model}",
            True,
            "downloaded" if models.whisper_present(settings.whisper.default_model) else "downloads on first use",
        )
    )
    out.append(("Speaker models", True, "downloaded" if models.speaker_present else "download on first use"))
    return out


def _apple_gpu(device: str) -> tuple[bool, str]:
    try:
        import mlx.core as mx
        import mlx_lm  # noqa: F401
        import mlx_whisper  # noqa: F401
    except Exception as exc:
        return False, f"the MLX engines don't load: {exc}"
    if not mx.metal.is_available():
        return False, "Metal isn't available"
    return True, f"MLX {mx.__version__}; Whisper runs on {device}, the summary model on the Apple GPU"


def _cuda_libraries() -> tuple[bool, str]:
    """A GPU can be present while cuDNN or bitsandbytes can't load; a job would only find out then."""
    import ctypes

    from vidnotes_web.speech import prepare_cuda

    prepare_cuda()
    problems = []
    names = (
        ("cudnn_ops64_9.dll", "cublas64_12.dll")
        if sys.platform == "win32"
        else ("libcudnn_ops.so.9", "libcublas.so.12")
    )
    for name in names:
        try:
            ctypes.CDLL(name)
        except OSError as exc:
            problems.append(f"{name}: {exc}")
    try:
        import bitsandbytes  # noqa: F401
    except Exception as exc:
        problems.append(f"bitsandbytes: {exc}")
    return (not problems, "; ".join(problems) or "cuDNN, cuBLAS and bitsandbytes load")


def cmd_doctor(args: argparse.Namespace) -> int:
    paths = DataPaths(Path(args.data_dir) if args.data_dir else default_root())
    results = checks(paths)
    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(f"{'OK ' if ok else 'NO '} {name.ljust(width)}  {detail}")
    failed = [n for n, ok, _ in results if not ok and n != "CUDA GPU"]
    print("\nReady." if not failed else f"\nFix: {', '.join(failed)}")
    return 0 if not failed else 1


def _serve_command(args: argparse.Namespace, windowless: bool) -> list[str]:
    exe = Path(sys.executable)
    if windowless and sys.platform == "win32" and exe.with_name("pythonw.exe").exists():
        exe = exe.with_name("pythonw.exe")
    cmd = [str(exe), "-m", "vidnotes_web", "serve", "--host", args.host, "--port", str(args.port)]
    if args.data_dir:
        cmd += ["--data-dir", str(Path(args.data_dir).resolve())]
    hosts = os.environ.get("VIDNOTES_ALLOWED_HOSTS", "").strip()
    if hosts:
        cmd += ["--allowed-hosts", hosts]
    return cmd


def task_xml(command: list[str], user: str) -> str:
    """The sign-in task, without Task Scheduler's default limit that stops a task after three days."""
    program, arguments = command[0], subprocess.list2cmdline(command[1:])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><LogonTrigger><Enabled>true</Enabled><UserId>{escape(user)}</UserId></LogonTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>{escape(user)}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd></IdleSettings>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author"><Exec><Command>{escape(program)}</Command><Arguments>{escape(arguments)}</Arguments></Exec></Actions>
</Task>
"""


def systemd_unit(command: list[str]) -> str:
    exec_start = " ".join(f'"{p}"' if " " in p else p for p in command)
    return (
        "[Unit]\nDescription=VidNotes web\nAfter=network-online.target\n\n"
        # A user unit's PATH is short: uv and pip put tools such as yt-dlp in ~/.local/bin.
        "[Service]\nEnvironment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin\n"
        f"ExecStart={exec_start}\nRestart=on-failure\nRestartSec=10\nTimeoutStopSec=60\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def cmd_import_model(args: argparse.Namespace) -> int:
    """Same as Settings ▸ Models ▸ Import: verify every file against the pinned SHA-256, then copy."""
    from vidnotes_web.catalog import ModelImportError, ModelLifecycle
    from vidnotes_web.store import Store

    paths = DataPaths(Path(args.data_dir) if args.data_dir else default_root())
    paths.create()
    lifecycle = ModelLifecycle(paths)
    last = [-1]

    def progress(f: float) -> None:
        pct = int(f * 100)
        if pct != last[0] and pct % 5 == 0:
            last[0] = pct
            print(f"  {pct}%", flush=True)

    try:
        m = lifecycle.import_folder(Path(args.folder), progress)
    except ModelImportError as exc:
        print(exc)
        return 1
    store = Store(str(paths.database))
    settings = store.load_settings()
    if lifecycle.installed(settings.llm.model_id) is None or settings.llm.model_id == m.id:
        settings.llm.model_id = m.id
        store.save_settings(settings)
    print(f"Imported {m.display_name}; every file matched its published checksum. You can delete {args.folder} now.")
    return 0


def cmd_startup(args: argparse.Namespace) -> int:
    if sys.platform == "win32":
        if args.action == "install":
            user = f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}".lstrip("\\")
            with tempfile.TemporaryDirectory() as folder:
                xml = Path(folder) / "task.xml"
                xml.write_text(task_xml(_serve_command(args, windowless=True), user), encoding="utf-16")
                r = subprocess.run(
                    ["schtasks", "/Create", "/TN", TASK_NAME, "/F", "/XML", str(xml)], capture_output=True, text=True
                )
            print(r.stdout.strip() or r.stderr.strip())
            if r.returncode == 0:
                print(f"VidNotes will start when you sign in. Start it now with: schtasks /Run /TN {TASK_NAME}")
            return r.returncode
        if args.action == "remove":
            r = subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True, text=True)
            print(r.stdout.strip() or r.stderr.strip())
            return r.returncode
        r = subprocess.run(
            ["schtasks", "/Query", "/TN", TASK_NAME, "/V", "/FO", "LIST"], capture_output=True, text=True
        )
        print(r.stdout.strip() or r.stderr.strip())
        return r.returncode
    if sys.platform.startswith("linux"):
        unit = Path.home() / ".config" / "systemd" / "user" / UNIT_NAME
        if args.action == "install":
            unit.parent.mkdir(parents=True, exist_ok=True)
            unit.write_text(systemd_unit(_serve_command(args, windowless=False)), encoding="utf-8")
            print(f"Wrote {unit}")
            if shutil.which("systemctl"):
                subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
                r = subprocess.run(["systemctl", "--user", "enable", "--now", UNIT_NAME], check=False)
                return r.returncode
            return 0
        if args.action == "remove":
            if shutil.which("systemctl"):
                subprocess.run(["systemctl", "--user", "disable", "--now", UNIT_NAME], check=False)
            unit.unlink(missing_ok=True)
            print(f"Removed {unit}")
            return 0
        return subprocess.run(["systemctl", "--user", "status", UNIT_NAME], check=False).returncode
    print(
        "Start-at-login is set up on Windows (Task Scheduler) and Linux (systemd). On this system, run `vidnotes-web serve`."
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vidnotes-web", description="VidNotes, used from a browser.")
    parser.add_argument("--version", action="version", version=f"vidnotes-web {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--data-dir",
            default=os.environ.get("VIDNOTES_DATA_DIRECTORY"),
            help="library folder (default: per-user app data)",
        )

    serve = sub.add_parser("serve", help="run the web app and the worker")
    common(serve)
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other devices on your network")
    serve.add_argument("--port", type=int, default=8800)
    serve.add_argument("--verbose", action="store_true")
    serve.add_argument("--allowed-hosts", default="", help="extra host names, as VIDNOTES_ALLOWED_HOSTS")
    serve.set_defaults(fn=cmd_serve)

    doctor = sub.add_parser("doctor", help="check tools, GPU and models")
    common(doctor)
    doctor.set_defaults(fn=cmd_doctor)

    imp = sub.add_parser("import-model", help="import a summary model folder downloaded from Hugging Face")
    common(imp)
    imp.add_argument("folder")
    imp.set_defaults(fn=cmd_import_model)

    startup = sub.add_parser("startup", help="start VidNotes when you sign in")
    common(startup)
    startup.add_argument("action", choices=["install", "remove", "status"])
    startup.add_argument("--host", default="127.0.0.1")
    startup.add_argument("--port", type=int, default=8800)
    startup.set_defaults(fn=cmd_startup)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
