"""The web app: server-rendered pages, a small JSON API for uploads, and an SSE stream for live progress."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt
from markdown_it.token import Token

from vidnotes_web import __version__
from vidnotes_web.catalog import MODELS, ModelImportError, ModelLifecycle, loadable_models
from vidnotes_web.catalog import display_name as model_display_name
from vidnotes_web.guard import GuardMiddleware
from vidnotes_web.hardware import apple_silicon
from vidnotes_web.llm import SummaryGenerator, best_device
from vidnotes_web.models import (
    PIPELINE,
    STAGE_LABELS,
    WHISPER_LABELS,
    WHISPER_MODELS,
    EventType,
    JobStage,
    summary_style,
)
from vidnotes_web.operations import UPLOAD_CHUNK_BYTES, OperationError, Operations
from vidnotes_web.paths import DataPaths
from vidnotes_web.settings import Settings
from vidnotes_web.speech import (
    MlxWhisperTranscriber,
    NoDiarizer,
    SherpaDiarizer,
    SpeechModels,
    WhisperTranscriber,
    cuda_devices,
    resolve_device,
)
from vidnotes_web.stages import Engines
from vidnotes_web.store import Store
from vidnotes_web.text import (
    display_body,
    format_datetime,
    format_duration,
    format_timestamp,
    transcript_lines,
)
from vidnotes_web.tools import FFmpegExtractor, ToolSet, YtDlpFetcher, install_command, tool_path_problem
from vidnotes_web.worker import Worker

log = logging.getLogger("vidnotes.app")
LOOPBACK = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
UI = Path(__file__).parent / "ui"


def _web_links_only(state) -> None:
    """Notes hold model output: only web links stay links, and images become their description."""
    for token in state.tokens:
        if token.type != "inline" or not token.children:
            continue
        kept, open_links = [], []
        for child in token.children:
            if child.type == "link_open":
                web = str(child.attrGet("href") or "").lower().startswith(("http://", "https://"))
                open_links.append(web)
                if not web:
                    continue
            elif child.type == "link_close" and open_links and not open_links.pop():
                continue
            elif child.type == "image":
                text = Token("text", "", 0)
                text.content = child.content
                child = text
            kept.append(child)
        token.children = kept


_md = MarkdownIt("commonmark", {"breaks": True, "html": False})
_md.core.ruler.push("web_links_only", _web_links_only)


@dataclass
class Services:
    paths: DataPaths
    store: Store
    ops: Operations
    worker: Worker
    speech: SpeechModels
    generator: SummaryGenerator
    lifecycle: ModelLifecycle
    model_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)

    def settings(self) -> Settings:
        return self.store.load_settings()

    def tools(self) -> ToolSet:
        return ToolSet.find(self.settings().tools)


def build_services(paths: DataPaths, engines: Engines | None = None) -> Services:
    paths.create()
    store = Store(str(paths.database))
    settings = store.load_settings
    speech = SpeechModels(paths, lambda: resolve_device(settings())[0] == "mlx")
    lifecycle = ModelLifecycle(paths)
    lifecycle.recover()
    generator = SummaryGenerator(lifecycle, lambda: settings().llm)

    class _Diarizer:
        """Uses the speaker model unless identification is off (then every line is SPEAKER_00)."""

        def __init__(self) -> None:
            self.real = SherpaDiarizer(speech, settings)

        def diarize(self, audio, progress, cancel):
            engine = self.real if settings().diarizer.enabled else NoDiarizer()
            return engine.diarize(audio, progress, cancel)

        def unload(self) -> None:
            self.real.unload()

    class _Transcriber:
        """MLX on the Apple GPU, faster-whisper otherwise, as the device setting says now."""

        def __init__(self) -> None:
            self.mlx = MlxWhisperTranscriber(speech, settings)
            self.ct2 = WhisperTranscriber(speech, settings)

        def transcribe(self, audio, size, progress, cancel):
            engine = self.mlx if speech.mlx() else self.ct2
            return engine.transcribe(audio, size, progress, cancel)

        def unload(self) -> None:
            self.mlx.unload()
            self.ct2.unload()

        @property
        def models(self):
            return self.ct2.models

        @models.setter
        def models(self, value) -> None:
            self.mlx.models = self.ct2.models = value

    def tools() -> ToolSet:
        return ToolSet.find(settings().tools)

    engines = engines or Engines(
        extractor=FFmpegExtractor(tools),
        fetcher=YtDlpFetcher(tools),
        transcriber=_Transcriber(),
        diarizer=_Diarizer(),
        generator=generator,
    )
    worker = Worker(store, engines, paths, settings)

    def model_problem(model_id: str) -> str | None:
        ready, message = generator.status(model_id)
        return None if ready else message

    return Services(paths, store, Operations(store, paths, model_problem), worker, speech, generator, lifecycle)


def create_app(services: Services, *, start_worker: bool = True, allowed_hosts: set[str] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            services.worker.start()
        cleaner = asyncio.create_task(_cleanup_loop(services))
        try:
            yield
        finally:
            cleaner.cancel()
            if start_worker:
                await asyncio.to_thread(services.worker.stop)

    app = FastAPI(title="VidNotes", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(GuardMiddleware, allowed_hosts=allowed_hosts)
    app.mount("/static", StaticFiles(directory=UI / "static"), name="static")
    templates = Jinja2Templates(directory=UI / "templates")
    env = templates.env
    env.globals.update(STAGE_LABELS=STAGE_LABELS, PIPELINE=PIPELINE, WHISPER_MODELS=WHISPER_MODELS,
                       WHISPER_LABELS=WHISPER_LABELS, MODELS=MODELS, version=__version__,
                       INSTALL_COMMAND=install_command())  # fmt: skip
    env.filters["model_name"] = model_display_name
    env.filters["duration"] = format_duration
    env.filters["stamp"] = format_timestamp

    s = services

    def is_local(request: Request) -> bool:
        """From a browser on this machine. The PC's own settings change only from there."""
        return request.client is not None and request.client.host in LOOPBACK

    def local_only() -> PlainTextResponse:
        return PlainTextResponse("This setting can only be changed from a browser on this computer.", 403)

    def page(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        settings = s.settings()
        tz = settings.display.tz()
        ctx.setdefault("error", request.query_params.get("error"))
        ctx.setdefault("message", request.query_params.get("msg"))
        return templates.TemplateResponse(
            request,
            name,
            {"counts": s.store.queue_counts(), "settings": settings, "dt": lambda v: format_datetime(v, tz), **ctx},
        )

    def back(url: str, error: str | None = None, msg: str | None = None) -> RedirectResponse:
        sep = "&" if "?" in url else "?"
        if error:
            url += f"{sep}error={quote(error)}"
        elif msg:
            url += f"{sep}msg={quote(msg)}"
        return RedirectResponse(url, status_code=303)

    # --- pages ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def notes_page(request: Request):
        return page(request, "notes.html", notes=s.store.recent_notes(25), nav="notes")

    @app.get("/new", response_class=HTMLResponse)
    def new_page(request: Request):
        return page(request, "new.html", nav="new", preflight=_preflight(s))

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_page(request: Request, filter: str = "all"):
        filter_ = filter if filter in ("all", "active", "done", "failed") else "all"
        return page(request, "jobs.html", jobs=s.store.jobs(filter_, 100), filter=filter_, nav="jobs",
                    progress=_live_progress(s))  # fmt: skip

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def job_page(request: Request, job_id: int):
        job = s.store.job(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        events = s.store.events(job_id)
        note = s.store.note_for_job(job_id)
        since = next(
            (e.created_at for e in reversed(events) if e.type == EventType.START and e.stage == job.stage), None
        )
        last = next((e for e in reversed(events) if e.stage == job.stage and e.type == EventType.PROGRESS), None)
        return page(request, "job.html", job=job, events=events, note=note, since=since, last=last,
                    has_audio=s.ops.audio_path(job_id) is not None,
                    steps=_steps(job), nav="jobs")  # fmt: skip

    @app.get("/notes/{note_uuid}", response_class=HTMLResponse)
    def note_page(request: Request, note_uuid: str):
        note = s.store.note(note_uuid)
        if note is None:
            raise HTTPException(404, "Note not found")
        job = s.store.job(note.job_id)
        lines = transcript_lines(s.ops.transcript(note.job_id))
        audio = job is not None and job.audio_discarded_at is None and s.ops.audio_path(note.job_id) is not None
        speakers = len(note.speakers) or max(1, len({line["speaker"] for line in lines}))
        return page(request, "note.html", note=note, job=job, lines=lines, audio=audio, speakers=speakers,
                    body=_md.render(display_body(note.body_md)), style=summary_style(note.prompt_version), nav="notes")  # fmt: skip

    @app.get("/search", response_class=HTMLResponse)
    def search_page(request: Request, q: str = ""):
        return page(request, "search.html", q=q, hits=s.store.search(q, 50) if q.strip() else [], nav="search")

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        settings = s.settings()
        whisper = [
            {"size": m, "label": WHISPER_LABELS[m], "present": s.speech.whisper_present(m),
             "bytes": s.speech.size_of(s.speech.whisper_dir(m)), "task": s.model_tasks.get(f"whisper:{m}")}
            for m in WHISPER_MODELS
        ]  # fmt: skip
        device, compute = resolve_device(settings)
        return page(request, "settings.html", nav="settings", local=is_local(request), whisper=whisper,
                    preflight=_preflight(s),
                    speaker={"present": s.speech.speaker_present, "bytes": s.speech.size_of(s.paths.speaker_models),
                             "task": s.model_tasks.get("speaker")},
                    device=device, compute=compute, gpus=cuda_devices(), paths=s.paths, llm_device=best_device(),
                    apple=apple_silicon(),
                    llm_models=[{"m": m, "installed": s.lifecycle.installed(m.id)} for m in loadable_models()],
                    import_task=s.model_tasks.get("import"))  # fmt: skip

    # --- form actions -------------------------------------------------------------

    @app.post("/jobs")
    def create_url_job(url: str = Form(...), title: str = Form(""), whisper_model: str = Form("medium")):
        try:
            job_id = s.ops.create_url_job(url, title, whisper_model, s.settings())
        except OperationError as exc:
            return back("/new", str(exc))
        s.worker.poke()
        return back(f"/jobs/{job_id}")

    def act(fn, done_url: str) -> RedirectResponse:
        try:
            fn()
        except OperationError as exc:
            return back(done_url, str(exc))
        s.worker.poke()
        return back(done_url)

    @app.post("/jobs/{job_id}/retry")
    def retry(job_id: int):
        return act(lambda: s.ops.retry(job_id, s.settings()), f"/jobs/{job_id}")

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: int):
        return act(lambda: s.worker.cancel(job_id), f"/jobs/{job_id}")

    @app.post("/jobs/{job_id}/rerun")
    def rerun(job_id: int, from_stage: str = Form(...), whisper_model: str = Form(""), prompt_version: str = Form("")):
        stage = JobStage.TRANSCRIBE if from_stage == "transcribe" else JobStage.SUMMARIZE
        return act(
            lambda: s.ops.rerun(job_id, stage, s.settings(), whisper_model or None, prompt_version or None),
            f"/jobs/{job_id}",
        )

    @app.post("/jobs/{job_id}/approve")
    def approve(job_id: int, keep_audio: str = Form("false"), next: str = Form("")):
        # Only same-site paths: "//host" and "/\\host" would leave the site.
        target = next if next.startswith("/") and not next.startswith(("//", "/\\")) else f"/jobs/{job_id}"
        return act(lambda: s.ops.approve(job_id, keep_audio == "true"), target)

    @app.post("/jobs/{job_id}/delete")
    def delete_job(job_id: int):
        try:
            s.ops.delete_job(job_id)
        except OperationError as exc:
            return back(f"/jobs/{job_id}", str(exc))
        return back("/jobs", msg="Job deleted.")

    @app.post("/notes/{note_uuid}/delete")
    def delete_note(note_uuid: str):
        try:
            s.ops.delete_note(note_uuid)
        except OperationError as exc:
            return back(f"/notes/{note_uuid}", str(exc))
        return back("/", msg="Note deleted. The job and transcript remain.")

    @app.get("/notes/{note_uuid}/audio")
    def note_audio(note_uuid: str):
        note = s.store.note(note_uuid)
        if note is None:
            raise HTTPException(404, "Note not found")
        job = s.store.job(note.job_id)
        if job and job.audio_discarded_at is not None:
            raise HTTPException(410, "Audio discarded")
        path = s.ops.audio_path(note.job_id)
        if path is None:
            raise HTTPException(404, "Audio file missing")
        return FileResponse(path, media_type="audio/wav")

    @app.get("/notes/{note_uuid}/markdown")
    def note_markdown(note_uuid: str):
        note = s.store.note(note_uuid)
        if note is None:
            raise HTTPException(404, "Note not found")
        name = PureWindowsPath(note.file_path).name
        return Response(note.body_md, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})  # fmt: skip

    @app.post("/settings")
    async def save_settings(request: Request):
        form = await request.form()
        current = s.settings()
        data = current.model_dump()
        local = is_local(request)
        for key, value in form.items():
            if not local and key.startswith("tools.") and value != data["tools"].get(key[6:]):
                return local_only()
            if "." not in key:
                continue
            section, name = key.split(".", 1)
            if section in data and name in data[section]:
                data[section][name] = value
        for section, name in (("diarizer", "enabled"),):
            data[section][name] = form.get(f"{section}.{name}") == "on"
        try:
            updated = Settings.model_validate(data)
        except Exception as exc:
            return back("/settings", f"Invalid settings: {exc}")
        for tool, key in (("ffmpeg", "ffmpeg_path"), ("ffprobe", "ffprobe_path"), ("yt-dlp", "ytdlp_path")):
            value = getattr(updated.tools, key)
            if value != getattr(current.tools, key):
                problem = tool_path_problem(tool, value, s.paths.root)
                if problem:
                    return back("/settings", problem)
        s.store.save_settings(updated)
        return back("/settings", msg="Settings saved.")

    @app.post("/settings/models/{kind}")
    def model_action(
        request: Request,
        kind: str,
        action: str = Form(...),
        size: str = Form(""),
        folder: str = Form(""),
        model_id: str = Form(""),
    ):
        if action in ("import", "remove") and not is_local(request):
            return local_only()
        if action in ("import", "remove") and s.worker.current is not None:
            verb = "Remove" if action == "remove" else "Import"
            return back("/settings#models", f"A job is running. {verb} models once it has finished.")
        if kind == "llm":
            if action == "import":
                path = Path(folder.strip().strip('"')).expanduser()
                try:
                    s.lifecycle.identify(path)  # fail fast on a wrong folder
                except ModelImportError as exc:
                    return back("/settings#models", str(exc))

                def run_import(progress):
                    m = s.lifecycle.import_folder(path, lambda f: progress(f, "Verifying and copying"))
                    settings = s.settings()
                    if s.lifecycle.installed(settings.llm.model_id) is None or settings.llm.model_id == m.id:
                        settings.llm.model_id = m.id
                        s.store.save_settings(settings)

                _background(s, "import", run_import)
                return back("/settings#models", msg="Importing: every file is checked against its published checksum.")
            if action == "remove" and model_id:
                if not any(m.id == model_id for m in MODELS):
                    return back("/settings#models", "Unknown summary model.")
                s.generator.unload()
                s.lifecycle.remove(model_id)
            return back("/settings#models")
        if kind == "whisper" and size in WHISPER_MODELS:
            key = f"whisper:{size}"
            if action == "download":
                _background(s, key, lambda p: s.speech.ensure_whisper(size, p))
            elif action == "remove":
                s.speech.remove_whisper(size)
        elif kind == "speaker":
            if action == "download":
                _background(s, "speaker", lambda p: s.speech.ensure_speaker(p))
            elif action == "remove":
                s.speech.remove_speaker()
        return back("/settings#models")

    # --- JSON API -----------------------------------------------------------------

    def api_error(exc: OperationError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.post("/api/uploads")
    async def upload_init(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"detail": "Expected a JSON object."}, status_code=422)
        try:
            total = int(body.get("total_size", 0))
        except (TypeError, ValueError):
            return JSONResponse({"detail": "total_size must be a whole number of bytes."}, status_code=422)
        title = body.get("title")
        try:
            whisper = str(body.get("whisper_model") or s.settings().whisper.default_model)
            return await asyncio.to_thread(
                s.ops.upload_init, str(body.get("filename", "")), total, str(title) if title else None, whisper
            )
        except OperationError as exc:
            return api_error(exc)

    @app.get("/api/uploads/{session_id}")
    def upload_status(session_id: str):
        try:
            return s.ops.upload_status(session_id)
        except OperationError as exc:
            return api_error(exc)

    @app.put("/api/uploads/{session_id}")
    async def upload_chunk(session_id: str, request: Request, offset: int):
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > UPLOAD_CHUNK_BYTES:
            return JSONResponse({"detail": f"Chunks are at most {UPLOAD_CHUNK_BYTES} bytes."}, status_code=413)
        data = await request.body()
        try:
            return await asyncio.to_thread(s.ops.upload_chunk, session_id, offset, data)
        except OperationError as exc:
            return api_error(exc)

    @app.post("/api/uploads/{session_id}/complete")
    def upload_complete(session_id: str):
        try:
            job_id = s.ops.upload_complete(session_id, s.settings())
        except OperationError as exc:
            return api_error(exc)
        s.worker.poke()
        return {"job_id": job_id}

    @app.get("/api/state")
    def state():
        c = s.store.queue_counts()
        return {"active": c.active, "done": c.done, "failed": c.failed, "progress": _live_progress(s)}

    @app.get("/api/models")
    def models_state():
        return {"tasks": s.model_tasks}

    @app.get("/api/events")
    async def events(request: Request, after: int | None = None):
        """All job events after a cursor, as Server-Sent Events. Reconnects resume via Last-Event-ID."""
        header = request.headers.get("last-event-id")
        cursor = (
            after if after is not None else (int(header) if header and header.isdigit() else s.store.last_event_id())
        )

        async def stream():
            nonlocal cursor
            yield "retry: 2000\n\n"
            idle = 0.0
            while not await request.is_disconnected():
                batch = await asyncio.to_thread(s.store.events_since, cursor)
                for e in batch:
                    cursor = e.id
                    data = {"id": e.id, "job_id": e.job_id, "stage": str(e.stage), "label": e.stage.label,
                            "type": str(e.type), "event": e.ui_name, "progress_pct": e.progress_pct,
                            "message": e.message, "at": e.created_at.isoformat()}  # fmt: skip
                    yield f"id: {e.id}\nevent: {e.ui_name}\ndata: {json.dumps(data)}\n\n"
                if batch:
                    idle = 0.0
                else:
                    idle += 0.5
                    if idle >= 15:
                        idle = 0.0
                        yield ": keep-alive\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.get("/healthz")
    def health():
        return {"ok": True, "version": __version__, "worker": s.worker.running}

    return app


# --- helpers -----------------------------------------------------------------------


def _steps(job) -> list[dict[str, str]]:
    """Each pipeline step's state: done, running, failed or pending."""
    out = []
    current = PIPELINE.index(job.stage) if job.stage in PIPELINE else None
    failed = PIPELINE.index(job.error_stage) if job.stage == JobStage.FAILED and job.error_stage in PIPELINE else None
    for i, stage in enumerate(PIPELINE):
        if job.stage == JobStage.DONE:
            state = "done"
        elif job.stage == JobStage.FAILED:
            state = "pending" if failed is None else ("done" if i < failed else "failed" if i == failed else "pending")
        elif current is None:
            state = "pending"
        else:
            state = "done" if i < current else "running" if i == current else "pending"
        out.append({"stage": str(stage), "label": stage.label, "state": state})
    return out


def _live_progress(s: Services) -> dict[int, dict[str, Any]]:
    cur = s.worker.current
    if cur is None:
        return {}
    events = s.store.events(cur.job_id)
    last = next((e for e in reversed(events) if e.stage == cur.stage and e.type == EventType.PROGRESS), None)
    return {cur.job_id: {"stage": str(cur.stage), "label": cur.stage.label, "since": cur.since.isoformat(),
                         "pct": last.progress_pct if last else None, "message": last.message if last else None}}  # fmt: skip


def _preflight(s: Services) -> dict[str, Any]:
    settings = s.settings()
    tools = s.tools()
    ready, message = s.generator.status(settings.llm.model_id)
    return {"tools": tools, "missing": tools.missing, "llm_ok": ready, "llm": message, "model": settings.llm.model_id}


def _background(s: Services, key: str, fn) -> None:
    if key in s.model_tasks and not s.model_tasks[key].get("error"):
        return
    s.model_tasks[key] = {"fraction": None, "message": "Starting"}

    def progress(fraction, message):
        s.model_tasks[key] = {"fraction": fraction, "message": message}

    def run():
        try:
            fn(progress)
            s.model_tasks.pop(key, None)
        except Exception as exc:
            log.exception("model download failed")
            s.model_tasks[key] = {"fraction": None, "message": None, "error": str(exc)}

    threading.Thread(target=run, name=f"download-{key}", daemon=True).start()


async def _cleanup_loop(s: Services) -> None:
    while True:
        try:
            await asyncio.to_thread(s.ops.cleanup_uploads)
            await asyncio.to_thread(s.ops.retry_deletes)
        except Exception:
            log.exception("cleanup failed")
        await asyncio.sleep(3600)
