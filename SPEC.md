# VidNotes — Build Spec

Nov 9, 2026 · @Akshit

Frozen for v1. Changes need my agreement and land in the same commit as the code. §2 and §14 are
not up for discussion.

## 1. Overview

VidNotes turns a video or audio file, or a link, into a Markdown note: a speaker-labelled
transcript, a short summary, key points, action items and a line per speaker. It runs on a PC
with a 12 GB NVIDIA GPU (Windows or Linux), or on an Apple-silicon Mac, and is used from a browser on
that machine or the home network. All of the work happens on that machine. Without a GPU it runs on
the CPU, slowly, with the 1.7B summary model.

Principles:

- **Walk away.** A two-hour recording can be uploaded and left. Every stage is resumable, and a stop
  or crash resumes at the same stage.
- **One heavy model at a time.** Whisper, the speaker model and the summary model never share
  memory; each unloads after its stage.
- **Native, for the GPU.** VidNotes installs straight onto the machine, so Whisper and the summary
  model get the GPU directly: CUDA on the PC, Metal through MLX on the Mac. No containers.
  `install.sh` (Mac, Linux) and `install.ps1` (Windows) set a machine up.

## 2. Fixed decisions

| Area | Decision |
| --- | --- |
| Platform | Windows 11 and x86-64 Linux with an NVIDIA GPU, and Apple-silicon Macs through MLX; native installs, no WSL2, no Docker, no Rust or desktop shell |
| Language | Python 3.12 with `uv` and a committed lockfile that covers Windows, x86-64 Linux and Apple-silicon Macs |
| Web | FastAPI + Jinja server-rendered pages, plain CSS and JavaScript, no build step, no CDN |
| Database | SQLite (standard library) with named migrations (`v1`, then `web-v1` for upload sessions); FTS5 for notes and transcripts |
| Transcription | faster-whisper, CUDA float16 (int8 on CPU), sizes `tiny` to `large-v3` from the ungated `Systran/faster-whisper-*` repositories; on Apple silicon, mlx-whisper from `mlx-community` (`device: auto` picks it); samples are passed in directly (no PyAV decoding). Word timestamps, VAD, language auto-detect |
| CUDA libraries | `nvidia-cublas-cu12` 12.8.x (the line PyTorch's cu128 build uses) and `nvidia-cudnn-cu12` 9 from PyPI; added to the DLL path on Windows, preloaded on Linux |
| Speakers | sherpa-onnx: pyannote segmentation 3.0 + WeSpeaker ResNet34-LM, CPU, from fixed Hugging Face revisions, pinned by SHA-256; no PyTorch. Automatic speaker count, numbered by first appearance |
| Summaries | In-app: Qwen3 from Hugging Face loaded with `transformers` (PyTorch CUDA 12.8 build) on NVIDIA, or with `mlx-lm` on Apple silicon (three 4-bit `mlx-community` folders, Qwen3 8B the default there, 1.7B through PyTorch as the fallback); NVIDIA catalog Qwen3 8B 4-bit (default, `unsloth/Qwen3-8B-bnb-4bit`), 4B 4-bit, 1.7B (runs without a GPU); every entry pinned by revision and per-file SHA-256; imported from a folder, never downloaded by the app; thinking off via the chat template plus `/no_think`; context from settings (default 16,384); unloaded after the summarize stage |
| Structured output | Schema in the prompt, `<think>` stripped, first balanced JSON object extracted, strict validation, **one** repair re-prompt with the validation error, every attempt audited |
| External tools | `ffmpeg`, `ffprobe`, `yt-dlp`: a configured path is used alone (missing if it isn't a file of that name); otherwise `PATH`, then the usual install folders (winget's and `C:\ffmpeg\bin` on Windows; `/opt/homebrew/bin`, `/usr/local/bin`, `/usr/bin`, `~/.local/bin` on a Mac or Linux); run with fixed arguments (§5); child `PATH` includes the tools' folders |
| Uploads | Chunked (8 MB), sequential, resumable; expire after 24 h idle |
| Run | `vidnotes-web serve` (port 8800 by default; `--host`, `--port`, `--data-dir`, `--allowed-hosts`, `--verbose`), `doctor`, `import-model`, `startup install`/`status`/`remove` (Task Scheduler at sign-in on Windows, a systemd user unit on Linux; on a Mac, run `serve`). Logs rotate in `Logs/vidnotes-web.log` |
| Network | 127.0.0.1 by default; `--host 0.0.0.0` for the home network with a warning; no authentication. Requests must use a known host name (loopback, this PC's name, a private, link-local or 100.64.0.0/10 address, or one named in `VIDNOTES_ALLOWED_HOSTS` or `serve --allowed-hosts`), and state-changing requests from another site are refused. Outbound: only speech-model downloads and yt-dlp. No telemetry |
| Library | `%LOCALAPPDATA%\VidNotes`, `$XDG_DATA_HOME/vidnotes` (default `~/.local/share/vidnotes`) on Linux, `~/Library/Application Support/VidNotes Web` on a Mac; `VIDNOTES_DATA_DIRECTORY` or `--data-dir` overrides it |

**Settings of the PC itself** (the three tool paths, model import by folder and model removal)
change only from a browser on that machine. From another device they are shown and not editable,
and posting them is refused. A tool path must name a regular file called `ffmpeg`, `ffprobe` or
`yt-dlp` outside the library. An upload's extension is kept only if it is 1 to 10 letters or digits.

**Safety.** One `serve` per library (a lock file); a second one says "VidNotes is already open on this
library." and exits before starting a worker. Pages cannot be framed and load no images from other
sites; note links other than `http` and `https` are dropped.

## 3. Architecture

One process: uvicorn serves the app; the worker runs in a background thread (claim oldest, resume on
start, transient retry 3 × 30 s, stop abandons, cancel fails). One SQLite connection guarded by a
lock is shared by request threads and the worker. ML and subprocess work run in the worker thread,
never in the event loop. Engines sit behind small interfaces so tests inject fakes.

| Module | Role |
| --- | --- |
| `models.py`, `settings.py`, `paths.py` | domain types, settings, library layout |
| `store.py`, `schema.py` | the store on SQLite, migrations |
| `text.py` | merge, chunking, prompts and note templates, slugs, display |
| `tools.py` | cancellable subprocesses, ffmpeg, yt-dlp |
| `speech.py` | faster-whisper, mlx-whisper, sherpa-onnx, speech-model downloads |
| `catalog.py` | summary model catalog and verified import |
| `llm.py` | in-app generators (PyTorch, MLX), structured client, summarizer |
| `stages.py`, `worker.py`, `operations.py` | pipeline, worker, user actions |
| `app.py`, `guard.py`, `ui/` | pages, upload API, SSE, audio, request guard |
| `cli.py` | serve, doctor, import-model, startup |

## 4. Sources

- **File:** uploaded from the New job page (chosen or dropped). Several files make one job each.
  The upload is moved into the job folder by the ingest stage. Anything ffmpeg reads is accepted;
  the picker offers video, audio, mkv, webm, mov, mp4, m4a, mp3, wav, flac, opus, ogg. In the job
  folder the extension is the original's, or `.bin` when it is missing, longer than 10 characters,
  not letters and digits, or one of the scratch endings `part`, `partial` and `ytdl`.
- **Link:** `http(s)` only, at most 2048 characters. yt-dlp downloads the best audio as Opus.
- **Title:** optional. File jobs default to the file name (a typed title applies to a single file
  only); link jobs default to the link and take the video's title from yt-dlp unless one was typed.
- **Whisper model:** picked per job (both kinds), defaulting to Settings ▸ Transcription.

## 5. Pipeline

Seven stages; each is idempotent from its outputs and returns `cached` when they exist.
Job folder `Jobs/<id>/`: `source.<ext>`, `audio.wav`, `transcript.json`, `diarized.json`,
`aligned.json`, `summary.json`, `note.md`. Files are written to a partial name and renamed.

| Stage | Cached when | Work | Errors |
| --- | --- | --- | --- |
| ingest | one non-empty `source.*` | move the upload in (a crash leaving only `source.<ext>.partial` finishes the rename on resume); or `yt-dlp -f bestaudio --extract-audio --audio-format opus --no-playlist --no-progress --print-json --no-simulate -o <dir>/source.%(ext)s -- <url>` (10 min, 3 attempts, 2/4 s backoff) | missing upload, yt-dlp not found, no audio file written, or yt-dlp permanent patterns (age, private, unavailable, members-only, removed, copyright, unsupported URL) → permanent; other yt-dlp failures and timeouts → transient |
| extract | `audio.wav` non-empty (still probes a missing duration) | `ffmpeg -nostdin -y -i SRC -vn -ac 1 -ar 16000 -c:a pcm_s16le audio.wav` (30 min); `ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 SRC` (60 s) | ffmpeg failure, timeout, bad duration → permanent |
| transcribe | `transcript.json` and a run row for (job, model) | faster-whisper, or mlx-whisper in speech chunks of at most 30 s; duration from the WAV's frame count | out of memory or a model download failure → transient; else permanent |
| diarize | `diarized.json` and `speaker_segments` set | sherpa-onnx (skipped, writing `[]`, when speaker identification is off); speakers renumbered by first turn of at least 0.5 s | out of memory or a network failure fetching the models → transient; a checksum mismatch and anything else → permanent |
| merge | `aligned_segments` set and `aligned.json` | max-overlap speaker per segment (first wins ties), else nearest midpoint, else `SPEAKER_00` | missing run → permanent |
| summarize | `summary.json` and `note.md` | §6 | empty transcript, invalid output after repair, model not imported → permanent; out of memory → transient |
| persist | job has a note whose file exists | write `Notes/<YYYY-MM-DD>-<slug≤80>.md` (`-<id>` on collision; an identical unrecorded file left by a crash is adopted), insert the note and link it in one transaction | missing artifacts → permanent |

**Worker.** Claims the oldest unclaimed non-terminal job, emits `start`, runs the stage, retries
transient failures (3 attempts, 30 s apart; a `progress` event announces each retry), then records
`complete` and advances in one transaction, or records `error` and fails the job in one
transaction. After each stage it re-reads the job. On start it clears claims left by a previous run
and emits "worker restarted; resuming from last completed stage" for each.

**Stop and cancel.** Stopping the server abandons the running stage (subprocesses are terminated,
faster-whisper stops at its next segment, mlx-whisper at its next speech chunk, the summary model at its next token) and leaves the claim and
stage alone, so the job resumes there. Steps that can't be interrupted (speaker identification,
model loads) don't hold up the stop for more than 10 s. Cancel marks the job failed with
"Cancelled by user", also when it lands between two stages or while the worker is claiming it;
Retry restarts it. A link job whose folder holds a half-finished download (yt-dlp scratch files, or
two finished-looking files) downloads again instead of failing. A tool that runs past its timeout
or is cancelled is ended with every process it started.

**Progress.** Transcription, the speaker-model download and summary parts report a fraction and
message, throttled to 2 s or 2 points. A link download, a Whisper download and model loads report a
message only; extract is indeterminate.

## 6. Summaries

- Prompts are `summarize_v1` and `chapter_v1`, fixed verbatim. The transcript block is
  `Recording duration: <round 1> seconds.`, `Speakers detected: <sorted ids>.`, then
  `[<start %.1f>s] <speaker>: <text>` per segment. One user message; temperature from settings (default 0.2).
- Output contract (§2) with `SummaryOutput { derived_title, tldr, key_points[{text, timestamp?}],
  action_items[{text, owner?, due?}], speaker_summary{id: text} }`; `speaker_summary` keeps the
  model's key order; `null` lists read as empty.
- **Budget.** Context = min(Settings ▸ Context, the model's window). Single pass when the transcript
  is at most 100,000 characters **and** the prompt fits context − max output − 700. Otherwise
  map-reduce: chunks of ≤ 32,000 characters split only at speaker changes, shrunk to the real token
  budget (exact counts from the model's tokenizer), any chunk still too long split again (at a turn
  only when unavoidable). The reduce pass sees one `CHUNK_NN` line per part, lists the real
  speakers, and its output drops `CHUNK_NN` owners, timestamps and speaker keys.
- **Audit.** One `llm_calls` row per attempt: purpose (`summarize`, `summarize_chunk_<i>`,
  `summarize_reduce`, `…_repair`), model, prompt/completion tokens, latency, success, error
  (`no_json:`, `schema_validation:`, `generation:`), request (messages, schema, parameters),
  response (text, finish reason).
- **Notes.** `note.md` is byte-for-byte the golden template output (standard and chapter), with
  `generated_at` as `YYYY-MM-DDTHH:MM:SS+00:00`.
- **MLX memory.** The buffer cache is capped at 256 MB and prefill runs in 512-token steps (uncapped,
  a 22k-token prompt peaked at 13 GB on the 1.7B model).

## 7. Operations

| Action | Rule |
| --- | --- |
| Mark done | finished jobs; sets `approved_at`, keeps audio |
| Approve & discard audio | finished jobs; deletes `source.*` and `audio.wav`, sets `audio_discarded_at` |
| Summarize again / as chapter | finished or failed jobs with a transcript; works after the audio is discarded; replaces the note |
| Transcribe again (any size) | finished or failed jobs that have audio (not offered otherwise); deletes the note first, then that model's run; replaces the note |
| Retry | failed jobs; restarts at ingest (ingest/extract), transcribe, diarize (diarize/merge) or summarize; refused before summarize when the audio is gone |
| Cancel | running → failed "Cancelled by user"; queued → same, at once |
| Delete job | not while running; removes its note file, folder, rows and any upload not yet ingested |
| Delete note | removes the row, the Markdown file and the job's `summary.json` and `note.md`; the job and transcript stay |

- **Summary model.** Summarize again, as chapter, Transcribe again and Retry switch the job to the
  summary model chosen in Settings now. They are refused when it can't be used here (not imported,
  unknown, a 4-bit NVIDIA model without an NVIDIA GPU, an MLX model off Apple silicon), e.g. "The
  summary model <name> isn't imported (Settings ▸ Models)". A job that reaches summarize without it
  fails with "The summary model <name> isn't imported. Open Settings ▸ Models to import it."
- **Atomic.** Delete and retry act on the database in one conditional statement, and re-run in one
  transaction on a finished or failed job: a job the worker has just claimed is left alone, and files
  are touched only when a row changed.
- **Inside the library.** A note's file is found by its file name inside `Notes/`, whatever path the
  database holds. Deleting never reaches outside the library.
- **Files in use.** On Windows a file that can't be deleted yet (audio still playing, an open note)
  is recorded as deleted at once and removed on a later hourly pass.
- **Uploads.** Refused unless the free space is at least the file's size plus 1 GB. An interrupted
  upload resumes while its page stays open; after a reload it starts again (a known limit).

## 8. Speech models

Whisper models download from Hugging Face into `Models/whisper` (`Models/whisper-mlx` on Apple
silicon), and the speaker models from fixed Hugging Face revisions into `Models/speaker`, the
first time a job needs them, or in advance from Settings ▸ Models (from any device; removing them
only from this machine). A download failure is transient; a speaker-model checksum mismatch is
permanent. Presence checks are local.

## 9. Summary models

Settings ▸ Models shows the catalog for this machine, the `hf download … --local-dir …` command for
each, and Import folder (also `vidnotes-web import-model <folder>`). Import identifies the model by
its `config.json` hash, checks every file's size, copies through a staging folder while hashing
(symlinks followed, so a Hugging Face cache snapshot works), compares each SHA-256 with the catalog,
writes `.vidnotes-model.json` and swaps the folder into `Models/llm`. An imported model becomes the
Settings choice when the current one isn't imported. Import and removal are refused while a job runs:
"A job is running. Import/Remove models once it has finished."

## 10. Persistence

SQLite with migrations `v1` and `web-v1`, applied in order, recorded in `schema_migrations` and never
edited once shipped. A library written by a newer version is refused: "This library was written by a
newer version of VidNotes. Update it to open the library." Times are ISO-8601 UTC text with
milliseconds, JSON columns are `TEXT CHECK (json_valid(…))`, and the jobs' stage and model columns
have `CHECK (… IN …)`.

| Table | Notes |
| --- | --- |
| `jobs` | stage/model CHECKs, `import_path`, `import_move`; `note_id → notes ON DELETE SET NULL` |
| `job_events` | append-only; `event_type IN (start, progress, complete, error)`; cascade |
| `transcription_runs` | `UNIQUE (job_id, whisper_model)`; segments, speaker segments, aligned segments as JSON |
| `notes` | `UNIQUE (job_id)` (one note per job); `note_uuid` lowercase; speakers as an ordered JSON object |
| `notes_fts` | FTS5 external content over title, tldr, body; kept by triggers |
| `transcript_fts` | FTS5 rows per aligned segment (job id, index, start, speaker, text); rewritten with the aligned segments, purged on job delete |
| `llm_calls` | audit (§6); `job_id ON DELETE SET NULL` |
| `settings` | one JSON document under key `settings`; tolerant decoding; `VIDNOTES_<SECTION>__<KEY>` env overrides (not stored) |
| `upload_sessions` | `web-v1`: chunked browser uploads |

Search = `notes_fts MATCH` ∪ title `LIKE` (escaped) ∪ `transcript_fts MATCH` → note, newest first,
50 at most, unranked.

## 11. Pages

A sidebar with New job, Notes, Jobs (active and failed counts as badges), Search, Settings and a
quick search box. Live updates come from one Server-Sent Events stream of all job events
(`/api/events`, resumable with `Last-Event-ID`; `/api/state`, `/api/models` and `/healthz` also exist); pages update progress in place and reload on stage
changes. Actions are HTML forms that redirect back.

- **Notes:** the 25 most recent with date and AI summary; "N active" / "N failed" pills open the
  filtered jobs list; an empty state with New job.
- **New job:** Files (drop or choose, title, Whisper model, upload progress per file; a failing
  piece is retried up to 6 times) and Link (link, title, Whisper model). The page explains an
  unusable summary model or a missing tool and points to Settings; Upload is disabled while the
  summary model is unusable or ffmpeg is missing, Queue while the model is unusable or any tool is
  missing.
- **Jobs:** up to 100, newest first; filter All / Active / Done / Failed; stage badge, link or file
  icon, note indicator, inline progress.
- **Job:** stage, error box, the seven steps (done / running / failed / pending) with progress,
  message and a live elapsed timer; Retry, Cancel, a Re-run menu (summarize again, as chapter,
  transcribe again with any size), Delete; details; event log. A re-run that would replace a note
  asks first: "Re-summarize this recording? The current note is replaced.", the chapter wording, or
  "Transcribe this recording again? The current note is replaced."
- **Note:** title, AI summary, details (created, AI model, summary style, length, speakers, source
  link or file, Whisper size), an audio player over `audio.wav` with range requests, the rendered
  body, the transcript (`M:SS` jump buttons, "Speaker N" labels blank for one speaker, 8 colours by
  first appearance, current line highlighted), Summarize as chapter (standard notes), Mark done
  (until approved), Approve & discard audio, Download .md, Delete note. Discarded audio answers 410.
- **Search:** notes and transcripts; transcript hits show the time and snippet.
- **Settings:** Summaries (model, context 4,096–40,960, max summary length 256–8,192), Transcription
  (default Whisper size, device, precision), Speakers (on/off, clustering threshold 0.1–1.5; values
  out of range are refused), Tools (paths), Display (time zone,
  default the server's), Models (§8, §9), Library (folders). `vidnotes-web doctor` checks Python,
  SQLite FTS5, the library, the tools, the GPU, the CUDA libraries, PyTorch, the summary model and
  the speech models.

## 12. Memory and performance

A 12 GB NVIDIA GPU holds Whisper `large-v3` or the Qwen3 8B 4-bit model, one at a time. The worker
holds the model slot for one stage at a time and frees GPU memory before an out-of-memory retry.
On an Apple M3 Pro with 18 GB, a 22,000-token prompt on Qwen3 8B 4-bit peaks at about 8 GB of MLX
memory, and the MLX memory is fully released after unload.

## 13. Testing

- `uv run pytest`: the fixtures and goldens in `tests/fixtures` (notes, prompts, slugs, the output
  contract), the shared rule vectors (merge, chunking, note paths, overrides, owners, retry, source
  names, titles), the store, the worker on fakes (resume at every stage, retry, cancel), every
  operation, uploads, the structured client, map-reduce and budget, tools, the Apple GPU paths on
  fakes, and the app through FastAPI's test client (pages, upload flow, range requests, SSE,
  settings, the request guard).
- `VIDNOTES_LIVE_TESTS=1 VIDNOTES_LIVE_MODELS=<scratch folder> VIDNOTES_LIVE_LLM_DIR=<a model folder>
  uv run pytest tests/test_live.py -s`: real engines. Without `VIDNOTES_LIVE_MODELS` the speech
  models download into the real library. Off the Mac (no `say`) add
  `VIDNOTES_LIVE_MEDIA=<a two-speaker recording>`.

## 14. Out of scope

Authentication, HTTPS, multiple users, PostgreSQL, Docker, WSL2, Linux on ARM, a desktop wrapper, Ollama,
OpenAI-compatible or any separate model server, cloud inference, downloading summary models from
the app, vector or semantic search, live transcription, speaker-name enrollment or renaming, PDF
export, an in-app prompt editor, tags or folders, translation, mobile apps, sync between libraries.
