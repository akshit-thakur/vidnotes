# VidNotes

VidNotes turns a video, an audio file or a link into a Markdown note: a speaker-labelled
transcript, a summary, key points, action items and a line per speaker. It is a website you run on
your own machine and use from a browser; nothing leaves that machine.

It runs on Windows, Linux and macOS. It installs natively, not in Docker, so Whisper and the summary
model use the GPU directly: CUDA on a PC with an NVIDIA GPU (Windows or Linux), Metal (MLX) on an
Apple-silicon Mac. Without a GPU it still works on the CPU, slowly, with the small summary model.
The design of record is [SPEC.md](SPEC.md).

| Step | Engine | Where |
| --- | --- | --- |
| Audio | ffmpeg, yt-dlp for links | command-line tools |
| Transcript | faster-whisper (CUDA, half precision); mlx-whisper on a Mac | GPU |
| Speakers | pyannote segmentation 3.0 + WeSpeaker on ONNX Runtime | CPU |
| Summary | Qwen3 8B 4-bit from Hugging Face, loaded in the app (transformers + bitsandbytes; mlx-lm on a Mac) | GPU |

Only one model uses the GPU at a time, so 12 GB covers Whisper large-v3 and the 8B summary model.

## Install

You need `git`, and for the GPU the NVIDIA driver (no CUDA toolkit: the CUDA libraries come with
the Python packages). The install script does the rest: it installs `uv`, ffmpeg and yt-dlp if they
are missing, Python 3.12 and the packages, then downloads the summary model from Hugging Face (it asks
first), imports it with every file checked against its published SHA-256, and runs `doctor`. It is
safe to run again.

**Windows** (PowerShell):

```powershell
git clone https://github.com/akshit-thakur/vidnotes.git $HOME\vidnotes
cd $HOME\vidnotes
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**Linux** (x86-64; installing ffmpeg asks for your password) **and macOS** (Apple silicon, with
[Homebrew](https://brew.sh)):

```sh
git clone https://github.com/akshit-thakur/vidnotes.git ~/vidnotes
cd ~/vidnotes
./install.sh
```

Options: `-Model ID` / `--model ID` picks another summary model, `-NoModel` / `--no-model` skips
it (import one later in Settings ▸ Models), and `-StartAtSignIn` (Windows) / `--start-at-login`
(Linux) starts VidNotes when you sign in.

## Run

```sh
uv run vidnotes-web serve       # then open http://localhost:8800
uv run vidnotes-web doctor      # checks tools, GPU and models: every line should say OK
```

Start it automatically when you sign in, without a window (logs go to the library's `Logs` folder):
`uv run vidnotes-web startup install` sets up Task Scheduler on Windows and a systemd user unit on
Linux. `startup status` shows it and `startup remove` undoes it. On a Mac, run `serve`.

### Use it from another computer or a phone

VidNotes has no login, so only do this on your home network.

1. Serve on all interfaces: `uv run vidnotes-web serve --host 0.0.0.0`
   (for login start: `uv run vidnotes-web startup install --host 0.0.0.0`).
2. Allow port 8800 on private networks. Windows, in an administrator PowerShell:
   ```powershell
   New-NetFirewallRule -DisplayName "VidNotes" -Direction Inbound -Protocol TCP -LocalPort 8800 -Action Allow -Profile Private
   ```
   Linux: `sudo firewall-cmd --permanent --add-port=8800/tcp && sudo firewall-cmd --reload`
   (firewalld) or `sudo ufw allow 8800/tcp` (ufw).
3. Open `http://<pc-name>:8800` from the other device. The PC's name, `<pc-name>.local` and private
   IP addresses work as they are; for any other name (a router DNS entry, say) set
   `VIDNOTES_ALLOWED_HOSTS=name1,name2` before starting VidNotes.

### Summary models by hand

Settings ▸ Models shows each model's exact download command, pinned to a revision. Download one, then
import its folder there or with `uv run vidnotes-web import-model <folder>`; afterwards the download
can be deleted.

## Library

`%LOCALAPPDATA%\VidNotes` (Windows), `~/.local/share/vidnotes` (Linux, or `$XDG_DATA_HOME/vidnotes`)
or `~/Library/Application Support/VidNotes Web` (Mac):

- `vidnotes.sqlite`: jobs, events, transcripts, notes, the summary audit log, settings.
- `Jobs/<id>/`: source media, `audio.wav` and the pipeline's JSON files.
- `Notes/`: one Markdown file per note.
- `Models/`: the imported summary model (`llm/`), Whisper and speaker models (downloaded on first use).
- `Uploads/`, `Logs/`.

`--data-dir` or `VIDNOTES_DATA_DIRECTORY` points VidNotes at another folder.

## Develop

```sh
uv sync
uv run pytest                                  # fixtures, goldens and fake engines
uv run ruff check src tests && uv run ruff format --check src tests
VIDNOTES_LIVE_TESTS=1 VIDNOTES_LIVE_MODELS=/tmp/vn-live VIDNOTES_LIVE_LLM_DIR=models/Qwen3-1.7B uv run pytest tests/test_live.py -s   # every real engine
```

## License

[MIT](LICENSE)
