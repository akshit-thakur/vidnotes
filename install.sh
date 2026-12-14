#!/usr/bin/env bash
# Install VidNotes on an Apple-silicon Mac or an x86-64 Linux PC. Run it from the VidNotes folder:
#
#   ./install.sh                     tools, Python packages, the summary model, then a check
#   ./install.sh --model ID          a different summary model: qwen3-8b-bnb-4bit, qwen3-4b-bnb-4bit or
#                                    qwen3-1.7b on Linux; qwen3-8b-4bit, qwen3-4b-4bit or qwen3-1.7b-4bit on a Mac
#   ./install.sh --no-model          skip the summary model (import one later in Settings)
#   ./install.sh --start-at-login    Linux: also start VidNotes when you log in (systemd user unit)
#
# Safe to run again: it skips what is already there. On Windows use install.ps1.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\ninstall.sh: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

MODEL="" SKIP_MODEL=0 AT_LOGIN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?--model needs a model id}"; shift 2 ;;
    --no-model) SKIP_MODEL=1; shift ;;
    --start-at-login) AT_LOGIN=1; shift ;;
    -h | --help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done

case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) PLATFORM=mac ;;
  Linux/x86_64) PLATFORM=linux ;;
  *) die "VidNotes runs on Apple-silicon Macs, x86-64 Linux and Windows (install.ps1); this is $(uname -s)/$(uname -m)." ;;
esac

# --- 1. Tools: uv, ffmpeg, ffprobe, yt-dlp ---------------------------------------------------------

if [ "$PLATFORM" = mac ]; then
  have brew || die "Homebrew is needed first: https://brew.sh"
  missing=()
  have uv || missing+=(uv)
  { have ffmpeg && have ffprobe; } || missing+=(ffmpeg)
  have yt-dlp || missing+=(yt-dlp)
  if [ ${#missing[@]} -gt 0 ]; then
    say "Installing ${missing[*]} with Homebrew"
    brew install "${missing[@]}"
  fi
else
  export PATH="$HOME/.local/bin:$PATH"
  if ! have uv; then
    say "Installing uv (https://docs.astral.sh/uv/) into ~/.local/bin"
    have curl || die "curl is needed to install uv."
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if ! { have ffmpeg && have ffprobe; }; then
    say "Installing ffmpeg (asks for your password)"
    if have apt-get; then
      sudo apt-get update && sudo apt-get install -y ffmpeg
    elif have dnf; then
      sudo dnf install -y ffmpeg || sudo dnf install -y ffmpeg-free
    elif have pacman; then
      sudo pacman -S --needed --noconfirm ffmpeg
    elif have zypper; then
      sudo zypper install -y ffmpeg
    else
      die "Install ffmpeg with your package manager, then run ./install.sh again."
    fi
  fi
  if ! have yt-dlp; then
    say "Installing yt-dlp with uv"
    uv tool install yt-dlp
  fi
  have nvidia-smi || printf '\nNote: no NVIDIA driver found (nvidia-smi). VidNotes will run on the CPU: slow, and only\nthe Qwen3 1.7B summary model works without a GPU.\n'
fi

# --- 2. Python and packages --------------------------------------------------------------------------

say "Installing Python 3.12 and the packages (the first time downloads a few GB)"
uv sync

# --- 3. The summary model ----------------------------------------------------------------------------

if [ "$SKIP_MODEL" = 0 ]; then
  # id, name, repo, revision, folder, size in GB, imported (1/0): from the app's own catalog.
  info=$(uv run python - "$MODEL" <<'PY'
import sys

from vidnotes_web.catalog import ModelLifecycle, default_model_id, loadable_models
from vidnotes_web.hardware import apple_silicon
from vidnotes_web.paths import DataPaths, default_root
from vidnotes_web.speech import cuda_devices

usable = {m.id: m for m in loadable_models()}
wanted = sys.argv[1] if len(sys.argv) > 1 else ""
if not wanted:
    wanted = default_model_id()
    if not apple_silicon() and cuda_devices() == 0:
        wanted = next(m.id for m in usable.values() if m.runtime == "plain")
if wanted not in usable:
    sys.exit(f"Unknown summary model {wanted!r} for this machine. Choose one of: {', '.join(usable)}")
m = usable[wanted]
imported = ModelLifecycle(DataPaths(default_root())).installed(m.id) is not None
fields = [m.id, m.display_name, m.repo, m.revision, m.repo.split("/")[-1], f"{m.total_bytes / 1e9:.1f}"]
print("\t".join([*fields, "1" if imported else "0"]))
PY
  ) || die "could not read the model catalog."
  IFS=$'\t' read -r id name repo revision folder gb imported <<<"$info"
  if [ "$imported" = 1 ]; then
    say "$name is already imported"
  else
    answer=y
    if [ -t 0 ]; then
      read -r -p "Download and import $name from Hugging Face ($gb GB)? [Y/n] " answer || answer=y
    fi
    case "${answer:-y}" in
      [Nn]*) echo "Skipped. Import it later in Settings ▸ Models." ;;
      *)
        fresh=0
        [ -d "models/$folder" ] || fresh=1
        say "Downloading $name"
        uv run hf download "$repo" --revision "$revision" --local-dir "models/$folder"
        say "Importing $name (every file is checked against its published SHA-256)"
        uv run vidnotes-web import-model "models/$folder"
        if [ "$fresh" = 1 ]; then
          rm -rf "models/$folder"
          echo "Removed the download in models/$folder: VidNotes keeps its own checked copy."
        fi
        ;;
    esac
  fi
fi

# --- 4. Check, and start at login --------------------------------------------------------------------

say "Checking the setup"
uv run vidnotes-web doctor || true

if [ "$AT_LOGIN" = 1 ]; then
  if [ "$PLATFORM" = linux ]; then
    say "Starting VidNotes at login (systemd user unit)"
    uv run vidnotes-web startup install
  else
    echo "Start at login is not set up on a Mac; run VidNotes with the command below."
  fi
fi

cat <<EOF

Done. Start VidNotes with:

    cd "$PWD" && uv run vidnotes-web serve

then open http://localhost:8800 in your browser.
EOF
