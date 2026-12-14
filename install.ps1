<#
Install VidNotes on a Windows PC. Run it from the VidNotes folder in PowerShell:

  powershell -ExecutionPolicy Bypass -File .\install.ps1                 tools, Python packages, the summary model, then a check
  powershell -ExecutionPolicy Bypass -File .\install.ps1 -Model ID       a different summary model: qwen3-8b-bnb-4bit, qwen3-4b-bnb-4bit or qwen3-1.7b
  powershell -ExecutionPolicy Bypass -File .\install.ps1 -NoModel        skip the summary model (import one later in Settings)
  powershell -ExecutionPolicy Bypass -File .\install.ps1 -StartAtSignIn  also start VidNotes when you sign in (Task Scheduler)

Safe to run again: it skips what is already there. On a Mac or Linux use install.sh.
#>
param(
    [string]$Model = "",
    [switch]$NoModel,
    [switch]$StartAtSignIn
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Say($message) { Write-Host "`n==> $message" -ForegroundColor Cyan }
function Fail($message) { Write-Host "`ninstall.ps1: $message" -ForegroundColor Red; exit 1 }
function Have($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Check($what) { if ($LASTEXITCODE -ne 0) { Fail "$what failed (exit code $LASTEXITCODE)." } }
function Refresh-Path {
    $winget = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
    $env:Path = @(
        [Environment]::GetEnvironmentVariable("Path", "Machine"),
        [Environment]::GetEnvironmentVariable("Path", "User"),
        $winget,
        (Join-Path $HOME ".local\bin")
    ) -join ";"
}

if ($env:OS -ne "Windows_NT") { Fail "install.ps1 is for Windows. On a Mac or Linux use install.sh." }

# --- 1. Tools: uv, ffmpeg, ffprobe, yt-dlp ---------------------------------------------------------

Refresh-Path
$packages = @()
if (-not (Have "uv")) { $packages += "astral-sh.uv" }
if (-not ((Have "ffmpeg") -and (Have "ffprobe"))) { $packages += "Gyan.FFmpeg" }
if (-not (Have "yt-dlp")) { $packages += "yt-dlp.yt-dlp" }
if ($packages.Count -gt 0) {
    if (-not (Have "winget")) { Fail "winget is needed (App Installer from the Microsoft Store)." }
    foreach ($id in $packages) {
        Say "Installing $id with winget"
        winget install --id $id --exact --accept-source-agreements --accept-package-agreements --disable-interactivity
        Check "winget install $id"
    }
    Refresh-Path
}
foreach ($tool in "uv", "ffmpeg", "ffprobe", "yt-dlp") {
    if (-not (Have $tool)) { Fail "$tool is still not found. Open a new PowerShell window and run install.ps1 again." }
}
if (-not (Have "nvidia-smi")) {
    Write-Host "`nNote: no NVIDIA driver found (nvidia-smi). VidNotes will run on the CPU: slow, and only"
    Write-Host "the Qwen3 1.7B summary model works without a GPU. Install the driver from nvidia.com first."
}

# --- 2. Python and packages --------------------------------------------------------------------------

Say "Installing Python 3.12 and the packages (the first time downloads PyTorch with CUDA, about 3 GB)"
uv sync
Check "uv sync"

# --- 3. The summary model ----------------------------------------------------------------------------

$catalog = @'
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
'@

if (-not $NoModel) {
    # id, name, repo, revision, folder, size in GB, imported (1/0): from the app's own catalog.
    $info = $catalog | uv run python - $Model
    Check "Reading the model catalog"
    $id, $name, $repo, $revision, $folder, $gb, $imported = ($info | Select-Object -Last 1).Trim().Split("`t")
    if ($imported -eq "1") {
        Say "$name is already imported"
    } else {
        $answer = Read-Host "Download and import $name from Hugging Face ($gb GB)? [Y/n]"
        if ($answer -match "^[Nn]") {
            Write-Host "Skipped. Import it later in Settings > Models."
        } else {
            $target = "models\$folder"
            $fresh = -not (Test-Path $target)
            Say "Downloading $name"
            uv run hf download $repo --revision $revision --local-dir $target
            Check "Downloading $name"
            Say "Importing $name (every file is checked against its published SHA-256)"
            uv run vidnotes-web import-model $target
            Check "Importing $name"
            if ($fresh) {
                Remove-Item -Recurse -Force $target
                Write-Host "Removed the download in $target`: VidNotes keeps its own checked copy."
            }
        }
    }
}

# --- 4. Check, and start at sign-in ------------------------------------------------------------------

Say "Checking the setup"
uv run vidnotes-web doctor

if ($StartAtSignIn) {
    Say "Starting VidNotes when you sign in (Task Scheduler)"
    uv run vidnotes-web startup install
    Check "startup install"
}

Write-Host @"

Done. Start VidNotes with:

    cd "$PWD"; uv run vidnotes-web serve

then open http://localhost:8800 in your browser.
"@
