# JARVIS — Local Bilingual Workstation AI Assistant (Windows)

JARVIS is a persistent, low-latency desktop AI assistant for Windows powered by a local LLM (**Ollama / Qwen 3.5 9B**), a **12-server Model Context Protocol (MCP)** background daemon, **PostgreSQL** memory and session checkpointing, **GPU-accelerated English + Hindi voice I/O**, a transparent **Arc-Reactor Desktop HUD**, a **global screen-snip visual tutor** (`Alt+Shift+J`), and a **Snip-to-3D Hologram Stage** (`Alt+Shift+3`).

![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)
![Package Manager](https://img.shields.io/badge/Managed%20by-uv-DE5FE9)
![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20%7C%20Qwen%203.5%209B-111111)
![Orchestration](https://img.shields.io/badge/Agent-LangGraph%20%2B%2012%20MCP%20Servers-2E7D32)
![UI](https://img.shields.io/badge/HUD%20%26%203D-PySide6%20%2B%20Three.js-0891B2)

---

## Table of Contents

- [Core Features](#core-features)
- [Architecture](#architecture)
- [MCP Services & Ports](#mcp-services--ports)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Configuration (`.env`)](#configuration-env)
- [Daily Usage & Command Reference](#daily-usage--command-reference)
- [Project Layout](#project-layout)
- [Maintenance & Troubleshooting](#maintenance--troubleshooting)
- [Security & Privacy](#security--privacy)

---

## Core Features

- **Always-Warm Background Daemon (`jarvis-daemon`):** Waits for PostgreSQL (`5432`) and Ollama (`11434`) at Windows login, launches 12 local FastMCP servers (`8001`–`8012`), the Win32 global hotkey listener, and the Arc-Reactor HUD, with crash-loop protection, clean user-quit handling for the HUD, and fast two-pass shutdown.
- **Low-Latency Bilingual English & Hindi Voice Pipeline:**
  - **STT (`src/voice/stt.py`):** `faster-whisper` (`large-v3-turbo` on NVIDIA CUDA `float16`, with automatic CPU `int8` fallback), native **WASAPI 48 kHz** capture with exact 3:1 decimation to 16 kHz mono, 0.5 s pre-roll buffering, adaptive noise-floor calibration, and peak normalization.
  - **Asymmetric Bilingual Smart Gate:** Evaluates `en` vs `hi` probabilities via `detect_language()` with English-priority gating and script-pure prompts so Indian English commands never flip into Devanagari while Hindi speech still triggers Devanagari transcription automatically (plus instant `"Hindi mode"` / `"English mode"` voice overrides).
  - **TTS (`src/voice/tts.py`):** Parallel sentence-streaming playback (`StreamingSpeaker`) routing English to local **Kokoro ONNX** (`bm_george`, with `en-GB-RyanNeural` fallback) and Hindi Devanagari to **Microsoft Edge Neural TTS** (`hi-IN-MadhurNeural`, with local Kokoro `hm_omega` fallback).
- **Always-On-Top Arc-Reactor Desktop HUD (`src/ui/arc_hud.py`):**
  - Frameless, transparent **PySide6** overlay (0 MB VRAM, ~35 MB RAM) with live state themes (`LISTENING`, `SPEAKING`, `THINKING`, `STANDBY`, and `MUTED`).
  - Real-time **NVML (`nvidia-ml-py`) + `psutil`** outer telemetry rings for GPU VRAM usage, GPU utilization/temperature, and CPU load, plus audio-reactive radial equalizer bars synced via `hud_state.py`.
  - System tray menu with **Click-Through (Ghost Mode)**, corner snapping, saved screen position, and double-click mute toggle.
- **Global Screen-Snip Visual Tutor (`Alt+Shift+J`) & Snip-to-3D Hologram Stage (`Alt+Shift+3`):**
  - **`Alt+Shift+J`:** Captures any equation, diagram, or paper excerpt from any window and launches a voice-synced **GSAP + KaTeX** browser walkthrough on port `8013`.
  - **`Alt+Shift+3`:** Captures any object on screen, optionally isolates the subject, and projects an interactive **Three.js 3D Hologram** on port `8013` (360° textured GLB mesh with automatic local offline **Depth Anything V2** 3D fallback).
- **Three-State Privacy & Mute System:**
  1. **Global Hard Mute (`Alt+Shift+M`):** Cross-process `.hard_mute` flag that halts microphone capture from any window and immediately turns the Arc-Reactor HUD crimson.
  2. **Conversation Sleep (`"Jarvis mute"` / `"go to sleep"`):** Ignores background chatter until woken via `"Jarvis wake up"`, `"Unmute"`, or `"उठो जार्विस"`.
  3. **Auto-Mute During Visual Narration:** Polls `127.0.0.1:8013/status` so JARVIS never triggers on its own stage narration.
- **Adaptive Reasoning, Persistent Memory & Safe Execution:**
  - **PostgreSQL + LangGraph:** Stores per-thread conversation checkpoints and extracted long-term user memories (`MemoryStore`).
  - **Adaptive Reasoning & Language Lock:** Uses `qwen3.5:9b` reasoning on tools, math, and code while skipping hidden reasoning tokens on simple turns, paired with a recency-weighted output language lock.
  - **Tier 1 Human-in-the-Loop Approval:** Sensitive desktop/system actions require explicit confirmation unless **Desktop Autopilot** is enabled.
  - **Single-Instance Guard:** Uses a Windows named mutex (`Local\JARVIS_VoiceLoop_SingleInstance`) to prevent overlapping voice loops.

---

## Architecture

```mermaid
flowchart LR
    subgraph Boot["Windows Logon (JARVIS-Background-Daemon)"]
        D["src/daemon.py Supervisor"]
        HK["Win32 Hotkeys\nAlt+Shift+J | Alt+Shift+M | Alt+Shift+3"]
        HUD["Arc-Reactor HUD\nPySide6 + NVML (0 MB VRAM)"]
        MCP["12 FastMCP Servers\n127.0.0.1:8001–8012"]
        STAGE["Visual Tutor & 3D Hologram Stage\n127.0.0.1:8013"]
    end

    subgraph Client["Foreground Client (jarvis / jarvis --voice)"]
        STT["faster-whisper\nCUDA float16 + WASAPI 48kHz"]
        LG["LangGraph Agent\n(src/core/graph.py)"]
        TTS["StreamingSpeaker\nKokoro ONNX + Edge TTS"]
    end

    subgraph Backends["Local Backends"]
        OL["Ollama\nqwen3.5:9b (11434)"]
        PG["PostgreSQL\nCheckpoints & Memory (5432)"]
    end

    D --> MCP
    D --> HK
    D --> HUD
    HK -->|Alt+Shift+J Visual Tutor| STAGE
    HK -->|Alt+Shift+3 Snip-to-3D| MCP
    HK -->|Hard Mute Flag| STT
    HK -.->|Mute State| HUD
    STAGE -.->|Auto-Mute & Speaking Status| STT
    STAGE -.->|Speaking Pulse| HUD
    STT --> LG
    LG --> OL
    LG --> PG
    LG --> MCP
    LG --> TTS
    TTS -.->|Live RMS Level| HUD
```

### MCP Services & Ports

| Port | Server Module | Responsibility |
| :--- | :--- | :--- |
| `8001` | `src.mcp_servers.workspace` | Local workspace file operations |
| `8002` | `src.mcp_servers.notes` | Local note taking and retrieval |
| `8003` | `src.mcp_servers.skills` | Reusable agent skills and workflows |
| `8004` | `src.mcp_servers.web` | Live web search and fetching |
| `8005` | `src.mcp_servers.system` | Windows system inspection and utilities |
| `8006` | `src.mcp_servers.vision` | Screen capture, OCR, `image_to_3d`, and `snip_to_3d` (360° GLB + Depth Anything V2) |
| `8007` | `src.mcp_servers.notion` | Notion workspace sync |
| `8008` | `src.mcp_servers.github` | GitHub repository and issue tools |
| `8009` | `src.mcp_servers.sandbox` | Isolated code execution |
| `8010` | `src.mcp_servers.browser` | Browser automation |
| `8011` | `src.mcp_servers.desktop` | Windows UI automation (supports Autopilot) |
| `8012` | `src.mcp_servers.animator` | Concept animation compiler & 3D Hologram launcher MCP endpoint |
| `8013` | Animator & Hologram Stage HTTP Server | Voice-synced GSAP + KaTeX tutor, Three.js 3D Hologram Stage (`/holo/`), and `/status` mute endpoint |

---

## Prerequisites

- **OS:** Windows 10 or Windows 11 (uses Win32 `RegisterHotKey`, WASAPI audio, and named mutexes)
- **Python:** 3.12+ (managed automatically by `uv`)
- **Package Manager:** [Astral `uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU (Recommended):** NVIDIA RTX GPU with 8 GB+ VRAM for `qwen3.5:9b` + CUDA `float16` Whisper STT (CUDA 12 `cublas`/`cudart`/`cudnn` runtime wheels are managed via `uv`; CPU `int8` fallback works without a GPU)
- **Local LLM:** [Ollama](https://ollama.com/) with `qwen3.5:9b` pulled
- **Database:** [PostgreSQL](https://www.postgresql.org/download/windows/) 15+ running as a Windows service (`Automatic` startup)
- **Microphone Permissions:** Windows **Settings → Privacy & security → Microphone → Let desktop apps access your microphone** enabled

---

## Installation & Setup

### 1. Clone the Repository

```powershell
git clone [https://github.com/](https://github.com/)<your-username>/jarvis.git C:\Users\$env:USERNAME\jarvis
Set-Location C:\Users\$env:USERNAME\jarvis
```

### 2. Install `uv` and Pull the Local LLM

```powershell
# Install uv via Astral's standalone PowerShell installer (or: winget install --id=astral-sh.uv -e)
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"

# Pull the primary local reasoning model in Ollama
ollama pull qwen3.5:9b
```

Verify **Start Ollama at login** is enabled from the Ollama system tray icon.

### 3. Download Local Kokoro ONNX Voice Weights

Download `kokoro-v1.0.onnx` (~310 MB) and `voices-v1.0.bin` (~27 MB) from the `thewh1teagle/kokoro-onnx` release into the project root (or your models directory):

```powershell
Invoke-WebRequest `
    -Uri "[https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx](https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx)" `
    -OutFile ".\kokoro-v1.0.onnx"

Invoke-WebRequest `
    -Uri "[https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin](https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin)" `
    -OutFile ".\voices-v1.0.bin"
```

### 4. Create the PostgreSQL Database

Create a database named `jarvis` (tables and checkpointer schemas initialize automatically on first launch):

```powershell
psql -U postgres -c "CREATE DATABASE jarvis;"
```

*(Optional, run in an elevated PowerShell prompt to guarantee cold-boot availability:)*

```powershell
Set-Service -Name "postgresql*" -StartupType Automatic
```

### 5. Configure `.env`

Copy `.env.example` to `.env` and fill in your PostgreSQL credentials, Kokoro model paths, microphone index, and optional API keys:

```powershell
Copy-Item .env.example .env
notepad .env
```

### 6. Run the One-Command Bootstrap (Recommended)

`scripts/bootstrap.ps1` syncs dependencies (`uv sync --locked`), installs global editable CLI commands (`jarvis` and `jarvis-daemon`), updates your Windows `PATH`, registers the interactive `JARVIS-Background-Daemon` logon Scheduled Task, creates Start Menu shortcuts, and verifies all 12 MCP ports:

```powershell
.\scripts\bootstrap.ps1
```

*(Optional: install `uv add rembg onnxruntime` if you want local background cutout before uploading screen snips to 3D mesh generation.)*

<details>
<summary><strong>Manual Installation Steps (without bootstrap.ps1)</strong></summary>

```powershell
# 1. Install dependencies (including PySide6 HUD, NVML telemetry, 3D tools, and CUDA 12 runtime wheels)
uv sync --locked
uv tool install --editable . --force --reinstall
uv tool update-shell
$env:PATH = "$((uv tool dir --bin).Trim());$env:PATH"

# 2. Register the Windows logon daemon (MUST use Interactive LogonType so the PySide6 HUD draws on desktop)
$DaemonExe = Join-Path (uv tool dir --bin).Trim() "jarvis-daemon.exe"
$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -Command `"& '$DaemonExe'`"" `
    -WorkingDirectory (Get-Location).Path
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Days 365)

Register-ScheduledTask `
    -TaskName "JARVIS-Background-Daemon" `
    -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings -Force

# 3. Start the daemon and create Start Menu shortcuts
Start-ScheduledTask -TaskName "JARVIS-Background-Daemon"
.\scripts\install-shortcuts.ps1
```

</details>

---

## Configuration (`.env`)

```env
# Database & Local LLM
DATABASE_URL=postgresql://postgres:password@localhost:5432/jarvis
OLLAMA_BASE_URL=[http://127.0.0.1:11434](http://127.0.0.1:11434)
OLLAMA_CONTEXT_LENGTH=8192
JARVIS_EXEC_MODEL=qwen3.5:9b

# Speech-to-Text (faster-whisper CUDA float16 with automatic CPU int8 fallback)
JARVIS_STT_MODEL=large-v3-turbo      # Use 'small' or 'medium' for tighter VRAM headroom
JARVIS_STT_DEVICE=cuda               # 'cuda' or 'cpu'
JARVIS_STT_COMPUTE=float16           # 'float16' recommended for RTX 50-series; 'int8' for CPU
JARVIS_STT_LANG=smart                # 'smart' (asymmetric en/hi gate) | 'en' | 'hi'
JARVIS_STT_HI_THRESHOLD=0.72
JARVIS_SILENCE_SECONDS=0.65

# Microphone (pin a WASAPI device index for clearest capture)
JARVIS_MIC_DEVICE=9
JARVIS_MIC_RATE=48000
JARVIS_MIC_CHANNELS=2

# Text-to-Speech (Kokoro ONNX + Edge Neural TTS)
JARVIS_VOICE_EN=bm_george
JARVIS_EDGE_VOICE_EN=en-GB-RyanNeural
JARVIS_EDGE_VOICE_HI=hi-IN-MadhurNeural
JARVIS_EDGE_RATE_HI=+6%
JARVIS_KOKORO_MODEL=C:\Users\<your-username>\jarvis\kokoro-v1.0.onnx
JARVIS_KOKORO_VOICES=C:\Users\<your-username>\jarvis\voices-v1.0.bin

# Global Hotkeys, 3D Hologram & Arc-Reactor HUD
JARVIS_SNIP_HOTKEY=alt+shift+j
JARVIS_MUTE_HOTKEY=alt+shift+m
JARVIS_SNIP3D_HOTKEY=alt+shift+3
JARVIS_SNIP3D_MODE=mesh              # 'mesh' (360° GLB + Depth fallback) | 'fast' (instant local depth)
JARVIS_HUD_ENABLED=true
JARVIS_WAKE_WORD_ONLY=false
```

---

## Daily Usage & Command Reference

### Launch Modes

| Command / Shortcut | Mode |
| :--- | :--- |
| `jarvis --voice` (or Start Menu → **JARVIS Voice**) | Bilingual voice assistant attached to the warm MCP daemon |
| `jarvis` (or Start Menu → **JARVIS CLI**) | Interactive terminal client attached to the warm MCP daemon |
| `jarvis-daemon` | Background supervisor for ports `8001`–`8012`, hotkeys, and Arc-Reactor HUD (runs automatically at login) |
| `.\scripts\restart-jarvis.ps1` (or Start Menu → **Restart JARVIS Daemon**) | Cleanly stops lingering workers/HUD, restarts the daemon, and verifies active ports |

### Global Win32 Hotkeys (Work From Any Window)

| Hotkey | Behavior | Audio Cue |
| :--- | :--- | :--- |
| **`Alt + Shift + J`** | Drag a cyan box over any equation, chart, or paragraph to launch the voice-synced GSAP + KaTeX visual tutor (auto-pauses mic during narration) | Single `880 Hz` tone |
| **`Alt + Shift + 3`** | Drag a box over any object on screen to generate and project an interactive **Three.js 3D Hologram** on port `8013` (press `H` in the stage for cyan wireframe mode) | `1046 Hz` chime + spoken confirmation |
| **`Alt + Shift + M`** | Toggle hard microphone mute across processes and switch the Arc-Reactor HUD to crimson `MUTED` | Descending tone (`440 → 330 Hz`) = Muted; Rising tone (`523 → 784 Hz`) = Unmuted |

### Arc-Reactor HUD Controls

| Action | Result |
| :--- | :--- |
| **Left-click & drag** | Move HUD anywhere on screen (position auto-saves to `~/jarvis_workspace/.hud_pos.json`) |
| **Double-click** | Toggle global hard mute (`Alt+Shift+M`) |
| **Right-click HUD or System Tray icon** | Toggle **Click-Through (Ghost Mode)**, snap Top-Right / Bottom-Right, toggle mute, or quit HUD cleanly |

### Voice Commands

| Action | Spoken Phrases (English / Hindi) |
| :--- | :--- |
| **Snip to 3D Hologram** | `"Snip this into a 3D model"`, `"Turn this on my screen into a fast 3D hologram"` |
| **Switch STT Language Mode** | `"Hindi mode"` / `"switch to Hindi"` — `"English mode"` / `"switch to English"` |
| **Enter Conversation Sleep** | `"Jarvis mute"`, `"mute yourself"`, `"go to sleep"`, `"chup ho jao"`, `"म्यूट हो जाओ"`, `"जार्विस म्यूट"` |
| **Wake From Sleep** | `"Jarvis wake up"`, `"unmute"`, `"wake up"`, `"Jarvis listen"`, `"उठो जार्विस"`, `"अनम्यूट"` |
| **Start Fresh Thread** | `"Jarvis new chat"`, `"reset conversation"`, `"clear context"` |
| **Toggle Desktop Autopilot** | `"enable autopilot"` / `"hands free mode"` — `"disable autopilot"` / `"manual approval"` |
| **Approve Tier 1 Tool Call** | `"approve"`, `"yes"`, `"go ahead"`, `"confirm"` (any other reply cancels) |
| **Exit Voice Loop** | `"Jarvis exit"`, `"Jarvis shutdown"`, `"stop listening"` |

---

## Project Layout

| Path | Description |
| :--- | :--- |
| `src/daemon.py` | Background supervisor waiting on PostgreSQL/Ollama, launching 12 MCP servers + hotkey listener + Arc-Reactor HUD with crash-loop protection |
| `src/launch.py` | Smart launcher that attaches immediately when the background daemon is running or boots servers inline |
| `src/cli.py` | Interactive Rich terminal client with live HUD state updates |
| `src/core/graph.py` | LangGraph agent orchestration, adaptive `qwen3.5:9b` reasoning toggle, 3D tool routing, and recency language lock |
| `src/core/db.py` | Async PostgreSQL connection pool and LangGraph checkpointer |
| `src/memory/` | Long-term memory schema, `MemoryStore`, and background extraction worker |
| `src/ui/arc_hud.py` | Frameless transparent PySide6 Arc-Reactor HUD with NVML GPU/VRAM/CPU telemetry rings, Ghost Mode, and tray menu |
| `src/utils/hud_state.py` | Atomic `.hud_state.json` IPC bridge for live listening/thinking/speaking states and Kokoro voice RMS pulse |
| `src/utils/hotkey_listener.py` | Win32 global hotkey listener (`Alt+Shift+J`, `Alt+Shift+M`, `Alt+Shift+3`) |
| `src/utils/snip_to_3d.py` | Standalone fallback runner for `Alt+Shift+3` Snip-to-3D generation |
| `src/voice/loop.py` | Async voice event loop, Windows `SelectorEventLoop`, single-instance mutex, sleep/mute state machine, and Tier 1 approvals |
| `src/voice/stt.py` | CUDA `float16` / CPU `int8` `faster-whisper` loader, Windows CUDA 12 DLL registration, WASAPI 48 kHz capture, and asymmetric `en`/`hi` smart gate |
| `src/voice/tts.py` | `StreamingSpeaker`, Kokoro ONNX English synthesis, Edge Neural Hindi/English synthesis, and bounded `sounddevice` playback |
| `src/voice/mute_state.py` | Cross-process `.hard_mute` flag and `127.0.0.1:8013/status` stage-narration polling |
| `src/mcp_servers/` | 12 FastMCP server modules (`workspace` through `animator`, including `vision` Snip-to-3D and `animator` Three.js Hologram Stage) |
| `scripts/` | `bootstrap.ps1`, `restart-jarvis.ps1`, and `install-shortcuts.ps1` |

---

## Maintenance & Troubleshooting

### Check Daemon & HUD Logs

All background workers write unbuffered logs to `%USERPROFILE%\jarvis_workspace\logs\`:

```powershell
# Tail hotkey registrations, Arc-Reactor HUD, and Animator logs
Get-Content "$env:USERPROFILE\jarvis_workspace\logs\hotkey_listener.log" -Tail 15
Get-Content "$env:USERPROFILE\jarvis_workspace\logs\arc_hud.log" -Tail 15
Get-Content "$env:USERPROFILE\jarvis_workspace\logs\animator.log" -Tail 15
```

### Common Fixes

| Issue | Resolution |
| :--- | :--- |
| **`Access is denied (os error 5)` during `uv tool install --reinstall`** | Stop `JARVIS-Background-Daemon` and terminate any running `jarvis`, `jarvis-daemon`, `arc_hud`, or `uv\tools\jarvis` processes before reinstalling so Windows releases `.exe` locks. Regular `.py` edits do not require reinstalling when `--editable` is active. |
| **`Invalid sample rate [PaErrorCode -9997]`** | Windows WASAPI microphones require their native hardware rate (typically `48000 Hz`). Set `JARVIS_MIC_DEVICE=<wasapi_index>`, `JARVIS_MIC_RATE=48000`, and `JARVIS_MIC_CHANNELS=2` in `.env`; `stt.py` automatically decimates 3:1 to 16 kHz mono for Whisper. |
| **`Library cublas64_12.dll is not found`** | Install `uv add nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 "nvidia-cudnn-cu12>=9,<10"`. If launching via the global `jarvis` command, stop the daemon and run `uv tool install --editable . --force --reinstall` so the CUDA 12 wheels are copied into the global tool environment. |
| **Arc-Reactor HUD is not visible** | Confirm Task Scheduler runs `JARVIS-Background-Daemon` with `LogonType Interactive` (Session 1+, not headless Session 0), verify `JARVIS_HUD_ENABLED=true`, and delete stale `%USERPROFILE%\jarvis_workspace\.hud_pos.json` if it moved off-screen. Keep `arc_hud.py` free of ONNX/Kokoro imports to prevent Qt native thread crashes. |
| **English commands transcribe in Devanagari Hindi** | Keep `JARVIS_STT_LANG=smart` (or lock `en`), raise `JARVIS_STT_HI_THRESHOLD` (e.g., `0.78`), and keep `EN_INITIAL_PROMPT` strictly Latin-only. |
| **VRAM tight with `qwen3.5:9b` + `large-v3-turbo`** | Watch the left VRAM ring on the Arc-Reactor HUD; if combined usage exceeds 7.6 GB on an 8 GB GPU, set `JARVIS_STT_MODEL=small` or `medium` (still CUDA `float16`). |
| **Hearing your own voice echo** | Press `Win + R` → `mmsys.cpl` → **Recording** → double-click your microphone → **Listen** → uncheck **Listen to this device**. |

---

## Security & Privacy

- LLM inference (`Ollama`), speech recognition (`faster-whisper`), English synthesis (`Kokoro ONNX`), the Arc-Reactor HUD (`PySide6` + `NVML`), and persistent memory (`PostgreSQL`) run **100% locally** on your Windows machine.
- Web search (`8004`), Notion/GitHub tools, Edge Neural Hindi TTS (`hi-IN-MadhurNeural`), and optional 360° cloud mesh generation (`mode="mesh"`) make outbound requests only when invoked; setting `JARVIS_SNIP3D_MODE=fast` keeps 3D depth holograms completely offline.
- `.gitignore` excludes `.env`, `.venv/`, `*.onnx`, `*.bin`, audio recordings, and `*.log` so credentials and model weights are never committed to GitHub.
