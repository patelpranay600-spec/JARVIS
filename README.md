# JARVIS — Local Bilingual Workstation AI Assistant (Windows)

JARVIS is a persistent, low-latency desktop AI assistant for Windows powered by a local LLM (**Ollama / Qwen 3.5 9B**), a **12-server Model Context Protocol (MCP)** background daemon, **PostgreSQL** memory and session checkpointing, **English + Hindi bilingual voice I/O**, and a **global screen-snip visual tutor** (`Alt+Shift+J`) that explains equations and concepts with voice-synced animations.

![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)
![Package Manager](https://img.shields.io/badge/Managed%20by-uv-DE5FE9)
![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20%7C%20Qwen%203.5%209B-111111)
![Orchestration](https://img.shields.io/badge/Agent-LangGraph%20%2B%2012%20MCP%20Servers-2E7D32)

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

- **Always-Warm Background Daemon (`jarvis-daemon`):** Runs 12 local FastMCP tool servers (ports `8001`–`8012`) and the global Win32 hotkey listener silently at Windows login via Task Scheduler, allowing `jarvis` and `jarvis --voice` clients to attach almost immediately.
- **Bilingual English & Hindi Voice Pipeline (0 MB VRAM STT/TTS):**
  - **STT:** `faster-whisper` (`small`, CPU `int8`) with one-time ambient noise-floor calibration, dynamic Realtek/default mic discovery, and bilingual prompt biasing for English, Hindi, and Hinglish.
  - **TTS:** Parallel sentence-streaming playback (`StreamingSpeaker`) routing English to local **Kokoro ONNX** (`bm_george`, with automatic `en-GB-RyanNeural` fallback) and Hindi Devanagari to **Microsoft Edge Neural TTS** (`hi-IN-MadhurNeural`, with local Kokoro `hm_omega` fallback).
- **Adaptive Reasoning & Output Language Lock:** Keeps `qwen3.5:9b` reasoning active for tool calls, math, code, and research explanations while skipping hidden reasoning tokens on simple greetings/stories, paired with a recency-weighted language lock so English and Hindi turns switch cleanly without history inertia.
- **Three-State Privacy & Mute System:**
  1. **Global Hard Mute (`Alt+Shift+M`):** Cross-process flag that stops microphone capture immediately from any window (descending chime = muted, rising chime = unmuted).
  2. **Conversation Sleep (`"Jarvis mute"` / `"go to sleep"`):** Ignores room chatter until woken via `"Jarvis wake up"`, `"Unmute"`, or `"उठो जार्विस"`.
  3. **Auto-Mute During Visual Narration:** Polls the visual stage (`127.0.0.1:8013/status`) so JARVIS does not trigger on its own voice while explaining snipped content.
- **Global Screen-Snip Visual Tutor (`Alt+Shift+J`):** Captures any region of your screen (PDF equations, diagrams, or paragraphs) without needing a terminal open and launches a voice-synced **GSAP + KaTeX** browser stage on port `8013`.
- **Persistent Memory & Safe Desktop Execution:**
  - **PostgreSQL + LangGraph:** Stores conversation checkpoints per session thread plus extracted long-term user memories (`MemoryStore`).
  - **Tier 1 Human-in-the-Loop Approval:** Sensitive tool calls require explicit voice/CLI confirmation unless **Desktop Autopilot** is toggled on.
  - **Single-Instance Guard:** Uses a Windows named mutex (`Local\JARVIS_VoiceLoop_SingleInstance`) to prevent overlapping duplicate voice loops.

---

## Architecture

```mermaid
flowchart LR
    subgraph Boot["Windows Logon (JARVIS-Background-Daemon)"]
        D["src/daemon.py Supervisor"]
        HK["Win32 Hotkeys\nAlt+Shift+J | Alt+Shift+M"]
        MCP["12 FastMCP Servers\n127.0.0.1:8001–8012"]
        STAGE["Visual Tutor Stage\n127.0.0.1:8013"]
    end

    subgraph Client["Foreground Client (jarvis / jarvis --voice)"]
        STT["faster-whisper (CPU int8)"]
        LG["LangGraph Agent\n(src/core/graph.py)"]
        TTS["StreamingSpeaker\nKokoro ONNX + Edge TTS"]
    end

    subgraph Backends["Local Backends"]
        OL["Ollama\nqwen3.5:9b (11434)"]
        PG["PostgreSQL\nCheckpoints & Memory (5432)"]
    end

    D --> MCP
    D --> HK
    HK -->|Snip| STAGE
    HK -->|Hard Mute Flag| STT
    STAGE -.->|Auto-Mute Status| STT
    STT --> LG
    LG --> OL
    LG --> PG
    LG --> MCP
    LG --> TTS
```

### MCP Services & Ports

| Port | Server Module | Responsibility |
| :--- | :--- | :--- |
| `8001` | `src.mcp_servers.workspace` | Local workspace file operations |
| `8002` | `src.mcp_servers.notes` | Local note taking and retrieval |
| `8003` | `src.mcp_servers.skills` | Reusable agent skills and workflows |
| `8004` | `src.mcp_servers.web` | Live web search and fetching |
| `8005` | `src.mcp_servers.system` | Windows system inspection and utilities |
| `8006` | `src.mcp_servers.vision` | Screen capture and image analysis |
| `8007` | `src.mcp_servers.notion` | Notion workspace sync |
| `8008` | `src.mcp_servers.github` | GitHub repository and issue tools |
| `8009` | `src.mcp_servers.sandbox` | Isolated code execution |
| `8010` | `src.mcp_servers.browser` | Browser automation |
| `8011` | `src.mcp_servers.desktop` | Windows UI automation (supports Autopilot) |
| `8012` | `src.mcp_servers.animator` | Concept animation compiler & MCP endpoint |
| `8013` | Animator Stage HTTP Server | Voice-synced GSAP + KaTeX browser stage & `/status` mute endpoint |

---

## Prerequisites

- **OS:** Windows 10 or Windows 11 (uses Win32 `RegisterHotKey` and named mutexes)
- **Python:** 3.12+ (managed automatically by `uv`)
- **Package Manager:** [Astral `uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **Local LLM:** [Ollama](https://ollama.com/) with `qwen3.5:9b` pulled (GPU with 8 GB+ VRAM recommended for fast streaming)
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

Download `kokoro-v1.0.onnx` (~310 MB) and `voices-v1.0.bin` (~27 MB) from the `thewh1teagle/kokoro-onnx` `model-files-v1.1` release into the project root:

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

Copy `.env.example` to `.env` and fill in your PostgreSQL password, Kokoro paths, and optional API keys (Notion, GitHub, etc.):

```powershell
Copy-Item .env.example .env
notepad .env
```

### 6. Run the One-Command Bootstrap (Recommended)

`scripts/bootstrap.ps1` syncs locked dependencies (`uv sync --locked`), installs global editable CLI commands (`jarvis` and `jarvis-daemon`), updates your Windows `PATH`, registers the `JARVIS-Background-Daemon` logon Scheduled Task, creates Start Menu shortcuts, and verifies all 12 MCP ports:

```powershell
.\scripts\bootstrap.ps1
```

<details>
<summary><strong>Manual Installation Steps (without bootstrap.ps1)</strong></summary>

```powershell
# 1. Install dependencies and global editable entrypoints
uv sync --locked
uv tool install --editable . --force --reinstall
uv tool update-shell
$env:PATH = "$((uv tool dir --bin).Trim());$env:PATH"

# 2. Register the silent Windows logon daemon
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
OLLAMA_URL=[http://127.0.0.1:11434](http://127.0.0.1:11434)
OLLAMA_CONTEXT_LENGTH=8192
EXEC_MODEL=qwen3.5:9b

# Speech-to-Text (faster-whisper CPU int8)
JARVIS_STT_MODEL=small
# Optional: pin a specific sounddevice input index if auto-detection picks the wrong mic
# JARVIS_MIC_DEVICE=2

# Text-to-Speech (Kokoro ONNX + Edge Neural TTS)
JARVIS_VOICE_EN=bm_george
JARVIS_EDGE_VOICE_EN=en-GB-RyanNeural
JARVIS_EDGE_VOICE_HI=hi-IN-MadhurNeural
JARVIS_EDGE_RATE_HI=+6%
JARVIS_KOKORO_MODEL=C:\Users\RISHI\jarvis\kokoro-v1.0.onnx
JARVIS_KOKORO_VOICES=C:\Users\RISHI\jarvis\voices-v1.0.bin

# Global Hotkeys & Listening Controls
JARVIS_SNIP_HOTKEY=alt+shift+j
JARVIS_MUTE_HOTKEY=alt+shift+m
JARVIS_WAKE_WORD_ONLY=false
```

---

## Daily Usage & Command Reference

### Launch Modes

| Command / Shortcut | Mode |
| :--- | :--- |
| `jarvis --voice` (or Start Menu → **JARVIS Voice**) | Bilingual voice assistant attached to the warm MCP daemon |
| `jarvis` (or Start Menu → **JARVIS CLI**) | Interactive terminal client attached to the warm MCP daemon |
| `jarvis-daemon` | Background supervisor for ports `8001`–`8012` + global hotkeys (runs automatically at login) |
| `.\scripts\restart-jarvis.ps1` (or Start Menu → **Restart JARVIS Daemon**) | Cleanly stops lingering workers, restarts the daemon, and checks all 12 ports |

### Global Win32 Hotkeys (Work From Any Window)

| Hotkey | Behavior | Audio Cue |
| :--- | :--- | :--- |
| **`Alt + Shift + J`** | Drag a cyan selection box over any equation, chart, or paragraph to launch the voice-synced GSAP + KaTeX visual tutor (auto-pauses mic during narration) | Single `880 Hz` tone |
| **`Alt + Shift + M`** | Toggle hard microphone mute across processes | Descending tone (`440 → 330 Hz`) = Muted; Rising tone (`523 → 784 Hz`) = Unmuted |

### Voice Commands

| Action | Spoken Phrases (English / Hindi) |
| :--- | :--- |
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
| `src/daemon.py` | Background supervisor waiting on PostgreSQL/Ollama, launching 12 MCP servers + hotkey listener, and auto-restarting crashed workers |
| `src/launch.py` | Smart launcher that attaches immediately when the background daemon is running or boots servers inline |
| `src/cli.py` | Interactive Rich terminal client |
| `src/core/graph.py` | LangGraph agent orchestration, adaptive `qwen3.5:9b` reasoning toggle, and recency language lock |
| `src/core/db.py` | Async PostgreSQL connection pool and LangGraph checkpointer |
| `src/memory/` | Long-term memory schema, `MemoryStore`, and background extraction worker |
| `src/voice/loop.py` | Async voice event loop, Windows `SelectorEventLoop`, single-instance mutex, sleep/mute state machine, and Tier 1 approvals |
| `src/voice/stt.py` | `faster-whisper` CPU `int8` transcription, dynamic mic selection, and one-time ambient noise calibration |
| `src/voice/tts.py` | `StreamingSpeaker`, Kokoro ONNX English synthesis, Edge Neural Hindi/English synthesis, and bounded `sounddevice` playback |
| `src/voice/mute_state.py` | Cross-process `.hard_mute` flag and `127.0.0.1:8013/status` stage-narration polling |
| `src/utils/hotkey_listener.py` | Win32 global hotkey listener (`Alt+Shift+J` and `Alt+Shift+M`) |
| `src/mcp_servers/` | 12 FastMCP server modules (`workspace` through `animator`) |
| `scripts/` | `bootstrap.ps1`, `restart-jarvis.ps1`, and `install-shortcuts.ps1` |

---

## Maintenance & Troubleshooting

### Check Daemon Logs

All background workers write logs to `%USERPROFILE%\jarvis_workspace\logs\`:

```powershell
# Tail hotkey registrations and mute events
Get-Content "$env:USERPROFILE\jarvis_workspace\logs\hotkey_listener.log" -Tail 15

# Tail all MCP worker logs
Get-ChildItem "$env:USERPROFILE\jarvis_workspace\logs\*.log" | ForEach-Object {
    Write-Output "=== $($_.Name) ==="
    Get-Content $_.FullName -Tail 8
}
```

### Common Fixes

| Issue | Resolution |
| :--- | :--- |
| **`Access is denied (os error 5)` during `uv sync` or reinstall** | Windows locks active `.exe` wrappers. Run `.\scripts\restart-jarvis.ps1` (or close open `jarvis` terminals and stop `JARVIS-Background-Daemon`) before running `uv sync` / `uv tool install --reinstall`. Regular `.py` edits do not require reinstalling because `--editable` is active. |
| **Wrong microphone or silent STT capture** | List devices with `uv run python -c "import sounddevice as sd; print(sd.query_devices())"` and set `JARVIS_MIC_DEVICE=<index>` in `.env`. |
| **Hearing your own voice echo** | Press `Win + R` → `mmsys.cpl` → **Recording** → double-click your microphone → **Listen** → uncheck **Listen to this device**. |
| **Kokoro model files not found** | Confirm `JARVIS_KOKORO_MODEL` and `JARVIS_KOKORO_VOICES` in `.env` point to existing `.onnx` and `.bin` files. |
| **Stale language carryover** | Say `"Jarvis new chat"` (or restart `jarvis --voice` for a fresh timestamped session thread). |

---

## Security & Privacy

- All LLM inference (`Ollama`), speech recognition (`faster-whisper`), English synthesis (`Kokoro ONNX`), and memory storage (`PostgreSQL`) run locally on your machine.
- Web search (`8004`), Notion/GitHub integrations, and Edge Neural Hindi TTS (`hi-IN-MadhurNeural`) make outbound network requests only when triggered.
- `.gitignore` excludes `.env`, `.venv/`, `*.onnx`, `*.bin`, audio files, and `*.log` so credentials and model weights are not pushed to GitHub.
