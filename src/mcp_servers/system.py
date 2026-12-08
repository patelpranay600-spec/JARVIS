import os
import subprocess
import webbrowser
from urllib.parse import urlparse

import psutil
import pyperclip
from fastmcp import FastMCP

mcp = FastMCP("Jarvis-System")

# Allowlisted apps for safe Tier 1 launching
ALLOWED_APPS = {
    "vscode": "code",
    "terminal": "wt",
    "notepad": "notepad",
    "explorer": "explorer",
    "calc": "calc",
}


@mcp.tool()
def get_system_stats() -> str:
    """[TIER 0] Return live CPU, RAM, disk, and NVIDIA GPU/VRAM telemetry."""
    cpu = psutil.cpu_percent(interval=0.3)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("C:\\")

    lines = [
        f"CPU Usage: {cpu:.1f}%",
        f"RAM: {mem.used / (1024**3):.1f} GB / {mem.total / (1024**3):.1f} GB ({mem.percent}%)",
        f"Disk (C:): {disk.free / (1024**3):.1f} GB free / {disk.total / (1024**3):.1f} GB total",
    ]

    # Query NVIDIA GPU via nvidia-smi (no extra Python GPU libraries needed)
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            shell=False,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            name, util, vram_used, vram_total, temp = [
                x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")
            ]
            lines.append(
                f"GPU ({name}): {util}% util | VRAM {vram_used}/{vram_total} MB | Temp {temp}°C"
            )
    except Exception:
        lines.append("GPU: nvidia-smi unavailable")

    return "\n".join(lines)


@mcp.tool()
def list_top_processes(limit: int = 8) -> str:
    """[TIER 0] List top running processes sorted by RAM usage."""
    n = max(1, min(limit, 15))
    procs = []
    for p in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            mb = p.info["memory_info"].rss / (1024**2)
            procs.append((mb, p.info["pid"], p.info["name"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    procs.sort(reverse=True)
    rows = [f"PID {pid:<6} | {mb:7.1f} MB | {name}" for mb, pid, name in procs[:n]]
    return "\n".join(rows) if rows else "No processes found."


@mcp.tool()
def read_clipboard() -> str:
    """[TIER 0] Read the current text from the Windows clipboard (capped at 2000 chars)."""
    text = pyperclip.paste() or ""
    if not text.strip():
        return "Clipboard is empty."
    return text[:2000] + ("\n...[TRUNCATED]" if len(text) > 2000 else "")


@mcp.tool()
def write_clipboard(text: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Copy text to the Windows clipboard."""
    pyperclip.copy(text)
    return f"Copied {len(text)} characters to clipboard."


@mcp.tool()
def open_app_or_url(target: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Open an allowlisted app (vscode, terminal, notepad, explorer, calc) or http(s) URL."""
    cleaned = target.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        webbrowser.open(cleaned)
        return f"Opened URL: {cleaned}"

    key = cleaned.lower()
    if key in ALLOWED_APPS:
        subprocess.Popen(ALLOWED_APPS[key], shell=True)
        return f"Launched application: {key}"

    return f"Blocked: '{target}' is not a valid URL or allowlisted app ({', '.join(ALLOWED_APPS)})."


@mcp.tool()
def kill_process(pid: int) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Terminate a running process by PID."""
    if pid <= 4 or pid == os.getpid():
        return "Refused: cannot terminate system or self process."
    try:
        proc = psutil.Process(pid)
        name = proc.name()
        proc.terminate()
        return f"Sent terminate signal to {name} (PID {pid})."
    except psutil.NoSuchProcess:
        return f"No process found with PID {pid}."
    except psutil.AccessDenied:
        return f"Access denied when trying to terminate PID {pid}."


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8005)