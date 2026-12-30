import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

LOGS_DIR = Path.home() / "jarvis_workspace" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

HUD_ENABLED = os.getenv("JARVIS_HUD_ENABLED", "true").strip().lower() in ("1", "true", "yes")
MAX_RAPID_CRASHES = 5
CRASH_WINDOW_SEC = 60.0

MCP_SERVERS = [
    {"name": "workspace", "module": "src.mcp_servers.workspace", "port": 8001},
    {"name": "notes", "module": "src.mcp_servers.notes", "port": 8002},
    {"name": "skills", "module": "src.mcp_servers.skills", "port": 8003},
    {"name": "web", "module": "src.mcp_servers.web", "port": 8004},
    {"name": "system", "module": "src.mcp_servers.system", "port": 8005},
    {"name": "vision", "module": "src.mcp_servers.vision", "port": 8006},
    {"name": "notion", "module": "src.mcp_servers.notion", "port": 8007},
    {"name": "github", "module": "src.mcp_servers.github", "port": 8008},
    {"name": "sandbox", "module": "src.mcp_servers.sandbox", "port": 8009},
    {"name": "browser", "module": "src.mcp_servers.browser", "port": 8010},
    {"name": "desktop", "module": "src.mcp_servers.desktop", "port": 8011},
    {"name": "animator", "module": "src.mcp_servers.animator", "port": 8012},
]

_STOP = threading.Event()


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


def _wait_for_core_services(timeout_sec: float = 30.0) -> None:
    """Give PostgreSQL (5432) and Ollama (11434) a brief window to bind after Windows login."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline and not _STOP.is_set():
        if is_port_open(5432) and is_port_open(11434):
            return
        time.sleep(1.5)


def _spawn_worker(name: str, module: str) -> tuple[subprocess.Popen, object]:
    log_file = open(LOGS_DIR / f"{name}.log", "a", encoding="utf-8", buffering=1)
    log_file.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Daemon] Starting {module}...\n")
    log_file.flush()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [sys.executable, "-m", module],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    return proc, log_file


def _handle_exit(_signum, _frame) -> None:
    _STOP.set()


def main() -> None:
    signal.signal(signal.SIGINT, _handle_exit)
    signal.signal(signal.SIGTERM, _handle_exit)

    if is_port_open(8001) and is_port_open(8012):
        print("JARVIS background daemon is already running.", flush=True)
        return

    _wait_for_core_services(timeout_sec=30.0)
    if _STOP.is_set():
        return

    workers: dict[str, dict] = {}

    for srv in MCP_SERVERS:
        proc, lf = _spawn_worker(srv["name"], srv["module"])
        workers[srv["name"]] = {
            "module": srv["module"],
            "proc": proc,
            "log": lf,
            "respect_clean_exit": False,
            "crash_times": [],
            "disabled": False,
        }

    background_apps: list[tuple[str, str, bool]] = [
        ("hotkey_listener", "src.utils.hotkey_listener", False),
    ]
    if HUD_ENABLED:
        background_apps.append(("arc_hud", "src.ui.arc_hud", True))

    for app_name, app_module, respect_clean_exit in background_apps:
        proc, lf = _spawn_worker(app_name, app_module)
        workers[app_name] = {
            "module": app_module,
            "proc": proc,
            "log": lf,
            "respect_clean_exit": respect_clean_exit,
            "crash_times": [],
            "disabled": False,
        }

    try:
        while not _STOP.is_set():
            now = time.monotonic()
            for name, info in workers.items():
                if info["disabled"]:
                    continue

                rc = info["proc"].poll()
                if rc is None:
                    continue

                # Respect user clicking "Quit JARVIS HUD" (exit code 0) instead of force-respawning
                if info["respect_clean_exit"] and rc == 0:
                    info["log"].write(
                        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Daemon] {name} exited cleanly (code 0); not respawning.\n"
                    )
                    info["log"].close()
                    info["disabled"] = True
                    continue

                # Prevent infinite crash loops (e.g., missing PySide6 or Session 0 headless task)
                recent_crashes = [t for t in info["crash_times"] if now - t < CRASH_WINDOW_SEC]
                recent_crashes.append(now)
                info["crash_times"] = recent_crashes

                if len(recent_crashes) >= MAX_RAPID_CRASHES:
                    info["log"].write(
                        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Daemon] Disabling auto-restart for {name} "
                        f"after {MAX_RAPID_CRASHES} rapid crashes (last exit code {rc}).\n"
                    )
                    info["log"].close()
                    info["disabled"] = True
                    continue

                info["log"].write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Daemon] {name} exited (code {rc}); restarting...\n"
                )
                info["log"].close()
                proc, lf = _spawn_worker(name, info["module"])
                info["proc"] = proc
                info["log"] = lf

            _STOP.wait(5.0)
    finally:
        # Pass 1: request termination for all active workers simultaneously
        for info in workers.values():
            if info["proc"].poll() is None:
                try:
                    info["proc"].terminate()
                except Exception:
                    pass

        # Pass 2: wait briefly, force-kill stragglers, and close log files
        for info in workers.values():
            try:
                if info["proc"].poll() is None:
                    info["proc"].wait(timeout=3.0)
            except Exception:
                try:
                    info["proc"].kill()
                except Exception:
                    pass
            finally:
                try:
                    if not info["log"].closed:
                        info["log"].close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()