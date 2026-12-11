import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


def _wait_for_core_services(timeout_sec: float = 30.0) -> None:
    """Give PostgreSQL (5432) and Ollama (11434) a brief window to bind after Windows login."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline and not _STOP.is_set():
        pg_ready = is_port_open(5432)
        ollama_ready = is_port_open(11434)
        if pg_ready and ollama_ready:
            return
        time.sleep(1.5)
LOGS_DIR = Path.home() / "jarvis_workspace" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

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


def _spawn_worker(name: str, module: str) -> tuple[subprocess.Popen, object]:
    log_file = open(LOGS_DIR / f"{name}.log", "a", encoding="utf-8")
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [sys.executable, "-m", module],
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

    workers: dict[str, dict] = {}
    for srv in MCP_SERVERS:
        proc, lf = _spawn_worker(srv["name"], srv["module"])
        workers[srv["name"]] = {"module": srv["module"], "proc": proc, "log": lf}

    hk_proc, hk_log = _spawn_worker("hotkey_listener", "src.utils.hotkey_listener")
    workers["hotkey_listener"] = {
        "module": "src.utils.hotkey_listener",
        "proc": hk_proc,
        "log": hk_log,
    }

    try:
        while not _STOP.is_set():
            for name, info in workers.items():
                if info["proc"].poll() is not None:
                    info["log"].close()
                    proc, lf = _spawn_worker(name, info["module"])
                    info["proc"] = proc
                    info["log"] = lf
            time.sleep(5.0)
    finally:
        for info in workers.values():
            try:
                info["proc"].terminate()
                info["proc"].wait(timeout=3)
            except Exception:
                info["proc"].kill()
            finally:
                info["log"].close()


if __name__ == "__main__":
    main()