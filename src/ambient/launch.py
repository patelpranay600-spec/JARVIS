from contextlib import ExitStack
import socket
import subprocess
import sys
import time
from pathlib import Path

from rich.markdown import args

LOG_DIR = Path("logs")

MCP_SERVERS = [
    {
        "name": "workspace",
        "module": "src.mcp_servers.workspace",
        "host": "127.0.0.1",
        "port": 8001,
    },
    {
        "name": "notes",
        "module": "src.mcp_servers.notes",
        "host": "127.0.0.1",
        "port": 8002,
    },
    {"name": "skills", "module": "src.mcp_servers.skills", "host": "127.0.0.1", "port": 8003},
    {"name": "github", "module": "src.mcp_servers.github", "host": "127.0.0.1", "port": 8008},
    {"name": "context7", "module": "src.mcp_servers.context7", "host": "127.0.0.1", "port": 8007},
]

BACKGROUND_WORKERS = [
    {
        "name": "ambient",
        "module": "src.ambient.daemon",
    },
]


def wait_for_port(host: str, port: int, proc: subprocess.Popen, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    running: list[tuple[str, subprocess.Popen]] = []

    with ExitStack() as stack:
        try:
            # 1. Start HTTP MCP servers and wait for their ports
            for srv in MCP_SERVERS:
                log_path = LOG_DIR / f"{srv['name']}_mcp.log"
                log_handle = stack.enter_context(log_path.open("w", encoding="utf-8"))
                proc = subprocess.Popen(
                    [sys.executable, "-m", srv["module"]],
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                running.append((f"{srv['name']} MCP server", proc))
                print(
                    f"Starting {srv['name']} MCP server on http://{srv['host']}:{srv['port']} ..."
                )
                if not wait_for_port(srv["host"], srv["port"], proc):
                    print(
                        f"{srv['name']} MCP server failed to start. Check {log_path} for details."
                    )
                    sys.exit(1)

            # 2. Start background ambient workers (no TCP port to poll)
            for worker in BACKGROUND_WORKERS:
                log_path = LOG_DIR / f"{worker['name']}.log"
                log_handle = stack.enter_context(log_path.open("w", encoding="utf-8"))
                proc = subprocess.Popen(
                    [sys.executable, "-m", worker["module"]],
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                running.append((f"{worker['name']} daemon", proc))
                print(f"Starting {worker['name']} daemon (log: {log_path}) ...")
                time.sleep(0.5)
                if proc.poll() is not None:
                    print(
                        f"{worker['name']} daemon exited early. Check {log_path} for details."
                    )
                    sys.exit(1)

            # 3. Run the interactive CLI in the foreground
            # 2. Launch either Voice Loop or Text CLI in the foreground
            target_module = "src.voice.loop" if args.voice else "src.cli"
            fg_proc = subprocess.Popen([sys.executable, "-m", target_module])
            try:
                while fg_proc.poll() is None:
                    time.sleep(0.2)
            except KeyboardInterrupt:
                print("\nStopping JARVIS...")
                if fg_proc.poll() is None:
                    fg_proc.kill()


if __name__ == "__main__":
    main()