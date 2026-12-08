from contextlib import ExitStack
import socket
import subprocess
import sys
import time
from pathlib import Path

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
    {
        "name": "skills",
        "module": "src.mcp_servers.skills",
        "host": "127.0.0.1",
        "port": 8003,
    },
    {
        "name": "web",
        "module": "src.mcp_servers.web",
        "host": "127.0.0.1",
        "port": 8004,
    },
    {"name": "system", "module": "src.mcp_servers.system", "host": "127.0.0.1", "port": 8005},
    {
        "name": "vision",
        "module": "src.mcp_servers.vision",
        "host": "127.0.0.1",
        "port": 8006,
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
            for srv in MCP_SERVERS:
                log_path = LOG_DIR / f"{srv['name']}_mcp.log"
                log_handle = stack.enter_context(log_path.open("w", encoding="utf-8"))
                proc = subprocess.Popen(
                    [sys.executable, "-m", srv["module"]],
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                running.append((srv["name"], proc))
                print(
                    f"Starting {srv['name']} MCP server on http://{srv['host']}:{srv['port']} ..."
                )
                if not wait_for_port(srv["host"], srv["port"], proc):
                    print(
                        f"{srv['name']} MCP server failed to start. Check {log_path} for details."
                    )
                    sys.exit(1)

            subprocess.run([sys.executable, "-m", "src.cli"], check=False)
        except KeyboardInterrupt:
            pass
        finally:
            for name, proc in reversed(running):
                print(f"Stopping {name} MCP server...")
                stop_process(proc)


if __name__ == "__main__":
    main()