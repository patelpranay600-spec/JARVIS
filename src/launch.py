import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path
import os
from src.daemon import is_port_open

MCP_SERVERS = [
    {"name": "workspace", "module": "src.mcp_servers.workspace", "host": "127.0.0.1", "port": 8001},
    {"name": "notes", "module": "src.mcp_servers.notes", "host": "127.0.0.1", "port": 8002},
    {"name": "skills", "module": "src.mcp_servers.skills", "host": "127.0.0.1", "port": 8003},
    {"name": "web", "module": "src.mcp_servers.web", "host": "127.0.0.1", "port": 8004},
    {"name": "system", "module": "src.mcp_servers.system", "host": "127.0.0.1", "port": 8005},
    {"name": "vision", "module": "src.mcp_servers.vision", "host": "127.0.0.1", "port": 8006},
    {"name": "notion", "module": "src.mcp_servers.notion", "host": "127.0.0.1", "port": 8007},
    {"name": "github", "module": "src.mcp_servers.github", "host": "127.0.0.1", "port": 8008},
   {"name": "sandbox", "module": "src.mcp_servers.sandbox", "host": "127.0.0.1", "port": 8009},
   {"name": "browser", "module": "src.mcp_servers.browser", "host": "127.0.0.1", "port": 8010},
   {"name": "desktop", "module": "src.mcp_servers.desktop", "host": "127.0.0.1", "port": 8011},
   {"name": "animator", "module": "src.mcp_servers.animator", "host": "127.0.0.1", "port": 8012},
]

LOGS_DIR = Path("logs")


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.2)
    return False


def main() -> None:
    if is_port_open(8001) and is_port_open(8012):
        target_mod = "src.voice.loop" if "--voice" in sys.argv else "src.cli"
        subprocess.run([sys.executable, "-m", target_mod], check=False)
        return
    parser = argparse.ArgumentParser(description="Launch JARVIS and its MCP servers.")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Start JARVIS in hands-free voice mode instead of the text CLI.",
    )
    args = parser.parse_args()

    LOGS_DIR.mkdir(exist_ok=True)
    procs: list[tuple[str, subprocess.Popen, object]] = []

    try:
        # 1. Start all 6 MCP servers in the background
        for srv in MCP_SERVERS:
            log_file = open(LOGS_DIR / f"{srv['name']}_mcp.log", "w", encoding="utf-8")
            print(f"Starting {srv['name']} MCP server on http://{srv['host']}:{srv['port']} ...")
            proc = subprocess.Popen(
                [sys.executable, "-m", srv["module"]],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            procs.append((srv["name"], proc, log_file))
        # Start global hotkey listener (Ctrl+Shift+J -> Snip & Visual Tutor)
        hotkey_label = os.getenv("JARVIS_SNIP_HOTKEY", "alt+shift+j").upper()
        hotkey_log = open(LOGS_DIR / "hotkey_listener.log", "w", encoding="utf-8")
        print(f"Starting global hotkey listener ({hotkey_label}) ...")
        hotkey_proc = subprocess.Popen(
            [sys.executable, "-m", "src.utils.hotkey_listener"],
            stdout=hotkey_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(("hotkey_listener", hotkey_proc, hotkey_log))

        # Wait for servers to bind their ports
        for srv in MCP_SERVERS:
            if not _wait_for_port(srv["host"], srv["port"], timeout=10.0):
                print(f"[WARN] {srv['name']} MCP server did not respond on port {srv['port']} in time.")

        # 2. Launch either Voice Loop or Text CLI in the foreground
        target_module = "src.voice.loop" if args.voice else "src.cli"
        subprocess.run([sys.executable, "-m", target_module], check=False)

    except KeyboardInterrupt:
        pass
    finally:
        # 3. Cleanly terminate all background MCP servers
        for name, proc, log_file in reversed(procs):
            if proc.poll() is None:
                print(f"Stopping {name} MCP server...")
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log_file.close()


if __name__ == "__main__":
    main()