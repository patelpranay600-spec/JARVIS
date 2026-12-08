import re
import shlex
import subprocess
from pathlib import Path
from mcp.server.fastmcp import FastMCP
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path.home() / "jarvis_workspace"
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
MAX_TOOL_OUTPUT = 3000

mcp = FastMCP("Jarvis-Workspace", host="127.0.0.1", port=8001)
SAFE_ROOT = Path.home() / "jarvis_workspace"
SAFE_ROOT.mkdir(exist_ok=True)

# Base commands allowed as the first token (lowercase)
ALLOWED_COMMANDS = {
    "git",
    "python",
    "pytest",
    "uv",
    "dir",
    "ls",
    "get-childitem",
    "get-content",
    "select-string",
    "echo",
    "write-output",
    "mkdir",
    "pwd",
    "get-location",
}

# Block chaining, piping, redirection, and sub-expression expansion
BLOCKED_PATTERNS = re.compile(r"[;|&`><\r\n]|\$\(")
MAX_TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 6000

def _resolve_workspace_dir(rel_path: str = ".") -> Path:
    """Resolve a subdirectory inside WORKSPACE_ROOT and block path traversal."""
    root = WORKSPACE_ROOT.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise PermissionError(f"Path '{rel_path}' is outside the allowed workspace.")
    if not target.exists():
        raise FileNotFoundError(f"Path '{rel_path}' does not exist in workspace.")
    return target


def _run_cmd(args: list[str], cwd: Path, timeout: int = 20) -> str:
    """Run a command without a shell and return capped stdout/stderr."""
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    output = output.strip() or f"(exit code {proc.returncode}, no output)"
    if len(output) > MAX_TOOL_OUTPUT:
        output = output[:MAX_TOOL_OUTPUT] + "\n\n...[OUTPUT TRUNCATED]"
    return f"Exit code: {proc.returncode}\n{output}"


@mcp.tool()
def git_status(repo_path: str = ".") -> str:
    """[TIER 0] Show concise git branch and working tree status (git status -sb)."""
    cwd = _resolve_workspace_dir(repo_path)
    return _run_cmd(["git", "status", "-sb"], cwd=cwd)


@mcp.tool()
def git_diff(repo_path: str = ".", staged: bool = False, file_path: str = "") -> str:
    """[TIER 0] Inspect unstaged or staged git diff, optionally scoped to a single file."""
    cwd = _resolve_workspace_dir(repo_path)
    cmd = ["git", "diff"]
    if staged:
        cmd.append("--staged")
    if file_path.strip():
        # Ensure the file itself is inside the workspace
        _resolve_workspace_dir(str(Path(repo_path) / file_path.strip()))
        cmd.extend(["--", file_path.strip()])
    return _run_cmd(cmd, cwd=cwd)


@mcp.tool()
def git_log(repo_path: str = ".", limit: int = 10) -> str:
    """[TIER 0] Show recent git commits in concise oneline format."""
    cwd = _resolve_workspace_dir(repo_path)
    n = max(1, min(limit, 30))
    return _run_cmd(["git", "log", f"-n{n}", "--oneline", "--decorate"], cwd=cwd)


@mcp.tool()
def run_pytest(target: str = ".", repo_path: str = ".", k_filter: str = "") -> str:
    """[TIER 1 - REQUIRES APPROVAL] Run pytest on a file, directory, or test filter with short tracebacks."""
    cwd = _resolve_workspace_dir(repo_path)
    if target.strip() and target.strip() != ".":
        _resolve_workspace_dir(str(Path(repo_path) / target.strip()))

    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", target.strip() or "."]
    if k_filter.strip():
        cmd.extend(["-k", k_filter.strip()])

    return _run_cmd(cmd, cwd=cwd, timeout=60)


@mcp.tool()
def read_file(relative_path: str) -> str:
    """[TIER 0] Read a file inside the allowed workspace."""
    target = (SAFE_ROOT / relative_path).resolve()
    if not target.is_relative_to(SAFE_ROOT):
        raise PermissionError("Path escapes workspace sandbox.")
    return target.read_text(encoding="utf-8")


@mcp.tool()
def write_file(relative_path: str, content: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Write or overwrite a file in the workspace."""
    target = (SAFE_ROOT / relative_path).resolve()
    if not target.is_relative_to(SAFE_ROOT):
        raise PermissionError("Path escapes workspace sandbox.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {relative_path}"


@mcp.tool()
def run_powershell(
    command: str,
    relative_cwd: str = ".",
    timeout_seconds: int = 15,
) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Run an allowlisted PowerShell command inside the workspace."""
    cleaned = command.strip()
    if not cleaned:
        raise ValueError("Command cannot be empty.")

    if BLOCKED_PATTERNS.search(cleaned):
        raise PermissionError(
            "Blocked shell metacharacter detected (no chaining, pipes, or redirection)."
        )

    tokens = shlex.split(cleaned, posix=False)
    base_cmd = tokens[0].strip("\"'").lower()
    if base_cmd not in ALLOWED_COMMANDS:
        raise PermissionError(
            f"Command '{base_cmd}' is not in the allowlist: {sorted(ALLOWED_COMMANDS)}"
        )

    work_dir = (SAFE_ROOT / relative_cwd).resolve()
    if not work_dir.is_relative_to(SAFE_ROOT) or not work_dir.is_dir():
        raise PermissionError("Working directory escapes workspace sandbox or does not exist.")

    clamped_timeout = max(1, min(timeout_seconds, MAX_TIMEOUT_SECONDS))

    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Restricted",
                "-Command",
                cleaned,
            ],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=clamped_timeout,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: Command exceeded {clamped_timeout}s limit and was terminated."

    output = f"EXIT CODE: {result.returncode}\n"
    if result.stdout:
        output += f"STDOUT:\n{result.stdout}\n"
    if result.stderr:
        output += f"STDERR:\n{result.stderr}\n"

    if len(output) > MAX_OUTPUT_CHARS:
        return output[:MAX_OUTPUT_CHARS] + "\n...[OUTPUT TRUNCATED]"
    return output.strip()



if __name__ == "__main__":
    mcp.run(transport="streamable-http")
