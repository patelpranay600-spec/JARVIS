import re
from datetime import datetime
from pathlib import Path
from fastmcp import FastMCP

mcp = FastMCP("Jarvis-Notes")
NOTES_ROOT = Path.home() / "jarvis_notes"
NOTES_ROOT.mkdir(exist_ok=True)
TASKS_FILE = NOTES_ROOT / "tasks.md"

TASK_LINE_RE = re.compile(r"^- \[([ xX])\] \[(\d+)\] (.+)$")


def _safe_note_path(title: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.strip().lower()).strip("-")
    if not slug:
        raise ValueError("Note title must contain alphanumeric characters.")
    return NOTES_ROOT / f"{slug}.md"


def _load_task_lines() -> list[str]:
    if not TASKS_FILE.exists():
        return ["# JARVIS Tasks", ""]
    return TASKS_FILE.read_text(encoding="utf-8").splitlines()


@mcp.tool()
def list_notes() -> str:
    """[TIER 0] List all Markdown notes in the notes vault."""
    files = sorted(
        p.stem for p in NOTES_ROOT.glob("*.md") if p.name != TASKS_FILE.name
    )
    if not files:
        return "No notes found."
    return "\n".join(f"- {name}" for name in files)


@mcp.tool()
def read_note(title: str) -> str:
    """[TIER 0] Read a Markdown note by title or slug."""
    path = _safe_note_path(title)
    if not path.exists():
        return f"Note '{path.stem}' does not exist."
    return path.read_text(encoding="utf-8")


@mcp.tool()
def search_notes(query: str) -> str:
    """[TIER 0] Case-insensitive keyword search across all notes and tasks."""
    needle = query.strip().lower()
    if not needle:
        return "Search query cannot be empty."

    hits = []
    for path in sorted(NOTES_ROOT.glob("*.md")):
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if needle in line.lower():
                hits.append(f"{path.name}:{idx}: {line.strip()}")
                if len(hits) >= 30:
                    return "\n".join(hits) + "\n...[RESULTS TRUNCATED]"
    return "\n".join(hits) if hits else f"No matches for '{query}'."


@mcp.tool()
def save_note(title: str, content: str, append: bool = False) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Create, overwrite, or append to a Markdown note."""
    path = _safe_note_path(title)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    if append and path.exists():
        existing = path.read_text(encoding="utf-8").rstrip()
        updated = f"{existing}\n\n---\n*Updated {timestamp}*\n\n{content.strip()}\n"
        path.write_text(updated, encoding="utf-8")
        return f"Appended to note '{path.name}'."

    header = f"# {title.strip()}\n*Updated {timestamp}*\n\n"
    body = content.strip() if content.lstrip().startswith("#") else header + content.strip()
    path.write_text(body + "\n", encoding="utf-8")
    return f"Saved note '{path.name}'."


@mcp.tool()
def list_tasks(status: str = "open") -> str:
    """[TIER 0] List tasks from tasks.md. status can be 'open', 'done', or 'all'."""
    status = status.lower()
    results = []
    for line in _load_task_lines():
        match = TASK_LINE_RE.match(line.strip())
        if not match:
            continue
        mark, task_id, text = match.groups()
        is_done = mark.lower() == "x"
        if status == "open" and is_done:
            continue
        if status == "done" and not is_done:
            continue
        results.append(line.strip())
    return "\n".join(results) if results else f"No {status} tasks."


@mcp.tool()
def add_task(description: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Add a new open task to tasks.md."""
    lines = _load_task_lines()
    existing_ids = [
        int(m.group(2))
        for line in lines
        if (m := TASK_LINE_RE.match(line.strip()))
    ]
    next_id = max(existing_ids, default=0) + 1
    new_line = f"- [ ] [{next_id}] {description.strip()}"
    lines.append(new_line)
    TASKS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Added task: {new_line}"


@mcp.tool()
def complete_task(task_id: int) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Mark a task ID as completed in tasks.md."""
    lines = _load_task_lines()
    updated = False
    for idx, line in enumerate(lines):
        match = TASK_LINE_RE.match(line.strip())
        if match and int(match.group(2)) == task_id:
            lines[idx] = f"- [x] [{task_id}] {match.group(3)}"
            updated = True
            break

    if not updated:
        return f"Task ID {task_id} not found."
    TASKS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Marked task [{task_id}] as completed."


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8002)