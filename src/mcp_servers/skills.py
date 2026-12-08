import re
from pathlib import Path
from fastmcp import FastMCP

mcp = FastMCP("Jarvis-Skills")
SKILLS_ROOT = Path.home() / "jarvis_skills"
SKILLS_ROOT.mkdir(exist_ok=True)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ValueError("Skill name must contain alphanumeric characters.")
    return slug


def _parse_frontmatter(text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    if not text.startswith("---"):
        return meta
    parts = text.split("---", 2)
    if len(parts) < 3:
        return meta
    for line in parts[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


@mcp.tool()
def list_skills() -> str:
    """[TIER 0] List all available procedural skills with their 1-line descriptions."""
    entries = []
    for skill_file in sorted(SKILLS_ROOT.glob("*/SKILL.md")):
        meta = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
        name = meta.get("name", skill_file.parent.name)
        desc = meta.get("description", "No description provided.")
        entries.append(f"- {name}: {desc}")
    return "\n".join(entries) if entries else "No procedural skills saved yet."


@mcp.tool()
def load_skill(name: str) -> str:
    """[TIER 0] Load the full step-by-step playbook for a procedural skill."""
    slug = _slugify(name)
    skill_file = SKILLS_ROOT / slug / "SKILL.md"
    if not skill_file.exists():
        return f"Skill '{slug}' not found. Call list_skills() to see available skills."
    return skill_file.read_text(encoding="utf-8")


@mcp.tool()
def save_skill(name: str, description: str, instructions: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Save or update a verified multi-step workflow as a SKILL.md."""
    slug = _slugify(name)
    skill_dir = SKILLS_ROOT / slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"

    content = (
        f"---\n"
        f"name: {slug}\n"
        f"description: {description.strip()}\n"
        f"---\n\n"
        f"{instructions.strip()}\n"
    )
    skill_file.write_text(content, encoding="utf-8")
    return f"Saved procedural skill '{slug}' to {skill_file}"


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8003)