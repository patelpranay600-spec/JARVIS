import re
from langchain_core.messages import BaseMessage

# Keyword patterns per MCP server group
SERVER_PATTERNS: dict[str, re.Pattern] = {
    "vision": re.compile(
        r"\b(screen|monitor|display|screenshot|ocr|image|picture|look at|what'?s on my)\b",
        re.IGNORECASE,
    ),
    "system": re.compile(
        r"\b(cpu|ram|gpu|vram|memory|disk|temp|temperature|nvidia|process|pid|kill|"
        r"clipboard|paste|copy|open|launch|vscode|terminal|notepad|diagnostics|stats)\b",
        re.IGNORECASE,
    ),
    "web": re.compile(
        r"\b(search|web|internet|online|google|duckduckgo|url|http|https|docs|"
        r"documentation|fetch|research|article|latest|news)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"\b(skill|skills|playbook|workflow|runbook|procedure|debug-and-fix|"
        r"research-and-summarize)\b",
        re.IGNORECASE,
    ),
    "notes": re.compile(
        r"\b(note|notes|task|tasks|todo|remind|brief|daily|save note|log|journal)\b",
        re.IGNORECASE,
    ),
    "workspace": re.compile(
        r"\b(file|files|folder|dir|code|python|script|read|write|edit|patch|"
        r"git|diff|commit|log|status|branch|pytest|test|tests|powershell|run|workspace)\b",
        re.IGNORECASE,
    ),
    "notion": re.compile(
    r"\b(notion|syllabus|tracker|database|wiki|notion page|roadmap|workspace doc)\b",
    re.IGNORECASE,
),
"github": re.compile(
    r"\b(github|repo|repos|repository|pr|pull request|issue|issues|commit|branch)\b",
    re.IGNORECASE,
),
"context7": re.compile(
    r"\b(context7|docs|documentation|api reference|syntax|how to use|"
    r"fastapi|pytorch|langgraph|langchain|nextjs|next\.js|react|supabase|pydantic)\b",
    re.IGNORECASE,
),
"sandbox": re.compile(
    r"\b(calculate|compute|math|equation|evaluate|sandbox|run python|execute python|"
    r"simulate|benchmark|parse json|parse csv|verify math|script)\b",
    re.IGNORECASE,
),
"browser": re.compile(
    r"\b(browser|playwright|open website|open url|navigate|click|fill form|"
    r"scrape|webpage|web page|screenshot of|visit)\b",
    re.IGNORECASE,
),
"desktop": re.compile(
    r"\b(open app|launch|close window|switch window|alt tab|mouse|cursor|move mouse|"
    r"click on|double click|right click|scroll|type|press enter|hotkey|shortcut|"
    r"desktop|screen controls|notepad|chrome|youtube|calculator)\b",
    re.IGNORECASE,
),
"animator": re.compile(
    r"\b(animate|animation|visualize|visualise|explain visually|visual explanation|"
    r"teach me|study doubt|research paper|diagram|flowchart|manim|walkthrough|"
    r"show me how|on screen animation)\b",
    re.IGNORECASE,
),
"vision": re.compile(
    r"\b(screen|screenshot|snip|sniping|snipping|box|crop|region|see my screen|"
    r"look at|ocr|equation on screen|passage|pdf on screen)\b",
    re.IGNORECASE,
),
"animator": re.compile(
    r"\b(animate|animation|visualize|visualise|explain visually|visual explanation|"
    r"teach me|study doubt|research paper|diagram|flowchart|manim|walkthrough|"
    r"show me how|on screen animation|snip|sniping|snipping|box equation|passage)\b",
    re.IGNORECASE,
),
}

DEFAULT_SERVERS = ("workspace", "notes")
MAX_GROUPS_PER_TURN = 3


def _latest_human_text(messages: list[BaseMessage]) -> str:
    """Find the most recent human message so multi-step tool loops keep their active groups."""
    for msg in reversed(messages):
        if msg.type == "human" and isinstance(msg.content, str):
            return msg.content
    return ""


def route_tool_groups(
    messages: list[BaseMessage],
    tools_by_server: dict[str, list],
) -> tuple[list[str], list]:
    """Select relevant MCP server groups for the current turn and return (group_names, tools)."""
    text = _latest_human_text(messages)
    matched: list[str] = []

    for server_name, pattern in SERVER_PATTERNS.items():
        if server_name in tools_by_server and pattern.search(text):
            matched.append(server_name)

    # If a skill is requested, also include workspace + web + notes if space allows
    if "skills" in matched and len(matched) == 1:
        for extra in ("workspace", "notes"):
            if extra in tools_by_server and extra not in matched:
                matched.append(extra)

    # Fallback for general/ambiguous prompts
    if not matched:
        matched = [s for s in DEFAULT_SERVERS if s in tools_by_server]

    # Cap bound groups to protect num_ctx=4096
    selected_groups = matched[:MAX_GROUPS_PER_TURN]

    selected_tools = []
    for name in selected_groups:
        selected_tools.extend(tools_by_server.get(name, []))

    return selected_groups, selected_tools