import os
from dotenv import load_dotenv
from fastmcp import FastMCP
from notion_client import Client

load_dotenv()
mcp = FastMCP("Jarvis-Notion")

MAX_OUTPUT_CHARS = 3000


def _get_client() -> Client:
    token = os.getenv("NOTION_API_KEY", "").strip()
    if not token:
        raise RuntimeError("NOTION_API_KEY is missing in .env")
    return Client(auth=token)


def _extract_rich_text(rich_text_list: list[dict]) -> str:
    return "".join(item.get("plain_text", "") for item in rich_text_list).strip()


def _extract_title(obj: dict) -> str:
    props = obj.get("properties", {})
    for prop in props.values():
        if prop.get("type") == "title":
            return _extract_rich_text(prop.get("title", [])) or "Untitled"
    if "title" in obj and isinstance(obj["title"], list):
        return _extract_rich_text(obj["title"]) or "Untitled"
    return "Untitled"


@mcp.tool()
def notion_search(query: str, limit: int = 8) -> str:
    """[TIER 0] Search Notion pages and databases shared with JARVIS."""
    client = _get_client()
    res = client.search(query=query, page_size=max(1, min(limit, 15)))
    results = res.get("results", [])
    if not results:
        return f"No Notion pages or databases found matching '{query}'."

    lines = []
    for item in results:
        obj_type = item.get("object", "item")
        title = _extract_title(item)
        item_id = item.get("id", "")
        lines.append(f"[{obj_type.upper()}] {title} | id: {item_id}")
    return "\n".join(lines)


@mcp.tool()
def notion_read_page(page_id: str) -> str:
    """[TIER 0] Read the text blocks of a Notion page by its page_id."""
    client = _get_client()
    blocks = client.blocks.children.list(block_id=page_id.strip(), page_size=50).get("results", [])
    lines = []
    for block in blocks:
        btype = block.get("type", "")
        data = block.get(btype, {})
        if "rich_text" in data:
            text = _extract_rich_text(data["rich_text"])
            if text:
                prefix = "- " if "list_item" in btype or btype == "to_do" else ""
                lines.append(f"{prefix}{text}")

    output = "\n".join(lines).strip() or "(Page has no readable text blocks.)"
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n\n...[TRUNCATED]"
    return output


@mcp.tool()
def notion_append_note(page_id: str, text: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Append a text paragraph to an existing Notion page."""
    client = _get_client()
    chunks = [line.strip() for line in text.strip().splitlines() if line.strip()]
    children = [
        {
            "object": "block",
            "type": "paragraph",
            "paragraph": {"rich_text": [{"type": "text", "text": {"content": c[:1900]}}]},
        }
        for c in chunks[:10]
    ]
    client.blocks.children.append(block_id=page_id.strip(), children=children)
    return f"Appended {len(children)} block(s) to Notion page {page_id}."


@mcp.tool()
def notion_create_page(parent_page_id: str, title: str, content: str = "") -> str:
    """[TIER 1 - REQUIRES APPROVAL] Create a new child page under an existing Notion page."""
    client = _get_client()
    children = []
    if content.strip():
        for line in content.strip().splitlines()[:10]:
            if line.strip():
                children.append(
                    {
                        "object": "block",
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"type": "text", "text": {"content": line.strip()[:1900]}}]
                        },
                    }
                )

    page = client.pages.create(
        parent={"page_id": parent_page_id.strip()},
        properties={"title": [{"type": "text", "text": {"content": title.strip()}}]},
        children=children,
    )
    return f"Created Notion page '{title}' | id: {page.get('id')}"


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8007)