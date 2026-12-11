import base64
import os
import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()
mcp = FastMCP("Jarvis-GitHub")

API_BASE = "https://api.github.com"
MAX_OUTPUT_CHARS = 3000


def _headers() -> dict[str, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError("GITHUB_TOKEN is missing in .env")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _cap(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + "\n\n...[TRUNCATED]"
    return text


@mcp.tool()
def github_list_repos(limit: int = 10) -> str:
    """[TIER 0] List your most recently updated GitHub repositories."""
    n = max(1, min(limit, 20))
    with httpx.Client(timeout=15) as client:
        r = client.get(
            f"{API_BASE}/user/repos",
            headers=_headers(),
            params={"sort": "updated", "per_page": n},
        )
        r.raise_for_status()
        repos = r.json()

    if not repos:
        return "No repositories found."
    lines = [
        f"- {repo['full_name']} ({'private' if repo['private'] else 'public'}) | "
        f"⭐ {repo['stargazers_count']} | {repo.get('language') or 'n/a'}"
        for repo in repos
    ]
    return _cap("\n".join(lines))


@mcp.tool()
def github_list_issues(owner: str, repo: str, state: str = "open", limit: int = 10) -> str:
    """[TIER 0] List issues or pull requests in a GitHub repository (owner, repo)."""
    n = max(1, min(limit, 20))
    with httpx.Client(timeout=15) as client:
        r = client.get(
            f"{API_BASE}/repos/{owner}/{repo}/issues",
            headers=_headers(),
            params={"state": state, "per_page": n},
        )
        r.raise_for_status()
        items = r.json()

    if not items:
        return f"No {state} issues found in {owner}/{repo}."
    lines = []
    for item in items:
        kind = "PR" if "pull_request" in item else "Issue"
        lines.append(f"[{kind} #{item['number']}] {item['title']} ({item['state']})")
    return _cap("\n".join(lines))


@mcp.tool()
def github_read_file(owner: str, repo: str, path: str, ref: str = "") -> str:
    """[TIER 0] Read a file from a GitHub repository (owner, repo, path)."""
    params = {"ref": ref} if ref.strip() else {}
    with httpx.Client(timeout=15) as client:
        r = client.get(
            f"{API_BASE}/repos/{owner}/{repo}/contents/{path.lstrip('/')}",
            headers=_headers(),
            params=params,
        )
        r.raise_for_status()
        data = r.json()

    if isinstance(data, list):
        return _cap("\n".join(f"[{e['type']}] {e['path']}" for e in data))
    if data.get("encoding") == "base64" and data.get("content"):
        decoded = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return _cap(decoded)
    return "Unable to decode file content."


@mcp.tool()
def github_search_code(query: str, limit: int = 6) -> str:
    """[TIER 0] Search code across GitHub (e.g., 'FastMCP repo:owner/name')."""
    n = max(1, min(limit, 10))
    with httpx.Client(timeout=15) as client:
        r = client.get(
            f"{API_BASE}/search/code",
            headers=_headers(),
            params={"q": query, "per_page": n},
        )
        r.raise_for_status()
        items = r.json().get("items", [])

    if not items:
        return f"No code matches for '{query}'."
    return _cap(
        "\n".join(f"- {i['repository']['full_name']} :: {i['path']}" for i in items)
    )


@mcp.tool()
def github_create_issue(owner: str, repo: str, title: str, body: str = "") -> str:
    """[TIER 1 - REQUIRES APPROVAL] Create a new issue in a GitHub repository."""
    with httpx.Client(timeout=15) as client:
        r = client.post(
            f"{API_BASE}/repos/{owner}/{repo}/issues",
            headers=_headers(),
            json={"title": title.strip(), "body": body.strip()},
        )
        r.raise_for_status()
        issue = r.json()
    return f"Created issue #{issue['number']}: {issue['html_url']}"


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8008)