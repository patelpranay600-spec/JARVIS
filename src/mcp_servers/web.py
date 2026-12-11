import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from fastmcp import FastMCP

mcp = FastMCP("Jarvis-Web")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
}
MAX_PAGE_CHARS = 5000
TIMEOUT_SECONDS = 12.0


def _validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must start with http:// or https:// and include a hostname.")

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        raise PermissionError("Access to local loopback addresses is blocked.")

    try:
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise PermissionError(f"Access to non-public IP ({ip}) is blocked.")
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}'.") from exc

    return parsed.geturl()


def _html_to_clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@mcp.tool()
async def search_web(query: str, max_results: int = 5) -> str:
    """[TIER 0] Search the web via DuckDuckGo HTML and return titles, URLs, and snippets."""
    cleaned = query.strip()
    if not cleaned:
        return "Search query cannot be empty."

    limit = max(1, min(max_results, 10))
    async with httpx.AsyncClient(headers=HEADERS, timeout=TIMEOUT_SECONDS, follow_redirects=True) as client:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": cleaned},
        )
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for block in soup.select(".result")[:limit]:
        title_el = block.select_one(".result__a")
        snippet_el = block.select_one(".result__snippet")
        if not title_el:
            continue
        title = title_el.get_text(strip=True)
        href = title_el.get("href", "")
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        results.append(f"- **{title}**\n  URL: {href}\n  {snippet}")

    return "\n\n".join(results) if results else f"No web results found for '{cleaned}'."


@mcp.tool()
async def fetch_url(url: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    """[TIER 0] Fetch a public web page or documentation URL and return clean readable text."""
    safe_url = _validate_public_url(url)
    cap = max(500, min(max_chars, 3000))

    async with httpx.AsyncClient(headers=HEADERS, timeout=TIMEOUT_SECONDS, follow_redirects=True) as client:
        resp = await client.get(safe_url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()

        if "text/html" in content_type or "application/xhtml" in content_type:
            text = _html_to_clean_text(resp.text)
        elif "text/" in content_type or "json" in content_type or "xml" in content_type:
            text = resp.text.strip()
        else:
            return f"Unsupported content-type: {content_type}"

    if len(text) > cap:
        return text[:cap] + "\n\n...[PAGE TRUNCATED]"
    return text or "Page returned no readable text."


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8004)