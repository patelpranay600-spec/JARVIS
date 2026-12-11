from pathlib import Path
from fastmcp import FastMCP
from playwright.async_api import Browser, Page, Playwright, async_playwright

mcp = FastMCP("Jarvis-Browser")

MAX_OUTPUT_CHARS = 3000
SCREENSHOT_DIR = Path.home() / "jarvis_workspace" / "screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

_pw: Playwright | None = None
_browser: Browser | None = None
_page: Page | None = None


async def _get_page() -> Page:
    global _pw, _browser, _page
    if _pw is None:
        _pw = await async_playwright().start()
    if _browser is None or not _browser.is_connected():
        _browser = await _pw.chromium.launch(headless=True)
    if _page is None or _page.is_closed():
        _page = await _browser.new_page(viewport={"width": 1280, "height": 800})
    return _page


def _cap(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + "\n\n...[TRUNCATED]"
    return text


async def _page_summary(page: Page) -> str:
    title = await page.title()
    body_text = await page.evaluate(
        "() => (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim()"
    )
    return _cap(f"URL: {page.url}\nTitle: {title}\n\n{body_text}")


@mcp.tool()
async def browser_open(url: str) -> str:
    """[TIER 0] Open a URL in headless Chromium and return the page title and visible text."""
    target = url.strip()
    if not target.startswith(("http://", "https://")):
        target = "https://" + target
    page = await _get_page()
    await page.goto(target, wait_until="domcontentloaded", timeout=20000)
    await page.wait_for_timeout(800)
    return await _page_summary(page)


@mcp.tool()
async def browser_get_elements(limit: int = 25) -> str:
    """[TIER 0] List interactive links, buttons, and inputs on the current page with their selectors."""
    page = await _get_page()
    n = max(1, min(limit, 40))
    items = await page.evaluate(
        """(maxItems) => {
            const nodes = Array.from(document.querySelectorAll('a, button, input, textarea, select'));
            const out = [];
            for (const el of nodes) {
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 && rect.height === 0) continue;
                const tag = el.tagName.toLowerCase();
                const id = el.id ? '#' + el.id : '';
                const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
                const text = (el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().slice(0, 60);
                const selector = id || (name ? `${tag}${name}` : (text ? `text=${text}` : tag));
                out.push(`[${tag}] "${text}" -> ${selector}`);
                if (out.length >= maxItems) break;
            }
            return out;
        }""",
        n,
    )
    if not items:
        return "No visible interactive elements found on the current page."
    return _cap("\n".join(items))


@mcp.tool()
async def browser_screenshot(filename: str = "page.png") -> str:
    """[TIER 0] Capture a screenshot of the current browser page and save it to workspace/screenshots."""
    page = await _get_page()
    safe_name = Path(filename).name
    if not safe_name.endswith(".png"):
        safe_name += ".png"
    out_path = SCREENSHOT_DIR / safe_name
    await page.screenshot(path=str(out_path), full_page=False)
    return f"Saved screenshot to {out_path}"


@mcp.tool()
async def browser_click(selector: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Click an element on the current page using a CSS selector or 'text=...'."""
    page = await _get_page()
    await page.locator(selector).first.click(timeout=10000)
    await page.wait_for_timeout(800)
    return await _page_summary(page)


@mcp.tool()
async def browser_fill(selector: str, value: str, press_enter: bool = False) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Fill an input field and optionally press Enter."""
    page = await _get_page()
    loc = page.locator(selector).first
    await loc.fill(value, timeout=10000)
    if press_enter:
        await loc.press("Enter")
        await page.wait_for_timeout(1000)
    return await _page_summary(page)


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8010)