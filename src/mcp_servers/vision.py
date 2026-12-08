from datetime import datetime
from pathlib import Path

import mss
from fastmcp import FastMCP
from PIL import Image
from rapidocr import RapidOCR

mcp = FastMCP("Jarvis-Vision")

WORKSPACE_ROOT = Path.home() / "jarvis_workspace"
SCREENSHOT_DIR = WORKSPACE_ROOT / "screenshots"
MAX_OCR_CHARS = 3000

# Lazy-loaded CPU OCR engine so server startup stays instant
_ocr_engine: RapidOCR | None = None


def _get_ocr() -> RapidOCR:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def _extract_lines(result) -> list[str]:
    """Handle RapidOCR v3 result objects (result.txts) and legacy tuple outputs."""
    if result is None:
        return []
    txts = getattr(result, "txts", None)
    if txts is not None:
        return [str(t).strip() for t in txts if str(t).strip()]
    if isinstance(result, tuple) and result[0]:
        return [str(item[1]).strip() for item in result[0] if len(item) >= 2]
    return []


def _format_ocr(lines: list[str]) -> str:
    text = "\n".join(lines).strip()
    if not text:
        return "No readable text detected."
    if len(text) > MAX_OCR_CHARS:
        return text[:MAX_OCR_CHARS] + "\n\n...[OCR OUTPUT TRUNCATED]"
    return text


@mcp.tool()
def list_monitors() -> str:
    """[TIER 0] List available displays and their resolutions."""
    with mss.mss() as sct:
        lines = []
        for idx, mon in enumerate(sct.monitors[1:], start=1):
            lines.append(
                f"Monitor {idx}: {mon['width']}x{mon['height']} "
                f"(left={mon['left']}, top={mon['top']})"
            )
    return "\n".join(lines) if lines else "No monitors detected."


@mcp.tool()
def read_screen(monitor: int = 1, save_copy: bool = False) -> str:
    """[TIER 0] Capture the specified monitor and extract visible text via CPU OCR."""
    with mss.mss() as sct:
        if monitor < 1 or monitor >= len(sct.monitors):
            return f"Invalid monitor {monitor}. Available: 1..{len(sct.monitors) - 1}."
        raw = sct.grab(sct.monitors[monitor])
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    saved_note = ""
    if save_copy:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        fname = SCREENSHOT_DIR / f"screen-{datetime.now().strftime('%Y%m%d-%H%M%S')}.png"
        img.save(fname)
        saved_note = f"[Saved screenshot to {fname}]\n\n"

    result = _get_ocr()(img)
    return saved_note + _format_ocr(_extract_lines(result))


@mcp.tool()
def read_image_file(rel_path: str) -> str:
    """[TIER 0] Run CPU OCR on an image file inside ~/jarvis_workspace."""
    root = WORKSPACE_ROOT.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        return f"Blocked: '{rel_path}' is outside ~/jarvis_workspace."
    if not target.is_file():
        return f"File not found: '{rel_path}'."

    result = _get_ocr()(str(target))
    return _format_ocr(_extract_lines(result))


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8006)