from datetime import datetime
from pathlib import Path
import base64
import os
from pathlib import Path
import subprocess
import sys
import time
import httpx
import mss
from fastmcp import FastMCP
from PIL import Image
from rapidocr import RapidOCR

mcp = FastMCP("Jarvis-Vision")

WORKSPACE_ROOT = Path.home() / "jarvis_workspace"
SCREENSHOT_DIR = WORKSPACE_ROOT / "screenshots"
MAX_OCR_CHARS = 3000
SNIP_DIR = Path.home() / "jarvis_workspace" / "snips"
SNIP_DIR.mkdir(parents=True, exist_ok=True)
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
VISION_MODEL = os.getenv("JARVIS_VISION_MODEL", "qwen3.5:9b")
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
@mcp.tool()
def vision_snip_region(focus_hint: str = "equation or research paper passage") -> str:
    """[TIER 0] Open a screen snipping overlay so the user can box an equation, diagram, or passage, then extract its exact text and LaTeX."""
    out_path = SNIP_DIR / f"snip_{int(time.time())}.png"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "src.utils.snip_overlay", str(out_path)],
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "FAILED: Snip overlay timed out after 90s without a selection."
    except Exception as exc:
        return f"FAILED: Could not launch snip overlay ({exc})."

    if proc.returncode == 2 or not out_path.exists():
        return "CANCELLED: User closed the snip overlay without boxing a region."
    if proc.returncode != 0:
        return f"FAILED: Snip overlay exited with code {proc.returncode}."

    img_b64 = base64.b64encode(out_path.read_bytes()).decode("utf-8")
    extract_prompt = (
        f"You are analyzing a snipped screenshot of a {focus_hint}. "
        "Extract everything inside the box accurately in this compact format:\n"
        "PASSAGE_TEXT: <exact prose or labels inside the box>\n"
        "EQUATIONS_LATEX: <pure KaTeX math expressions WITHOUT $ or $$ delimiters; 'None' if no equations>\n"
        "CONCEPT_FLOW: <3 to 4 concise bullets describing how the terms, variables, or steps connect>\n"
        "Keep the entire response under 2200 characters."
    )

    try:
        resp = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": VISION_MODEL,
                "stream": False,
                "options": {"num_ctx": 4096, "temperature": 0.1},
                "messages": [
                    {
                        "role": "user",
                        "content": extract_prompt,
                        "images": [img_b64],
                    }
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        extracted = resp.json().get("message", {}).get("content", "").strip()
    except Exception as exc:
        return (
            f"FAILED: Snip saved to {out_path}, but Ollama vision call to '{VISION_MODEL}' failed ({exc}). "
            "If your current model tag is text-only, set JARVIS_VISION_MODEL=qwen2.5vl:7b (or another Ollama vision model) in .env."
        )

    if not extracted:
        return f"FAILED: Snip saved to {out_path}, but vision extraction returned empty text."

    if len(extracted) > 2500:
        extracted = extracted[:2500] + "\n...[TRUNCATED]"

    return (
        f"SUCCESS: Snipped region saved to {out_path}.\n\n"
        f"{extracted}\n\n"
        "NEXT STEP: If the user asked to explain or visualize this snip, immediately call "
        "animate_concept_scene using the extracted PASSAGE_TEXT, EQUATIONS_LATEX (pure KaTeX without $), "
        "and CONCEPT_FLOW to launch a voice-synced visual walkthrough."
    )


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8006)