import asyncio
import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import winsound

from dotenv import load_dotenv
from fastmcp import Client
import httpx
from src.voice.mute_state import toggle_hard_mute

MUTE_HOTKEY_SPEC = os.getenv("JARVIS_MUTE_HOTKEY", "alt+shift+m")
HOTKEY_MUTE_ID = 102

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
EXEC_MODEL = os.getenv("JARVIS_EXEC_MODEL", "qwen3.5:9b")
VISION_MODEL = os.getenv("JARVIS_VISION_MODEL", EXEC_MODEL)
HOTKEY_SPEC = os.getenv("JARVIS_SNIP_HOTKEY", "alt+shift+j")
ANIMATOR_MCP_URL = "http://127.0.0.1:8012/mcp"

SNIP_DIR = Path.home() / "jarvis_workspace" / "snips"
SNIP_DIR.mkdir(parents=True, exist_ok=True)

# Win32 constants
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
HOTKEY_ID = 101

_MOD_MAP = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
}

_STOP_EVENT = threading.Event()
_PIPELINE_LOCK = threading.Lock()

STORYBOARD_SCHEMA_PROMPT = (
    "You are JARVIS Visual Tutor. Turn the snipped equation, diagram, or research paper "
    "passage into a clear 3 to 4 step interactive visual animation storyboard.\n"
    "Output ONLY valid raw JSON (no markdown fences, no commentary) matching this exact schema:\n"
    "{\n"
    '  "title": "Short concept title",\n'
    '  "subtitle": "Concise subtitle",\n'
    '  "steps": [\n'
    "    {\n"
    '      "heading": "Step title",\n'
    '      "caption": "1-2 clear sentences shown on screen",\n'
    '      "narration": "Natural spoken English for TTS (pronounce symbols in words, no LaTeX commands)",\n'
    '      "latex": "Pure KaTeX equation WITHOUT $or$$ delimiters, or empty string",\n'
    '      "nodes": [{"id": "n1", "label": "Node Name", "sublabel": "short detail or math", "x": 20, "y": 45, "color": "cyan", "shape": "rect"}],\n'
    '      "edges": [{"from": "n1", "to": "n2", "label": "flow", "packet": true}],\n'
    '      "highlights": ["n1"]\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Rules:\n"
    "- Place nodes cleanly between x: 15-85 and y: 20-80 without overlap.\n"
    "- Use colors from: cyan, emerald, amber, rose, violet.\n"
    "- Keep latex pure KaTeX with NO $or$$ wrappers.\n"
    "- Write narration in plain spoken English so Kokoro reads formulas smoothly."
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [Hotkey] {msg}", flush=True)


def _beep(freq: int, duration_ms: int) -> None:
    try:
        winsound.Beep(freq, duration_ms)
    except Exception:
        pass


def _parse_hotkey(spec: str) -> tuple[int, int]:
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if len(parts) < 2:
        return (MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, ord("J"))

    mods = MOD_NOREPEAT
    key_token = parts[-1]
    for mod in parts[:-1]:
        mods |= _MOD_MAP.get(mod, 0)

    if len(key_token) == 1 and key_token.isalnum():
        vk = ord(key_token.upper())
    elif key_token.startswith("f") and key_token[1:].isdigit():
        f_num = int(key_token[1:])
        vk = 0x70 + max(0, min(f_num - 1, 11))
    else:
        vk = ord("J")
    return mods, vk


def _parse_storyboard_json(raw: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


async def _ollama_chat(payload: dict, timeout: float = 120.0) -> str:
    """Call Ollama /api/chat, log full error body on failure, and retry without 'think' if unsupported."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
            retry_payload = {k: v for k, v in payload.items() if k != "think"}
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json=retry_payload)

        if resp.status_code >= 400:
            raise RuntimeError(
                f"Ollama HTTP {resp.status_code} (model={payload.get('model')}): {resp.text[:500]}"
            )

        data = resp.json()
        msg = data.get("message") or {}
        content = (msg.get("content") or "").strip()
        if not content and msg.get("thinking"):
            content = str(msg["thinking"]).strip()
        return content


async def _generate_storyboard_from_snip(image_path: Path) -> dict:
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    # Single-pass Vision -> Storyboard when using one multimodal model (faster, no VRAM swap)
    if VISION_MODEL == EXEC_MODEL:
        _log(f"Single-pass vision storyboard via '{VISION_MODEL}'...")
        raw = await _ollama_chat(
            {
                "model": VISION_MODEL,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 4096, "temperature": 0.2},
                "messages": [
                    {"role": "system", "content": STORYBOARD_SCHEMA_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Read the equation, diagram, or passage inside this snipped image "
                            "and immediately output the storyboard JSON explaining it step by step."
                        ),
                        "images": [img_b64],
                    },
                ],
            }
        )
        return _parse_storyboard_json(raw)

    # Two-pass path when a separate dedicated vision model is configured
    _log(f"Extracting snip with '{VISION_MODEL}'...")
    extracted = await _ollama_chat(
        {
            "model": VISION_MODEL,
            "stream": False,
            "think": False,
            "options": {"num_ctx": 4096, "temperature": 0.1},
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Extract all text, pure KaTeX equations (without $), and 3-4 concept flow bullets "
                        "from this snipped study image. Keep under 2000 characters."
                    ),
                    "images": [img_b64],
                }
            ],
        }
    )
    if not extracted:
        raise RuntimeError("Vision model returned empty extraction.")

    _log(f"Compiling storyboard with '{EXEC_MODEL}'...")
    raw = await _ollama_chat(
        {
            "model": EXEC_MODEL,
            "stream": False,
            "think": False,
            "options": {"num_ctx": 4096, "temperature": 0.2},
            "messages": [
                {"role": "system", "content": STORYBOARD_SCHEMA_PROMPT},
                {
                    "role": "user",
                    "content": f"Build the visual tutor storyboard JSON for:\n\n{extracted[:2200]}",
                },
            ],
        }
    )
    return _parse_storyboard_json(raw)


async def _process_snip_and_animate(snip_path: Path) -> None:
    t0 = time.perf_counter()
    storyboard = await _generate_storyboard_from_snip(snip_path)
    steps = storyboard.get("steps") or []
    if not steps:
        raise RuntimeError(f"Storyboard JSON had no 'steps': {str(storyboard)[:300]}")

    _log(f"Storyboard ready in {time.perf_counter() - t0:.1f}s ({len(steps)} steps). Launching stage...")
    async with Client(ANIMATOR_MCP_URL) as client:
        result = await client.call_tool(
            "animate_concept_scene",
            {
                "title": str(storyboard.get("title") or "Snipped Concept Walkthrough"),
                "subtitle": str(storyboard.get("subtitle") or "Voice-Synced Paper Explainer"),
                "steps": steps,
            },
        )

    if getattr(result, "data", None) is not None:
        _log(str(result.data))
    else:
        chunks = [getattr(c, "text", str(c)) for c in getattr(result, "content", [])]
        _log("\n".join(chunks) or "Animation launched.")

    _beep(1046, 80)
    _beep(1318, 90)


def _dispatch_pipeline() -> None:
    if not _PIPELINE_LOCK.acquire(blocking=False):
        _log("Snip-and-explain is already running; ignoring duplicate press.")
        return

    _beep(880, 75)
    try:
        snip_path = SNIP_DIR / f"snip_{int(time.time())}.png"
        _log("Launching snipping overlay...")
        proc = subprocess.run(
            [sys.executable, "-m", "src.utils.snip_overlay", str(snip_path)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode == 2 or not snip_path.exists():
            _log("Snip cancelled by user.")
            return
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            _log(f"Snip overlay failed (code {proc.returncode}): {err}")
            _beep(350, 180)
            return

        _log(f"Saved snip to {snip_path}")
        asyncio.run(_process_snip_and_animate(snip_path))
    except Exception:
        _log("Pipeline error:\n" + traceback.format_exc())
        _beep(320, 220)
    finally:
        _PIPELINE_LOCK.release()


def _handle_signal(_signum, _frame) -> None:
    _STOP_EVENT.set()


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    user32 = ctypes.windll.user32
    mods, vk = _parse_hotkey(HOTKEY_SPEC)

    mute_mods, mute_vk = _parse_hotkey(MUTE_HOTKEY_SPEC)
    mute_registered = bool(user32.RegisterHotKey(None, HOTKEY_MUTE_ID, mute_mods, mute_vk))
    if mute_registered:
        _log(f"Listening globally for {MUTE_HOTKEY_SPEC.upper()} (Toggle Voice Mute).")
    else:
        _log(f"WARNING: Could not register {MUTE_HOTKEY_SPEC.upper()} (Win32 error {ctypes.get_last_error()}).")

    if not user32.RegisterHotKey(None, HOTKEY_ID, mods, vk):
        err = ctypes.get_last_error()
        _log(
            f"FAILED to register global hotkey '{HOTKEY_SPEC.upper()}' (Win32 error {err}). "
            "Set JARVIS_SNIP_HOTKEY in .env (e.g. ctrl+alt+j)."
        )
        return

    _log(f"Listening globally for {HOTKEY_SPEC.upper()} (Snip -> Voice-Synced Visual Tutor).")
    msg = wintypes.MSG()

    try:
        while not _STOP_EVENT.is_set():
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    _log(f"Triggered {HOTKEY_SPEC.upper()}!")
                    threading.Thread(target=_dispatch_pipeline, daemon=True).start()

                elif msg.message == WM_HOTKEY and msg.wParam == HOTKEY_MUTE_ID:
                    muted = toggle_hard_mute()
                    _log(f"Voice {'MUTED' if muted else 'UNMUTED'} via {MUTE_HOTKEY_SPEC.upper()}.")
                    if muted:
                        _beep(440, 90)
                        _beep(330, 120)
                    else:
                        _beep(523, 80)
                        _beep(784, 110)
            time.sleep(0.05)
    finally:
        user32.UnregisterHotKey(None, HOTKEY_ID)
        _log("Unregistered global hotkey and exited cleanly.")
        if mute_registered:
            user32.UnregisterHotKey(None, HOTKEY_MUTE_ID)


if __name__ == "__main__":
    main()