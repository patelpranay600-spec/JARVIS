import json
import os
from pathlib import Path
import time

HUD_STATE_FILE = Path.home() / "jarvis_workspace" / ".hud_state.json"
HUD_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

_LAST_LEVEL_WRITE = 0.0


def _atomic_write(payload: dict) -> None:
    tmp = HUD_STATE_FILE.with_suffix(".tmp")
    raw = json.dumps(payload, separators=(",", ":"))
    try:
        tmp.write_text(raw, encoding="utf-8")
        os.replace(tmp, HUD_STATE_FILE)
    except OSError:
        # Windows can transiently lock during concurrent reads; safe to skip one frame
        try:
            HUD_STATE_FILE.write_text(raw, encoding="utf-8")
        except OSError:
            pass


def set_hud_state(state: str, detail: str = "", level: float = 0.0) -> None:
    """Update JARVIS HUD state: 'listening' | 'thinking' | 'speaking' | 'sleeping'."""
    _atomic_write(
        {
            "state": (state or "listening").strip().lower(),
            "detail": (detail or "")[:40],
            "level": max(0.0, min(1.0, float(level))),
            "ts": time.time(),
        }
    )


def set_hud_voice_level(rms: float, detail: str = "KOKORO") -> None:
    """Throttled (~20 Hz) amplitude push from Kokoro / Edge TTS playback."""
    global _LAST_LEVEL_WRITE
    now = time.monotonic()
    if now - _LAST_LEVEL_WRITE < 0.05:
        return
    _LAST_LEVEL_WRITE = now
    # Boost typical speech RMS (0.02-0.25) into a vivid 0.0-1.0 pulse range
    boosted = max(0.0, min(1.0, float(rms) * 4.5))
    set_hud_state("speaking", detail=detail, level=boosted)


def read_hud_state() -> dict:
    try:
        data = json.loads(HUD_STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"state": "listening", "detail": "", "level": 0.0, "ts": 0.0}