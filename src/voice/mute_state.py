from pathlib import Path
import time
import urllib.request
import json

WORKSPACE_DIR = Path.home() / "jarvis_workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
HARD_MUTE_FLAG = WORKSPACE_DIR / ".hard_mute"
STAGE_STATUS_URL = "http://127.0.0.1:8013/status"


def is_hard_muted() -> bool:
    return HARD_MUTE_FLAG.exists()


def set_hard_mute(muted: bool) -> bool:
    if muted:
        HARD_MUTE_FLAG.write_text(str(time.time()), encoding="utf-8")
    else:
        HARD_MUTE_FLAG.unlink(missing_ok=True)
    return is_hard_muted()


def toggle_hard_mute() -> bool:
    return set_hard_mute(not is_hard_muted())


def is_stage_speaking() -> bool:
    """Check if the local visual tutor window is currently narrating a step."""
    try:
        with urllib.request.urlopen(STAGE_STATUS_URL, timeout=0.15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("speaking", False))
    except Exception:
        return False