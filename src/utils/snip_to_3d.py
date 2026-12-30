import os
import sys
import winsound

from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from src.mcp_servers.vision import _image_to_3d


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else os.getenv("JARVIS_SNIP3D_MODE", "mesh")
    try:
        winsound.Beep(1046, 90)
    except Exception:
        pass

    result = _image_to_3d(
        image_path="snip",
        mode=mode,
        title="Snip-to-3D Hologram",
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()