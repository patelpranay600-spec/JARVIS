import base64
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from dotenv import load_dotenv
from fastmcp import FastMCP
import httpx
import mss
from PIL import Image
from rapidocr import RapidOCR

import json
import socket
import numpy as np

try:
    from gradio_client import Client as GradioClient, handle_file
except ImportError:
    GradioClient = None
    handle_file = None



PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

mcp = FastMCP("Jarvis-Vision")


WORKSPACE_ROOT = Path.home() / "jarvis_workspace"
SCREENSHOT_DIR = WORKSPACE_ROOT / "screenshots"
SNIP_DIR = WORKSPACE_ROOT / "snips"
POKEMON_OUT_DIR = WORKSPACE_ROOT / "generated_pokemon"
SNIP_DIR.mkdir(parents=True, exist_ok=True)
POKEMON_OUT_DIR.mkdir(parents=True, exist_ok=True)
HOLO_DIR = WORKSPACE_ROOT / "holograms"
HOLO_DIR.mkdir(parents=True, exist_ok=True)
STAGE_PORT = 8013

_depth_pipe = None
_depth_lock = threading.Lock()


MAX_OCR_CHARS = 3000
OLLAMA_URL = (
    os.getenv("OLLAMA_BASE_URL")
    or os.getenv("OLLAMA_URL")
    or "http://127.0.0.1:11434"
).rstrip("/")
VISION_MODEL = os.getenv("JARVIS_VISION_MODEL", "qwen3.5:9b")

# Lazy-loaded CPU OCR engine & HF Gradio client so server startup stays instant
_ocr_engine: RapidOCR | None = None
_hf_pokemon_client = None
_hf_client_lock = threading.Lock()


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


def _get_pokemon_client():
    global _hf_pokemon_client, GradioClient, handle_file
    if GradioClient is None:
        try:
            from gradio_client import Client as _GC, handle_file as _hf
            GradioClient = _GC
            handle_file = _hf
        except ImportError as exc:
            raise RuntimeError(
                f"gradio_client is not installed in {sys.executable} ({exc}). "
                "Restart the daemon with 'uv run python -m src.daemon'."
            ) from exc

    if _hf_pokemon_client is not None:
        return _hf_pokemon_client

    with _hf_client_lock:
        if _hf_pokemon_client is not None:
            return _hf_pokemon_client
        space_id = os.getenv("HF_POKEMON_SPACE", "pr007p/POKEMON_STABLE_DIFF").strip()
        hf_token = os.getenv("HF_TOKEN", "").strip() or None
        _hf_pokemon_client = GradioClient(
            space_id,
            token=hf_token,
            httpx_kwargs={"timeout": 120.0},
        )
        return _hf_pokemon_client
def _preprocess_snip_for_3d(src_img: Path, remove_bg: bool = True) -> Path:
    """Pad non-square snips onto a clean canvas and optionally isolate the subject with rembg."""
    img = Image.open(src_img).convert("RGBA")

    if remove_bg:
        try:
            from rembg import remove as rembg_remove
            img = rembg_remove(img)
            # Crop tightly around the isolated foreground with 12% margin
            alpha = img.getchannel("A")
            bbox = alpha.getbbox()
            if bbox:
                img = img.crop(bbox)
        except Exception:
            pass  # rembg is optional; HF Spaces also run their own background removal

    w, h = img.size
    side = int(max(w, h) * 1.18)
    # Clamp tiny snips up to at least 512px and huge snips down to 1024px
    target_side = max(512, min(1024, side))
    scale = (target_side * 0.84) / float(max(w, h, 1))
    resized = img.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))),
        Image.Resampling.LANCZOS,
    )

    bg_color = (0, 0, 0, 0) if remove_bg else (255, 255, 255, 255)
    canvas = Image.new("RGBA", (target_side, target_side), bg_color)
    canvas.paste(
        resized,
        ((target_side - resized.width) // 2, (target_side - resized.height) // 2),
        resized,
    )

    clean_path = SNIP_DIR / f"{src_img.stem}_clean3d.png"
    canvas.save(clean_path)
    return clean_path

def _extract_gradio_image_path(result) -> Path | None:
    """Unpack a downloaded local image path from Gradio string, dict, or tuple outputs."""
    if isinstance(result, str) and Path(result).exists():
        return Path(result)
    if isinstance(result, dict):
        for key in ("path", "image", "url"):
            val = result.get(key)
            if isinstance(val, str) and Path(val).exists():
                return Path(val)
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _extract_gradio_image_path(item)
            if found is not None:
                return found
    return None


def _predict_pokemon_space(
    client,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int,
):
    """Auto-match Space endpoint and parameter names via Gradio's API spec, with safe fallback."""
    env_api_name = os.getenv("HF_POKEMON_API_NAME", "").strip() or None

    try:
        api_info = client.view_api(all_endpoints=False, print_info=False, return_format="dict")
        named = api_info.get("named_endpoints") or {}
        endpoint_name = env_api_name if env_api_name in named else None
        if endpoint_name is None and named:
            # Prefer an endpoint whose name suggests generation/prediction
            for candidate in named:
                if any(k in candidate.lower() for k in ("generat", "predict", "infer", "sample", "run")):
                    endpoint_name = candidate
                    break
            if endpoint_name is None:
                endpoint_name = next(iter(named))

        if endpoint_name and endpoint_name in named:
            params = named[endpoint_name].get("parameters") or []
            kwargs: dict = {}
            for p in params:
                pname = str(p.get("parameter_name") or "")
                plabel = str(p.get("label") or "").lower()
                key_l = pname.lower()
                if not pname:
                    continue
                if any(k in key_l or k in plabel for k in ("prompt", "caption", "text")):
                    kwargs[pname] = prompt
                elif any(k in key_l or k in plabel for k in ("step", "ddim")):
                    kwargs[pname] = steps
                elif any(k in key_l or k in plabel for k in ("cfg", "guidance", "scale")):
                    kwargs[pname] = guidance_scale
                elif "seed" in key_l or "seed" in plabel:
                    kwargs[pname] = seed

            if kwargs:
                return client.predict(**kwargs, api_name=endpoint_name)
    except Exception:
        pass

    # Fallback if API introspection is unavailable
    call_kwargs = {"api_name": env_api_name} if env_api_name else {}
    try:
        return client.predict(
            prompt=prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            **call_kwargs,
        )
    except TypeError:
        return client.predict(prompt, **call_kwargs)


def _generate_pokemon_image(
    prompt: str,
    steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = -1,
    open_image: bool = True,
) -> str:
    """Core Pokemon generator callable directly in Python or via the MCP tool."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        return "FAILED: prompt cannot be empty."

    try:
        client = _get_pokemon_client()
        raw_result = _predict_pokemon_space(
            client,
            prompt=clean_prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
    except Exception as exc:
        global _hf_pokemon_client
        _hf_pokemon_client = None
        return (
            f"FAILED: Could not generate Pokemon from Hugging Face Space ({exc}). "
            "If the Space was sleeping on free tier, wait 15-30 seconds and try again."
        )

    src_path = _extract_gradio_image_path(raw_result)
    if src_path is None:
        return f"FAILED: Space responded without a downloadable image file: {raw_result!r}"

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_prompt.lower()).strip("_")[:40] or "pokemon"
    suffix = src_path.suffix or ".png"
    dest_path = POKEMON_OUT_DIR / f"{slug}_{int(time.time())}{suffix}"
    shutil.copy2(src_path, dest_path)

    if open_image and os.name == "nt":
        try:
            os.startfile(str(dest_path))
        except Exception:
            pass

    return (
        f"SUCCESS: Generated Pokemon image for '{clean_prompt}' and saved to {dest_path}. "
        "It has been opened on screen."
    )

def _is_stage_port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", STAGE_PORT)) == 0


def _launch_hologram_url(holo_id: str) -> tuple[str, str]:
    """Open the hologram URL on port 8013 (auto-starting the stage server in standalone VS Code tests)."""
    from src.mcp_servers.animator import _ensure_stage_server, _open_stage_window

    if not _is_stage_port_open():
        _ensure_stage_server()
    url = f"http://127.0.0.1:{STAGE_PORT}/holo/{holo_id}"
    return url, _open_stage_window(url)


def _resolve_3d_source_image(image_path: str) -> tuple[Path | None, str]:
    """Resolve an explicit path, 'snip', or 'latest' / 'latest_pokemon' / 'latest_snip'."""
    raw = (image_path or "").strip()
    low = raw.lower()

    if low == "snip":
        out_path = SNIP_DIR / f"snip3d_{int(time.time())}.png"
        proc = subprocess.run(
            [sys.executable, "-m", "src.utils.snip_overlay", str(out_path)],
            timeout=90,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            return None, "CANCELLED: Screen snip closed before selecting a region."
        return out_path, ""

    if low in ("", "latest", "latest_pokemon", "latest_snip"):
        search_dirs = (
            [POKEMON_OUT_DIR]
            if low == "latest_pokemon"
            else [SNIP_DIR]
            if low == "latest_snip"
            else [POKEMON_OUT_DIR, SNIP_DIR, SCREENSHOT_DIR]
        )
        candidates: list[Path] = []
        for folder in search_dirs:
            if folder.exists():
                for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                    candidates.extend(folder.glob(ext))
        if not candidates:
            return None, "FAILED: No recent image found in generated_pokemon, snips, or screenshots."
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        return newest, ""

    p = Path(raw)
    if not p.is_absolute():
        ws_candidate = (WORKSPACE_ROOT / raw).resolve()
        p = ws_candidate if ws_candidate.is_file() else p.resolve()
    if not p.is_file():
        return None, f"FAILED: Image file not found at '{image_path}'."
    return p, ""


def _get_depth_pipeline():
    global _depth_pipe
    if _depth_pipe is not None:
        return _depth_pipe

    with _depth_lock:
        if _depth_pipe is not None:
            return _depth_pipe
        from transformers import pipeline as hf_pipeline

        model_id = os.getenv("JARVIS_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf").strip()
        # Keep Depth Anything V2 on CPU (device=-1) so Ollama's 8 GB VRAM stays untouched
        _depth_pipe = hf_pipeline("depth-estimation", model=model_id, device=-1)
        return _depth_pipe


def _build_depth_hologram(src_img: Path, title: str, depth_strength: float) -> tuple[str, Path]:
    """Generate a local CPU Depth Anything V2 color+depth bundle for Three.js."""
    img = Image.open(src_img).convert("RGB")
    pipe = _get_depth_pipeline()
    depth_pil = pipe(img)["depth"]

    # Resize to max 300px on the longest edge (~65k-90k crisp 3D points at 60 FPS)
    max_side = 300
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h)))
    new_size = (max(32, int(w * scale)), max(32, int(h * scale)))
    img_small = img.resize(new_size, Image.Resampling.LANCZOS)
    depth_small = depth_pil.resize(new_size, Image.Resampling.LANCZOS).convert("L")

    d_arr = np.asarray(depth_small, dtype=np.float32)
    d_norm = (d_arr - d_arr.min()) / (d_arr.max() - d_arr.min() + 1e-6)
    depth_u8 = Image.fromarray((d_norm * 255.0).clip(0, 255).astype(np.uint8), mode="L")

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or src_img.stem).lower()).strip("_")[:36] or "holo"
    holo_id = f"{slug}_{int(time.time())}"
    out_dir = HOLO_DIR / holo_id
    out_dir.mkdir(parents=True, exist_ok=True)

    img_small.save(out_dir / "color.png")
    depth_u8.save(out_dir / "depth.png")
    manifest = {
        "kind": "pointcloud",
        "title": title or src_img.stem,
        "subtitle": "Depth Anything V2 Small (Local CPU) — Press H for Hologram, V for Surface",
        "color": "color.png",
        "depth": "depth.png",
        "depth_strength": float(depth_strength),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return holo_id, out_dir


def _extract_glb_path(result) -> Path | None:
    """Recursively locate a downloaded .glb/.gltf path from Gradio Space output."""
    if isinstance(result, str) and result.lower().endswith((".glb", ".gltf")) and Path(result).exists():
        return Path(result)
    if isinstance(result, dict):
        for key in ("path", "value", "url", "file"):
            found = _extract_glb_path(result.get(key))
            if found is not None:
                return found
        for val in result.values():
            found = _extract_glb_path(val)
            if found is not None:
                return found
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _extract_glb_path(item)
            if found is not None:
                return found
    return None


def _run_hunyuan_space(src_img: Path, space_id: str, hf_token: str | None) -> Path:
    """Call tencent/Hunyuan3D-2 (or 2.1) Gradio Space and return the downloaded GLB path."""
    client = GradioClient(space_id, token=hf_token, httpx_kwargs={"timeout": 240.0})
    api_info = client.view_api(all_endpoints=False, print_info=False, return_format="dict")
    named = api_info.get("named_endpoints") or {}

    endpoint = None
    for preferred in ("/generation_all", "/gen_textured_shape", "/shape_generation"):
        if preferred in named:
            endpoint = preferred
            break
    if endpoint is None and named:
        endpoint = next(iter(named))

    file_arg = handle_file(str(src_img))
    if endpoint and endpoint in named:
        params = named[endpoint].get("parameters") or []
        kwargs: dict = {}
        for p in params:
            pname = str(p.get("parameter_name") or "")
            plabel = str(p.get("label") or "").lower()
            if "image" in pname.lower() or "image" in plabel:
                kwargs[pname] = file_arg
                break
        if kwargs:
            res = client.predict(**kwargs, api_name=endpoint)
            glb = _extract_glb_path(res)
            if glb is not None:
                return glb

    # Positional fallback matching Hunyuan3D-2 (caption=None, image=handle_file(...))
    res = client.predict(None, file_arg, api_name=endpoint or "/generation_all")
    glb = _extract_glb_path(res)
    if glb is None:
        raise RuntimeError(f"Hunyuan3D Space returned no GLB file: {res!r}")
    return glb


def _run_trellis_space(src_img: Path, space_id: str, hf_token: str | None) -> Path:
    """Call trellis-community/TRELLIS Gradio Space and extract the generated GLB mesh."""
    client = GradioClient(space_id, token=hf_token, httpx_kwargs={"timeout": 240.0})
    api_info = client.view_api(all_endpoints=False, print_info=False, return_format="dict")
    named = api_info.get("named_endpoints") or {}
    file_arg = handle_file(str(src_img))

    if "/start_session" in named:
        client.predict(api_name="/start_session")

    if "/preprocess_image" in named:
        pre = client.predict(file_arg, api_name="/preprocess_image")
        if isinstance(pre, str) and Path(pre).exists():
            file_arg = handle_file(pre)

    # Trigger 3D latent generation
    gen_ep = next((ep for ep in ("/image_to_3d", "/generate_and_extract_glb") if ep in named), None)
    if gen_ep is None:
        raise RuntimeError(f"No recognized generation endpoint on {space_id}: {list(named.keys())}")

    gen_params = named[gen_ep].get("parameters") or []
    gen_kwargs: dict = {}
    for p in gen_params:
        pname = str(p.get("parameter_name") or "")
        if "image" in pname.lower():
            gen_kwargs[pname] = file_arg
            break

    res = client.predict(**(gen_kwargs or {"image": file_arg}), api_name=gen_ep)
    glb = _extract_glb_path(res)
    if glb is not None:
        return glb

    if "/extract_glb" in named:
        glb_res = client.predict(api_name="/extract_glb")
        glb = _extract_glb_path(glb_res)
        if glb is not None:
            return glb

    raise RuntimeError(f"TRELLIS Space did not return a GLB file: {res!r}")


def _build_glb_hologram(src_img: Path, title: str, backend: str) -> tuple[str, Path, str]:
    """Generate a full 360-degree GLB mesh via Hunyuan3D-2 or TRELLIS HF Space."""
    if GradioClient is None or handle_file is None:
        raise RuntimeError("gradio_client is not installed. Run 'uv add gradio_client'.")

    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    hunyuan_space = os.getenv("HF_HUNYUAN3D_SPACE", "tencent/Hunyuan3D-2").strip()
    trellis_space = os.getenv("HF_TRELLIS_SPACE", "trellis-community/TRELLIS").strip()

    order = (
        [("trellis", trellis_space), ("hunyuan", hunyuan_space)]
        if backend == "trellis"
        else [("hunyuan", hunyuan_space), ("trellis", trellis_space)]
    )

    last_err: Exception | None = None
    glb_src: Path | None = None
    used_space = ""

    for kind, space_id in order:
        try:
            glb_src = (
                _run_trellis_space(src_img, space_id, hf_token)
                if kind == "trellis"
                else _run_hunyuan_space(src_img, space_id, hf_token)
            )
            used_space = space_id
            break
        except Exception as exc:
            last_err = exc

    if glb_src is None:
        raise RuntimeError(f"All 3D Spaces failed (last error: {last_err})")

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or src_img.stem).lower()).strip("_")[:36] or "mesh3d"
    holo_id = f"{slug}_{int(time.time())}"
    out_dir = HOLO_DIR / holo_id
    out_dir.mkdir(parents=True, exist_ok=True)

    dest_glb = out_dir / "model.glb"
    shutil.copy2(glb_src, dest_glb)
    manifest = {
        "kind": "glb",
        "title": title or src_img.stem,
        "subtitle": f"360° Mesh via {used_space} — Press H for Hologram, W for Wireframe",
        "glb": dest_glb.name,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return holo_id, dest_glb, used_space


def _image_to_3d(
    image_path: str = "latest",
    mode: str = "fast",
    title: str = "",
    depth_strength: float = 1.4,
) -> str:
    """Core Image-to-3D pipeline callable directly from Python or via the MCP tool."""
    src_img, err = _resolve_3d_source_image(image_path)
    if src_img is None:
        return err

    chosen = (mode or "fast").strip().lower()
    display_title = title.strip() or src_img.stem.replace("_", " ").title()

    if chosen in ("mesh", "glb", "360", "hunyuan", "trellis"):
        backend = "trellis" if chosen == "trellis" else "hunyuan"
        mesh_input = (
            _preprocess_snip_for_3d(src_img, remove_bg=True)
            if (image_path or "").strip().lower() in ("snip", "latest_snip")
            else src_img
        )
        try:
            holo_id, glb_path, used_space = _build_glb_hologram(mesh_input, display_title, backend)
            url, launch_msg = _launch_hologram_url(holo_id)
            return (
                f"SUCCESS: Generated 360-degree GLB mesh via {used_space} ({glb_path}). "
                f"{launch_msg} ({url}). Press H in the window for cyan hologram mode."
            )
        except Exception as exc:
            # Graceful fallback to instant local Depth Anything V2 point cloud if ZeroGPU is busy
            holo_id, out_dir = _build_depth_hologram(src_img, f"{display_title} (Depth Fallback)", depth_strength)
            url, launch_msg = _launch_hologram_url(holo_id)
            return (
                f"PARTIAL SUCCESS: Cloud 3D mesh failed ({exc}), so I projected an instant local "
                f"Depth Anything V2 3D hologram instead ({out_dir}). {launch_msg} ({url})."
            )

    try:
        holo_id, out_dir = _build_depth_hologram(src_img, display_title, depth_strength)
        url, launch_msg = _launch_hologram_url(holo_id)
        return (
            f"SUCCESS: Projected instant 3D hologram from '{src_img.name}' using local Depth Anything V2 "
            f"({out_dir}). {launch_msg} ({url}). Drag to orbit, scroll to zoom, press H for cyan hologram or V for surface."
        )
    except Exception as exc:
        return f"FAILED: Local Depth Anything V2 3D projection failed ({exc}). Ensure 'transformers' and 'torch' are installed."


@mcp.tool()
def snip_to_3d(
    mode: str = "mesh",
    title: str = "Snipped 3D Hologram",
    depth_strength: float = 1.4,
) -> str:
    """[TIER 0] Open the screen snipping overlay so the user can box ANY object on screen and immediately project it as an interactive 3D hologram.

    Args:
        mode: 'mesh' for a full 360-degree textured GLB mesh (with automatic fast fallback), or 'fast' for instant offline CPU Depth Anything V2 3D point cloud.
        title: Title displayed on the Three.js Hologram HUD.
        depth_strength: Depth extrusion scale for 'fast' mode (default 1.4).
    """
    return _image_to_3d(
        image_path="snip",
        mode=mode,
        title=title,
        depth_strength=depth_strength,
    )

@mcp.tool()
def image_to_3d(
    image_path: str = "latest",
    mode: str = "fast",
    title: str = "",
    depth_strength: float = 1.4,
) -> str:
    """[TIER 0] Convert any 2D image into an interactive 3D hologram and launch it on the Three.js Hologram Stage.

    Args:
        image_path: Path to an image, 'latest' (most recent generated Pokemon/snip), 'latest_pokemon', or 'snip' to capture a screen region.
        mode: 'fast' for instant offline CPU Depth Anything V2 3D point cloud/surface (0 MB VRAM), or 'mesh' / 'hunyuan' / 'trellis' for a full 360-degree GLB mesh via Hugging Face Spaces.
        title: Optional title shown in the Hologram HUD.
        depth_strength: Initial depth extrusion for 'fast' mode (default 1.4).
    """
    return _image_to_3d(
        image_path=image_path,
        mode=mode,
        title=title,
        depth_strength=depth_strength,
    )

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


@mcp.tool()
def generate_pokemon_image(
    prompt: str,
    steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = -1,
    open_image: bool = True,
) -> str:
    """[TIER 0] Generate a custom Pokemon image using the deployed Hugging Face Stable Diffusion Space and open it on screen.

    Args:
        prompt: Visual description of the Pokemon (e.g. "a fiery electric dragon pokemon with glowing blue wings").
        steps: Number of DDIM denoising steps (default 50).
        guidance_scale: Classifier-free guidance scale (default 7.5).
        seed: Random seed (-1 for random).
        open_image: Open the generated PNG automatically on Windows.
    """
    return _generate_pokemon_image(
        prompt=prompt,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        open_image=open_image,
    )


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8006)