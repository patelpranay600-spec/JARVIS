import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

from fastmcp import FastMCP
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

try:
    from src.voice.tts import _clean_for_speech, synthesize_speech
except Exception as _tts_exc:
    print(f"[Animator] TTS import failed: {_tts_exc!r}", file=sys.stderr, flush=True)

    def _clean_for_speech(text: str) -> str:
        return text

    def synthesize_speech(text: str, speed_en: float = 1.04):
        return None

try:
    from src.voice.tts import _clean_for_speech, synthesize_speech
except Exception:
    def _clean_for_speech(text: str) -> str:
        return text

    def synthesize_speech(text: str, speed_en: float = 1.04):
        return None

mcp = FastMCP("Jarvis-Animator")

ANIM_DIR = Path.home() / "jarvis_workspace" / "animations"
ANIM_DIR.mkdir(parents=True, exist_ok=True)
STAGE_PROFILE_DIR = ANIM_DIR / ".stage_profile"
MAX_OUTPUT_CHARS = 3000
STAGE_PORT = 8013
_STAGE_SPEAKING_UNTIL = 0.0

_BROWSER_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

_SCENES: dict[str, dict] = {}
_SCENE_HTML: dict[str, bytes] = {}
_AUDIO_CACHE: dict[tuple[str, int], bytes] = {}
_SCENE_ORDER: list[str] = []
_TTS_LOCK = threading.Lock()
_SERVER_LOCK = threading.Lock()
_STAGE_SERVER: ThreadingHTTPServer | None = None
HOLO_DIR = Path.home() / "jarvis_workspace" / "holograms"
HOLO_DIR.mkdir(parents=True, exist_ok=True)

_HOLO_MIME = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json; charset=utf-8",
}

HOLO_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>JARVIS Hologram Stage — __TITLE__</title>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.187.0/examples/jsm/"
  }
}
</script>
<style>
  :root {
    --bg: #040812; --panel: rgba(10, 18, 34, 0.84); --border: rgba(56, 189, 248, 0.3);
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24; --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: radial-gradient(circle at 50% 35%, #0c1d38 0%, var(--bg) 72%); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; }
  #viewport { position: fixed; inset: 0; }
  .hud-top {
    position: fixed; top: 16px; left: 20px; right: 20px; z-index: 10;
    display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none;
  }
  .title-card {
    pointer-events: auto; background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(10px); border-radius: 12px; padding: 12px 18px;
    box-shadow: 0 0 28px rgba(56, 189, 248, 0.14);
  }
  .title-card h1 { font-size: 16px; color: var(--cyan); letter-spacing: 0.6px; text-transform: uppercase; }
  .title-card .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .pill {
    pointer-events: auto; font-size: 12px; font-weight: 600; padding: 7px 14px; border-radius: 999px;
    background: var(--panel); border: 1px solid var(--border); color: var(--emerald);
    letter-spacing: 0.4px;
  }
  .hud-bottom {
    position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); z-index: 10;
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(10px);
    padding: 10px 16px; border-radius: 14px; max-width: 94vw;
  }
  button {
    background: rgba(30, 41, 59, 0.9); color: var(--text); border: 1px solid #334155;
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  button:hover { border-color: var(--cyan); color: var(--cyan); }
  button.active { background: rgba(56, 189, 248, 0.22); border-color: var(--cyan); color: var(--cyan); }
  .slider-wrap { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
  input[type="range"] { width: 88px; accent-color: var(--cyan); }
  #loading {
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    z-index: 20; pointer-events: none; font-size: 15px; color: var(--cyan); letter-spacing: 1px;
  }
</style>
</head>
<body>
<div id="viewport"></div>
<div id="loading">INITIALIZING HOLOGRAM PROJECTION...</div>

<div class="hud-top">
  <div class="title-card">
    <h1 id="holo-title"></h1>
    <div class="sub" id="holo-sub"></div>
  </div>
  <div class="pill" id="mode-badge">HOLOGRAM ONLINE</div>
</div>

<div class="hud-bottom">
  <button id="btn-holo" class="active">Hologram: ON (H)</button>
  <button id="btn-wire">Wireframe (W)</button>
  <button id="btn-surface" style="display:none;">View: Points (V)</button>
  <button id="btn-spin" class="active">Spin: ON (R)</button>
  <button id="btn-reset">Reset View (0)</button>
  <label class="slider-wrap" id="wrap-depth" style="display:none;">
    Depth <input id="sl-depth" type="range" min="0.2" max="3.0" step="0.1" value="1.4" />
  </label>
  <label class="slider-wrap" id="wrap-size" style="display:none;">
    Pt Size <input id="sl-size" type="range" min="1.0" max="6.0" step="0.2" value="2.8" />
  </label>
  <label class="slider-wrap" id="wrap-cut" style="display:none;">
    BG Cut <input id="sl-cut" type="range" min="0" max="0.65" step="0.02" value="0.06" />
  </label>
</div>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const MANIFEST = __MANIFEST_JSON__;
const HOLO_ID = "__HOLO_ID__";
const ASSET_BASE = `/holo-asset/${encodeURIComponent(HOLO_ID)}/`;

document.getElementById("holo-title").textContent = MANIFEST.title || "3D Hologram";
document.getElementById("holo-sub").textContent = MANIFEST.subtitle || "Left-drag: Orbit | Scroll: Zoom | Right-drag: Pan";
document.getElementById("mode-badge").textContent = MANIFEST.kind === "glb" ? "360° GLB MESH" : "DEPTH V2 POINT CLOUD";

const container = document.getElementById("viewport");
const loadingEl = document.getElementById("loading");

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 100);
camera.position.set(0, 1.35, 3.8);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 0.9, 0);
controls.update();

// Studio + holographic lighting
scene.add(new THREE.AmbientLight(0xdbeafe, 0.95));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(4, 6, 5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.4);
rimLight.position.set(-5, 3, -4);
scene.add(rimLight);
const fillLight = new THREE.PointLight(0x34d399, 0.8, 15);
fillLight.position.set(0, 2.5, 3);
scene.add(fillLight);

// Holographic grid floor + glowing pedestal ring
const grid = new THREE.GridHelper(10, 28, 0x38bdf8, 0x132238);
grid.material.opacity = 0.35;
grid.material.transparent = true;
scene.add(grid);

const ringGeo = new THREE.RingGeometry(1.32, 1.38, 96);
const ringMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.65 });
const baseRing = new THREE.Mesh(ringGeo, ringMat);
baseRing.rotation.x = -Math.PI / 2;
baseRing.position.y = 0.005;
scene.add(baseRing);

// Vertical sweep scan ring
const scanRing = new THREE.Mesh(
  new THREE.RingGeometry(1.22, 1.25, 72),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.32 })
);
scanRing.rotation.x = -Math.PI / 2;
scene.add(scanRing);

const rootGroup = new THREE.Group();
scene.add(rootGroup);

let holoMode = MANIFEST.kind !== "glb"; // Start GLB in true PBR color, point clouds in hologram or color
let wireframeOn = false;
let autoSpin = true;
let showSurface = false;

let glbRoot = null;
let pcPoints = null;
let pcSurface = null;
let pcMeta = null;

const btnHolo = document.getElementById("btn-holo");
const btnWire = document.getElementById("btn-wire");
const btnSurface = document.getElementById("btn-surface");
const btnSpin = document.getElementById("btn-spin");
const slDepth = document.getElementById("sl-depth");
const slSize = document.getElementById("sl-size");
const slCut = document.getElementById("sl-cut");

function syncButtons() {
  btnHolo.classList.toggle("active", holoMode);
  btnHolo.textContent = holoMode ? "Hologram: ON (H)" : "True Color (H)";
  btnWire.classList.toggle("active", wireframeOn);
  btnSpin.classList.toggle("active", autoSpin);
  btnSpin.textContent = autoSpin ? "Spin: ON (R)" : "Spin: OFF (R)";
  btnSurface.textContent = showSurface ? "View: Surface (V)" : "View: Points (V)";
}

function applyGlbShader() {
  if (!glbRoot) return;
  glbRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    if (!obj.userData.origMat) obj.userData.origMat = obj.material;
    if (holoMode) {
      obj.material = new THREE.MeshPhongMaterial({
        color: 0x38bdf8,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.55,
        transparent: true,
        opacity: wireframeOn ? 0.88 : 0.72,
        wireframe: wireframeOn,
        shininess: 90,
      });
    } else {
      const mat = obj.userData.origMat;
      if (Array.isArray(mat)) mat.forEach((m) => { m.wireframe = wireframeOn; });
      else if (mat) mat.wireframe = wireframeOn;
      obj.material = mat;
    }
  });
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

function rebuildPointCloudGeometry() {
  if (!pcMeta) return;
  const { w, h, rgb, depth } = pcMeta;
  const depthScale = parseFloat(slDepth.value);
  const cutoff = parseFloat(slCut.value);
  const aspect = w / h;
  const worldH = 2.0;
  const worldW = worldH * aspect;

  // 1. Points cloud
  const positions = [];
  const colors = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const d = depth[idx] / 255.0;
      if (d < cutoff) continue;
      const px = ((x / (w - 1)) - 0.5) * worldW;
      const py = (0.5 - (y / (h - 1))) * worldH + 1.1;
      const pz = (d - 0.5) * depthScale;
      positions.push(px, py, pz);

      if (holoMode) {
        const lum = (0.299 * rgb[idx * 4] + 0.587 * rgb[idx * 4 + 1] + 0.114 * rgb[idx * 4 + 2]) / 255.0;
        const boost = 0.35 + 0.65 * Math.max(lum, d);
        colors.push(0.15 * boost, 0.78 * boost, 1.0 * boost);
      } else {
        colors.push(rgb[idx * 4] / 255.0, rgb[idx * 4 + 1] / 255.0, rgb[idx * 4 + 2] / 255.0);
      }
    }
  }

  if (pcPoints) {
    pcPoints.geometry.dispose();
    rootGroup.remove(pcPoints);
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  pGeo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  const pMat = new THREE.PointsMaterial({
    size: parseFloat(slSize.value) * 0.0085,
    vertexColors: true,
    transparent: true,
    opacity: holoMode ? 0.92 : 1.0,
    sizeAttenuation: true,
  });
  pcPoints = new THREE.Points(pGeo, pMat);
  pcPoints.visible = !showSurface;
  rootGroup.add(pcPoints);

  // 2. Displaced relief surface mesh
  if (pcSurface) {
    pcSurface.geometry.dispose();
    pcSurface.material.dispose();
    rootGroup.remove(pcSurface);
  }
  const segW = Math.min(w - 1, 140);
  const segH = Math.min(h - 1, 140);
  const mGeo = new THREE.PlaneGeometry(worldW, worldH, segW, segH);
  const posAttr = mGeo.attributes.position;
  const colArr = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    const u = (posAttr.getX(i) / worldW) + 0.5;
    const v = 0.5 - (posAttr.getY(i) / worldH);
    const ix = Math.min(w - 1, Math.max(0, Math.round(u * (w - 1))));
    const iy = Math.min(h - 1, Math.max(0, Math.round(v * (h - 1))));
    const idx = iy * w + ix;
    const d = depth[idx] / 255.0;
    posAttr.setZ(i, (d - 0.5) * depthScale);
    if (holoMode) {
      const b = 0.35 + 0.65 * d;
      colArr[i * 3] = 0.14 * b; colArr[i * 3 + 1] = 0.78 * b; colArr[i * 3 + 2] = 1.0 * b;
    } else {
      colArr[i * 3] = rgb[idx * 4] / 255.0; colArr[i * 3 + 1] = rgb[idx * 4 + 1] / 255.0; colArr[i * 3 + 2] = rgb[idx * 4 + 2] / 255.0;
    }
  }
  mGeo.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  mGeo.computeVertexNormals();
  const mMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.45,
    metalness: holoMode ? 0.35 : 0.08,
    wireframe: wireframeOn,
    side: THREE.DoubleSide,
  });
  pcSurface = new THREE.Mesh(mGeo, mMat);
  pcSurface.position.y = 1.1;
  pcSurface.visible = showSurface;
  rootGroup.add(pcSurface);
}

async function initScene() {
  try {
    if (MANIFEST.kind === "glb") {
      holoMode = false;
      syncButtons();
      const loader = new GLTFLoader();
      const gltf = await loader.loadAsync(ASSET_BASE + MANIFEST.glb);
      glbRoot = gltf.scene;
      const box = new THREE.Box3().setFromObject(glbRoot);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z) || 1;
      const scale = 2.2 / maxDim;
      glbRoot.scale.setScalar(scale);
      glbRoot.position.set(-center.x * scale, -box.min.y * scale + 0.05, -center.z * scale);
      rootGroup.add(glbRoot);
      applyGlbShader();
    } else {
      document.getElementById("btn-surface").style.display = "inline-block";
      document.getElementById("wrap-depth").style.display = "flex";
      document.getElementById("wrap-size").style.display = "flex";
      document.getElementById("wrap-cut").style.display = "flex";
      slDepth.value = String(MANIFEST.depth_strength || 1.4);
      holoMode = false;
      syncButtons();

      const [cImg, dImg] = await Promise.all([
        loadImage(ASSET_BASE + MANIFEST.color),
        loadImage(ASSET_BASE + MANIFEST.depth),
      ]);
      const w = cImg.width, h = cImg.height;
      const cv = document.createElement("canvas");
      cv.width = w; cv.height = h;
      const ctx = cv.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(cImg, 0, 0, w, h);
      const rgb = new Uint8ClampedArray(ctx.getImageData(0, 0, w, h).data);
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(dImg, 0, 0, w, h);
      const dRaw = ctx.getImageData(0, 0, w, h).data;
      const depth = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) depth[i] = dRaw[i * 4];
      pcMeta = { w, h, rgb, depth };
      rebuildPointCloudGeometry();
    }
    loadingEl.style.display = "none";
  } catch (err) {
    loadingEl.textContent = "FAILED TO LOAD 3D HOLOGRAM: " + err;
    console.error(err);
  }
}

btnHolo.onclick = () => {
  holoMode = !holoMode;
  syncButtons();
  if (MANIFEST.kind === "glb") applyGlbShader();
  else rebuildPointCloudGeometry();
};

btnWire.onclick = () => {
  wireframeOn = !wireframeOn;
  if (MANIFEST.kind !== "glb" && wireframeOn) showSurface = true;
  syncButtons();
  if (MANIFEST.kind === "glb") applyGlbShader();
  else rebuildPointCloudGeometry();
};

btnSurface.onclick = () => {
  showSurface = !showSurface;
  syncButtons();
  if (pcPoints) pcPoints.visible = !showSurface;
  if (pcSurface) pcSurface.visible = showSurface;
};

btnSpin.onclick = () => { autoSpin = !autoSpin; syncButtons(); };

document.getElementById("btn-reset").onclick = () => {
  camera.position.set(0, 1.35, 3.8);
  controls.target.set(0, 0.9, 0);
  rootGroup.rotation.set(0, 0, 0);
  controls.update();
};

slDepth.oninput = () => rebuildPointCloudGeometry();
slCut.oninput = () => rebuildPointCloudGeometry();
slSize.oninput = () => {
  if (pcPoints) pcPoints.material.size = parseFloat(slSize.value) * 0.0085;
};

window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "h") btnHolo.click();
  else if (k === "w") btnWire.click();
  else if (k === "v" && MANIFEST.kind !== "glb") btnSurface.click();
  else if (k === "r" || e.code === "Space") { e.preventDefault(); btnSpin.click(); }
  else if (k === "0") document.getElementById("btn-reset").click();
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();
  if (autoSpin) rootGroup.rotation.y += 0.0055;
  scanRing.position.y = 0.08 + ((Math.sin(t * 1.4) + 1) * 0.5) * 2.1;
  scanRing.material.opacity = holoMode ? 0.36 : 0.12;
  controls.update();
  renderer.render(scene, camera);
}

initScene();
animate();
</script>
</body>
</html>
"""


class NodeSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(description="Short unique node ID, e.g. 'q', 'k', 'attn'")
    label: str = Field(description="Main text shown inside the node")
    sublabel: str = Field(default="", description="Optional short subtext or math like 'd_k'")
    x: float = Field(default=50, description="Horizontal position from 10 to 90")
    y: float = Field(default=50, description="Vertical position from 15 to 85")
    color: str = Field(default="cyan", description="cyan, emerald, amber, rose, violet, blue, or slate")
    shape: str = Field(default="rect", description="rect, pill, or circle")


class EdgeSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    source: str = Field(default="", description="Source node ID")
    target: str = Field(default="", description="Target node ID")
    label: str = Field(default="", description="Short arrow label, e.g. 'matmul'")
    packet: bool = Field(default=True, description="Animate a glowing packet along this arrow")


class StepSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    heading: str = Field(description="Short step title")
    caption: str = Field(default="", description="1-2 sentence on-screen explanation")
    narration: str = Field(default="", description="Natural spoken narration (pronounce math in words)")
    latex: str = Field(default="", description="Optional pure KaTeX equation without $ delimiters")
    nodes: list[NodeSpec] = Field(
        default_factory=list,
        description="2 to 6 diagram nodes to draw on the SVG canvas for this step",
    )
    edges: list[EdgeSpec] = Field(
        default_factory=list,
        description="Directed arrows connecting node IDs in this step",
    )
    highlights: list[str] = Field(
        default_factory=list,
        description="Node IDs to highlight with glow in this step",
    )
    duration_ms: int = Field(default=5500, description="Fallback step duration in milliseconds")


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:40] or "concept") + f"_{int(time.time())}"


def _clean_latex(raw: str) -> str:
    """Strip outer math delimiters and repair common JSON-escaped LaTeX prefixes."""
    s = (raw or "").strip()
    if not s:
        return ""
    s = s.replace("\x0c", r"\f").replace("\x08", r"\b")
    s = re.sub(r"\t(?=(?:ext|imes|heta|au|op|o\b))", r"\\t", s)
    for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)].strip()
            break
    return s


def _spoken_from_step(step: dict) -> str:
    """Build clean spoken narration from step.narration or heading + caption."""
    raw = (step.get("narration") or "").strip()
    if not raw:
        heading = (step.get("heading") or "").strip()
        caption = (step.get("caption") or "").strip()
        raw = f"{heading}. {caption}" if heading and caption else (caption or heading)
    raw = re.sub(r"\$\$(.*?)\$\$", r" \1 ", raw)
    raw = re.sub(r"\$(.*?)\$", r" \1 ", raw)
    raw = re.sub(r"\\text\{([^}]*)\}", r"\1", raw)
    raw = raw.replace(r"\cdot", " dot ").replace(r"\times", " times ").replace(r"\sqrt", " square root of ")
    raw = re.sub(r"\\[a-zA-Z]+", " ", raw)
    raw = raw.replace("{", " ").replace("}", " ").replace("_", " ")
    return _clean_for_speech(re.sub(r"\s+", " ", raw).strip())


def _synth_step_wav(scene_id: str, step_idx: int) -> bytes | None:
    """Synthesize (or fetch cached) 16-bit PCM WAV bytes for a single animation step."""
    key = (scene_id, step_idx)
    if key in _AUDIO_CACHE:
        return _AUDIO_CACHE[key]
    result = synthesize_speech(spoken, speed_en=1.04)
    if result is None:
        print(f"[Animator] synthesize_speech returned None for step {step_idx}", file=sys.stderr, flush=True)
        return None

    scene = _SCENES.get(scene_id)
    if not scene:
        return None
    steps = scene.get("steps", [])
    if step_idx < 0 or step_idx >= len(steps):
        return None

    spoken = _spoken_from_step(steps[step_idx])
    if not spoken or not re.search(r"[A-Za-z0-9\u0900-\u097F]", spoken):
        return None

    with _TTS_LOCK:
        if key in _AUDIO_CACHE:
            return _AUDIO_CACHE[key]
        result = synthesize_speech(spoken, speed_en=1.04)
        if result is None:
            return None
        samples, sr = result
        global _STAGE_SPEAKING_UNTIL
        duration_sec = len(samples) / float(sr)
        _STAGE_SPEAKING_UNTIL = max(_STAGE_SPEAKING_UNTIL, time.monotonic() + duration_sec + 0.5)
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        wav_bytes = buf.getvalue()
        _AUDIO_CACHE[key] = wav_bytes
        return wav_bytes


def _prewarm_scene_audio(scene_id: str, total_steps: int) -> None:
    for idx in range(total_steps):
        if scene_id not in _SCENES:
            break
        try:
            _synth_step_wav(scene_id, idx)
        except Exception:
            break


class _StageHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]

        if path == "/" and _SCENE_ORDER:
            latest = _SCENE_ORDER[-1]
            self.send_response(302)
            self.send_header("Location", f"/scene/{latest}")
            self.end_headers()
            return

        if path.startswith("/scene/"):
            scene_id = path[len("/scene/") :].strip("/")
            body = _SCENE_HTML.get(scene_id)
            if not body:
                self.send_error(404, "Scene not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/status":
            payload = json.dumps({"speaking": time.monotonic() < _STAGE_SPEAKING_UNTIL}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if path.startswith("/audio/"):
            m = re.match(r"^/audio/([^/]+)/(\d+)\.wav$", path)
            if not m:
                self.send_error(404, "Invalid audio path")
                return
            scene_id, step_idx = m.group(1), int(m.group(2))
            wav_bytes = _synth_step_wav(scene_id, step_idx)
            if not wav_bytes:
                self.send_error(503, "TTS unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(wav_bytes)
            return
        if path.startswith("/holo/"):
            holo_id = path[len("/holo/") :].strip("/")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", holo_id):
                self.send_error(400, "Invalid hologram ID")
                return
            manifest_path = HOLO_DIR / holo_id / "manifest.json"
            if not manifest_path.is_file():
                self.send_error(404, "Hologram not found")
                return
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            safe_manifest = json.dumps(manifest).replace("</", "<\\/")
            page_bytes = (
                HOLO_HTML_TEMPLATE
                .replace("__TITLE__", html.escape(str(manifest.get("title") or "3D Hologram")))
                .replace("__MANIFEST_JSON__", safe_manifest)
                .replace("__HOLO_ID__", holo_id)
                .encode("utf-8")
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page_bytes)
            return

        if path.startswith("/holo-asset/"):
            parts = path[len("/holo-asset/") :].strip("/").split("/")
            if len(parts) != 2:
                self.send_error(400, "Invalid asset path")
                return
            holo_id, filename = parts
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", holo_id) or not re.fullmatch(r"[a-zA-Z0-9._-]+", filename):
                self.send_error(400, "Invalid asset identifier")
                return
            asset_path = (HOLO_DIR / holo_id / filename).resolve()
            if HOLO_DIR.resolve() not in asset_path.parents or not asset_path.is_file():
                self.send_error(404, "Asset not found")
                return
            data = asset_path.read_bytes()
            ctype = _HOLO_MIME.get(asset_path.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Not found")


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def _ensure_stage_server() -> None:
    global _STAGE_SERVER
    with _SERVER_LOCK:
        if _STAGE_SERVER is not None:
            return
        _STAGE_SERVER = _ReusableHTTPServer(("127.0.0.1", STAGE_PORT), _StageHandler)
        t = threading.Thread(target=_STAGE_SERVER.serve_forever, daemon=True)
        t.start()


def _open_stage_window(target: str | Path) -> str:
    """Open URL or HTML file in an isolated Chromium app window with autoplay unlocked."""
    uri = target if isinstance(target, str) and target.startswith(("http://", "https://")) else Path(target).resolve().as_uri()
    browser = shutil.which("chrome") or shutil.which("msedge")
    if not browser:
        for candidate in _BROWSER_PATHS:
            if Path(candidate).exists():
                browser = candidate
                break

    if browser:
        try:
            STAGE_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(
                [
                    browser,
                    f"--app={uri}",
                    f"--user-data-dir={STAGE_PROFILE_DIR}",
                    "--autoplay-policy=no-user-gesture-required",
                    "--window-size=1140,780",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"Opened synced animation window via {Path(browser).name}"
        except Exception:
            pass

    os.startfile(uri)
    return "Opened animation in default browser"


SCENE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>JARVIS Visual Tutor — __TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
<style>
  :root {
    --bg: #070b14; --panel: #0f172a; --border: #1e293b;
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24;
    --rose: #fb7185; --violet: #a78bfa; --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at top, #0f1c34 0%, var(--bg) 65%);
    color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(15, 23, 42, 0.85);
  }
  header h1 { font-size: 18px; color: var(--cyan); letter-spacing: 0.4px; }
  header .sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
  .header-right { display: flex; align-items: center; gap: 10px; }
  .badge {
    font-size: 12px; padding: 5px 12px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.4);
    color: var(--cyan); font-weight: 600;
  }
  .voice-badge {
    font-size: 12px; padding: 5px 12px; border-radius: 999px;
    background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.4);
    color: var(--emerald); font-weight: 600; display: flex; align-items: center; gap: 6px;
  }
  .voice-badge.idle {
    background: rgba(148, 163, 184, 0.12); border-color: #334155; color: var(--muted);
  }
  .pulse-dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--emerald);
    animation: pulse 1s infinite ease-in-out;
  }
  .voice-badge.idle .pulse-dot { background: var(--muted); animation: none; }
  @keyframes pulse { 0%,100% { transform: scale(0.8); opacity: 0.5; } 50% { transform: scale(1.3); opacity: 1; } }
  main { flex: 1; display: flex; flex-direction: column; padding: 14px 22px; gap: 12px; min-height: 0; }
  #stage-wrap {
    flex: 1; background: rgba(10, 15, 28, 0.9); border: 1px solid var(--border);
    border-radius: 14px; position: relative; overflow: hidden; min-height: 0;
  }
  svg { width: 100%; height: 100%; display: block; }
  #equation-bar {
    min-height: 48px; padding: 10px 16px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.9); border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
    font-size: 17px; color: #f8fafc; overflow-x: auto;
  }
  #equation-bar .katex-display { margin: 0 !important; }
  #narration-box {
    background: var(--panel); border: 1px solid var(--border);
    border-left: 4px solid var(--cyan); border-radius: 10px;
    padding: 12px 18px 14px; position: relative; overflow: hidden;
  }
  #step-heading { font-size: 15px; font-weight: 700; color: var(--cyan); margin-bottom: 4px; }
  #step-caption { font-size: 14px; line-height: 1.5; color: var(--text); }
  #progress-track {
    position: absolute; left: 0; right: 0; bottom: 0; height: 3px; background: #1e293b;
  }
  #voice-progress {
    height: 100%; width: 0%; background: linear-gradient(90deg, var(--cyan), var(--emerald));
    transition: width 0.12s linear;
  }
  footer {
    padding: 10px 24px 14px; display: flex; align-items: center;
    justify-content: space-between; gap: 12px;
  }
  .controls { display: flex; gap: 8px; align-items: center; }
  button {
    background: #1e293b; color: var(--text); border: 1px solid #334155;
    padding: 7px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  button:hover { border-color: var(--cyan); color: var(--cyan); }
  button.primary { background: rgba(56, 189, 248, 0.2); border-color: var(--cyan); color: var(--cyan); }
  .dots { display: flex; gap: 6px; align-items: center; }
  .dot {
    width: 10px; height: 10px; border-radius: 50%; background: #334155; cursor: pointer;
    transition: transform 0.2s, background 0.2s;
  }
  .dot.active { background: var(--cyan); transform: scale(1.25); }
  .hint { font-size: 12px; color: var(--muted); }
  #unlock-banner {
    display: none; position: fixed; top: 72px; right: 28px; z-index: 20;
    background: rgba(251, 191, 36, 0.16); border: 1px solid var(--amber);
    color: var(--amber); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title"></h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="header-right">
    <div class="voice-badge idle" id="voice-badge"><span class="pulse-dot"></span><span id="voice-status">Sync Ready</span></div>
    <div class="badge" id="step-counter">Step 1 / 1</div>
  </div>
</header>
<div id="unlock-banner">Click to enable JARVIS voice</div>
<main>
  <div id="stage-wrap">
    <svg id="stage" viewBox="0 0 1000 500" preserveAspectRatio="xMidYMid meet">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
        </marker>
        <marker id="arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
        </marker>
        <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="5" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      <g id="edges-layer"></g>
      <g id="packets-layer"></g>
      <g id="nodes-layer"></g>
    </svg>
  </div>
  <div id="equation-bar" style="display:none;"></div>
  <div id="narration-box">
    <div id="step-heading"></div>
    <div id="step-caption"></div>
    <div id="progress-track"><div id="voice-progress"></div></div>
  </div>
</main>
<footer>
  <div class="controls">
    <button id="prev-btn">Prev</button>
    <button id="play-btn" class="primary">Pause</button>
    <button id="next-btn">Next</button>
    <button id="replay-btn">Replay</button>
    <button id="mute-btn">Voice: ON</button>
    <button id="speed-btn">1.0x</button>
  </div>
  <div class="dots" id="dots"></div>
  <div class="hint">Space: Play/Pause | Left/Right: Step | M: Mute</div>
</footer>
<script>
const SCENE = __SCENE_JSON__;
const SCENE_ID = "__SCENE_ID__";
const PALETTE = {
  cyan: "#38bdf8", blue: "#60a5fa", green: "#34d399", emerald: "#34d399",
  amber: "#fbbf24", yellow: "#fbbf24", orange: "#fb923c",
  red: "#fb7185", rose: "#fb7185", purple: "#a78bfa", violet: "#a78bfa", slate: "#94a3b8"
};
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};

document.getElementById("title").textContent = SCENE.title || "Concept Walkthrough";
document.getElementById("subtitle").textContent = SCENE.subtitle || "Interactive Visual Explainer";
const steps = Array.isArray(SCENE.steps) && SCENE.steps.length ? SCENE.steps : [{ heading: "Overview", caption: "No steps provided.", nodes: [], edges: [] }];

let idx = 0;
let playing = true;
let muted = false;
let timer = null;
let renderToken = 0;
const speeds = [0.9, 1.0, 1.2];
let speedIdx = 1;

const player = new Audio();
const voiceBadge = document.getElementById("voice-badge");
const voiceStatus = document.getElementById("voice-status");
const progressBar = document.getElementById("voice-progress");
const unlockBanner = document.getElementById("unlock-banner");

const dotsEl = document.getElementById("dots");
steps.forEach((_, i) => {
  const d = document.createElement("div");
  d.className = "dot";
  d.onclick = () => { playing = true; syncPlayBtn(); renderStep(i); };
  dotsEl.appendChild(d);
});

function setVoiceBadge(text, active) {
  voiceStatus.textContent = text;
  voiceBadge.classList.toggle("idle", !active);
}

function syncPlayBtn() {
  document.getElementById("play-btn").textContent = playing ? "Pause" : "Play";
}

function stopAudio() {
  clearTimeout(timer);
  player.pause();
  player.onended = null;
  player.onerror = null;
  player.ontimeupdate = null;
  if (window.speechSynthesis) window.speechSynthesis.cancel();
  progressBar.style.width = "0%";
}

function mapCoord(val, minOut, span, fallback, maxInput) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  const denom = maxInput > 100 ? maxInput : 100;
  const norm = Math.max(0, Math.min(1, n / denom));
  return minOut + norm * span;
}

function stripMathDelimiters(raw) {
  let s = (raw || "").trim();
  const pairs = [["$$", "$$"], ["$", "$"], ["\\[", "\\]"], ["\\(", "\\)"]];
  for (const [l, r] of pairs) {
    if (s.startsWith(l) && s.endsWith(r) && s.length > l.length + r.length) {
      return s.slice(l.length, s.length - r.length).trim();
    }
  }
  return s;
}

function scheduleAutoAdvance(step, token, delayMs) {
  clearTimeout(timer);
  if (!playing || idx >= steps.length - 1) return;
  timer = setTimeout(() => {
    if (playing && token === renderToken) renderStep(idx + 1);
  }, delayMs);
}

function speakStep(step, stepIdx, token) {
  stopAudio();
  unlockBanner.style.display = "none";

  if (muted) {
    setVoiceBadge("Muted", false);
    scheduleAutoAdvance(step, token, Math.max(2500, Number(step.duration_ms || 5500)));
    return;
  }

  if (!playing) {
    setVoiceBadge("Paused", false);
    return;
  }

  setVoiceBadge("Synthesizing...", true);
  player.src = `/audio/${encodeURIComponent(SCENE_ID)}/${stepIdx}.wav`;
  player.playbackRate = speeds[speedIdx];

  player.onplay = () => {
    if (token !== renderToken) return;
    setVoiceBadge("JARVIS Speaking", true);
  };

  player.ontimeupdate = () => {
    if (token !== renderToken || !player.duration) return;
    const pct = Math.min(100, (player.currentTime / player.duration) * 100);
    progressBar.style.width = pct.toFixed(1) + "%";
  };

  player.onended = () => {
    if (token !== renderToken) return;
    progressBar.style.width = "100%";
    if (idx < steps.length - 1) {
      setVoiceBadge("Next step...", false);
      scheduleAutoAdvance(step, token, 650);
    } else {
      setVoiceBadge("Walkthrough Complete", false);
      playing = false;
      syncPlayBtn();
    }
  };

  player.onerror = () => {
    if (token !== renderToken) return;
    if (window.speechSynthesis && (step.narration || step.caption)) {
      const u = new SpeechSynthesisUtterance(step.narration || `${step.heading}. ${step.caption}`);
      u.rate = speeds[speedIdx];
      u.onstart = () => setVoiceBadge("Browser Voice", true);
      u.onend = () => {
        if (token !== renderToken) return;
        progressBar.style.width = "100%";
        if (idx < steps.length - 1) scheduleAutoAdvance(step, token, 650);
        else { setVoiceBadge("Walkthrough Complete", false); playing = false; syncPlayBtn(); }
      };
      window.speechSynthesis.speak(u);
    } else {
      setVoiceBadge("Timer Mode", false);
      scheduleAutoAdvance(step, token, Math.max(3000, Number(step.duration_ms || 5500)));
    }
  };

  const p = player.play();
  if (p && typeof p.catch === "function") {
    p.catch(() => {
      if (token !== renderToken) return;
      setVoiceBadge("Click to Play Voice", false);
      unlockBanner.style.display = "block";
    });
  }
}

function renderStep(i) {
  renderToken += 1;
  const myToken = renderToken;
  stopAudio();

  idx = (i + steps.length) % steps.length;
  const step = steps[idx];

  document.getElementById("step-counter").textContent = `Step ${idx + 1} / ${steps.length}`;
  document.getElementById("step-heading").textContent = step.heading || `Step ${idx + 1}`;
  document.getElementById("step-caption").textContent = step.caption || "";
  [...dotsEl.children].forEach((d, k) => d.classList.toggle("active", k === idx));

  const eqBar = document.getElementById("equation-bar");
  const cleanEq = stripMathDelimiters(step.latex || "");
  if (cleanEq) {
    eqBar.style.display = "flex";
    if (window.katex) {
      katex.render(cleanEq, eqBar, { displayMode: true, throwOnError: false });
    } else {
      eqBar.textContent = cleanEq;
    }
  } else {
    eqBar.style.display = "none";
  }

  const edgesLayer = document.getElementById("edges-layer");
  const packetsLayer = document.getElementById("packets-layer");
  const nodesLayer = document.getElementById("nodes-layer");
  edgesLayer.innerHTML = ""; packetsLayer.innerHTML = ""; nodesLayer.innerHTML = "";

  const nodes = step.nodes || [];
  const edges = step.edges || [];
  const highlights = new Set(step.highlights || []);
  const posMap = {};

  const maxX = Math.max(100, ...nodes.map((n) => Number(n.x) || 0));
  const maxY = Math.max(100, ...nodes.map((n) => Number(n.y) || 0));

  nodes.forEach((node, nIdx) => {
    const autoX = nodes.length > 1 ? 140 + (nIdx / (nodes.length - 1)) * 720 : 500;
    const x = mapCoord(node.x, 120, 760, autoX, maxX);
    const y = mapCoord(node.y, 90, 320, 250, maxY);
    posMap[node.id] = { x, y, node };
  });

  edges.forEach((edge, eIdx) => {
    const a = posMap[edge.from], b = posMap[edge.to];
    if (!a || !b) return;
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const pad = 54;
    const x1 = a.x + (dx / dist) * Math.min(pad, dist * 0.3);
    const y1 = a.y + (dy / dist) * Math.min(pad, dist * 0.3);
    const x2 = b.x - (dx / dist) * Math.min(pad, dist * 0.3);
    const y2 = b.y - (dy / dist) * Math.min(pad, dist * 0.3);

    const active = Boolean(edge.packet || highlights.has(edge.from) || highlights.has(edge.to));
    const line = el("line", {
      x1, y1, x2, y2,
      stroke: active ? "#38bdf8" : "#64748b",
      "stroke-width": active ? 3 : 2,
      "marker-end": active ? "url(#arrow-active)" : "url(#arrow)",
      opacity: 0
    });
    edgesLayer.appendChild(line);

    if (edge.label) {
      const lbl = el("text", {
        x: (x1 + x2) / 2, y: (y1 + y2) / 2 - 10,
        "text-anchor": "middle", fill: "#cbd5e1", "font-size": 12, "font-weight": 600, opacity: 0
      });
      lbl.textContent = edge.label;
      edgesLayer.appendChild(lbl);
      if (window.gsap) gsap.to(lbl, { opacity: 1, duration: 0.45, delay: 0.25 + eIdx * 0.08 });
      else lbl.setAttribute("opacity", 1);
    }

    if (window.gsap) gsap.to(line, { opacity: 0.95, duration: 0.45, delay: 0.2 + eIdx * 0.08 });
    else line.setAttribute("opacity", 0.95);

    if (edge.packet !== false && active) {
      const pkt = el("circle", { cx: x1, cy: y1, r: 5.5, fill: "#fbbf24", filter: "url(#glow)" });
      packetsLayer.appendChild(pkt);
      if (window.gsap) {
        gsap.to(pkt, {
          attr: { cx: x2, cy: y2 }, duration: 1.5, delay: 0.35 + eIdx * 0.12,
          repeat: -1, ease: "power1.inOut"
        });
      }
    }
  });

  nodes.forEach((node, nIdx) => {
    const { x, y } = posMap[node.id];
    const color = PALETTE[(node.color || "cyan").toLowerCase()] || node.color || "#38bdf8";
    const isHi = highlights.has(node.id);
    const g = el("g", { transform: `translate(${x}, ${y})`, opacity: 0 });
    const shape = (node.shape || "rect").toLowerCase();
    const hasSub = Boolean(node.sublabel && node.sublabel.trim());

    if (shape === "circle") {
      g.appendChild(el("circle", {
        r: hasSub ? 54 : 44, fill: "#0f172a", stroke: color,
        "stroke-width": isHi ? 3.5 : 2, filter: isHi ? "url(#glow)" : ""
      }));
    } else {
      const w = Math.max(145, Math.min(240, (node.label || "").length * 9 + 38));
      const h = hasSub ? 66 : 46;
      g.appendChild(el("rect", {
        x: -w / 2, y: -h / 2, width: w, height: h,
        rx: shape === "pill" ? h / 2 : 10,
        fill: "#0f172a", stroke: color,
        "stroke-width": isHi ? 3.5 : 2, filter: isHi ? "url(#glow)" : ""
      }));
    }

    const txt = el("text", {
      x: 0, y: hasSub ? -8 : 5, "text-anchor": "middle",
      fill: "#f8fafc", "font-size": 14, "font-weight": 700
    });
    txt.textContent = node.label || node.id;
    g.appendChild(txt);

    if (hasSub) {
      const rawSub = node.sublabel.trim();
      const looksLikeMath = /[$\\\\^_]/.test(rawSub);
      if (looksLikeMath && window.katex) {
        const fo = el("foreignObject", { x: -90, y: 2, width: 180, height: 28 });
        const div = document.createElement("div");
        div.setAttribute("xmlns", "http://www.w3.org/1999/xhtml");
        div.style.cssText =
          "width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:#94a3b8;font-size:12px;";
        katex.render(stripMathDelimiters(rawSub), div, { displayMode: false, throwOnError: false });
        fo.appendChild(div);
        g.appendChild(fo);
      } else {
        const sub = el("text", {
          x: 0, y: 18, "text-anchor": "middle", fill: "#94a3b8", "font-size": 11
        });
        sub.textContent = rawSub;
        g.appendChild(sub);
      }
    }

    nodesLayer.appendChild(g);
    if (window.gsap) {
      gsap.fromTo(g, { opacity: 0, scale: 0.85, transformOrigin: "center" },
        { opacity: 1, scale: isHi ? 1.06 : 1, duration: 0.45, delay: nIdx * 0.07, ease: "back.out(1.4)" });
    } else {
      g.setAttribute("opacity", 1);
    }
  });

  if (window.gsap) gsap.globalTimeline.paused(!playing);
  speakStep(step, idx, myToken);
}

unlockBanner.onclick = () => {
  unlockBanner.style.display = "none";
  player.play().catch(() => {});
};

document.getElementById("prev-btn").onclick = () => { playing = true; syncPlayBtn(); renderStep(idx - 1); };
document.getElementById("next-btn").onclick = () => { playing = true; syncPlayBtn(); renderStep(idx + 1); };
document.getElementById("replay-btn").onclick = () => { playing = true; syncPlayBtn(); renderStep(0); };

document.getElementById("play-btn").onclick = () => {
  playing = !playing;
  syncPlayBtn();
  if (window.gsap) gsap.globalTimeline.paused(!playing);
  if (playing) {
    if (player.src && !player.ended && player.currentTime > 0 && !muted) {
      player.play().catch(() => renderStep(idx));
      setVoiceBadge("JARVIS Speaking", true);
    } else {
      renderStep(idx === steps.length - 1 && player.ended ? 0 : idx);
    }
  } else {
    clearTimeout(timer);
    player.pause();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    setVoiceBadge("Paused", false);
  }
};

document.getElementById("mute-btn").onclick = () => {
  muted = !muted;
  document.getElementById("mute-btn").textContent = muted ? "Voice: OFF" : "Voice: ON";
  renderStep(idx);
};

document.getElementById("speed-btn").onclick = () => {
  speedIdx = (speedIdx + 1) % speeds.length;
  const spd = speeds[speedIdx];
  document.getElementById("speed-btn").textContent = spd.toFixed(1) + "x";
  player.playbackRate = spd;
};

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); document.getElementById("play-btn").click(); }
  if (e.code === "ArrowRight") document.getElementById("next-btn").click();
  if (e.code === "ArrowLeft") document.getElementById("prev-btn").click();
  if (e.key === "m" || e.key === "M") document.getElementById("mute-btn").click();
});

renderStep(0);
</script>
</body>
</html>
"""


def _build_fallback_pipeline(steps: list[dict], active_idx: int) -> tuple[list[dict], list[dict], list[str]]:
    """Auto-generate a connected progressive diagram when the LLM leaves nodes empty."""
    total = len(steps)
    nodes: list[dict] = []
    edges: list[dict] = []

    for k, st in enumerate(steps):
        if total <= 4:
            x = 50.0 if total == 1 else 14.0 + (k / (total - 1)) * 72.0
            y = 50.0
        else:
            cols = (total + 1) // 2
            row = 0 if k < cols else 1
            col = k if row == 0 else k - cols
            row_count = cols if row == 0 else total - cols
            x = 50.0 if row_count == 1 else 16.0 + (col / (row_count - 1)) * 68.0
            y = 28.0 if row == 0 else 72.0

        color = "cyan" if k == active_idx else ("emerald" if k < active_idx else "slate")
        status = "Active" if k == active_idx else ("Done" if k < active_idx else f"Step {k + 1}")
        nodes.append({
            "id": f"stage_{k}",
            "label": (st["heading"][:24] + "…") if len(st["heading"]) > 25 else st["heading"],
            "sublabel": status,
            "x": x,
            "y": y,
            "color": color,
            "shape": "rect",
        })
        if k > 0:
            edges.append({
                "from": f"stage_{k - 1}",
                "to": f"stage_{k}",
                "label": "",
                "packet": k <= active_idx,
            })

    return nodes, edges, [f"stage_{active_idx}"]


def _normalize_steps(raw_steps: list[StepSpec | dict] | str) -> list[dict]:
    """Normalize step schemas and guarantee every step has renderable nodes and edges."""
    if isinstance(raw_steps, str):
        try:
            raw_steps = json.loads(raw_steps)
        except Exception:
            return []
    if not isinstance(raw_steps, list):
        return []

    normalized: list[dict] = []
    for idx, item in enumerate(raw_steps):
        step = item.model_dump() if hasattr(item, "model_dump") else item
        if not isinstance(step, dict):
            continue

        raw_nodes = step.get("nodes") or []
        nodes = []
        for n_idx, n_item in enumerate(raw_nodes):
            n = n_item.model_dump() if hasattr(n_item, "model_dump") else n_item
            if not isinstance(n, dict):
                continue
            nodes.append({
                "id": str(n.get("id") or f"n{n_idx}"),
                "label": str(n.get("label") or n.get("name") or n.get("id") or f"Node {n_idx + 1}"),
                "sublabel": str(n.get("sublabel") or n.get("detail") or ""),
                "x": n.get("x"),
                "y": n.get("y"),
                "color": str(n.get("color") or "cyan"),
                "shape": str(n.get("shape") or "rect"),
            })

        raw_edges = step.get("edges") or []
        edges = []
        for e_item in raw_edges:
            e = e_item.model_dump() if hasattr(e_item, "model_dump") else e_item
            if not isinstance(e, dict):
                continue
            src = e.get("from") or e.get("source")
            dst = e.get("to") or e.get("target")
            if src and dst:
                edges.append({
                    "from": str(src),
                    "to": str(dst),
                    "label": str(e.get("label") or ""),
                    "packet": bool(e.get("packet", True)),
                })

        normalized.append({
            "heading": str(step.get("heading") or step.get("title") or f"Step {idx + 1}"),
            "caption": str(step.get("caption") or step.get("description") or step.get("text") or ""),
            "narration": str(step.get("narration") or step.get("voice") or step.get("speech") or ""),
            "latex": _clean_latex(str(step.get("latex") or step.get("formula") or step.get("equation") or "")),
            "nodes": nodes,
            "edges": edges,
            "highlights": [str(h) for h in (step.get("highlights") or [])],
            "duration_ms": int(step.get("duration_ms") or 5500),
        })

    # If any step omitted nodes, inherit prior custom nodes or synthesize a progressive pipeline
    last_custom_nodes: list[dict] = []
    last_custom_edges: list[dict] = []
    for idx, st in enumerate(normalized):
        if st["nodes"]:
            last_custom_nodes = st["nodes"]
            last_custom_edges = st["edges"]
        elif last_custom_nodes:
            st["nodes"] = last_custom_nodes
            st["edges"] = last_custom_edges
        else:
            st["nodes"], st["edges"], st["highlights"] = _build_fallback_pipeline(normalized, idx)

    return normalized


def _build_and_launch_scene(
    title: str,
    steps: list[StepSpec | dict] | str,
    subtitle: str = "",
) -> str:
    """Core scene compiler callable directly in Python or via the MCP tool wrapper."""
    clean_steps = _normalize_steps(steps)
    if not clean_steps:
        return "FAILED: 'steps' must be a non-empty list of step objects."

    scene_id = _slug(title)
    scene = {
        "title": title.strip() or "Concept Animation",
        "subtitle": subtitle.strip() or "Voice-Synced Interactive Walkthrough",
        "steps": clean_steps,
    }

    safe_json = json.dumps(scene).replace("</", "<\\/")
    page_html = (
        SCENE_HTML_TEMPLATE
        .replace("__TITLE__", html.escape(scene["title"]))
        .replace("__SCENE_JSON__", safe_json)
        .replace("__SCENE_ID__", scene_id)
    )

    out_path = ANIM_DIR / f"{scene_id}.html"
    out_path.write_text(page_html, encoding="utf-8")

    _SCENES[scene_id] = scene
    _SCENE_HTML[scene_id] = page_html.encode("utf-8")
    _SCENE_ORDER.append(scene_id)
    while len(_SCENE_ORDER) > 5:
        old_id = _SCENE_ORDER.pop(0)
        _SCENES.pop(old_id, None)
        _SCENE_HTML.pop(old_id, None)
        for k in [k for k in _AUDIO_CACHE if k[0] == old_id]:
            _AUDIO_CACHE.pop(k, None)

    _ensure_stage_server()
    threading.Thread(
        target=_prewarm_scene_audio,
        args=(scene_id, len(clean_steps)),
        daemon=True,
    ).start()

    stage_url = f"http://127.0.0.1:{STAGE_PORT}/scene/{scene_id}"
    launch_msg = _open_stage_window(stage_url)

    step_summary = " | ".join(
        f"Step {i + 1}: {s['heading']}" for i, s in enumerate(clean_steps[:8])
    )
    return (
        f"SUCCESS: {launch_msg} ({stage_url}). "
        f"Loaded {len(clean_steps)} voice-synced steps ({step_summary}). "
        f"IMPORTANT: Synchronized voice narration is now playing directly inside the animation window. "
        f"Reply with ONLY a brief 1-sentence confirmation."
    )


@mcp.tool()
def animate_concept_scene(
    title: str,
    steps: list[StepSpec],
    subtitle: str = "",
) -> str:
    """[TIER 0] Compile a structured storyboard with SVG diagram nodes, arrows, KaTeX math, and voice narration into a live animation window."""
    return _build_and_launch_scene(title=title, steps=steps, subtitle=subtitle)


@mcp.tool()
def animate_custom_visual(title: str, body_html: str, script_js: str) -> str:
    """[TIER 0] Render a custom HTML5 Canvas/SVG animation with GSAP and KaTeX loaded, and open it on screen."""
    out_path = ANIM_DIR / f"{_slug(title)}.html"
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8" />
<title>JARVIS Visual — {html.escape(title)}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
<style>
  body {{ margin:0; background:#070b14; color:#e2e8f0; font-family:'Segoe UI',system-ui,sans-serif; padding:18px; }}
  h2 {{ color:#38bdf8; margin:0 0 12px; }}
  canvas, svg {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; max-width:100%; }}
</style></head><body>
<h2>{html.escape(title)}</h2>
{body_html}
<script>
{script_js}
</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    launch_msg = _open_stage_window(out_path)
    return f"SUCCESS: {launch_msg}. Saved custom visual to {out_path}."


@mcp.tool()
def animate_manim(script_code: str, scene_class: str = "ConceptScene", quality: str = "l") -> str:
    """[TIER 1 - REQUIRES APPROVAL] Render a 3Blue1Brown-style Manim Python Scene to MP4 (quality: 'l'=480p fast, 'm'=720p) and play it on screen."""
    q = quality if quality in {"l", "m", "h"} else "l"
    script_path = ANIM_DIR / f"{_slug(scene_class)}.py"
    script_path.write_text(script_code, encoding="utf-8")
    media_dir = ANIM_DIR / "manim_media"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "manim", f"-q{q}", "--media_dir", str(media_dir), str(script_path), scene_class],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except subprocess.TimeoutExpired:
        return "FAILED: Manim render timed out after 90s. Simplify the scene or use animate_concept_scene."
    except Exception as exc:
        return f"FAILED: Could not invoke Manim ({exc}). Install with 'uv add manim' and ensure FFmpeg is installed."

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout)[-MAX_OUTPUT_CHARS:]
        return f"FAILED: Manim exited with code {proc.returncode}:\n{err}"

    videos = sorted(media_dir.rglob(f"{scene_class}.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not videos:
        return "FAILED: Manim finished but no MP4 output was found."

    os.startfile(str(videos[0]))
    return f"SUCCESS: Rendered and opened Manim animation: {videos[0]}"

@mcp.tool()
def show_hologram(asset_path: str, title: str = "3D Hologram") -> str:
    """[TIER 0] Open an existing .glb/.gltf 3D mesh file or hologram folder ID inside the interactive Three.js Hologram Stage."""
    candidate = Path(asset_path)
    if (HOLO_DIR / asset_path / "manifest.json").is_file():
        holo_id = asset_path
    elif candidate.is_file() and candidate.suffix.lower() in {".glb", ".gltf"}:
        holo_id = _slug(title or candidate.stem)
        dest_dir = HOLO_DIR / holo_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_glb = dest_dir / f"model{candidate.suffix.lower()}"
        shutil.copy2(candidate, dest_glb)
        manifest = {
            "kind": "glb",
            "title": title or candidate.stem,
            "subtitle": f"360° Mesh ({candidate.name}) — Press H for Hologram Shader",
            "glb": dest_glb.name,
        }
        (dest_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    else:
        return f"FAILED: Could not find a valid .glb/.gltf file or hologram ID at '{asset_path}'."

    _ensure_stage_server()
    holo_url = f"http://127.0.0.1:{STAGE_PORT}/holo/{holo_id}"
    launch_msg = _open_stage_window(holo_url)
    return f"SUCCESS: {launch_msg} ({holo_url})."


if __name__ == "__main__":
    _ensure_stage_server()
    mcp.run(transport="http", host="127.0.0.1", port=8012)


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8012)