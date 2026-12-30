from collections import deque
import os
from pathlib import Path
import re
import sys
import threading
import time

# Prevent OpenMP runtime conflicts on Windows when onnxruntime (Kokoro) and ctranslate2 (Whisper) both load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:
    pass


def _register_cuda_dlls() -> None:
    """Expose pip/uv-installed cuBLAS 12 and cuDNN 9 DLLs to CTranslate2 on Windows."""
    if sys.platform != "win32":
        return
    dll_dirs: list[Path] = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            mod = __import__(pkg, fromlist=["__path__"])
            for base in getattr(mod, "__path__", []):
                for sub in ("bin", "lib"):
                    candidate = Path(base) / sub
                    if candidate.is_dir():
                        dll_dirs.append(candidate)
        except Exception:
            pass

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for d in dll_dirs:
        d_str = str(d)
        try:
            os.add_dll_directory(d_str)
        except OSError:
            pass
        if d_str not in path_entries:
            path_entries.insert(0, d_str)
    os.environ["PATH"] = os.pathsep.join(path_entries)


# MUST run before importing ctranslate2 or faster_whisper on Windows
_register_cuda_dlls()

import ctranslate2
from faster_whisper import WhisperModel
import numpy as np
import sounddevice as sd

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

EN_INITIAL_PROMPT = (
    "JARVIS, open calculator, Chrome, VS Code, terminal, Python, GPU, "
    "hologram, 3D model, Pokemon, gradient descent, transformer."
)
HI_INITIAL_PROMPT = "जार्विस, नमस्ते, कृपया हिंदी में समझाओ।"

WHISPER_RATE = 16000
STT_MODEL_NAME = os.getenv("JARVIS_STT_MODEL", "large-v3-turbo").strip()
STT_DEVICE = os.getenv("JARVIS_STT_DEVICE", "cuda").strip().lower()
STT_COMPUTE = os.getenv("JARVIS_STT_COMPUTE", "float16").strip().lower()
STT_LANG_MODE = os.getenv("JARVIS_STT_LANG", "smart").strip().lower()  # "smart" | "en" | "hi"
STT_HI_THRESHOLD = float(os.getenv("JARVIS_STT_HI_THRESHOLD", "0.72"))

BLOCK_DURATION = 0.05  # 50 ms chunks (2400 @ 48 kHz -> 800 @ 16 kHz)
BASE_SILENCE_THRESHOLD = float(os.getenv("JARVIS_SILENCE_THRESHOLD", "0.004"))
SILENCE_SECONDS = float(os.getenv("JARVIS_SILENCE_SECONDS", "0.65"))
MAX_RECORD_SECONDS = 15.0
PRE_ROLL_BLOCKS = 10      # Keep 0.5 s of audio before speech triggers
MIN_SPEECH_BLOCKS = 6     # Ignore blips shorter than 0.3 s
AMBIENT_CALIB_BLOCKS = 6  # Calibrate noise floor over first 0.3 s

_whisper_model: WhisperModel | None = None
_whisper_lock = threading.Lock()


def _resolve_mic_config() -> tuple[int | None, int, int]:
    """Return (device_index, native_samplerate, channels) compatible with WASAPI and MME."""
    raw_dev = os.getenv("JARVIS_MIC_DEVICE", "").strip()
    device = int(raw_dev) if raw_dev.lstrip("-").isdigit() else None
    dev_info = sd.query_devices(device, "input")

    env_rate = os.getenv("JARVIS_MIC_RATE", "").strip()
    capture_rate = int(env_rate) if env_rate.isdigit() else int(dev_info["default_samplerate"])

    max_ch = max(1, int(dev_info.get("max_input_channels", 1)))
    env_ch = os.getenv("JARVIS_MIC_CHANNELS", "").strip()
    channels = min(max_ch, int(env_ch)) if env_ch.isdigit() else min(2, max_ch)
    return device, capture_rate, channels


def _to_16k_mono(block: np.ndarray, capture_rate: int) -> np.ndarray:
    """Convert stereo/mono capture block at native rate into 16 kHz float32 mono for Whisper."""
    mono = block.mean(axis=1) if block.ndim == 2 and block.shape[1] > 1 else block.reshape(-1)
    if capture_rate == WHISPER_RATE:
        return mono.astype(np.float32)
    if capture_rate % WHISPER_RATE == 0:
        step = capture_rate // WHISPER_RATE  # 48000 -> 16000 is exact 3:1 decimation
        usable = (len(mono) // step) * step
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        return mono[:usable].reshape(-1, step).mean(axis=1).astype(np.float32)
    n_out = max(1, int(round(len(mono) * WHISPER_RATE / capture_rate)))
    x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def load_whisper_model() -> WhisperModel:
    """Load Whisper on RTX 5060 CUDA (float16) with cache-first check and CPU int8 fallback."""
    if STT_DEVICE == "cuda" and ctranslate2.get_cuda_device_count() > 0:
        compute_candidates = list(dict.fromkeys([STT_COMPUTE, "float16", "float32"]))
        for compute in compute_candidates:
            try:
                print(f"[STT] Loading Whisper '{STT_MODEL_NAME}' (CUDA {compute})...", flush=True)
                try:
                    return WhisperModel(
                        STT_MODEL_NAME,
                        device="cuda",
                        compute_type=compute,
                        local_files_only=True,
                    )
                except Exception as cache_exc:
                    msg = str(cache_exc).lower()
                    if any(k in msg for k in ("local", "not found", "cannot find", "snapshot", "download", "no such file")):
                        print(f"[STT] Downloading Whisper '{STT_MODEL_NAME}'...", flush=True)
                        return WhisperModel(
                            STT_MODEL_NAME,
                            device="cuda",
                            compute_type=compute,
                            local_files_only=False,
                        )
                    raise
            except Exception as exc:
                print(f"[STT] CUDA {compute} failed ({exc}); trying fallback...", flush=True)

    threads = max(4, (os.cpu_count() or 8) // 2)
    fallback_model = "small" if STT_MODEL_NAME.startswith("large") else STT_MODEL_NAME
    print(f"[STT] Falling back to Whisper '{fallback_model}' (CPU int8, {threads} threads)...", flush=True)
    try:
        return WhisperModel(
            fallback_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(
            fallback_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            local_files_only=False,
        )


def _get_whisper() -> WhisperModel:
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    with _whisper_lock:
        if _whisper_model is None:
            _whisper_model = load_whisper_model()
        return _whisper_model


def _pick_bilingual_language(model: WhisperModel, audio_16k: np.ndarray, mode: str) -> str:
    """Resolve 'en' vs 'hi' cleanly without Indian English flipping to Devanagari."""
    m = (mode or "smart").strip().lower()
    if m in ("en", "hi"):
        return m

    duration_sec = len(audio_16k) / float(WHISPER_RATE)
    if duration_sec < 1.2:
        return "en"

    _top_lang, _top_prob, all_probs = model.detect_language(audio_16k)
    probs = {str(code).strip("<|>").lower(): float(prob) for code, prob in (all_probs or [])}
    p_en = probs.get("en", 0.0)
    p_hi = probs.get("hi", 0.0)

    if p_hi >= STT_HI_THRESHOLD and p_hi > (p_en * 1.4):
        return "hi"
    return "en"


def transcribe_clip(
    model: WhisperModel,
    audio_16k: np.ndarray,
    lang_mode: str = STT_LANG_MODE,
    initial_prompt: str | None = None,
) -> tuple[str, str]:
    """Transcribe a 16 kHz float32 clip on GPU and return (text, chosen_lang)."""
    chosen_lang = _pick_bilingual_language(model, audio_16k, lang_mode)

    # Keep prompt strictly script-pure so mixed Hindi/English hints never trigger Devanagari English
    if chosen_lang == "hi":
        prompt = HI_INITIAL_PROMPT
    elif initial_prompt and not _DEVANAGARI_RE.search(initial_prompt):
        prompt = initial_prompt
    else:
        prompt = EN_INITIAL_PROMPT

    segments, _info = model.transcribe(
        audio_16k,
        language=chosen_lang,
        task="transcribe",
        beam_size=1,
        best_of=1,
        temperature=0.0,
        without_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=False,
        no_speech_threshold=0.6,
        initial_prompt=prompt,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, chosen_lang


def listen_and_transcribe(
    stop_event: threading.Event | None = None,
    initial_prompt: str | None = None,
    language_mode: str | None = None,
) -> str:
    """Wait for speech with adaptive noise-floor calibration and transcribe English/Hindi on GPU."""
    model = _get_whisper()
    mic_device, capture_rate, mic_channels = _resolve_mic_config()

    try:
        sd.stop()
        time.sleep(0.05)
    except Exception:
        pass

    blocksize = int(capture_rate * BLOCK_DURATION)
    silence_blocks_limit = max(1, int(SILENCE_SECONDS / BLOCK_DURATION))
    max_blocks = int(MAX_RECORD_SECONDS / BLOCK_DURATION)

    pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_BLOCKS)
    frames: list[np.ndarray] = []
    ambient_samples: list[float] = []
    speaking = False
    speech_blocks = 0
    silent_blocks = 0
    threshold = BASE_SILENCE_THRESHOLD

    print("🎙 Listening...", flush=True)

    with sd.InputStream(
        device=mic_device,
        samplerate=capture_rate,
        channels=mic_channels,
        dtype="float32",
        blocksize=blocksize,
    ) as stream:
        while len(frames) < max_blocks:
            if stop_event and stop_event.is_set():
                return ""
            raw_chunk, _ = stream.read(blocksize)
            chunk_16k = _to_16k_mono(raw_chunk, capture_rate)
            if len(chunk_16k) == 0:
                continue

            rms = float(np.sqrt(np.mean(chunk_16k**2)))

            # Calibrate threshold against the first 0.3s of room ambient noise
            if not speaking and len(ambient_samples) < AMBIENT_CALIB_BLOCKS:
                ambient_samples.append(rms)
                if len(ambient_samples) == AMBIENT_CALIB_BLOCKS:
                    ambient_avg = float(np.mean(ambient_samples))
                    threshold = max(BASE_SILENCE_THRESHOLD, min(ambient_avg * 2.4, 0.025))
                pre_roll.append(chunk_16k)
                continue

            if rms > threshold:
                if not speaking:
                    speaking = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                speech_blocks += 1
                silent_blocks = 0
                frames.append(chunk_16k)
            elif speaking:
                frames.append(chunk_16k)
                silent_blocks += 1
                if silent_blocks >= silence_blocks_limit:
                    break
            else:
                pre_roll.append(chunk_16k)

    if not frames or speech_blocks < MIN_SPEECH_BLOCKS or (stop_event and stop_event.is_set()):
        return ""

    audio = np.concatenate(frames, axis=0).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.003:
        audio = (audio * (0.75 / peak)).astype(np.float32)

    t0 = time.perf_counter()
    active_mode = language_mode or os.getenv("JARVIS_STT_LANG", STT_LANG_MODE)
    text, chosen_lang = transcribe_clip(
        model,
        audio,
        lang_mode=active_mode,
        initial_prompt=initial_prompt,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if text:
        print(f"Heard [{chosen_lang} | {elapsed_ms:.0f}ms]: {text}", flush=True)
    return text