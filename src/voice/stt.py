from collections import deque
import os
import threading
import time

# Prevent OpenMP runtime conflicts on Windows when onnxruntime (Kokoro) and ctranslate2 (Whisper) both load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

STT_MODEL_NAME = os.getenv("JARVIS_STT_MODEL", "small")
SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1
BASE_SILENCE_THRESHOLD = 0.0035
SILENCE_SECONDS = 1.2
MAX_RECORD_SECONDS = 15.0
PRE_ROLL_BLOCKS = 5       # Keep 0.5s of audio before speech triggers
MIN_SPEECH_BLOCKS = 3     # Ignore blips shorter than 0.3s

_whisper_model: WhisperModel | None = None
_whisper_lock = threading.Lock()
_cached_device: int | None = None


def _get_whisper() -> WhisperModel:
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    with _whisper_lock:
        if _whisper_model is not None:
            return _whisper_model

        print(f"[STT] Loading Whisper '{STT_MODEL_NAME}' (CPU int8)...", flush=True)
        try:
            _whisper_model = WhisperModel(
                STT_MODEL_NAME,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                local_files_only=True,
            )
        except Exception:
            print(f"[STT] Downloading Whisper '{STT_MODEL_NAME}'...", flush=True)
            _whisper_model = WhisperModel(
                STT_MODEL_NAME,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                local_files_only=False,
            )
        return _whisper_model


def _resolve_input_device() -> int | None:
    """Find the active Realtek/primary microphone dynamically instead of hardcoding index 2."""
    global _cached_device
    if _cached_device is not None:
        return _cached_device

    env_idx = os.getenv("JARVIS_MIC_DEVICE", "").strip()
    if env_idx.isdigit():
        _cached_device = int(env_idx)
        return _cached_device

    devices = sd.query_devices()
    # Prefer Realtek Microphone Array when present
    for idx, dev in enumerate(devices):
        name = str(dev.get("name", "")).lower()
        if dev.get("max_input_channels", 0) > 0 and "realtek" in name and "mic" in name:
            _cached_device = idx
            return idx

    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    if default_in is not None and int(default_in) >= 0:
        _cached_device = int(default_in)
        return _cached_device

    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            _cached_device = idx
            return idx
    return None


def listen_and_transcribe(
    stop_event: threading.Event | None = None,
    initial_prompt: str | None = None,
) -> str:
    """Wait for speech with adaptive noise-floor calibration and transcribe English/Hindi on CPU."""
    model = _get_whisper()
    device_idx = _resolve_input_device()

    try:
        sd.stop()
        time.sleep(0.05)
    except Exception:
        pass

    block_size = int(SAMPLE_RATE * BLOCK_DURATION)
    silence_blocks_limit = int(SILENCE_SECONDS / BLOCK_DURATION)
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
        device=device_idx,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_size,
    ) as stream:
        while len(frames) < max_blocks:
            if stop_event and stop_event.is_set():
                return ""
            chunk, _ = stream.read(block_size)
            rms = float(np.sqrt(np.mean(chunk**2)))

            # Calibrate threshold against the first 0.3s of room ambient noise
            if not speaking and len(ambient_samples) < 3:
                ambient_samples.append(rms)
                if len(ambient_samples) == 3:
                    ambient_avg = float(np.mean(ambient_samples))
                    threshold = max(BASE_SILENCE_THRESHOLD, min(ambient_avg * 2.4, 0.025))
                pre_roll.append(chunk.copy())
                continue

            if rms > threshold:
                if not speaking:
                    speaking = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                speech_blocks += 1
                silent_blocks = 0
                frames.append(chunk.copy())
            elif speaking:
                frames.append(chunk.copy())
                silent_blocks += 1
                if silent_blocks >= silence_blocks_limit:
                    break
            else:
                pre_roll.append(chunk.copy())

    if not frames or speech_blocks < MIN_SPEECH_BLOCKS or (stop_event and stop_event.is_set()):
        return ""

    audio = np.concatenate(frames, axis=0).flatten()
    segments, _ = model.transcribe(
    audio,
    language=None,
    task="transcribe",
    beam_size=2,
    vad_filter=False,
    condition_on_previous_text=False,
    initial_prompt=initial_prompt,
)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    if text:
        print(f"Heard: {text}", flush=True)
    return text