import asyncio
import os
from pathlib import Path
import queue
import re
import threading
import time

from dotenv import load_dotenv
import numpy as np
import sounddevice as sd

from src.utils.hud_state import set_hud_state, set_hud_voice_level

try:
    from kokoro_onnx import Kokoro
except ImportError:
    Kokoro = None

try:
    import edge_tts
    import miniaudio
except ImportError:
    edge_tts = None
    miniaudio = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

KOKORO_MODEL_PATH = os.getenv("JARVIS_KOKORO_MODEL", str(PROJECT_ROOT / "kokoro-v1.0.onnx"))
KOKORO_VOICES_PATH = os.getenv("JARVIS_KOKORO_VOICES", str(PROJECT_ROOT / "voices-v1.0.bin"))

KOKORO_VOICE_EN = os.getenv("JARVIS_VOICE_EN", "bm_george")
KOKORO_VOICE = KOKORO_VOICE_EN  # Backward-compatible alias
KOKORO_FALLBACK_HI = os.getenv("JARVIS_FALLBACK_VOICE_HI", "hm_omega")
EDGE_VOICE_HI = os.getenv("JARVIS_EDGE_VOICE_HI", "hi-IN-MadhurNeural")
EDGE_RATE_HI = os.getenv("JARVIS_EDGE_RATE_HI", "+6%")

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SPEAKABLE_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CODE_BLOCK_RE = re.compile(r"```[\s\(\S\)]*?```")

_kokoro_instance = None
_kokoro_lock = threading.Lock()


def is_hindi_text(text: str) -> bool:
    deva_count = len(_DEVANAGARI_RE.findall(text))
    if deva_count < 3:
        return False
    latin_count = len(re.findall(r"[A-Za-z]", text))
    return deva_count >= latin_count * 0.25


def _find_kokoro_files() -> tuple[Path, Path] | None:
    env_model = os.getenv("JARVIS_KOKORO_MODEL", "").strip()
    env_voices = os.getenv("JARVIS_KOKORO_VOICES", "").strip()
    if env_model and env_voices:
        m, v = Path(env_model), Path(env_voices)
        if m.exists() and v.exists():
            return m, v

    search_roots = [
        PROJECT_ROOT,
        Path.home() / "jarvis_workspace",
        Path.cwd(),
    ]
    found_model = None
    found_voices = None
    for root in search_roots:
        if not root.exists():
            continue
        if found_model is None:
            found_model = next(root.rglob("kokoro*.onnx"), None)
        if found_voices is None:
            found_voices = next(root.rglob("voices*.bin"), None)
        if found_model and found_voices:
            return found_model, found_voices
    return None


def _get_kokoro():
    global _kokoro_instance
    if _kokoro_instance is not None:
        return _kokoro_instance
    if Kokoro is None:
        print("[TTS] kokoro_onnx is not installed in this environment.", flush=True)
        return None

    with _kokoro_lock:
        if _kokoro_instance is not None:
            return _kokoro_instance
        found = _find_kokoro_files()
        if found is None:
            print("[TTS] Kokoro model files not found in .env, project, or jarvis_workspace.", flush=True)
            return None
        model_file, voices_file = found
        print(f"[TTS] Loading local Kokoro: {model_file}", flush=True)
        _kokoro_instance = Kokoro(str(model_file), str(voices_file))
        return _kokoro_instance


def _clean_for_speech(text: str) -> str:
    """Strip Markdown syntax while preserving English and Devanagari Hindi text."""
    cleaned = _CODE_BLOCK_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[`*_~#>]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _synth_edge_hindi(text: str) -> tuple[np.ndarray, int] | None:
    """Synthesize natural Hindi via Microsoft Edge Neural TTS and decode MP3 in memory."""
    if edge_tts is None or miniaudio is None:
        return None

    for _attempt in range(2):
        try:
            comm = edge_tts.Communicate(text=text, voice=EDGE_VOICE_HI, rate=EDGE_RATE_HI)
            mp3_buf = bytearray()
            for chunk in comm.stream_sync():
                if chunk.get("type") == "audio":
                    mp3_buf.extend(chunk["data"])
            if not mp3_buf:
                continue
            decoded = miniaudio.decode(
                bytes(mp3_buf),
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=24000,
            )
            samples = np.frombuffer(decoded.samples, dtype=np.float32).copy()
            if len(samples) > 0:
                return samples, int(decoded.sample_rate)
        except Exception:
            continue
    return None


def synthesize_speech(text: str, speed_en: float = 1.08) -> tuple[np.ndarray, int] | None:
    """Route English to Kokoro bm_george and Devanagari Hindi to hi-IN-MadhurNeural."""
    cleaned = _clean_for_speech(text)
    if not cleaned or not _SPEAKABLE_RE.search(cleaned):
        return None

    if is_hindi_text(cleaned):
        edge_result = _synth_edge_hindi(cleaned)
        if edge_result is not None:
            return edge_result

        kokoro = _get_kokoro()
        if kokoro is None:
            return None
        try:
            samples, sr = kokoro.create(
                cleaned, voice=KOKORO_FALLBACK_HI, speed=1.02, lang="hi"
            )
            return (samples, int(sr)) if samples is not None and len(samples) > 0 else None
        except ValueError:
            return None

    kokoro = _get_kokoro()
    if kokoro is None:
        return None
    try:
        samples, sr = kokoro.create(
            cleaned, voice=KOKORO_VOICE_EN, speed=speed_en, lang="en-gb"
        )
        return (samples, int(sr)) if samples is not None and len(samples) > 0 else None
    except ValueError:
        return None


def _play_blocking(samples: np.ndarray, sr: int) -> None:
    samples_f32 = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples_f32) == 0:
        return

    chunk_size = max(1, int(sr * 0.05))
    duration = len(samples_f32) / float(sr)

    sd.play(samples_f32, sr)
    start_time = time.monotonic()
    deadline = start_time + duration + 3.0
    stream = sd.get_stream()

    while stream is not None and stream.active and time.monotonic() < deadline:
        idx = int(max(0.0, time.monotonic() - start_time) * sr)
        chunk = samples_f32[idx : idx + chunk_size]
        if len(chunk) > 0:
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            set_hud_voice_level(rms, detail="KOKORO")
        time.sleep(0.05)

    if stream is not None and stream.active:
        sd.stop()


async def speak(text: str) -> None:
    """Speak a complete utterance asynchronously."""
    audio = await asyncio.to_thread(synthesize_speech, text, 1.08)
    if audio is None:
        return
    samples, sr = audio
    try:
        await asyncio.to_thread(_play_blocking, samples, sr)
    finally:
        set_hud_state("listening")


class StreamingSpeaker:
    """Buffers streamed LLM tokens and speaks sentences in parallel worker threads."""

    def __init__(self) -> None:
        self._buffer = ""
        self._first_chunk_sent = False
        self._stopped = False
        self._text_q: queue.Queue[str | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()
        self._synth_thread = threading.Thread(target=self._synth_worker, daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def _enqueue(self, raw_text: str) -> None:
        cleaned = _clean_for_speech(raw_text)
        if cleaned and _SPEAKABLE_RE.search(cleaned):
            self._text_q.put(cleaned)

    def feed(self, token: str) -> None:
        if not token or self._stopped:
            return
        self._buffer += token

        if not self._first_chunk_sent and len(self._buffer) >= 35:
            m = re.search(r"[,;:.!?\u0964\n]", self._buffer[20:])
            if m:
                cut = 20 + m.end()
                self._enqueue(self._buffer[:cut])
                self._buffer = self._buffer[cut:]
                self._first_chunk_sent = True
                return

        while True:
            m = re.search(r"[.!?\u0964\n]+(?:\s+|$)", self._buffer)
            if not m:
                break
            chunk = self._buffer[: m.end()]
            self._buffer = self._buffer[m.end() :]
            self._enqueue(chunk)
            self._first_chunk_sent = True

    def finish(self) -> None:
        if self._buffer.strip() and not self._stopped:
            self._enqueue(self._buffer)
            self._buffer = ""
        self._text_q.put(None)
        self._synth_thread.join(timeout=60.0)
        self._play_thread.join(timeout=120.0)

    def stop(self) -> None:
        self._stopped = True
        try:
            sd.stop()
        except Exception:
            pass
        set_hud_state("listening")

    def _synth_worker(self) -> None:
        try:
            while True:
                sentence = self._text_q.get()
                if sentence is None:
                    break
                if self._stopped:
                    continue
                try:
                    audio = synthesize_speech(sentence, speed_en=1.08)
                    if audio is not None:
                        self._audio_q.put(audio)
                except Exception as exc:
                    print(f"[TTS] Skipping chunk due to error: {exc}", flush=True)
        finally:
            self._audio_q.put(None)

    def _play_worker(self) -> None:
        try:
            while True:
                item = self._audio_q.get()
                if item is None:
                    break
                if self._stopped:
                    continue
                samples, sr = item
                try:
                    _play_blocking(samples, sr)
                except Exception as exc:
                    print(f"[TTS] Playback error: {exc}", flush=True)
        finally:
            set_hud_state("listening")
