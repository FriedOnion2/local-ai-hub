import asyncio
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import edge_tts
import pyttsx3
from faster_whisper import WhisperModel

from .config import HF_CACHE_DIR, load_config
from .system_monitor import get_gpu_stats

_WHISPER_LOCK = threading.Lock()
_WHISPER_INSTANCE: WhisperModel | None = None
_WHISPER_KEY: tuple[str, str] | None = None
_TTS_LOCK = threading.Lock()


def _choose_whisper_device(pref: str) -> tuple[str, str]:
    if pref == "cpu":
        return "cpu", "int8"
    if pref == "cuda":
        return "cuda", "float16"
    # Auto: use CPU int8 on 20-core Ultra 7 unless plenty of VRAM (>4GB) is free
    gpu = get_gpu_stats()
    if gpu.get("available") and gpu.get("vram_free_mb", 0) > 4500:
        return "cuda", "float16"
    return "cpu", "int8"


def _get_whisper(model_size: str | None = None) -> tuple[WhisperModel, str]:
    global _WHISPER_INSTANCE, _WHISPER_KEY
    cfg = load_config()
    size = model_size or cfg.get("whisper_model", "small")
    device, compute = _choose_whisper_device(cfg.get("whisper_device", "auto"))
    key = (size, device)

    with _WHISPER_LOCK:
        if _WHISPER_INSTANCE is not None and _WHISPER_KEY == key:
            return _WHISPER_INSTANCE, device
        try:
            _WHISPER_INSTANCE = WhisperModel(
                size,
                device=device,
                compute_type=compute,
                download_root=str(HF_CACHE_DIR / "whisper"),
            )
            _WHISPER_KEY = key
            return _WHISPER_INSTANCE, device
        except Exception:
            # Graceful fallback to CPU int8 if CUDA libs unavailable
            _WHISPER_INSTANCE = WhisperModel(
                size,
                device="cpu",
                compute_type="int8",
                download_root=str(HF_CACHE_DIR / "whisper"),
            )
            _WHISPER_KEY = (size, "cpu")
            return _WHISPER_INSTANCE, "cpu"


def transcribe_audio_bytes(audio_bytes: bytes, suffix: str = ".webm", language: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model, device = _get_whisper()
        segments, info = model.transcribe(
            tmp_path,
            language=language or None,
            vad_filter=True,
            beam_size=5,
        )
        text = "".join(seg.text for seg in segments).strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": text,
            "language": info.language,
            "duration_s": round(info.duration, 2),
            "elapsed_ms": elapsed_ms,
            "device": device,
        }
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def _synthesize_local_sapi(text: str, rate_offset: int = 0) -> bytes:
    with _TTS_LOCK:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            out_path = tmp.name
        try:
            engine = pyttsx3.init()
            # Prefer a Chinese voice if text has CJK
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
            voices = engine.getProperty("voices") or []
            if has_cjk:
                for v in voices:
                    if any(k in (v.name + " " + v.id).lower() for k in ("zh", "huihui", "yaoyao", "kangkang", "chinese")):
                        engine.setProperty("voice", v.id)
                        break
            base_rate = engine.getProperty("rate") or 190
            engine.setProperty("rate", max(100, min(300, int(base_rate + rate_offset))))
            engine.save_to_file(text, out_path)
            engine.runAndWait()
            engine.stop()
            return Path(out_path).read_bytes()
        finally:
            try:
                os.remove(out_path)
            except Exception:
                pass


async def synthesize_speech(text: str, engine: str | None = None, voice: str | None = None) -> tuple[bytes, str]:
    cfg = load_config()
    chosen_engine = (engine or cfg.get("tts_engine", "local")).lower()
    text = text.strip()
    if not text:
        return b"", "audio/wav"

    if chosen_engine == "edge":
        v = voice or cfg.get("tts_voice_edge", "zh-CN-XiaoxiaoNeural")
        # Map OpenAI voice aliases gracefully
        alias_map = {
            "alloy": "zh-CN-XiaoxiaoNeural",
            "nova": "zh-CN-XiaoyiNeural",
            "echo": "zh-CN-YunxiNeural",
            "onyx": "zh-CN-YunjianNeural",
            "shimmer": "zh-CN-XiaoxiaoNeural",
            "fable": "en-US-AriaNeural",
        }
        v = alias_map.get(v.lower(), v)
        try:
            comm = edge_tts.Communicate(text, voice=v)
            chunks = []
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            if chunks:
                return b"".join(chunks), "audio/mpeg"
        except Exception:
            # Automatically fall back to 100% offline Windows SAPI if network fails
            pass

    wav_bytes = await asyncio.to_thread(_synthesize_local_sapi, text, int(cfg.get("tts_rate", 0)))
    return wav_bytes, "audio/wav"
