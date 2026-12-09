"""Local text-to-speech fallback: Piper (ONNX on CPU, no PyTorch), used when every ElevenLabs key fails.

The voice model lives in ~/.jarvis/models/piper/ (see docs/ARCHITECTURE.md, "Speech output", for its source and
license). Settings come from the `local_tts` feature in config/features.json. Output is s16le mono PCM resampled to
the rate the speech player expects, so the same PcmPlayer plays either engine.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from math import gcd
from pathlib import Path
from typing import AsyncIterator, Callable

import numpy as np

MODELS = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis")) / "models" / "piper"
DEFAULT_VOICE = "en_GB-northern_english_male-medium"


class LocalTts:
    """Loads the Piper voice once (lazily, off the event loop) and streams PCM sentence by sentence."""

    def __init__(self, settings: Callable[[], dict] = lambda: {}, models: Path = MODELS,
                 log: logging.Logger | None = None):
        self.settings, self.models = settings, models
        self.log = log or logging.getLogger("jarvis")
        self._voice = None
        self._name = ""
        self._lock = threading.Lock()

    def model_path(self) -> Path:
        return self.models / f"{self.settings().get('voice', DEFAULT_VOICE)}.onnx"

    def available(self) -> bool:
        p = self.model_path()
        return p.is_file() and Path(str(p) + ".json").is_file()

    def _load(self):
        with self._lock:
            path = self.model_path()
            if self._voice is None or self._name != str(path):
                from piper_tts import PiperVoice
                t0 = time.monotonic()
                self._voice, self._name = PiperVoice.load(str(path)), str(path)
                self.log.info("local tts loaded %s in %.2fs", path.name, time.monotonic() - t0)
            return self._voice

    async def warm(self) -> None:
        if self.available():
            await asyncio.to_thread(self._load)

    async def synth(self, text: str, rate: int = 24000) -> AsyncIterator[bytes]:
        if not self.available():
            raise RuntimeError(f"No local voice model at {self.model_path()}")
        voice = await asyncio.to_thread(self._load)
        from piper_tts import SynthesisConfig
        s = self.settings()
        cfg = SynthesisConfig(length_scale=float(s.get("length_scale", 1.0)))
        it = iter(voice.synthesize(text, cfg))
        while (chunk := await asyncio.to_thread(next, it, None)) is not None:
            yield resample(chunk.audio_int16_array, chunk.sample_rate, rate)


def resample(pcm: np.ndarray, src: int, dst: int) -> bytes:
    """int16 mono samples at `src` Hz -> s16le bytes at `dst` Hz (polyphase filter)."""
    if src == dst or pcm.size == 0:
        return pcm.astype("<i2").tobytes()
    from scipy.signal import resample_poly
    g = gcd(src, dst)
    out = resample_poly(pcm.astype(np.float32), dst // g, src // g)
    return np.clip(out, -32768, 32767).astype("<i2").tobytes()


FALLBACK_ERRORS: tuple[type[BaseException], ...] = (OSError, asyncio.TimeoutError)


async def with_fallback(primary: Callable[[], AsyncIterator[bytes]], local: Callable[[], AsyncIterator[bytes]] | None,
                        *, log: logging.Logger, on_fallback: Callable[[str], None] = lambda reason: None,
                        on_done: Callable[[str, str], None] = lambda engine, reason: None,
                        skip_reason: str = "") -> AsyncIterator[bytes]:
    """Stream `primary()`; if it fails before its first chunk (every key out of quota, bad auth, network, timeout),
    stream `local()` instead. A failure after audio has started is raised: a sentence is never spoken twice.
    `skip_reason` (with `local`): go straight to the local voice, no primary attempt. `on_done(engine, reason)` names
    the engine that really produced the audio ("elevenlabs" | "piper") once it has finished or stopped."""
    import aiohttp
    from core.eleven import ElevenError
    started = False
    if skip_reason and local is not None:
        reason = skip_reason
    else:
        try:
            async for chunk in primary():
                started = True
                yield chunk
            return
        except (ElevenError, aiohttp.ClientError, *FALLBACK_ERRORS) as exc:
            if started or local is None:
                raise
            reason = type(exc).__name__ if not isinstance(exc, ElevenError) else str(exc)[:80]
        finally:
            if started:  # ElevenLabs produced (and billed) audio, even if it stopped early
                on_done("elevenlabs", "")
        log.warning("tts falling back to local voice: %s", reason)
        on_fallback(reason)
    started = False
    try:
        async for chunk in local():
            started = True
            yield chunk
    finally:
        if started:
            on_done("piper", reason)
