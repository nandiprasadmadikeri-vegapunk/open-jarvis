"""Microphone capture (PipeWire, raw 16 kHz mono s16le), levels and a simple speech check."""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import Callable

import numpy as np

RATE = 16000
# Without --raw, pw-record writes a Sun AU container (big-endian) to stdout: see docs/ARCHITECTURE.md.
REC_ARGV = ["pw-record", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16", "-"]


def to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0


def frame_rms(pcm: bytes, frame: int = RATE * 30 // 1000) -> np.ndarray:
    a = to_float(pcm)
    n = a.size // frame
    if not n:
        return np.zeros(0)
    f = a[: n * frame].reshape(n, frame)
    # Remove each frame's DC offset first: laptop mics drift (one sat at +0.031), and an offset counted as
    # loudness raises the noise floor until speech no longer clears it (docs/ARCHITECTURE.md).
    return np.sqrt(np.mean((f - f.mean(axis=1, keepdims=True)) ** 2, axis=1))


def speech_span(pcm: bytes) -> tuple[int, int]:
    """Measured speech and trailing silence in milliseconds, relative to the clip's own noise floor."""
    levels = frame_rms(pcm)
    if not levels.size:
        return 0, 0
    floor = min(float(np.percentile(levels, 20)), float(np.median(levels[:7])))
    loud = np.flatnonzero(levels > max(0.01, floor * 2.5))
    tail = len(levels) - 1 - int(loud[-1]) if loud.size else 0
    return loud.size * 30, tail * 30


def has_speech(pcm: bytes, min_ms: int = 200) -> bool:
    return speech_span(pcm)[0] >= min_ms


_TAGS = re.compile(r"[\[(][^\])]*[\])]")


def clean_transcript(text: str) -> str:
    """Drop audio-event tags; nothing worth sending if no real words remain."""
    t = re.sub(r"\s+", " ", _TAGS.sub(" ", text or "")).strip()
    return t if len(re.sub(r"[\W_]", "", t)) >= 2 else ""


def voice_stop(text: str) -> bool:
    words = re.findall(r"\w+", text.casefold())
    command = " ".join(word for word in words if word not in {"hey", "jarvis", "please"})
    return command in {"stop", "stop now", "cancel that", "never mind"}


class Recorder:
    def __init__(self, on_level: Callable[[float], None] | None = None, argv: list[str] | None = None,
                 max_seconds: float = 60.0):
        self.on_level, self.argv, self.max_bytes = on_level, argv, int(max_seconds * RATE * 2)
        self.proc: asyncio.subprocess.Process | None = None
        self.task: asyncio.Task | None = None
        self.buf = bytearray()
        self.t0 = 0.0
        self.on_cap: Callable[[], None] | None = None  # called once when max_seconds is reached

    @property
    def recording(self) -> bool:
        return self.proc is not None

    async def start(self) -> None:
        self.buf, self.t0 = bytearray(), time.monotonic()
        from core import aec
        self.proc = await asyncio.create_subprocess_exec(
            *(self.argv or aec.rec_argv(REC_ARGV)), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        self.task = asyncio.ensure_future(self._pump(self.proc))

    async def _pump(self, proc: asyncio.subprocess.Process) -> None:
        while chunk := await proc.stdout.read(3200):  # 100 ms
            self.buf += chunk
            if self.on_level:
                self.on_level(min(1.0, float(np.sqrt(np.mean(to_float(chunk) ** 2))) * 4.0))
            if len(self.buf) >= self.max_bytes:
                if self.on_cap:
                    self.on_cap()
                break

    async def stop(self) -> bytes:
        """Stop recording; returns the PCM captured so far (b'' if not recording)."""
        proc, self.proc = self.proc, None
        if proc is None:
            return b""
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2)
        if self.task:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.task, 1)
        if self.on_level:
            self.on_level(0.0)
        return bytes(self.buf)

    def elapsed_ms(self) -> float:
        return (time.monotonic() - self.t0) * 1000
