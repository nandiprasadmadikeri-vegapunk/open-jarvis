"""Local end-of-turn: Silero VAD (ONNX, no PyTorch) plus an adaptive, per-source silence timeout.

`config/features.json` top-level `endpointing.engine` picks the engine for Talk, the wake word, conversation
follow-ups and always-listen:
  "vad"    (default) -> `VadEnd` below; no cloud call is ever made to decide that the user has finished;
  "scribe"           -> the older `core.endpoint.SmartEnd`, which transcribes each pause with ElevenLabs Scribe.

How `VadEnd` decides, per 32 ms VAD frame:
  * Speech probability with hysteresis: speech starts at p >= `threshold`, and a pause starts only once
    p < `neg_threshold`, so a dip between two words does not start a pause.
  * At each pause the audio so far is transcribed by the *local* Whisper (if loaded; never the cloud STT) and the
    words are judged by `core.endpoint.sounds_finished`:
      finished   -> end after `complete_s` of silence;
      unfinished -> end after the learned `incomplete` timeout (a conjunction, preposition, no final punctuation);
      no verdict -> end after `base_s`.
  * The learned timeout comes from the user's own mid-utterance pauses (kept per source in traces.db as
    `endpoint_pause` signals): a running 90th percentile times `margin`, clamped to
    [feature `vad_floor_s`, `incomplete_max_s`]. `jarvis improve` raises `vad_floor_s` after cut-offs.
Transcripts are never logged or stored.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from core.jarvisd import HOME

MODEL = HOME / "models" / "silero-vad" / "silero_vad.onnx"
# snakers4/silero-vad v5.1.2, src/silero_vad/data/silero_vad.onnx, MIT licence (see docs/ARCHITECTURE.md)
MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"
MODEL_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
RATE = 16000
CHUNK = 512  # Silero v5 at 16 kHz: 32 ms per step
CONTEXT = 64  # samples of the previous chunk that v5 expects in front of each chunk
FRAME_S = CHUNK / RATE

DEFAULTS = {
    "engine": "vad",
    "threshold": 0.5,  # speech when p >= this
    "neg_threshold": 0.35,  # a pause only once p < this (hysteresis)
    "min_speech_s": 0.1,  # speech must last this long before any pause can end the turn
    "complete_s": 0.3,  # silence after a finished sentence
    "base_s": 1.0,  # silence when no words are available (no local Whisper, or nothing heard)
    "incomplete_default_s": 1.6,  # mid-sentence wait until enough pauses are learned
    "incomplete_max_s": 3.0,
    "percentile": 90,
    "margin": 1.25,  # learned timeout = margin * percentile(pauses) + 0.15 s
    "min_pauses": 10,  # learned pauses needed before the percentile is trusted
    "max_checks": 8,  # local transcriptions per utterance
    "local_words": True,  # load the local Whisper for wake/conversation/Talk when always-listen has not
    "talk_auto_stop": True,  # Talk ends itself at end of turn (a second press still stops it)
}
FLOOR_DEFAULT = 0.9  # per-feature `vad_floor_s`: the learned mid-sentence wait never goes below this
PAUSE_MIN_S = 0.15  # shorter gaps are between words, not pauses
PAUSES_KEPT = 300

log = logging.getLogger("jarvis")


def settings(j) -> dict:
    """The merged `endpointing` block of config/features.json (hot-reloaded with the registry)."""
    try:
        raw = j.registry.cfg.get("endpointing") or {}
    except Exception:  # noqa: BLE001
        raw = {}
    return {**DEFAULTS, **(raw if isinstance(raw, dict) else {})}


# ---- the model -------------------------------------------------------------------------------------------
class Silero:
    """Streaming Silero VAD v5 over onnxruntime. `prob(chunk)` takes exactly CHUNK float32 samples."""

    def __init__(self, path: Path = MODEL):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sr = np.array(RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(CONTEXT, np.float32)

    def prob(self, chunk: np.ndarray) -> float:
        x = np.concatenate([self.ctx, chunk.astype(np.float32)])[None, :]
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.ctx = chunk[-CONTEXT:].astype(np.float32)
        return float(out[0][0])


_SHARED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()


def load_vad() -> Silero | None:
    """A fresh streaming VAD (its own state) on a shared session, or None when the model is missing/broken."""
    with _LOAD_LOCK:
        base = _SHARED.get("silero")
        if base is None and not _SHARED.get("failed"):
            try:
                if not MODEL.is_file():
                    raise FileNotFoundError(MODEL)
                base = _SHARED["silero"] = Silero(MODEL)
            except Exception:  # noqa: BLE001
                _SHARED["failed"] = True
                log.warning("silero vad unavailable (%s); end of turn falls back to plain silence timing", MODEL)
                return None
    if base is None:
        return None
    v = Silero.__new__(Silero)
    v.sess, v.sr = base.sess, base.sr
    v.reset()
    return v


# ---- learned pauses --------------------------------------------------------------------------------------
class PauseStats:
    """The user's own mid-utterance pauses per source, newest PAUSES_KEPT, seeded once from traces.db."""

    def __init__(self):
        self.by: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    def seed(self, source: str, values) -> None:
        with self._lock:
            d = self.by.setdefault(source, collections.deque(maxlen=PAUSES_KEPT))
            if not d:
                d.extend(float(v) for v in values if v is not None)

    def add(self, source: str, pause_s: float) -> None:
        with self._lock:
            self.by.setdefault(source, collections.deque(maxlen=PAUSES_KEPT)).append(float(pause_s))

    def seeded(self, source: str) -> bool:
        return source in self.by

    def incomplete_s(self, source: str, s: dict, floor: float) -> float:
        with self._lock:
            vals = list(self.by.get(source, ()))
        hi = max(floor, float(s["incomplete_max_s"]))
        if len(vals) < int(s["min_pauses"]):
            return min(hi, max(floor, float(s["incomplete_default_s"])))
        learned = float(np.percentile(vals, float(s["percentile"]))) * float(s["margin"]) + 0.15
        return round(min(hi, max(floor, learned)), 3)


PAUSES = PauseStats()


def _seed_from_traces(j, source: str) -> None:
    if PAUSES.seeded(source):
        return
    vals: list[float] = []
    try:
        from core import traces
        if traces.enabled(j):
            vals = traces.recent_values("endpoint_pause", source, PAUSES_KEPT)
    except Exception:  # noqa: BLE001
        vals = []
    PAUSES.seed(source, vals)


# ---- local words -----------------------------------------------------------------------------------------
def local_stt(j, s: dict):
    """The local Whisper if it is loaded; otherwise start loading it once in the background (if allowed).
    Never returns the cloud STT."""
    stt = getattr(j, "local_stt", None)
    if stt is not None or not s.get("local_words", True):
        return stt
    if not _SHARED.get("whisper_loading"):
        _SHARED["whisper_loading"] = True

        def load():
            try:
                from core.local_stt import MODEL_DIR, LocalStt
                if (MODEL_DIR / "model.bin").is_file() and getattr(j, "local_stt", None) is None:
                    j.local_stt = LocalStt(log=getattr(j, "log", None) or log).load()
            except Exception:  # noqa: BLE001
                log.warning("local whisper for end-of-turn words failed to load", exc_info=True)
        threading.Thread(target=load, name="jarvis-vad-whisper", daemon=True).start()
    return None


# ---- the end-of-turn decider -----------------------------------------------------------------------------
class VadEnd:
    """Same interface as core.endpoint.SmartEnd: `should_stop(quiet_s, pcm)`, `close()`, `ready_text()`,
    `prefix()`. `quiet_s` (the caller's energy silence) is used only when the VAD model is unavailable."""

    def __init__(self, vad, local, s: dict, *, source: str, silence_s: float, floor_s: float = FLOOR_DEFAULT,
                 log=None, short_replies: bool = False, reuse_text: bool = False, on_pause=None, on_end=None,
                 clock=time.monotonic):
        self.vad, self.local, self.s, self.source = vad, local, {**DEFAULTS, **s}, source
        self.silence, self.log, self.short_replies, self.reuse_text = float(silence_s), log, short_replies, reuse_text
        self.on_pause, self.on_end, self.clock = on_pause, on_end, clock
        self.incomplete = PAUSES.incomplete_s(source, self.s, float(floor_s))
        self.pos = 0  # bytes of pcm already through the VAD
        self.speaking = False
        self.speech_s = 0.0
        self.silent_s = 0.0  # VAD silence since speech last ended
        self.pause = 0  # increments each time speech resumes
        self.checks = 0
        self.task: asyncio.Task | None = None
        self.task_pause = -1
        self.verdict: bool | None = None
        self.text = ""
        self.stopped_finished = False
        self.reason = ""
        self.timeout = 0.0

    # the VAD over whatever audio arrived since the last call
    def _feed(self, pcm: bytes) -> None:
        start = self.pos - self.pos % (CHUNK * 2)
        n = (len(pcm) - start) // (CHUNK * 2)
        if n <= 0:
            return
        a = np.frombuffer(pcm[start:start + n * CHUNK * 2], "<i2").astype(np.float32) / 32768.0
        self.pos = start + n * CHUNK * 2
        on, off = float(self.s["threshold"]), float(self.s["neg_threshold"])
        for chunk in a.reshape(n, CHUNK):
            p = self.vad.prob(chunk)
            if p >= on:
                if not self.speaking and self.speech_s >= float(self.s["min_speech_s"]) and self.silent_s >= PAUSE_MIN_S:
                    self._pause_ended(self.silent_s)
                self.speaking, self.silent_s = True, 0.0
                self.speech_s += FRAME_S
            elif self.speaking and p < off:
                self.speaking, self.silent_s = False, FRAME_S
            elif not self.speaking:
                self.silent_s += FRAME_S
            else:
                self.speech_s += FRAME_S  # between thresholds while speaking: still speech

    def _pause_ended(self, pause_s: float) -> None:
        self.pause += 1  # the words judged for the last pause are stale now
        PAUSES.add(self.source, pause_s)
        if self.on_pause:
            with contextlib.suppress(Exception):
                self.on_pause(self.source, round(pause_s, 3))

    async def _check(self, pcm: bytes, pause: int) -> None:
        t0, text = time.monotonic(), ""
        try:
            text = await self.local.transcribe(pcm)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            text = ""
        from core.audio import clean_transcript, voice_stop
        from core.endpoint import sounds_finished
        text = clean_transcript(text)
        if pause != self.pause:
            return
        short = self.short_replies and text.casefold().rstrip(".!?") in ("yes", "no")
        self.text, self.verdict = text, (short or voice_stop(text) or sounds_finished(text)) if text else None
        if self.log:
            self.log.info("vad endpoint words=%d finished=%s ms=%d", len(text.split()), self.verdict,
                          (time.monotonic() - t0) * 1000)

    def wait_s(self) -> float:
        """The silence that ends the turn, given what is known about the words right now."""
        if self.verdict is True and self.task_pause == self.pause:
            return float(self.s["complete_s"])
        if self.verdict is False and self.task_pause == self.pause:
            return self.incomplete
        if self.task is not None and self.task_pause == self.pause and not self.task.done():
            return max(float(self.s["base_s"]), float(self.s["complete_s"]))  # words still coming
        return float(self.s["base_s"])

    def should_stop(self, quiet_s: float, pcm: Callable[[], bytes]) -> bool:
        if self.vad is None:
            return quiet_s >= self.silence
        audio = pcm()
        self._feed(audio)
        if self.speech_s < float(self.s["min_speech_s"]):
            # the VAD has heard no speech (noise tripped the energy gate): plain timing, never stuck open
            return quiet_s >= max(self.silence, float(self.s["incomplete_max_s"]))
        if self.speaking:
            return False
        if (self.local is not None and self.task_pause != self.pause and self.checks < int(self.s["max_checks"])):
            if self.task and not self.task.done():
                self.task.cancel()
            self.checks += 1
            self.task_pause, self.verdict, self.text = self.pause, None, ""
            self.task = asyncio.ensure_future(self._check(audio[-30 * RATE * 2:], self.pause))
        self.timeout = self.wait_s()
        if self.silent_s >= self.timeout:
            self.stopped_finished = self.verdict is True and self.task_pause == self.pause
            self.reason = ("finished" if self.stopped_finished else "unfinished" if self.verdict is False
                           and self.task_pause == self.pause else "no-words")
            if self.on_end:
                with contextlib.suppress(Exception):
                    self.on_end(self.source, self)
            return True
        return False

    def close(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()

    def ready_text(self) -> str | None:
        """The local transcript, only where the local Whisper is also the final transcriber (always-listen)."""
        return self.text if self.reuse_text and self.stopped_finished and self.text else None

    def prefix(self):
        return None


# ---- the factory every recorder uses ---------------------------------------------------------------------
def make_ender(j, *, source: str, feature: str, fs: dict, silence_s: float, cloud_stt=None, local=None,
               log=None, short_replies: bool = False):
    """The end-of-turn decider for one recording. `cloud_stt` is used only by the "scribe" engine."""
    s = settings(j)
    if str(s.get("engine", "vad")).lower() == "scribe":
        from core.endpoint import SmartEnd
        return SmartEnd(cloud_stt, fs, silence_s, log, short_replies=short_replies)
    _seed_from_traces(j, source)
    words = local if local is not None else local_stt(j, s)
    from core import traces

    def on_pause(src, pause_s):
        traces.note(j, "endpoint_pause", source=src, value=pause_s)

    def on_end(src, e):
        traces.note(j, "endpoint_end", source=src, value=round(e.silent_s, 3), reason=e.reason,
                    timeout=round(e.timeout, 3), incomplete=e.incomplete)

    return VadEnd(load_vad(), words, s, source=source, silence_s=silence_s,
                  floor_s=float(fs.get("vad_floor_s", FLOOR_DEFAULT) or FLOOR_DEFAULT), log=log,
                  short_replies=short_replies, reuse_text=local is not None, on_pause=on_pause, on_end=on_end)
