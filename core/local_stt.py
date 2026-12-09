"""Local speech-to-text: faster-whisper (CTranslate2, int8, CPU) on distil-whisper small.en.

The same `Stt` interface as core/eleven.py (`await transcribe(pcm16k) -> str`), so nothing leaves the machine.
We segment the audio ourselves, so Whisper's own VAD is off. Latency is logged per utterance; the
transcript never is.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np

from core.jarvisd import HOME

MODEL_DIR = HOME / "models" / "faster-distil-whisper-small.en"
REVISION = "ef77d90526ccd62cde3808ee70626a01e5cf83e4"  # Systran/faster-distil-whisper-small.en, pinned


MIN_CTX_S = 10.0  # short-context encode: at least this much (padded) audio; less hurts accuracy (docs/ARCHITECTURE.md)
PAD_S = 2.0  # silence after the speech: without it Whisper repeats the last phrase
HOTWORD_TOKENS = 100  # faster-whisper caps hotwords at max_length // 2 - 1 (223); keep the prompt short
MAX_WPS = 6.0  # more words a second than anyone speaks: a repetition loop, so redo it the full way


class LocalStt:
    """`short_ctx`: encode only about the audio's own length (min MIN_CTX_S) instead of Whisper's fixed 30 s.
    The encoder is most of the cost: 1.25 s for 30 s of context, 0.26 s for 10 s (8 threads, 2026-11-27)."""

    def __init__(self, path=MODEL_DIR, threads: int = 8, log: logging.Logger | None = None, short_ctx: bool = True):
        self.path, self.threads, self.short_ctx = path, threads, short_ctx
        self.log = log or logging.getLogger("jarvis")
        self.model = None
        self.last_ms = 0.0
        self._lock = threading.Lock()  # one decode at a time: CTranslate2 shares its threads
        from core import stt_vocab  # owner-approved keyterms as Whisper hotwords (empty while self_improvement is off)
        self.hotwords = lambda: stt_vocab.hotwords_text(stt_vocab.approved_keyterms())

    def load(self) -> "LocalStt":
        """Blocking: load the model and warm up the path every utterance takes. Call it in a thread.

        The full 30 s fallback is not warmed: on 1 s of silence that warm-up cost 2.1 s and 13 CPU-seconds at
        every jarvisd start, while its first real use runs only about 40 ms slower than a warm one (1,258 vs
        1,216 ms, audit 2026-11-29)."""
        if not (self.path / "model.bin").is_file():
            raise RuntimeError(f"local speech-to-text model missing: {self.path}")
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(self.path), device="cpu", compute_type="int8", cpu_threads=self.threads)
        self._run(np.zeros(16000, np.float32))  # warm-up: the first decode pays for allocation
        return self

    def _run(self, audio: np.ndarray) -> str:
        if self.short_ctx and audio.size <= (30 - PAD_S) * 16000:
            try:
                text = self._run_short(audio)
                if len(text.split()) <= MAX_WPS * max(1.0, audio.size / 16000):
                    return text
            except Exception:
                self.log.warning("local stt short context failed; using the full 30 s path", exc_info=True)
        return self._run_full(audio)

    def _run_short(self, audio: np.ndarray) -> str:
        import ctranslate2
        from faster_whisper.tokenizer import Tokenizer
        m = self.model
        with self._lock:
            pad = max(int(PAD_S * 16000), int(MIN_CTX_S * 16000) - audio.size)
            feats = m.feature_extractor(np.concatenate([audio, np.zeros(pad, np.float32)]))
            n = min(3000, feats.shape[1] - feats.shape[1] % 2)
            enc = m.model.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats[None, :, :n])))
            tok = Tokenizer(m.hf_tokenizer, m.model.is_multilingual, task="transcribe", language="en")
            r = m.model.generate(enc, [self._prompt(tok)], beam_size=1,
                                 max_length=min(200, int(16 + 8 * audio.size / 16000)), suppress_blank=True)
            return tok.decode([t for t in r[0].sequences_ids[0] if t < tok.eot]).strip()

    def _hot(self) -> str:
        try:
            return self.hotwords() or ""
        except Exception:  # noqa: BLE001
            return ""

    def _prompt(self, tok) -> list[int]:
        """faster-whisper 1.2.1 `get_prompt` layout: [sot_prev, hotword tokens (< max_length/2)] + sot_sequence."""
        hot = self._hot()
        pre = [tok.sot_prev, *tok.encode(" " + hot.strip())[:HOTWORD_TOKENS]] if hot else []
        return [*pre, *tok.sot_sequence, tok.no_timestamps]

    def _run_full(self, audio: np.ndarray) -> str:
        with self._lock:
            segments, _ = self.model.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                                condition_on_previous_text=False, without_timestamps=True,
                                                hotwords=self._hot() or None)
            return " ".join(s.text.strip() for s in segments).strip()

    def transcribe_sync(self, pcm16k: bytes) -> str:
        if self.model is None:
            raise RuntimeError("local speech-to-text is not loaded")
        b = bytes(pcm16k)
        audio = np.frombuffer(b[: len(b) - len(b) % 2], "<i2").astype(np.float32) / 32768.0
        t0 = time.monotonic()
        from core.usage import measure  # usage ledger (no-op when off)
        with measure("whisper", self.path.name, units=audio.size / 16000):
            text = self._run(audio)
        self.last_ms = (time.monotonic() - t0) * 1000
        self.log.info("local stt audio_s=%.1f stt_ms=%d words=%d", audio.size / 16000, self.last_ms, len(text.split()))
        return text

    async def transcribe(self, pcm16k: bytes) -> str:
        return await asyncio.to_thread(self.transcribe_sync, pcm16k)
