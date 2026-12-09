"""Word-aware end of speech for hands-free recording (wake word `command()` and conversation `follow_up()`).

At each pause after speech that reaches `quick_s`, the audio so far is transcribed in the background (the mic
keeps being read) and the words are judged by plain rules, no model:
  finished   -> stop now, and the transcript is reused so it isn't transcribed twice;
  unfinished -> wait for `long_s` of silence;
  no verdict -> (STT failed or empty) the usual `silence_s`.
At most `max_checks` per utterance (ElevenLabs free tier); after that, plain silence timing. The transcript is
never logged. Lives in core/, not features/, so the registry never mistakes it for a feature.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import Callable

FILLERS = frozenset({"uh", "um", "er", "erm", "hmm", "like"})
LINKING = frozenset({
    "and", "or", "but", "so", "because", "then", "if", "that", "which", "who",
    "the", "a", "an", "to", "of", "for", "with", "in", "on", "at", "about", "from",
    "is", "are", "was", "were", "my", "your", "me", "i", "it's", "it", "can", "could", "should", "would",
    "will", "want",
})
TRAILING = ("...", "…", ",", "-", "–", "—")  # a sentence left hanging
DEFAULTS = {"smart_end": True, "quick_s": 0.7, "long_s": 4.0, "max_checks": 4}

_WORD = re.compile(r"[^\w']+")


def sounds_finished(text: str | None) -> bool | None:
    """True if the words sound like a finished request, False if they trail off, None if there are none."""
    t = (text or "").strip()
    if not t:
        return None
    if t.endswith(TRAILING):
        return False
    words = [w.strip("'") for w in _WORD.split(t.lower().replace("’", "'"))]
    words = [w for w in words if w]
    if not words:
        return None
    if len(words) < 2:
        return False
    if t.endswith(("?", "!")):
        return True  # a question or exclamation is complete, whatever its last word ("can you see it?")
    if words[-1] in FILLERS or words[-1] in LINKING:
        return False
    return True


class SmartEnd:
    """Decides, frame by frame, when a hands-free recording has ended.

    Call `should_stop(quiet_s, pcm)` after each frame once speech has been heard: `quiet_s` is the silence so far
    (it drops back when the user speaks again, which starts a new pause) and `pcm()` returns the audio so far.
    Call `close()` when recording ends, then `ready_text()` for a transcript that can be sent as is.
    """

    def __init__(self, stt, settings: dict, silence_s: float, log=None, *, short_replies: bool = False):
        s = {**DEFAULTS, **settings}
        self.on = bool(s["smart_end"]) and stt is not None
        self.stt, self.log, self.silence = stt, log, float(silence_s)
        self.short_replies = short_replies
        self.quick, self.long, self.max_checks = float(s["quick_s"]), float(s["long_s"]), int(s["max_checks"])
        self.checks, self.pause, self.last_quiet = 0, 0, 0.0
        self.task: asyncio.Task | None = None
        self.task_pause = -1  # which pause the running/finished check belongs to
        self.verdict: bool | None = None
        self.text = ""
        self.stopped_finished = False
        # rolling transcription: the audio up to the last checked pause, already transcribed
        self.base_len, self.base_text, self.base_pause = 0, "", -1

    async def _check(self, pcm: bytes) -> None:
        t0, text, ok = time.monotonic(), "", False
        base, base_text, pause = self.base_len, self.base_text, self.pause
        try:
            text, ok = await self.stt.transcribe(pcm[base:]), True  # only what was said since the last check
        except asyncio.CancelledError:
            raise
        except Exception:
            text = ""
        from core.audio import clean_transcript, voice_stop
        tail = clean_transcript(text)
        text = join(base_text, tail) if tail else ""  # no new words: no verdict, never the old words alone
        if ok and text and self.base_len == base:
            self.base_len, self.base_text, self.base_pause = len(pcm), text, pause
        short_answer = self.short_replies and text.casefold().rstrip(".!?") in ("yes", "no")
        self.text, self.verdict = text, short_answer or voice_stop(text) or sounds_finished(text)
        if self.log:
            self.log.info("endpoint check words=%d finished=%s ms=%d", len(text.split()), self.verdict,
                          (time.monotonic() - t0) * 1000)

    def should_stop(self, quiet_s: float, pcm: Callable[[], bytes]) -> bool:
        if not self.on:
            return quiet_s >= self.silence
        if quiet_s < self.last_quiet:
            self.pause += 1  # they spoke again: whatever was judged before is stale
        self.last_quiet = quiet_s
        if quiet_s >= self.quick and self.task_pause != self.pause and self.checks < self.max_checks:
            if self.task and not self.task.done():
                self.task.cancel()
            self.checks += 1
            self.task_pause, self.verdict, self.text = self.pause, None, ""
            self.task = asyncio.ensure_future(self._check(pcm()))
        if self.task_pause != self.pause:
            return quiet_s >= self.silence  # no check for this pause (checks used up): plain timing
        if not self.task.done():
            return quiet_s >= self.long  # still transcribing: keep listening, within the long bound
        if self.verdict is True:
            self.stopped_finished = True
            return True
        return quiet_s >= (self.long if self.verdict is False else self.silence)

    def close(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()

    def ready_text(self) -> str | None:
        """The checked transcript, when recording stopped on a "finished" check with no speech after it."""
        return self.text if self.stopped_finished and self.text else None

    def prefix(self) -> tuple[str, int, bool] | None:
        """For `rolling_text`: (words so far, bytes they cover, True if nothing was said after them)."""
        if not self.base_len or not self.base_text:
            return None
        return self.base_text, self.base_len, self.base_pause == self.pause


def join(a: str, b: str) -> str:
    return f"{a} {b}".strip() if a and b else (a or b)


async def rolling_text(stt, pcm: bytes, prefix: tuple[str, int, bool] | None) -> str:
    """The whole utterance's transcript, transcribing only the tail after the already-transcribed prefix."""
    if not prefix:
        return await stt.transcribe(pcm)
    text, n, nothing_after = prefix
    if nothing_after or len(pcm) <= n:
        return text
    from core.audio import clean_transcript
    return join(text, clean_transcript(await stt.transcribe(pcm[n:])))
