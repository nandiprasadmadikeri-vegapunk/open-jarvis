"""Speech: text normalisation, a single playback queue, and streaming PCM."""
from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

import numpy as np

from core import self_echo

PRIORITY = {"guard": 0, "reminder": 1, "reply": 2, "narration": 3}  # callers use the names, never the numbers
REMINDER_WAIT_S = 4.0  # a reminder lets the current reply/narration line finish, but waits at most this long

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_WIKI = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_PATHS = (
    re.compile(r"(?<![\w/])(?:~|\.{1,2})?/[\w.\-]+(?:/[\w.\-]*)*"),            # /abs, ~/x, ./x, ../x
    re.compile(r"\b[\w.\-]+/[\w.\-/]*\.\w{1,6}\b"),                             # dir/file.ext
    re.compile(r"\b[\w\-]+\.(?:py|tsx?|jsx?|json|md|txt|sh|toml|ya?ml|html|css|sql|lock|cfg|ini|log)\b"),
)
_BLOCK_MARK = re.compile(r"^\s{0,3}(?:#{1,6}|>|[-*+]|\d+[.)])\s+", re.M)
_EMPHASIS = (re.compile(r"\*\*(.+?)\*\*"), re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"),
             re.compile(r"(?<!\w)__?(?=\S)(.+?)(?<=\S)__?(?!\w)"), re.compile(r"~~(.+?)~~"))
_SYMBOLS = (
    (r"\s*&\s*", " and "), (r"(?<=\d)\s*%", " percent"), (r"\s*(?:->|→|=>)\s*", " to "),
    (r"\s*≥\s*", " at least "), (r"\s*≤\s*", " at most "), (r"\s*≈\s*", " about "),
    (r"~(?=\d)", "about "), (r"(?<=\d)\s*°C\b", " degrees Celsius"), (r"(?<=\d)\s*°", " degrees"),
    (r"#(?=\d)", "number "), (r"(?<=\s)@(?=\s)", "at"), (r"\s*\+\s*(?=\d)", " plus "),
)


def normalize_for_speech(text: str) -> str:
    """Strip what must never be read aloud (code, URLs, paths, markdown); expand symbols."""
    t = _FENCE.sub(" ", text or "")
    t = _INLINE.sub(" ", t)
    t = _WIKI.sub(lambda m: m.group(2) or m.group(1), t)
    t = _LINK.sub(r"\1", t)
    t = _URL.sub(" ", t)
    for pattern in _PATHS:
        t = pattern.sub(" ", t)
    t = _BLOCK_MARK.sub("", t)
    for pattern in _EMPHASIS:
        t = pattern.sub(r"\1", t)
    t = t.replace("|", " ")
    for pattern, repl in _SYMBOLS:
        t = re.sub(pattern, repl, t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", t)


_ABBREV = {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "st", "sr", "jr", "approx", "no", "fig", "cf",
           "inc", "ltd", "co", "a.m", "p.m", "u.s", "u.k", "min", "max", "est", "dept", "ver", "v"}
_CLOSERS = "\"')]}’”*_"


class SentenceSplitter:
    """Cuts streamed text into whole sentences as it arrives.

    A boundary is . ! ? or … (with any closing quote or bracket), then whitespace, then a character that does not
    start lower-case. Nothing splits inside `inline code`, after a known abbreviation or an initial ("e.g.", "Dr.",
    "J."), inside a decimal or a path ("3.5", "core/eleven.py": no whitespace follows the dot), or at an ellipsis
    followed by lower case. A boundary is only decided once the next character has arrived."""

    def __init__(self):
        self.buf = ""

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while (cut := self._boundary()) is not None:
            sentence, self.buf = self.buf[:cut].strip(), self.buf[cut:].lstrip()
            if sentence:
                out.append(sentence)
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []

    def _boundary(self) -> int | None:
        b, ticks = self.buf, 0
        i = 0
        while i < len(b):
            c = b[i]
            if c == "`":
                ticks += 1
            elif c in ".!?…" and ticks % 2 == 0:
                j = i
                while j + 1 < len(b) and b[j + 1] in ".!?…":
                    j += 1
                k = j + 1
                while k < len(b) and b[k] in _CLOSERS:
                    k += 1
                if k >= len(b):
                    return None  # the character after the punctuation has not arrived yet
                if not b[k].isspace():
                    i = k  # 3.5, file.py, a.b: no boundary
                    continue
                n = k
                while n < len(b) and b[n].isspace():
                    n += 1
                if n >= len(b):
                    return None
                ellipsis = (j > i) and b[i] == "." or c == "…"
                if not b[n].islower() and not (c == "." and not ellipsis and self._abbrev(b, i)):
                    return k
                i = n
                continue
            i += 1
        return None

    @staticmethod
    def _abbrev(b: str, dot: int) -> bool:
        start = dot
        while start > 0 and (b[start - 1].isalpha() or b[start - 1] == "."):
            start -= 1
        word = b[start:dot].casefold()
        return word in _ABBREV or (len(word) == 1 and word.isalpha())


class SentenceFeed:
    """Sentences for one streamed reply, in order. `close()` ends it; `kill()` (barge-in) drops what is queued."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.closed = self.dead = False
        self.count = 0

    def put(self, sentence: str) -> bool:
        if self.closed or not sentence.strip():
            return False
        self.count += 1
        self.q.put_nowait(sentence)
        return True

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.q.put_nowait(None)

    def kill(self) -> None:
        self.dead = True
        while not self.q.empty():
            self.q.get_nowait()
        self.closed = False
        self.close()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self.q.get()
        if item is None or self.dead:
            raise StopAsyncIteration
        return item


@dataclass(order=True)
class Item:
    prio: int
    seq: int
    text: str = field(compare=False)
    created: float = field(compare=False)
    meta: dict = field(compare=False, default_factory=dict)


Synth = Callable[[str, dict], AsyncIterator[bytes]]


class SpeechQueue:
    """One voice at a time. guard > reminder > reply > narration.

    A higher priority cuts the current line, except a reminder: it lets the line finish and cuts it only
    after REMINDER_WAIT_S. A reminder never cuts guard speech and, unlike narration, is never dropped as stale."""

    def __init__(self, synth: Synth, player_factory: Callable[[], "PcmPlayer"], *,
                 on_speaking: Callable[[bool], None] = lambda active: None,
                 on_spoken: Callable[[str, dict, dict], None] = lambda text, meta, stages: None,
                 on_error: Callable[[Exception], None] = lambda exc: None, stale_s: float = 5.0):
        self.synth, self.player_factory = synth, player_factory
        self.on_speaking, self.on_spoken, self.on_error = on_speaking, on_spoken, on_error
        self.stale_s = stale_s
        self.reminder_wait_s = REMINDER_WAIT_S
        self.heap: list[Item] = []
        self.seq = itertools.count()
        self.wake = asyncio.Event()
        self.current: Item | None = None
        self.task: asyncio.Task | None = None

    def request(self, text: str, priority: str = "reply", meta: dict | None = None) -> None:
        item = Item(PRIORITY[priority], next(self.seq), text, time.monotonic(), meta or {})
        if self.current and self.task and item.prio < self.current.prio:
            if priority == "reminder":
                cur, task = self.current, self.task
                asyncio.get_running_loop().call_later(
                    self.reminder_wait_s, lambda: task.cancel() if self.current is cur else None)
            else:
                self.task.cancel()
        heapq.heappush(self.heap, item)
        self.wake.set()

    def stream(self, priority: str = "reply", meta: dict | None = None) -> SentenceFeed:
        """Queue one line whose sentences arrive later (a reply still being written). Its sentences play through
        one player, each synthesised while the one before it plays."""
        feed = SentenceFeed()
        self.request("", priority, {**(meta or {}), "feed": feed})
        return feed

    def busy(self) -> bool:
        return bool(self.heap) or self.current is not None

    async def stop_all(self) -> None:
        """Barge-in: drop everything queued and cut the current line now."""
        for item in [*self.heap, *([self.current] if self.current else [])]:
            if (feed := item.meta.get("feed")) is not None:
                feed.kill()
        self.heap.clear()
        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.task

    async def run(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.heap:
                item = heapq.heappop(self.heap)
                if item.prio == PRIORITY["narration"] and time.monotonic() - item.created > self.stale_s:
                    continue
                self.current, self.task = item, asyncio.ensure_future(self._speak(item))
                try:
                    await self.task
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                except Exception as exc:
                    self.on_error(exc)
                finally:
                    self.current = self.task = None
            self.on_speaking(False)

    async def _speak(self, item: Item) -> None:
        player = self.player_factory()
        t0 = time.monotonic()
        stages = {"speech_queue": (t0 - item.created) * 1000}
        feed = item.meta.get("feed")
        if feed is None:
            self_echo.spoke(item.text)  # before a sound: a transcript of it must find it
        try:
            await player.start()
            async for chunk in (self._streamed(item, feed) if feed is not None else self.synth(item.text, item.meta)):
                if "tts_first_byte" not in stages:
                    stages["tts_first_byte"] = (time.monotonic() - t0) * 1000
                    self.on_speaking(True)
                await player.write(chunk)
                if "playback_at" not in stages:
                    stages["playback_at"] = time.monotonic()
                    stages["playback_start"] = (stages["playback_at"] - t0) * 1000
            await player.finish()
        except BaseException:
            player.kill()
            if feed is not None:
                feed.kill()
            raise
        if feed is not None and not feed.count:
            return  # the stream ended before its spoken paragraph had a sentence: nothing to say
        if "playback_at" not in stages:
            raise RuntimeError("The voice service returned no audio.")
        self.on_spoken(item.text, item.meta, stages)

    async def _streamed(self, item: Item, feed: SentenceFeed) -> AsyncIterator[bytes]:
        """Chunks of each sentence in order. One producer runs ahead of playback, so sentence N+1 is fetched
        while N plays; cancelling the line (barge-in) cancels the producer too."""
        out: asyncio.Queue = asyncio.Queue()
        spoken: list[str] = []

        async def produce():
            try:
                async for sentence in feed:
                    self_echo.spoke(sentence)
                    spoken.append(sentence)
                    item.text = " ".join(spoken)
                    async for chunk in self.synth(sentence, item.meta):
                        out.put_nowait(chunk)
                out.put_nowait(None)
            except Exception as exc:  # handed to the consumer, raised there
                out.put_nowait(exc)

        task = asyncio.ensure_future(produce())
        try:
            while (chunk := await out.get()) is not None:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


# FFmpeg 9 removed `-ac` for raw input ("Option not found"); `-ch_layout` is the replacement.
FFPLAY = ["ffplay", "-nodisp", "-autoexit", "-hide_banner", "-nostats", "-loglevel", "error",
          "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32", "-analyzeduration", "0",
          "-f", "s16le", "-ch_layout", "mono"]


class PcmPlayer:
    """Feeds s16le mono PCM to ffplay as it arrives; reports levels when that audio plays."""

    LEAD_S = 0.12  # ffplay's own buffering before sound comes out
    active = 0  # players currently making sound, whoever started them: the wake word listens for none of it

    def __init__(self, rate: int = 24000, on_level: Callable[[float], None] | None = None,
                 argv: list[str] | None = None):
        self.rate, self.on_level = rate, on_level
        self.argv = argv or [*FFPLAY, "-ar", str(rate), "-i", "pipe:0"]
        self.proc: asyncio.subprocess.Process | None = None
        self.carry, self.samples, self.t_first = b"", 0, None
        self.timers: list[asyncio.TimerHandle] = []

    async def start(self) -> None:
        from core import aec
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv, stdin=asyncio.subprocess.PIPE, env=aec.play_env(),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        PcmPlayer.active += 1
        self._counted = True
        self._span = self_echo.started()

    def _uncount(self) -> None:
        if getattr(self, "_counted", False):
            PcmPlayer.active -= 1
            self._counted = False
            self_echo.ended(self._span)

    async def write(self, chunk: bytes) -> None:
        data = self.carry + chunk
        cut = len(data) - len(data) % 2  # HTTP chunks can split a sample
        self.carry, data = data[cut:], data[:cut]
        if not data:
            return
        loop = asyncio.get_running_loop()
        if self.t_first is None:
            self.t_first = loop.time() + self.LEAD_S
        if self.on_level:
            self._levels(data, loop)
        self.proc.stdin.write(data)
        await self.proc.stdin.drain()

    def _levels(self, data: bytes, loop: asyncio.AbstractEventLoop) -> None:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        window = max(1, self.rate // 20)  # one level per 50 ms
        for i in range(0, samples.size, window):
            seg = samples[i:i + window]
            level = min(1.0, float(np.sqrt(np.mean(seg * seg))) * 4.0)
            when = self.t_first + (self.samples + i) / self.rate
            self.timers.append(loop.call_at(max(when, loop.time()), self.on_level, level))
        self.samples += samples.size

    async def finish(self) -> None:
        if self.proc and self.proc.stdin:
            self.proc.stdin.close()
            with contextlib.suppress(Exception):
                await self.proc.stdin.wait_closed()
            await self.proc.wait()
        self._uncount()
        self._levels_done()

    def kill(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.kill()
        self._uncount()
        self._levels_done()

    def _levels_done(self) -> None:
        # Playback is over: a level still scheduled on the estimated playback clock would land after the
        # closing 0 and leave the HUD bars up (docs/ARCHITECTURE.md), so drop them first.
        for timer in self.timers:
            timer.cancel()
        self.timers.clear()
        if self.on_level:
            self.on_level(0.0)
