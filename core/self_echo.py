"""Self-echo guard: what Jarvis played, and when, so no listener takes Jarvis's own voice as a command.

Every `PcmPlayer` (the speech queue, the doctor's greeting, any other) reports its start and end here, and the
speech queue records each line it speaks. Listeners ask three questions:
  - `quiet_for()`: seconds since the last playback ended (0 while anything plays); under TAIL_S is room echo.
  - `overlaps(t0, t1)`: did any playback (plus its tail) touch this span of monotonic time?
  - `echoes(text)`: does a transcript match, closely or as a substring, a line spoken in the last LINES_S?
Lines are kept in memory only, never logged or written (bug 2026-11-27, docs/ARCHITECTURE.md).
"""
from __future__ import annotations

import re
import time
from collections import deque
from difflib import SequenceMatcher

TAIL_S = 0.6  # room echo and ffplay's last buffer after playback ends
LINES_S = 30.0  # spoken lines kept this long for the transcript check
CLOSE = 0.8  # SequenceMatcher ratio that counts as the same sentence
_W = re.compile(r"[^\w']+")

clock = time.monotonic
_spans: deque = deque(maxlen=64)  # [start, end or None]
_lines: deque = deque(maxlen=32)  # (t, normalised text)


def _norm(text: str) -> str:
    return " ".join(w for w in _W.split((text or "").lower().replace("’", "'")) if w.strip("'"))


def reset() -> None:
    _spans.clear()
    _lines.clear()


def started() -> list:
    span = [clock(), None]
    _spans.append(span)
    return span


def ended(span: list) -> None:
    if span[1] is None:
        span[1] = clock()


def playing() -> bool:
    now = clock()
    return any(e is None or e > now for _, e in _spans)


def quiet_for() -> float:
    if not _spans:
        return float("inf")
    if playing():
        return 0.0
    return clock() - max(e for _, e in _spans)


def external(text: str, seconds: float) -> None:
    """Playback by another process (a CLI preview, a helper, a test script), announced before it plays: its
    span is known in advance, so it counts as playing until then (bug 2026-11-27, docs/ARCHITECTURE.md)."""
    now = clock()
    _spans.append([now, now + max(0.0, float(seconds))])
    spoke(text)


def announce(text: str, seconds: float, sock=None) -> bool:
    """Tell jarvisd, from any process, that we are about to play `seconds` of audio saying `text`.

    Blocking and best-effort (False if jarvisd isn't running): a plain HTTP POST over its Unix socket."""
    import json
    import socket
    if sock is None:
        from core.jarvisd import RUN
        sock = RUN / "jarvisd.sock"
    body = json.dumps({"text": text or "", "seconds": float(seconds)}).encode()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2.0)
            s.connect(str(sock))
            s.sendall(b"POST /playback HTTP/1.1\r\nHost: jarvis\r\nContent-Type: application/json\r\n"
                      b"Connection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
            return s.recv(64).startswith(b"HTTP/1.1 200")
    except OSError:
        return False


def overlaps(t0: float, t1: float | None = None, tail: float = TAIL_S) -> bool:
    t1 = clock() if t1 is None else t1
    return any(s < t1 and (e is None or e + tail > t0) for s, e in _spans)


def spoke(text: str) -> None:
    n = _norm(text)
    if n:
        _lines.append((clock(), n))


def recent(within: float = LINES_S) -> list[str]:
    cut = clock() - within
    return [t for at, t in _lines if at >= cut]


def echoes(text: str, within: float = LINES_S) -> bool:
    t = _norm(text)
    lines = recent(within)
    if not t or not lines:
        return False
    joined = " ".join(lines)  # one transcript can span two lines ("...go ahead. That's done, sir.")
    tn = len(t.split())
    for line in [*lines, joined]:
        # a substring counts when it is most of a line or a sentence of its own, so the answer "confirm" (or
        # "go ahead") to "Say confirm to go ahead" is never mistaken for the question
        if f" {t} " in f" {line} " and (tn >= 4 or 2 * tn >= len(line.split())):
            return True
        # a whole line heard inside a longer transcript counts only when it is most of that transcript: "Done, sir."
        # inside the owner's own command ("done sir, now show me the build...") is not an echo
        if len(line.split()) >= 2 and 2 * len(line.split()) >= tn and f" {line} " in f" {t} ":
            return True
        if SequenceMatcher(None, t, line).ratio() >= CLOSE:
            return True
    # mostly made of a recent stretch of Jarvis's words, as heard through a speaker and a room
    tw = t.split()
    if len(tw) < 4:
        return False
    m = SequenceMatcher(None, tw, joined.split(), autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) >= CLOSE * len(tw)
