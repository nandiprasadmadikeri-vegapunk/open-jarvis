"""Reminders and timers: pure logic (parse a spoken time, the store, the spoken lines). No new dependencies.

Times are read in IST (Asia/Kolkata) and stored as UTC epoch seconds. Anything parse_when does not
recognise returns None, so Jarvis asks again rather than guessing. jarvisd is the only writer of the store.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from vault.index import norm

IST = ZoneInfo("Asia/Kolkata")
LATE_S = 600  # on start-up, a reminder at most this overdue still fires, "a little late"

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDNUM = {w: i for i, w in enumerate(_ONES)} | {w: 10 * i for i, w in enumerate(_TENS) if w != "_"} | \
          {"a": 1, "an": 1, "one": 1}
UNIT_S = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}


def words(n: int) -> str:
    """0..99 as words ("forty-five"); larger numbers stay digits."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f"-{_ONES[o]}" if o else "")
    return str(n)


def _num(tok: str) -> float | None:
    tok = tok.strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok)
    if "-" in tok or " " in tok:  # "twenty-five", "twenty five"
        parts = re.split(r"[-\s]+", tok)
        if len(parts) == 2 and parts[0] in WORDNUM and parts[1] in WORDNUM and WORDNUM[parts[0]] >= 20:
            return float(WORDNUM[parts[0]] + WORDNUM[parts[1]])
        return None
    return float(WORDNUM[tok]) if tok in WORDNUM else None


_N = r"(\d+(?:\.\d+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|[a-z]+)"
_U = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)"
_PART = re.compile(rf"{_N}[-\s]+{_U}\b")


def _unit(u: str) -> int:
    return UNIT_S[u.rstrip("s") if u.rstrip("s") in UNIT_S else u]


def _duration(text: str) -> int | None:
    """"20 minutes", "an hour and a half", "half an hour", "1 hour and 30 minutes" -> seconds."""
    t = re.sub(r"\s+", " ", text.strip().lower())
    if re.fullmatch(r"(a )?half (an|a) hour", t):
        return 1800
    m = re.fullmatch(rf"{_N} {_U} and a half", t)
    if m and (n := _num(m.group(1))) is not None:
        return int((n + 0.5) * _unit(m.group(2)))
    total, pos = 0.0, 0
    for m in _PART.finditer(t):
        gap = t[pos:m.start()].strip()
        if gap not in ("", "and", ","):
            return None
        n = _num(m.group(1))
        if n is None:
            return None
        total += n * _unit(m.group(2))
        pos = m.end()
    if pos == 0 or t[pos:].strip() or total <= 0:
        return None
    return int(total)


@dataclass
class When:
    due: float      # UTC epoch seconds
    kind: str       # "reminder" | "timer"
    seconds: int = 0  # a timer's length


_AT = re.compile(r"^(?:(today|tonight|tomorrow)\s+)?(?:at\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?"
                 r"(?:\s+(today|tonight|tomorrow))?$")


def parse_when(text: str, now: datetime | float | None = None) -> When | None:
    """A spoken time -> When, in IST. Unrecognised -> None (ask again; never guess)."""
    if now is None:
        now = time.time()
    now = datetime.fromtimestamp(now, IST) if isinstance(now, (int, float)) else now.astimezone(IST)
    t = re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .!?,")
    if not t:
        return None
    # Some transcripts join the hour and minutes even with an explicit meridiem, e.g. 930am.
    t = re.sub(r"\b(\d{1,2})(\d{2})\s*(a\.?m\.?|p\.?m\.?)\b", r"\1:\2 \3", t)
    # timers: "5-minute timer", "a 10 second timer", "timer for 5 minutes"
    m = re.fullmatch(r"(?:an? )?(.+?) timer", t) or re.fullmatch(r"(?:set )?(?:an? )?timer (?:for )?(.+)", t)
    if m:
        secs = _duration(re.sub(rf"-{_U}\b", r" \1", m.group(1)))  # "5-minute" -> "5 minute"
        return When(now.timestamp() + secs, "timer", secs) if secs else None
    m = re.fullmatch(r"in (.+)", t)
    if m:
        secs = _duration(m.group(1))
        return When(now.timestamp() + secs, "reminder") if secs else None
    m = _AT.fullmatch(t)
    if not m or not (m.group(1) or m.group(5) or t.startswith("at ") or m.group(4)):
        return None
    day = m.group(1) or m.group(5) or ""
    h, mi, ap = int(m.group(2)), int(m.group(3) or 0), (m.group(4) or "").replace(".", "")
    if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
        return None
    if ap:
        h = h % 12 + (12 if ap == "pm" else 0)
    elif day == "tonight" and h < 12:
        h += 12
    base = now + timedelta(days=1) if day == "tomorrow" else now
    if not ap and h <= 12 and day == "tomorrow":
        hours = [h if h >= 7 else h + 12]  # "tomorrow at 9" is 9 am; "tomorrow at 3" is 3 pm
    elif not ap and 1 <= h <= 11 and day != "tonight":
        hours = [h, h + 12]  # "at 6": the next 6 o'clock, morning or evening
    else:
        hours = [h % 24]
    for hh in hours:
        cand = base.replace(hour=hh, minute=mi, second=0, microsecond=0)
        if cand > now:
            return When(cand.timestamp(), "reminder")
    if day in ("today", "tonight", "tomorrow"):
        return None  # "today at 9" when 9 has passed: ask, don't move it to another day
    cand = (base + timedelta(days=1)).replace(hour=hours[0], minute=mi, second=0, microsecond=0)
    return When(cand.timestamp(), "reminder")


# ---- spoken lines -------------------------------------------------------------------
def clock(due: float, now: float | None = None) -> str:
    """"3:40", "6 o'clock" style, plus "tomorrow" when it is not today (IST)."""
    d, n = datetime.fromtimestamp(due, IST), datetime.fromtimestamp(now or time.time(), IST)
    s = f"{d.hour % 12 or 12}:{d.minute:02d}"
    return s + (" tomorrow" if d.date() > n.date() else "")


def length(seconds: int) -> str:
    """A timer's length as an adjective: "five-minute", "ninety-second", "two-hour"."""
    for unit, n in (("hour", 3600), ("minute", 60), ("second", 1)):
        if seconds % n == 0 and seconds // n < 100:
            return f"{words(seconds // n)}-{unit}"
    return f"{words(seconds // 60)}-minute"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def label(r: dict, now: float | None = None) -> str:
    return f"{length(r.get('seconds', 0))} timer" if r["kind"] == "timer" and not r["text"] else \
        f"{r['text']} at {clock(r['due'], now)}"


def line_set(r: dict, a: str = "sir", now: float | None = None) -> str:
    if r["kind"] == "timer":
        return f"{cap(length(r['seconds']))} timer running, {a}."
    return f"Reminder set, {a}: {r['text']} at {clock(r['due'], now)}."


def line_fire(r: dict, a: str = "sir", late: bool = False) -> str:
    if r["kind"] == "timer" and not r["text"]:
        return f"{cap(a)}, your {length(r['seconds'])} timer is done."
    return f"{cap(a)}, {'a little late, ' if late else ''}a reminder: {r['text']}."


def line_list(rs: list[dict], a: str = "sir", now: float | None = None) -> str:
    if not rs:
        return f"You have no reminders, {a}."
    n = len(rs)
    shown = "; ".join(label(r, now) for r in rs[:2]) + (f"; and {words(n - 2)} more" if n > 2 else "")
    return f"You have {words(n)} reminder{'s' * (n > 1)}, {a}: {shown}."


def line_cancel(r: dict, a: str = "sir") -> str:
    what = "timer" if r["kind"] == "timer" and not r["text"] else f"{r['text']} reminder"
    return f"Cancelled the {what}, {a}."


def line_missed(rs: list[dict]) -> str:
    n = len(rs)
    names = "; ".join(r["text"] or f"{length(r.get('seconds', 0))} timer" for r in rs[:3])
    more = f"; and {words(n - 3)} more" if n > 3 else ""
    return f"While I was off, you missed {words(n)} reminder{'s' * (n > 1)}: {names}{more}."


def line_unclear(a: str = "sir") -> str:
    return f"I couldn't work out when, {a}. Could you say a time?"


def line_which(rs: list[dict], a: str = "sir") -> str:
    return f"Which one, {a}: " + " or ".join(label(r) for r in rs[:3]) + "?"


def line_none(a: str = "sir") -> str:
    return f"I found no reminder like that, {a}."


# ---- the store ----------------------------------------------------------------------
def write_private(path: Path, text: str) -> None:
    """Atomic, owner-only: a temp file in the same folder (0600 from creation), then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class Store:
    """~/.jarvis/reminders.json: [{id, text, due, created, kind, state, seconds}]. state: pending|fired|missed|cancelled."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def save(self, rs: list[dict]) -> None:
        write_private(self.path, json.dumps(rs, indent=1))

    def add(self, text: str, when: When, now: float | None = None) -> dict:
        r = {"id": uuid.uuid4().hex[:8], "text": text.strip().rstrip("."), "due": when.due,
             "created": now or time.time(), "kind": when.kind, "state": "pending", "seconds": when.seconds}
        rs = self.load()
        rs.append(r)
        self.save(rs)
        return r

    def pending(self) -> list[dict]:
        return sorted((r for r in self.load() if r["state"] == "pending"), key=lambda r: r["due"])

    def mark(self, ids: set[str], state: str) -> None:
        rs = self.load()
        for r in rs:
            if r["id"] in ids:
                r["state"] = state
        self.save(rs)

    def match(self, query: str) -> list[dict]:
        """Pending reminders whose text (or "timer") contains the query, by vault.index.norm."""
        q = norm(query)
        rs = self.pending()
        if not q:
            return []
        if q in (norm(r["id"]) for r in rs):
            return [r for r in rs if norm(r["id"]) == q]
        hits = [r for r in rs if q in norm(r["text"]) or (r["kind"] == "timer" and q in norm(
            f"{length(r.get('seconds', 0))} timer"))]
        exact = [r for r in hits if norm(r["text"]) == q]
        return exact if len(exact) == 1 else hits

    def cancel(self, query: str, a: str = "sir") -> dict:
        hits = self.match(query)
        if not hits:
            return {"ok": False, "line1": line_none(a), "matches": []}
        if len(hits) > 1:
            return {"ok": False, "ambiguous": True, "line1": line_which(hits, a), "matches": hits}
        self.mark({hits[0]["id"]}, "cancelled")
        return {"ok": True, "line1": line_cancel(hits[0], a), "cancelled": hits[0]}


def startup_sweep(store: Store, now: float) -> tuple[list[dict], list[dict]]:
    """Overdue at start-up: (late = due within LATE_S, fire now; missed = older, marked missed)."""
    due = [r for r in store.pending() if r["due"] <= now]
    late = [r for r in due if now - r["due"] <= LATE_S]
    missed = [r for r in due if now - r["due"] > LATE_S]
    if missed:
        store.mark({r["id"] for r in missed}, "missed")
    return late, missed
