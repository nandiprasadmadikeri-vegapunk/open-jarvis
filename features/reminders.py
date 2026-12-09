"""Reminders and timers: Claude sets them with the `jarvis remind` CLI; this loop speaks them when due.

jarvisd is the only writer of ~/.jarvis/reminders.json (the CLI goes through its /reminders route).
"""
from __future__ import annotations

import asyncio
import contextlib
import time

from core import reminders as R
from core.jarvisd import HOME, Feature

TICK_S = 30.0  # the loop never sleeps longer than this

SYSTEM = (
    "Reminders and timers: when I ask to be reminded of something or for a timer, run "
    "`jarvis remind add \"<when>\" \"<text>\"` (when: my own words, e.g. \"in 20 minutes\", \"at 6 pm\", "
    "\"tomorrow at 9\", \"5-minute timer\"; text empty for a bare timer). "
    "To hear them: `jarvis remind list`. To cancel: `jarvis remind cancel \"<query>\"`. "
    "Each prints JSON. Confirm a reminder only after the tool reports success, using its exact time and date. "
    "If a time is ambiguous or the tool asks when or which one, ask me and wait. Never write the reminders file yourself."
)


def store() -> R.Store:
    return R.Store(HOME / "reminders.json")


def announce(j, line: str) -> None:
    """Always a toast; spoken at reminder priority unless muted. Sleep ("go to sleep") does not silence it."""
    j.emit("ui.toast", {"text": line})
    if not j.muted:
        j.emit("speak.request", {"text": line, "priority": "reminder"}, session=j.active_session)


def fire_due(j, s: R.Store, now: float) -> int:
    due = [r for r in s.pending() if r["due"] <= now]
    if due:
        s.mark({r["id"] for r in due}, "fired")
        for r in due:
            announce(j, R.line_fire(r, j.address))
    return len(due)


def startup(j, s: R.Store, now: float) -> None:
    late, missed = R.startup_sweep(s, now)
    if late:
        s.mark({r["id"] for r in late}, "fired")
        for r in late:
            announce(j, R.line_fire(r, j.address, late=True))
    if missed:
        announce(j, R.line_missed(missed))


async def run(j) -> None:
    s = store()
    startup(j, s, time.time())
    while True:
        fire_due(j, s, time.time())
        nxt = s.pending()
        wait = TICK_S if not nxt else max(0.0, min(TICK_S, nxt[0]["due"] - time.time()))
        j.reminders_changed.clear()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(j.reminders_changed.wait(), wait)


async def self_test(j):
    from datetime import datetime
    now = datetime(2026, 1, 1, 12, 0, tzinfo=R.IST)
    ok = R.parse_when("in 20 minutes", now) is not None and R.parse_when("whenever", now) is None
    return ok, "time parser ok" if ok else "time parser broken"


FEATURE = Feature(id="reminders", label="Reminders", description="Spoken reminders and timers",
                  instructions=SYSTEM, self_test=self_test, run=run)
