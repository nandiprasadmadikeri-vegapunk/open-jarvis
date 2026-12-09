"""F13 Guard voice: speak the guard's pending question, and tell the HUD so it can show Confirm.

hooks/guard.py (a classic PreToolUse hook, no jarvisd) writes ~/.jarvis/guard/pending.json when it stops an
irreversible call. This watches that file: a new question is spoken at guard priority (it cuts a reply or
narration), even on typed turns, unless muted; `guard.pending` / `guard.resolved` drive the HUD's Confirm button.
The sentence is the guard's fixed template; nothing here writes a token (only the input path does).
"""
from __future__ import annotations

import asyncio
import json
import time

from core.jarvisd import HOME, Feature

POLL_S = 0.3
TTL_S = 60.0  # as config/guard.json pending_ttl_s: an older question is no longer confirmable


def pending_path():
    return HOME / "guard" / "pending.json"


def read() -> dict | None:
    try:
        p = json.loads(pending_path().read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(p, dict) or time.time() - float(p.get("ts", 0)) > TTL_S:
        return None
    return p


def check(j) -> None:
    """One look at pending.json: announce a new question once, and say when it is gone."""
    p, last = read(), getattr(j, "_guard_seen", None)
    key = (p["hash"], p["ts"]) if p else None
    if key == last:
        return
    j._guard_seen = key
    if last is not None and (key is None or key[0] != last[0]):
        j.emit("guard.resolved", {"hash": last[0]}, session=j.active_session)
    if p is None:
        return
    sentence = str(p.get("sentence", ""))[:300]
    j.emit("guard.pending", {"hash": p["hash"], "sentence": sentence}, session=j.active_session)
    if not j.muted and j.registry.enabled("voice_out") and sentence:
        j.emit("speak.request", {"text": sentence, "priority": "guard"}, session=j.active_session)


async def run(j) -> None:
    while True:
        try:
            check(j)
        except Exception:  # one bad read never ends the watch
            j.log.exception("guard_voice check failed")
        await asyncio.sleep(POLL_S)


FEATURE = Feature(
    id="guard_voice", label="Guard voice", enabled_by_default=True,
    description="Speak the guard's question about an irreversible action and show Confirm in the HUD",
    run=run,
)
