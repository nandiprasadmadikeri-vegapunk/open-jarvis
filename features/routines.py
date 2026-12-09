"""Routine suggestions: learn recurring requests (core/routines.py) and, only when `suggest` is on, offer them.

Learning stores intent keys, never transcripts, and runs on a background thread. Offers are a toast (one spoken
line per window only when `speak` is on). Nothing is ever run automatically.
"""
from __future__ import annotations

import asyncio

from core import routines as R
from core.jarvisd import Feature

TICK_S = 300.0
_LEARNER: R.Learner | None = None


def learner() -> R.Learner:
    global _LEARNER
    if _LEARNER is None:
        _LEARNER = R.Learner()
    return _LEARNER


def _cfg(j) -> dict:
    try:
        return {**R.DEFAULTS, **j.registry.settings(R.FEATURE_ID)}
    except Exception:  # noqa: BLE001
        return dict(R.DEFAULTS)


def _offer_fn(j, cfg: dict):
    loop = asyncio.get_event_loop()

    def offer(p: dict) -> None:
        line = R.offer(p, getattr(j, "address", "sir"))

        def send():
            j.emit("ui.toast", {"text": line})
            if cfg.get("speak") and not j.muted:
                j.emit("speak.request", {"text": line, "priority": "reply"}, session=j.active_session)
        loop.call_soon_threadsafe(send)
    return offer


def on_prompt(j, ev: dict) -> None:
    try:
        text = str((ev.get("data") or {}).get("text", ""))
        if text:
            cfg = _cfg(j)
            learner().observe(text, ev.get("session"), cfg, _offer_fn(j, cfg) if cfg.get("suggest") else None)
    except Exception:  # noqa: BLE001
        R.log.warning("routines: observe failed", exc_info=True)


async def run(j) -> None:
    while True:
        await asyncio.sleep(TICK_S)
        cfg = _cfg(j)
        if cfg.get("suggest"):
            learner().submit(learner().tick, cfg, _offer_fn(j, cfg))


async def self_test(j):
    try:
        learner().store()
    except Exception as exc:  # noqa: BLE001
        return False, f"routine store unavailable: {exc}"
    return True, "learning request routines (intent keys only); `jarvis routines` lists them"


FEATURE = Feature(
    id="routines", label="Routine suggestions", enabled_by_default=False, self_test=self_test, run=run,
    description="Learns recurring requests by hour-of-week and sequence (no transcripts); offers them only when "
                "settings.suggest is true, never acts",
    subscribes=("voice.prompt",), handlers={"voice.prompt": on_prompt}, settings=dict(R.DEFAULTS),
)
