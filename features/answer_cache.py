"""Semantic answer cache, shadow wiring (core/answer_cache.py).

turn.start: look the prompt up (shadow: log and count only). tool.pre/tool.post: mark the turn as a tool action.
turn.end: store a completed, tool-free, non-time-sensitive answer. Serving a cached answer instead of a Claude turn
is not wired: Claude Code always answers. The daemon only sends events to enabled features, so the feature flag
`enabled` turns the wiring on and `settings.mode` picks "shadow" (default: log and count) or "serve" (lookup
returns the match, counted as `hit`).
Every handler catches its own errors.
"""
from __future__ import annotations

import asyncio

from core.answer_cache import AnswerCache
from core.jarvisd import Feature

DEFAULTS = {"mode": "shadow", "threshold": 0.95, "ttl_s": 21600, "max_entries": 256}


def _cache(j) -> AnswerCache:
    c = j.__dict__.get("_answer_cache")
    s = {**DEFAULTS, **j.registry.settings("answer_cache")}
    if c is None:
        c = j.__dict__["_answer_cache"] = AnswerCache()
        j.__dict__["_answer_cache_tools"] = set()
    c.enabled = s["mode"] == "serve"  # "shadow": match, log and count, never return an answer
    c.threshold, c.ttl_s, c.max_entries = float(s["threshold"]), float(s["ttl_s"]), int(s["max_entries"])
    return c


async def on_turn_start(j, ev) -> None:
    try:
        cache, sk = _cache(j), ev.get("session") or "-"
        j.__dict__["_answer_cache_tools"].discard(sk)
        prompt = str(ev.get("data", {}).get("prompt", "")).strip().removeprefix("🎙").strip().split("\n\n", 1)[0]
        if prompt:
            await asyncio.to_thread(cache.lookup, prompt)
    except Exception as exc:  # noqa: BLE001
        j.log.warning("answer cache lookup failed: %s", type(exc).__name__)


def on_tool(j, ev) -> None:
    try:
        _cache(j)
        j.__dict__["_answer_cache_tools"].add(ev.get("session") or "-")
    except Exception:  # noqa: BLE001
        pass


async def on_turn_end(j, ev) -> None:
    try:
        cache, sk, turn = _cache(j), ev.get("session") or "-", ev.get("_turn")
        tools = j.__dict__["_answer_cache_tools"]
        used = sk in tools
        tools.discard(sk)
        if not turn or turn.get("aborted") or turn.get("superseded") or turn.get("reason") != "answer":
            return
        await asyncio.to_thread(cache.store, str(turn.get("prompt", "")), str(turn.get("answer", "")), tool_used=used)
    except Exception as exc:  # noqa: BLE001
        j.log.warning("answer cache store failed: %s", type(exc).__name__)


FEATURE = Feature(
    id="answer_cache",
    description="Semantic answer cache for stable facts (settings.mode shadow: log and count only)",
    enabled_by_default=False,
    label="Answer cache",
    subscribes=("turn.start", "turn.end", "tool.pre", "tool.post"),
    handlers={"turn.start": on_turn_start, "turn.end": on_turn_end, "tool.pre": on_tool, "tool.post": on_tool},
    settings=dict(DEFAULTS),
)
