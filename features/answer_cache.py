"""Semantic answer cache, shadow wiring (core/answer_cache.py).

turn.start: look the prompt up (shadow: log and count only). tool.pre/tool.post: mark the turn as a tool action.
turn.end: store a completed, tool-free, non-time-sensitive answer. Serving a cached answer instead of a Claude turn
happens in the daemon's voice path (jarvisd.hear -> `serve_voice`), before the prompt reaches Claude Code: a voice
question with a confident hit is spoken from the cache and never submitted. Typed turns cannot be skipped (the mod's
prompt.submit hook may add context but not cancel a prompt), so they are only looked up and counted. The daemon only sends events to enabled features, so the feature flag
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


SPOKEN_MAX = 400  # a served answer speaks its lead paragraph only; the toast carries the full text


def _saved_tokens(question: str, answer: str) -> int:
    """Rough tokens a skipped Claude turn would have cost (chars/4 of prompt + answer; the system prompt and
    context are not counted, so this is a lower bound). Labelled an estimate in the ledger."""
    return max(1, (len(question) + len(answer)) // 4)


def serve_voice(j, text: str, session: str | None) -> bool:
    """Serve mode only: speak a cached stable-fact answer in place of a Claude turn. True when served (the caller
    must then not emit voice.prompt). Never raises; any problem means the prompt goes to Claude as usual."""
    try:
        if not j.registry.enabled("answer_cache"):
            return False
        cache = _cache(j)
        if not cache.enabled:
            return False
        checked = j.__dict__.setdefault("_answer_cache_checked", [])
        checked.append(text.strip())
        del checked[:-8]
        found = cache.lookup(text)
        if not found:
            return False
        answer = str(found["answer"]).strip()
        lead = answer.split("\n\n", 1)[0].strip()[:SPOKEN_MAX]
        minutes = max(1, round(found["age_s"] / 60))
        j.emit("speak.request", {"text": lead, "priority": "reply", "voice": True, "cached": True}, session=session)
        j.emit("ui.toast", {"text": f"Answered from cache (asked {minutes} min ago, match {found['score']:.2f}): "
                                    f"{answer[:600]}"}, session=session)
        try:
            from core.usage import METER
            METER.add("answer_cache", "served", units=1)
            METER.add("answer_cache", "saved_tokens_est", units=_saved_tokens(text, answer))
        except Exception:  # noqa: BLE001
            pass
        j.log.info("answer cache served score=%.3f age_s=%.0f", found["score"], found["age_s"])
        return True
    except Exception as exc:  # noqa: BLE001
        j.log.warning("answer cache serve failed: %s", type(exc).__name__)
        return False


async def on_turn_start(j, ev) -> None:
    try:
        cache, sk = _cache(j), ev.get("session") or "-"
        j.__dict__["_answer_cache_tools"].discard(sk)
        prompt = str(ev.get("data", {}).get("prompt", "")).strip().removeprefix("🎙").strip().split("\n\n", 1)[0]
        checked = j.__dict__.get("_answer_cache_checked") or []
        if prompt in checked:  # serve mode already looked this voice prompt up in hear(); don't count it twice
            checked.remove(prompt)
            return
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
