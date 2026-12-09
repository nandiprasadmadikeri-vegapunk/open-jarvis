"""Model router: classify each main turn simple / normal / hard (core/model_router.py) and pick a Claude model.

mode "shadow" (default): only log the choice to the usage ledger (router table in ~/.jarvis/usage.db).
mode "enforce": also keep the choice so the mod's agent.spawn hook can ask POST /route and set the model of
subagents started in that turn. The main turn always stays on the session model.
"""
import asyncio
import time

from core import model_router, usage
from core.jarvisd import Feature

DEFAULTS = {"mode": "shadow", "voice_only": True, "models": dict(model_router.DEFAULT_MODELS)}
MAX_TURNS = 64


def _state(j) -> dict:
    return j.__dict__.setdefault("_router_state", {})


def settings(j) -> dict:
    return {**DEFAULTS, **j.registry.settings("model_router")}


def decision(j, turn: str) -> dict | None:
    """The kept choice for a turn, only in enforce mode while the feature is enabled."""
    if not j.registry.enabled("model_router") or settings(j).get("mode") != "enforce":
        return None
    return _state(j).get(turn)


async def on_turn_start(j, ev) -> None:
    try:
        turn, data = ev.get("turn"), ev.get("data") or {}
        voice = bool(data.get("voice"))
        s = settings(j)
        if not turn or (s.get("voice_only") and not voice):
            return
        d = await asyncio.to_thread(model_router.route, str(data.get("prompt", "")), s)
        st = _state(j)
        st[turn] = d
        while len(st) > MAX_TURNS:
            st.pop(next(iter(st)))
        await asyncio.to_thread(usage.write_route, {
            "ts": time.time(), "session": ev.get("session"), "turn": turn, "voice": int(voice),
            "mode": s.get("mode"), **{k: d[k] for k in ("label", "raw_label", "model", "confidence")},
            "floor": int(d["floor"]),
        })
    except Exception as exc:  # noqa: BLE001
        j.log.warning("model router failed: %s", type(exc).__name__)


FEATURE = Feature(
    id="model_router",
    label="Model router",
    description="Labels each request simple/normal/hard and picks Haiku/Sonnet/Opus (shadow mode logs only)",
    enabled_by_default=False,
    subscribes=("turn.start",),
    handlers={"turn.start": on_turn_start},
    settings=DEFAULTS,
)
