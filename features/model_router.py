"""Model router: classify each main turn simple / normal / hard (core/model_router.py) and pick a Claude model.

mode "shadow" (default): only log the choice to the usage ledger (router table in ~/.jarvis/usage.db).
mode "enforce": also keep the choice so the mod's agent.spawn hook can ask POST /route and set the model of
subagents started in that turn. The main turn always stays on the session model.

Learning (core/router_learn.py, setting "learn", default on): each routed turn's raw feature vector (numbers, no
text) is kept in ~/.jarvis/router_learn.db. After a turn ends, if the retrain cooldown has passed and enough new
turns are labelled, a retrain runs once the daemon has been idle for "retrain_idle_s". Retraining only replaces
the classifier; it never changes "mode" or "enabled", and the safety floor stays a hard override in route().
"""
import asyncio
import time

from core import model_router, router_learn, usage
from core.jarvisd import Feature

DEFAULTS = {"mode": "shadow", "voice_only": True, "models": dict(model_router.DEFAULT_MODELS),
            "learn": True, "retrain_idle_s": 120, "retrain_cooldown_s": router_learn.COOLDOWN_S,
            "retrain_min_new": router_learn.MIN_NEW}
MAX_TURNS = 64


def _state(j) -> dict:
    return j.__dict__.setdefault("_router_state", {})


def _learn(j) -> dict:
    return j.__dict__.setdefault("_router_learn", {"last_turn": 0.0, "task": None})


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
        _learn(j)["last_turn"] = time.time()
        if not turn or (s.get("voice_only") and not voice):
            return
        d = await asyncio.to_thread(model_router.route, str(data.get("prompt", "")), s, keep_x=True)
        x = d.pop("x", None)
        st = _state(j)
        st[turn] = d
        while len(st) > MAX_TURNS:
            st.pop(next(iter(st)))
        await asyncio.to_thread(usage.write_route, {
            "ts": time.time(), "session": ev.get("session"), "turn": turn, "voice": int(voice),
            "mode": s.get("mode"), **{k: d[k] for k in ("label", "raw_label", "model", "confidence")},
            "floor": int(d["floor"]),
        })
        if s.get("learn") and x is not None:
            await asyncio.to_thread(router_learn.record, turn, x, voice_id=str(data.get("voice_id") or ""),
                                    floor=d["floor"])
    except Exception as exc:  # noqa: BLE001
        j.log.warning("model router failed: %s", type(exc).__name__)


async def idle_retrain(j, s: dict, sleep=asyncio.sleep) -> dict | None:
    """Wait for idle, then retrain if due. Never touches mode/enabled."""
    lt = _learn(j)
    idle = float(s.get("retrain_idle_s", 120))
    while True:
        await sleep(idle)
        if time.time() - lt["last_turn"] >= idle:
            break
    rows = await asyncio.to_thread(router_learn.collect)
    n = sum(1 for r in rows if r.get("label") and r.get("x") is not None)
    if not router_learn.due(time.time(), n, cooldown_s=float(s.get("retrain_cooldown_s", router_learn.COOLDOWN_S)),
                            min_new=int(s.get("retrain_min_new", router_learn.MIN_NEW))):
        return None
    res = await asyncio.to_thread(router_learn.retrain, learned=rows, reason="idle")
    j.log.info("model router retrained on %d real turns", res["n_real"])
    return res


async def on_turn_end(j, ev) -> None:
    try:
        s = settings(j)
        lt = _learn(j)
        if not s.get("learn") or (lt["task"] and not lt["task"].done()):
            return
        async def run():
            try:
                await idle_retrain(j, s)
            except Exception as exc:  # noqa: BLE001
                j.log.warning("model router retrain failed: %s", type(exc).__name__)
        lt["task"] = asyncio.get_running_loop().create_task(run())
    except Exception as exc:  # noqa: BLE001
        j.log.warning("model router learning failed: %s", type(exc).__name__)


FEATURE = Feature(
    id="model_router",
    label="Model router",
    description="Labels each request simple/normal/hard and picks Haiku/Sonnet/Opus (shadow mode logs only)",
    enabled_by_default=False,
    subscribes=("turn.start", "turn.end"),
    handlers={"turn.start": on_turn_start, "turn.end": on_turn_end},
    settings=DEFAULTS,
)
