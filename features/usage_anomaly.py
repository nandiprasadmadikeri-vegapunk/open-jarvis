"""Usage anomaly alerts (core/anomaly.py): a HUD toast for a new spike, never speech, never an automatic action.

Records first-audio latency from `timings` into usage.db's `latency` table, re-scans the ledger a few seconds after
each turn ends (after usage_tracking writes its row) and every `check_s`. Only events newer than daemon start are
toasted, and each one once; the replay's own cooldown stops repeats across events.
"""
from __future__ import annotations

import asyncio
import time

from core import anomaly
from core.jarvisd import Feature

DEFAULTS = {**anomaly.DEFAULTS, "check_s": 600.0, "after_turn_s": 6.0}


def _state(j) -> dict:
    s = j.__dict__.get("_anomaly_state")
    if s is None:
        s = j.__dict__["_anomaly_state"] = {"since": time.time(), "seen": set()}
    return s


def _settings(j) -> dict:
    return {**DEFAULTS, **j.registry.settings("usage_anomaly")}


async def check(j) -> list[dict]:
    st, s = _state(j), _settings(j)
    try:
        rep = await asyncio.to_thread(anomaly.scan, 1, cfg=s)
    except Exception as exc:  # noqa: BLE001
        j.log.warning("usage anomaly scan failed: %s", type(exc).__name__)
        return []
    new = [e for e in rep["events"] if e["ts"] >= st["since"] and (e["metric"], e["ts"]) not in st["seen"]]
    for e in new:
        st["seen"].add((e["metric"], e["ts"]))
        j.emit("ui.toast", {"text": e["message"], "kind": "usage_anomaly"})
    return new


def on_timings(j, ev) -> None:
    try:
        total = (ev.get("data") or {}).get("total")
        if isinstance(total, (int, float)) and total >= 0:
            j.spawn(asyncio.to_thread(anomaly.record_latency, float(total), ev.get("session")))
    except Exception as exc:  # noqa: BLE001
        j.log.warning("usage anomaly latency failed: %s", type(exc).__name__)


async def on_turn_end(j, ev) -> None:
    await asyncio.sleep(float(_settings(j)["after_turn_s"]))
    await check(j)


async def run(j) -> None:
    while True:
        await asyncio.sleep(float(_settings(j)["check_s"]))
        await check(j)


FEATURE = Feature(
    id="usage_anomaly", label="Usage alerts",
    description="Toast when cost, tokens, latency, credits or local CPU spike above their baseline (no speech)",
    enabled_by_default=False,
    subscribes=("timings", "turn.end"),
    handlers={"timings": on_timings, "turn.end": on_turn_end},
    settings=dict(DEFAULTS), run=run,
)
