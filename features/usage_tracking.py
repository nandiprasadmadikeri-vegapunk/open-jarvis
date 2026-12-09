"""Usage & energy tracking: one ledger row per main Claude Code turn (core/usage.py), lengths and counts only.

Window of a query: from `lookback_s` before turn.start (wake word, recording, Scribe, speaker ID) to the row's write,
`settle_s` after turn.end (so the transcript is flushed and the reply's speech request is counted). Speech for a turn
that arrives after the row is written is added to it. Local work outside any window lands in the daily
`background` table. Every handler catches its own errors: tracking never fails or delays a voice turn.
"""
from __future__ import annotations

import asyncio
import time

from core import usage
from core.jarvisd import Feature

DEFAULTS = {"lookback_s": 30.0, "settle_s": 2.5, "cpu_watts": None, "flush_s": 30.0}
MAX_TURNS = 64


def _state(j) -> dict:
    s = j.__dict__.get("_usage_state")
    if s is None:
        s = j.__dict__["_usage_state"] = {"turns": {}, "written": {}, "tts": []}
    return s


def _settings(j) -> dict:
    return {**DEFAULTS, **j.registry.settings("usage_tracking")}


def _fail(j, where: str, exc: Exception) -> None:
    j.log.warning("usage tracking %s failed: %s", where, type(exc).__name__)


def on_turn_start(j, ev) -> None:
    try:
        st, sk, turn = _state(j), ev.get("session") or "-", ev.get("turn")
        if not turn:
            return
        cur = j.turns.get(sk) or {}
        path = usage.transcript_path(ev.get("session"))
        st["turns"][turn] = {
            "session": sk, "turn": turn, "start": time.time(), "voice": bool(cur.get("voice")),
            "source": cur.get("source") or "", "prompt_chars": len(str(cur.get("prompt", ""))),
            "path": path, "offset": path.stat().st_size if path else None, "tts": [],
        }
        while len(st["turns"]) > MAX_TURNS:
            st["turns"].pop(next(iter(st["turns"])))
    except Exception as exc:  # noqa: BLE001
        _fail(j, "turn.start", exc)


def on_usage_report(j, ev) -> None:
    """From the mod, after the turn event and never awaited: Claude Code's turn usage and /cost total."""
    try:
        st, turn, d = _state(j), ev.get("turn"), ev["data"]
        cost = d.get("session_cost_usd")
        cost = float(cost) if isinstance(cost, (int, float)) and cost >= 0 else None
        rec = st["turns"].get(turn)
        if d.get("phase") == "start":
            if rec is not None:
                rec["cost_start"] = cost
            return
        if rec is not None and not rec.get("written"):
            rec["cost_end"] = cost
            if isinstance(d.get("usage"), dict):
                rec["mod_usage"] = d["usage"]
            return
        start = st["written"].get(turn)
        if start is not None and cost is not None:
            j.spawn(asyncio.to_thread(usage.update_query, turn, {"claude_code_cost_usd": cost - start}))
    except Exception as exc:  # noqa: BLE001
        _fail(j, "usage.report", exc)


def record_tts(j, info: dict, meta: dict | None = None) -> None:
    """One synthesis that really produced audio (called by jarvisd's synth). `info`: engine ("elevenlabs"|"piper"),
    chars, model (ElevenLabs model or Piper voice), key (ElevenLabs key name, never its value), reason (why it fell
    back, if it did). ElevenLabs characters are counted only when ElevenLabs actually spoke."""
    try:
        meta = meta or {}
        eleven = info.get("engine") == "elevenlabs"
        chars = int(info.get("chars") or 0) if eleven else 0
        item = {"t": time.time(), "chars": chars, "eleven": eleven, "model": info.get("model") or "",
                "key": info.get("key") if eleven else None,
                "engine": f"{info.get('engine')}:{info.get('model') or ''}", "reason": info.get("reason") or None}
        st, turn = _state(j), meta.get("turn")
        rec = st["turns"].get(turn) if turn else None
        if rec is not None and not rec.get("written"):
            rec["tts"].append(item)
        elif turn and turn in st["written"]:
            fields = {"tts_engine": item["engine"], "tts_fallback_reason": item["reason"]}
            if eleven:
                c = usage.tts_cost(usage.load_pricing(), item["model"], chars)
                fields.update({"add_tts_chars": chars, "add_tts_requests": 1, "tts_model": item["model"],
                               "tts_key": item["key"], **{f"add_{k}": v for k, v in c.items() if v is not None}})
            j.spawn(asyncio.to_thread(usage.update_query, turn, fields))
        else:
            st["tts"].append(item)
            del st["tts"][:-200]
    except Exception as exc:  # noqa: BLE001
        _fail(j, "tts", exc)


def build_row(rec: dict, end: dict, local: dict, tts: list[dict], cpu_watts, pricing: dict) -> tuple[dict, list]:
    """The ledger row for one turn, from what was gathered. Pure: no I/O except the transcript read."""
    row = {"ts": rec.get("start") or end["t"], "session": rec.get("session"), "turn": rec.get("turn"),
           "voice": int(bool(rec.get("voice") or end.get("voice"))), "source": rec.get("source") or "",
           "outcome": end.get("outcome"), "duration_ms": end.get("duration_ms"),
           "prompt_chars": rec.get("prompt_chars"), "answer_chars": end.get("answer_chars")}
    requests, source = [], None
    if rec.get("path") is not None and rec.get("offset") is not None:
        try:
            requests = usage.transcript_requests(rec["path"], rec["offset"], until=end["t"] + 5)
            source = "transcript" if requests else None
        except OSError:
            requests = []
    summed = False
    if not requests and isinstance(rec.get("mod_usage"), dict) and rec["mod_usage"].get("model"):
        requests, source, summed = [{"model": rec["mod_usage"]["model"], "usage": rec["mod_usage"]}], "turn.complete", True
    row.update(usage.claude_summary(requests, pricing, summed=summed))
    if summed:
        row["claude_requests"] = None  # the mod's figure is a sum: how many requests made it is unknown
    row["claude_usage_source"] = source
    if rec.get("cost_start") is not None and rec.get("cost_end") is not None:
        row["claude_code_cost_usd"] = max(0.0, rec["cost_end"] - rec["cost_start"])
    if tts:
        row.update(tts_engine=tts[-1].get("engine"), tts_fallback_reason=tts[-1].get("reason"))
    tts = [i for i in tts if i.get("eleven", True)]  # only ElevenLabs synthesis is billed
    if tts:
        chars = sum(i["chars"] for i in tts)
        row.update(tts_chars=chars, tts_requests=len(tts), tts_model=tts[-1]["model"], tts_key=tts[-1]["key"])
        costs = [usage.tts_cost(pricing, i["model"], i["chars"]) for i in tts]
        for k in ("tts_credits", "tts_cost_usd", "tts_list_usd"):
            vals = [c[k] for c in costs]
            row[k] = None if any(v is None for v in vals) else sum(vals)
    stt = {k: v for k, v in local.items() if k[0] == "stt"}
    if stt:
        audio = sum(a["units"] for a in stt.values())
        model = sorted(stt)[-1][1]
        row.update(stt_audio_s=audio, stt_requests=sum(a["calls"] for a in stt.values()), stt_model=model,
                   **usage.stt_cost(pricing, model, audio))
    rows = usage.local_rows({k: v for k, v in local.items() if k[0] != "stt"}, cpu_watts)
    return row, rows


async def on_turn_end(j, ev) -> None:
    try:
        st, turn, d = _state(j), ev.get("turn"), ev["data"]
        if not turn:
            return
        s = _settings(j)
        done = ev.get("_turn") or {}
        rec = st["turns"].get(turn) or {"session": ev.get("session") or "-", "turn": turn,
                                       "start": done.get("started_at"), "voice": done.get("voice"),
                                       "source": done.get("source"), "prompt_chars": len(str(done.get("prompt", ""))),
                                       "tts": []}
        st["turns"][turn] = rec
        outcome = "superseded" if d.get("superseded") else "aborted" if d.get("aborted") else str(d.get("reason", "answer"))
        end = {"t": time.time(), "outcome": outcome, "voice": bool(d.get("voice")),
               "duration_ms": int(d["duration_ms"]) if isinstance(d.get("duration_ms"), (int, float)) else None,
               "answer_chars": len(str(d.get("answer", "")))}
        await asyncio.sleep(float(s["settle_s"]))
        since = (rec.get("start") or end["t"]) - float(s["lookback_s"])
        rec["written"] = True
        tts = rec["tts"] + [i for i in st["tts"] if i["t"] >= since]
        st["tts"] = [i for i in st["tts"] if i["t"] < since]
        local = usage.METER.take(since=since)
        row, rows = await asyncio.to_thread(build_row, rec, end, local, tts, s["cpu_watts"], usage.load_pricing())
        await asyncio.to_thread(usage.write_query, row, rows)
        st["turns"].pop(turn, None)
        # A /cost report that arrives late can still fill in the row while the start figure is known.
        st["written"][turn] = rec.get("cost_start") if rec.get("cost_end") is None else None
        while len(st["written"]) > MAX_TURNS:
            st["written"].pop(next(iter(st["written"])))
    except Exception as exc:  # noqa: BLE001
        _fail(j, "turn.end", exc)


async def flush(j, now: float | None = None) -> None:
    """Move work older than the lookback window, with no turn open, to the background table."""
    st, s = _state(j), _settings(j)
    now = time.time() if now is None else now
    open_starts = [r["start"] for r in st["turns"].values() if not r.get("written") and r.get("start")]
    cut = min([now - float(s["lookback_s"]), *[t - float(s["lookback_s"]) for t in open_starts]])
    local = usage.METER.take(before=cut)
    stale = [i for i in st["tts"] if i["t"] < cut]
    st["tts"] = [i for i in st["tts"] if i["t"] >= cut]
    if local:
        await asyncio.to_thread(usage.add_background, usage.local_rows(local, s["cpu_watts"]))
    if stale:  # speech outside any query (reminders, the start-up doctor): its own row, so quotas stay whole
        pricing = usage.load_pricing()
        row, _ = build_row({"start": stale[0]["t"], "session": None, "turn": None, "source": "background"},
                           {"t": now, "outcome": "background"}, {}, stale, None, pricing)
        row["claude_cost_status"] = None
        await asyncio.to_thread(usage.write_query, row, [])


async def run(j) -> None:
    usage.METER.enabled = True
    try:
        while True:
            s = _settings(j)
            w = s.get("cpu_watts")
            usage.METER.cpu_watts = float(w) if isinstance(w, (int, float)) and w > 0 else None
            await asyncio.sleep(float(s["flush_s"]))
            try:
                await flush(j)
            except Exception as exc:  # noqa: BLE001
                _fail(j, "flush", exc)
    finally:
        usage.METER.enabled = False


async def self_test(j) -> tuple[bool, str]:
    return True, f"ledger {usage.db_path()}, RAPL {usage.METER.rapl.status}"


FEATURE = Feature(
    id="usage_tracking", label="Usage", description="Per-query token, cost and local energy ledger (counts only)",
    enabled_by_default=False,
    subscribes=("turn.start", "turn.end", "usage.report"),
    handlers={"turn.start": on_turn_start, "turn.end": on_turn_end, "usage.report": on_usage_report,
              },
    settings=dict(DEFAULTS), run=run, self_test=self_test,
)
