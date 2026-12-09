"""Usage anomaly detection over the usage ledger (~/.jarvis/usage.db, core/usage.py).

Per metric, two baselines built only from earlier points:
- EWMA mean and variance (alpha 0.1), updated with a winsorised value so one spike does not poison it;
- a rolling robust z-score: (x - median) / (1.4826 * MAD) over the last `window` points.
A point is flagged only when BOTH z-scores reach `z`, the value is at least `min_ratio` times the rolling median,
the metric has at least `min_baseline` earlier points (warm-up), and the metric has not alerted within its cooldown.
Upward spikes only. Detection is a deterministic replay of the ledger, so listing and alerting agree and nothing
is stored except first-audio latency (table `latency`, written by features/usage_anomaly.py from `timings`).
Alerts are a HUD toast and one line in `jarvis usage`; never speech, never an automatic action.
"""
from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path

from core import usage

ROOT = Path(__file__).resolve().parent.parent
FLAG = "usage_anomaly"
DEFAULTS = {
    "z": 4.0,                  # both EWMA z and robust z must reach this
    "min_ratio": 1.5,          # and the value must be >= 1.5x the rolling median
    "alpha": 0.1,              # EWMA weight of the newest point
    "window": 30,              # rolling median/MAD window (points)
    "min_baseline": 10,        # warm-up: earlier points needed for per-query metrics
    "min_baseline_daily": 5,   # warm-up for per-day metrics (days)
    "cooldown_s": 6 * 3600,    # same metric does not alert again within 6 h
    "cooldown_daily_s": 2 * 86400,
    "history_days": 30,        # ledger history replayed for baselines
}
LATENCY_SCHEMA = "CREATE TABLE IF NOT EXISTS latency(ts REAL NOT NULL, day TEXT NOT NULL, session TEXT, " \
                 "first_audio_ms REAL NOT NULL)"

METRICS = {
    "cost_per_query": ("Cost per query", "usd"),
    "input_tokens_per_query": ("Input tokens per query", "tokens"),
    "cache_tokens_per_query": ("Cache tokens per query", "tokens"),
    "first_audio_ms": ("Latency to first audio", "ms"),
    "eleven_credits_per_day": ("ElevenLabs credits per day", "credits"),
}


def label(metric: str) -> tuple[str, str]:
    if metric.startswith("cpu_ms:"):
        return f"Local CPU time ({metric[7:]})", "ms"
    return METRICS.get(metric, (metric, ""))


def fmt(value: float, unit: str) -> str:
    if unit == "usd":
        return f"${value:.2f}" if value >= 0.1 else f"${value:.4f}"
    if unit == "ms":
        return f"{value:.0f} ms"
    return f"{value:,.0f} {unit}".strip()


def message(ev: dict) -> str:
    name, unit = label(ev["metric"])
    return f"{name} jumped to {fmt(ev['value'], unit)}, about {ev['ratio']:.0f}× normal." if ev["ratio"] >= 2 \
        else f"{name} jumped to {fmt(ev['value'], unit)}, about {ev['ratio']:.1f}× normal."


def settings(cfg: dict | None = None) -> dict:
    return {**DEFAULTS, **(cfg or {})}


def flag_enabled(path: Path | None = None) -> tuple[bool, dict]:
    """The feature flag and settings from config/features.json (read directly; the CLI has no daemon)."""
    try:
        entry = json.loads((path or ROOT / "config" / "features.json").read_text()).get("features", {}).get(FLAG, {})
    except (OSError, ValueError):
        return False, settings()
    return bool(entry.get("enabled", False)), settings(entry.get("settings"))


# ---- detection ---------------------------------------------------------------------------------------------------

def detect(series: list[tuple[float, float]], metric: str, cfg: dict | None = None, *, daily: bool = False) -> list[dict]:
    """Replay one time-ordered series [(ts, value)] and return the flagged points."""
    c = settings(cfg)
    z_thr, alpha = float(c["z"]), float(c["alpha"])
    need = int(c["min_baseline_daily" if daily else "min_baseline"])
    cooldown = float(c["cooldown_daily_s" if daily else "cooldown_s"])
    win: deque[float] = deque(maxlen=int(c["window"]))
    mean = var = None
    n, last_alert, out = 0, None, []
    for ts, x in series:
        if x is None or not math.isfinite(x):
            continue
        clipped = x
        if n >= need and mean is not None:
            med = statistics.median(win)
            mad = statistics.median(abs(v - med) for v in win)
            # Floors keep a flat baseline (MAD or variance 0) from turning tiny wobbles into huge z-scores.
            rscale = max(1.4826 * mad, 0.1 * abs(med), 1e-9)
            escale = max(math.sqrt(var), 0.1 * abs(mean), 1e-9)
            rz, ez = (x - med) / rscale, (x - mean) / escale
            ratio = x / med if med > 0 else math.inf
            if rz >= z_thr and ez >= z_thr and ratio >= float(c["min_ratio"]):
                clipped = mean + z_thr * escale
                if last_alert is None or ts - last_alert >= cooldown:
                    last_alert = ts
                    out.append({"metric": metric, "ts": ts, "time": datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
                                "value": x, "baseline": med, "ewma_mean": mean, "z": round(min(rz, ez), 2),
                                "robust_z": round(rz, 2), "ewma_z": round(ez, 2),
                                "ratio": round(ratio, 2) if math.isfinite(ratio) else None, "n": n})
        if mean is None:
            mean, var = x, 0.0
        else:
            diff = clipped - mean
            inc = alpha * diff
            mean += inc
            var = (1 - alpha) * (var + diff * inc)
        win.append(x)
        n += 1
    for ev in out:
        if ev["ratio"] is None:
            ev["ratio"] = math.inf
    return out


# ---- the ledger --------------------------------------------------------------------------------------------------

def open_ro(path: Path | None = None) -> sqlite3.Connection | None:
    p = path or usage.db_path()
    if not p.exists():
        return None
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def _has(con, table: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def series(con: sqlite3.Connection, since: float) -> dict[str, tuple[list[tuple[float, float]], bool]]:
    """metric -> (points, daily)."""
    out: dict[str, tuple[list, bool]] = {}
    q = con.execute("SELECT ts, claude_cost_usd, claude_input_tokens, claude_cache_read_tokens, "
                    "claude_cache_write_5m_tokens, claude_cache_write_1h_tokens, claude_requests FROM queries "
                    "WHERE ts >= ? AND COALESCE(source, '') != 'background' ORDER BY ts, id", (since,)).fetchall()
    out["cost_per_query"] = ([(r["ts"], r["claude_cost_usd"]) for r in q if r["claude_cost_usd"] is not None], False)
    used = [r for r in q if (r["claude_requests"] or 0) > 0]
    out["input_tokens_per_query"] = ([(r["ts"], float(r["claude_input_tokens"] or 0)) for r in used], False)
    out["cache_tokens_per_query"] = ([(r["ts"], float((r["claude_cache_read_tokens"] or 0)
                                                        + (r["claude_cache_write_5m_tokens"] or 0)
                                                        + (r["claude_cache_write_1h_tokens"] or 0))) for r in used],
                                     False)
    if _has(con, "latency"):
        out["first_audio_ms"] = ([(r[0], r[1]) for r in con.execute(
            "SELECT ts, first_audio_ms FROM latency WHERE ts >= ? ORDER BY ts", (since,))], False)
    days = {r[0]: float(r[1] or 0) for r in con.execute(
        "SELECT day, SUM(COALESCE(tts_credits, 0)) FROM queries WHERE ts >= ? GROUP BY day", (since,))}
    if days:  # days with no rows between the first and last are real zero days
        d, end, pts = date.fromisoformat(min(days)), date.fromisoformat(max(days)), []
        while d <= end:
            pts.append((datetime.combine(d, datetime.min.time()).timestamp(), days.get(d.isoformat(), 0.0)))
            d += timedelta(days=1)
        out["eleven_credits_per_day"] = (pts, True)
    for r in con.execute("SELECT q.ts AS ts, l.component AS c, SUM(l.cpu_ms) AS cpu FROM local_usage l JOIN queries q "
                         "ON q.id = l.query_id WHERE q.ts >= ? AND l.cpu_ms IS NOT NULL GROUP BY q.id, l.component "
                         "ORDER BY q.ts", (since,)):
        out.setdefault(f"cpu_ms:{r['c']}", ([], False))[0].append((r["ts"], float(r["cpu"])))
    return out


def scan(days: float = 7, *, path: Path | None = None, cfg: dict | None = None, now: datetime | None = None) -> dict:
    """Replay the ledger read-only and return flagged events from the last `days` days, plus per-metric counts."""
    c = settings(cfg)
    now = now or datetime.now()
    con = open_ro(path)
    if con is None:
        return {"ok": True, "empty": True, "events": [], "metrics": {}}
    try:
        data = series(con, (now - timedelta(days=float(c["history_days"]) + float(days))).timestamp())
    finally:
        con.close()
    cut = (now - timedelta(days=float(days))).timestamp()
    events, metrics = [], {}
    for metric, (pts, daily) in sorted(data.items()):
        found = detect(pts, metric, c, daily=daily)
        metrics[metric] = {"points": len(pts), "daily": daily, "flagged_all": len(found),
                           "warm": len(pts) > int(c["min_baseline_daily" if daily else "min_baseline"])}
        events += [e for e in found if e["ts"] >= cut]
    events.sort(key=lambda e: e["ts"])
    for e in events:
        e["message"] = message(e)
    return {"ok": True, "days": days, "events": events, "metrics": metrics,
            "thresholds": {k: c[k] for k in DEFAULTS}}


def record_latency(first_audio_ms: float, session: str | None = None, ts: float | None = None,
                   path: Path | None = None) -> None:
    """Called by the feature on each `timings` event: speech end -> first reply audio, in ms."""
    from time import time
    ts = time() if ts is None else ts
    con = usage.connect(path)
    try:
        with con:
            con.execute(LATENCY_SCHEMA)
            con.execute("INSERT INTO latency VALUES(?, ?, ?, ?)",
                        (ts, datetime.fromtimestamp(ts).date().isoformat(), session, float(first_audio_ms)))
    finally:
        con.close()


# ---- CLI ---------------------------------------------------------------------------------------------------------

def summary_line(path: Path | None = None) -> str | None:
    """The one line `jarvis usage` prints; None when the flag is off."""
    on, cfg = flag_enabled()
    if not on:
        return None
    try:
        rep = scan(1, path=path, cfg=cfg)
    except (sqlite3.Error, OSError):
        return "Anomalies: ledger unreadable."
    ev = rep["events"]
    if not ev:
        return "Anomalies (24 h): none."
    return f"Anomalies (24 h): {len(ev)}; latest {ev[-1]['time']}: {ev[-1]['message']} (jarvis usage anomalies)"


def render(rep: dict) -> str:
    if rep.get("empty"):
        return "No usage ledger yet."
    lines = [f"Usage anomalies, last {rep['days']:g} days: {len(rep['events'])} flagged "
             f"(z >= {rep['thresholds']['z']}, >= {rep['thresholds']['min_ratio']}x median).",
             "time                 metric                      value          baseline       z (robust/EWMA)"]
    for e in rep["events"]:
        _, unit = label(e["metric"])
        lines.append(f"{e['time']}  {e['metric']:<26}  {fmt(e['value'], unit):<13}  {fmt(e['baseline'], unit):<13}  "
                     f"{e['z']:.1f} ({e['robust_z']:.1f}/{e['ewma_z']:.1f})  {e['ratio']:.1f}x")
    lines.append("Points per metric: " + ", ".join(f"{m} {v['points']}{'' if v['warm'] else ' (warming up)'}"
                                                   for m, v in rep["metrics"].items()))
    return "\n".join(lines)


def cli(days: float = 7, as_json: bool = False) -> int:
    on, cfg = flag_enabled()
    try:
        rep = scan(days, cfg=cfg)
    except (sqlite3.Error, OSError) as exc:
        print(f"usage ledger unreadable: {type(exc).__name__}")
        return 1
    rep["enabled"] = on
    print(json.dumps(rep, indent=2, default=str) if as_json else render(rep)
          + ("" if on else "\n(usage_anomaly feature is off: no toasts.)"))
    return 0
