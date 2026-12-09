"""Usage anomaly detection: core/anomaly.py and features/usage_anomaly.py, on synthetic ledgers."""
import random
import sqlite3
from datetime import datetime, timedelta

import pytest

from core import anomaly, usage

T0 = datetime(2026, 12, 1, 9).timestamp()


def noisy(n, base=0.08, jitter=0.1, seed=1):
    r = random.Random(seed)
    return [(T0 + i * 600, base * (1 + r.uniform(-jitter, jitter))) for i in range(n)]


def test_detects_spike():
    s = noisy(40) + [(T0 + 40 * 600, 0.40)]
    ev = anomaly.detect(s, "cost_per_query")
    assert len(ev) == 1 and ev[0]["value"] == 0.40
    assert ev[0]["z"] >= 4 and 4 <= ev[0]["ratio"] <= 6
    assert anomaly.message(ev[0]) == "Cost per query jumped to $0.40, about 5× normal."


def test_ignores_slow_trend():
    r = random.Random(2)
    s = [(T0 + i * 600, 0.05 * 1.01 ** i * (1 + r.uniform(-0.05, 0.05))) for i in range(300)]  # ~20x over the run
    assert anomaly.detect(s, "cost_per_query") == []


def test_ignores_small_wobble_on_flat_baseline():
    s = [(T0 + i, 100.0) for i in range(30)] + [(T0 + 30, 120.0)]
    assert anomaly.detect(s, "x") == []


def test_warm_up():
    s = noisy(5) + [(T0 + 5 * 600, 1.0)]
    assert anomaly.detect(s, "cost_per_query") == []
    s = noisy(10) + [(T0 + 10 * 600, 1.0)]
    assert len(anomaly.detect(s, "cost_per_query")) == 1


def test_cooldown():
    s = noisy(40)
    s += [(T0 + 40 * 600, 1.0), (T0 + 41 * 600, 1.0)]  # 10 min apart: second suppressed
    s += [(T0 + 41 * 600 + 7 * 3600, 1.0)]              # after 6 h: alerts again
    ev = anomaly.detect(s, "cost_per_query")
    assert [e["ts"] for e in ev] == [T0 + 40 * 600, T0 + 41 * 600 + 7 * 3600]


def _ledger(path, costs, credits_by_day=None):
    con = usage.connect(path)
    with con:
        for i, (ts, c) in enumerate(costs):
            cur = con.execute("INSERT INTO queries(ts, day, turn, source, claude_cost_usd, claude_requests, "
                              "claude_input_tokens, claude_cache_read_tokens, tts_credits) VALUES(?,?,?,?,?,?,?,?,?)",
                              (ts, datetime.fromtimestamp(ts).date().isoformat(), f"t{i}", "typed", c, 1,
                               1000, 20000, 0))
            con.execute("INSERT INTO local_usage(query_id, component, calls, wall_ms, cpu_ms) VALUES(?,?,?,?,?)",
                        (cur.lastrowid, "embeddings", 1, 50, 40 if c < 0.2 else 4000))
        for day, cr in (credits_by_day or {}).items():
            con.execute("INSERT INTO queries(ts, day, source, tts_credits) VALUES(?,?,?,?)",
                        (datetime.fromisoformat(day + "T12:00").timestamp(), day, "background", cr))
    con.close()


def test_scan_real_shape_and_read_only(tmp_path):
    now = datetime.fromtimestamp(T0) + timedelta(days=1)
    p = tmp_path / "usage.db"
    _ledger(p, noisy(40) + [(T0 + 40 * 600, 0.40)],
            {(datetime(2026, 11, 20) + timedelta(days=i)).date().isoformat(): 500.0 for i in range(10)}
            | {"2026-11-30": 6000.0})
    before = p.read_bytes()
    rep = anomaly.scan(7, path=p, now=now)
    assert p.read_bytes() == before
    metrics = {e["metric"] for e in rep["events"]}
    assert {"cost_per_query", "cpu_ms:embeddings", "eleven_credits_per_day"} <= metrics
    assert "input_tokens_per_query" not in metrics
    assert "Usage anomalies" in anomaly.render(rep)


def test_latency_table(tmp_path):
    p = tmp_path / "usage.db"
    for i in range(20):
        anomaly.record_latency(900 + (i % 3) * 20, "s", ts=T0 + i, path=p)
    anomaly.record_latency(5000, "s", ts=T0 + 20, path=p)
    rep = anomaly.scan(7, path=p, now=datetime.fromtimestamp(T0 + 60))
    assert [e["metric"] for e in rep["events"]] == ["first_audio_ms"]


def test_missing_ledger(tmp_path):
    assert anomaly.scan(7, path=tmp_path / "none.db")["empty"]


async def test_feature_toasts_once(tmp_path, monkeypatch):
    from features import usage_anomaly
    p = tmp_path / "usage.db"
    _ledger(p, [(t + 0.0, c) for t, c in noisy(30)])
    monkeypatch.setattr(usage, "db_path", lambda: p)
    emitted = []

    class J:
        log = __import__("logging").getLogger("t")

        class registry:
            @staticmethod
            def settings(fid):
                return {}

        def emit(self, t, d=None, **kw):
            emitted.append((t, d))

    j = J()
    usage_anomaly._state(j)["since"] = 0
    now = datetime.now().timestamp()
    _ledger_add = sqlite3.connect(p)
    with _ledger_add:
        rows = [(now - 3600 + i * 60, 0.08) for i in range(15)] + [(now - 10, 0.5)]
        for i, (ts, c) in enumerate(rows):
            _ledger_add.execute("INSERT INTO queries(ts, day, turn, source, claude_cost_usd, claude_requests) "
                                "VALUES(?,?,?,?,?,1)", (ts, datetime.fromtimestamp(ts).date().isoformat(),
                                                        f"n{i}", "typed", c))
    _ledger_add.close()
    new = await usage_anomaly.check(j)
    again = await usage_anomaly.check(j)
    assert [e["metric"] for e in new] == ["cost_per_query"] and again == []
    assert emitted == [("ui.toast", {"text": new[0]["message"], "kind": "usage_anomaly"})]
