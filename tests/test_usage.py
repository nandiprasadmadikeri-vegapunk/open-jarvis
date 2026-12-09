"""Usage & energy ledger: core/usage.py, features/usage_tracking.py, `jarvis usage`, HUD /api/usage."""
import asyncio
import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from core import usage
from core.jarvisd import Jarvis, Registry, event

PRICING = json.loads((Path(__file__).resolve().parent.parent / "config" / "pricing.json").read_text())


@pytest.fixture
def db(tmp_path):
    return tmp_path / "usage.db"


@pytest.fixture
def meter():
    m = usage.Meter()
    m.enabled = True
    m._rapl = usage.Rapl(Path("/nonexistent"))
    return m


# ---- RAPL ------------------------------------------------------------------------------------------------

def _zone(base, name, energy, max_uj=1000, mode=0o644):
    d = base / name
    d.mkdir()
    (d / "name").write_text("package-0\n" if ":" not in name[11:] else "core\n")
    (d / "max_energy_range_uj").write_text(str(max_uj))
    (d / "energy_uj").write_text(str(energy))
    os.chmod(d / "energy_uj", mode)
    return d


def test_rapl_reads_package_zones_and_handles_wraparound(tmp_path):
    z = _zone(tmp_path, "intel-rapl:0", 900)
    _zone(tmp_path, "intel-rapl:0:0", 5)  # the core domain: inside the package figure, not added again
    r = usage.Rapl(tmp_path)
    assert r.status == "readable" and len(r.zones) == 1
    before = r.read()
    (z / "energy_uj").write_text("100")  # wrapped past max 1000: 900 -> 1000 -> 100 is 200 uJ
    assert r.joules(before, r.read()) == pytest.approx(200 / 1e6)
    assert usage.Rapl.delta_uj(900, 100, 0) is None  # no range known: unknowable, never guessed


def test_rapl_unreadable_is_reported_never_forced(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads anything")
    z = _zone(tmp_path, "intel-rapl:0", 900, mode=0)
    r = usage.Rapl(tmp_path)
    assert r.status == "unreadable" and r.read() is None
    assert stat.S_IMODE((z / "energy_uj").stat().st_mode) == 0  # permissions untouched
    assert usage.Rapl(tmp_path / "absent").status == "absent"


# ---- meter and energy ------------------------------------------------------------------------------------

def test_meter_off_is_a_noop_and_on_records_wall_and_cpu(meter):
    off = usage.Meter()
    with off.measure("whisper", "m"):
        pass
    assert off.bins == {}
    with meter.measure("whisper", "m", units=1.5):
        sum(range(20000))
    got = meter.take()
    a = got[("whisper", "m")]
    assert a["calls"] == 1 and a["units"] == 1.5 and a["wall_s"] > 0 and a["cpu_s"] >= 0
    assert meter.take() == {}


def test_measure_never_hides_the_callers_exception(meter):
    with pytest.raises(ValueError):
        with meter.measure("embeddings"):
            raise ValueError("boom")
    assert meter.take()[("embeddings", "")]["calls"] == 1


def test_take_splits_by_window(meter):
    meter.add("wake_word", "w", cpu_s=0.1, at=100)
    meter.add("wake_word", "w", cpu_s=0.2, at=200)
    assert meter.take(before=150)[("wake_word", "w")]["cpu_s"] == pytest.approx(0.1)
    assert meter.take(since=150)[("wake_word", "w")]["cpu_s"] == pytest.approx(0.2)


def test_energy_methods_are_flagged():
    a = {"calls": 2, "rapl_calls": 2, "rapl_j": 3.0, "unmeasured_cpu_s": 0.0}
    assert usage.energy_of(a, None) == (3.0, "rapl")
    b = {"calls": 2, "rapl_calls": 0, "rapl_j": 0.0, "unmeasured_cpu_s": 2.0}
    assert usage.energy_of(b, None) == (None, "unmeasured")
    assert usage.energy_of(b, 5) == (10.0, "estimated")
    c = {"calls": 2, "rapl_calls": 1, "rapl_j": 1.0, "unmeasured_cpu_s": 1.0}
    assert usage.energy_of(c, 2) == (3.0, "rapl+estimated")
    assert usage.energy_of(c, None) == (1.0, "partial")


# ---- Claude usage ------------------------------------------------------------------------------------------

def _line(mid, model="claude-opus-5-5", side=False, ts="2026-12-08T10:00:00Z", **u):
    usage_ = {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 1000,
              "cache_creation_input_tokens": 100,
              "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100}, **u}
    return json.dumps({"type": "assistant", "isSidechain": side, "timestamp": ts,
                       "message": {"id": mid, "model": model, "usage": usage_,
                                   "content": [{"type": "text", "text": "private words"}]}}) + "\n"


def test_transcript_requests_dedupe_skip_sidechain_synthetic_and_respect_offset(tmp_path):
    p = tmp_path / "s.jsonl"
    old = _line("m0")
    p.write_text(old + '{"type":"user","message":{"content":"x"}}\n' + _line("m1") + _line("m1") + _line("m2", side=True)
                 + _line("m3", model="<synthetic>") + '{"type":"assistant", broken\n' + _line("m4", ts="2030-01-01T00:00:00Z"))
    reqs = usage.transcript_requests(p, len(old), until=usage._ts("2026-12-08T10:00:05Z"))
    assert len(reqs) == 1 and reqs[0]["model"] == "claude-opus-5-5"
    assert "private words" not in json.dumps(reqs)


def test_transcript_path_only_for_safe_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "projects" / "-x").mkdir(parents=True)
    f = tmp_path / "projects" / "-x" / "abc-123-def.jsonl"
    f.write_text("")
    assert usage.transcript_path("abc-123-def") == f
    assert usage.transcript_path("../etc") is None and usage.transcript_path("*") is None
    assert usage.transcript_path("nope-0000") is None


def test_pricing_per_request_tiers_fast_and_unknown():
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert usage.price_request(PRICING, "claude-opus-5-5", u) == (pytest.approx(24.0), "priced")
    small = {"input_tokens": 1000, "output_tokens": 1000}
    assert usage.price_request(PRICING, "claude-haiku-5-5", small)[0] == pytest.approx((1000 * 0.10 + 1000 * 0.50) / 1e6)
    big = {"input_tokens": 10, "cache_read_input_tokens": 200_000, "output_tokens": 0}
    assert usage.price_request(PRICING, "claude-haiku-5-5", big)[0] == pytest.approx((10 * 0.5 + 200_000 * 0.05) / 1e6)
    assert usage.price_request(PRICING, "claude-haiku-5-5", big, summed=True)[1] == "lower_bound"
    fast = {"input_tokens": 1_000_000, "output_tokens": 0, "speed": "fast"}
    assert usage.price_request(PRICING, "claude-opus-5-5", fast)[0] == pytest.approx(8.0)
    assert usage.price_request(PRICING, "claude-sonnet-5-5", fast) == (None, "unknown_price")
    assert usage.price_request(PRICING, "claude-unknown-9", u) == (None, "unknown_price")
    cw = {"input_tokens": 0, "cache_creation_input_tokens": 1_000_000,
          "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1_000_000}}
    assert usage.price_request(PRICING, "claude-opus-5-5", cw)[0] == pytest.approx(8.0)
    assert usage.price_request(PRICING, "claude-opus-5-5", {**u, "inference_geo": "us"})[0] == pytest.approx(26.4)


def test_every_price_has_a_source_and_date():
    for section in ("anthropic", "elevenlabs"):
        assert PRICING[section]["source"].startswith("https://") and PRICING[section]["accessed"]


def test_elevenlabs_free_plan_costs_zero_but_counts_credits():
    c = usage.tts_cost(PRICING, "eleven_flash_v2_5", 1000)
    assert c == {"tts_credits": 500.0, "tts_list_usd": pytest.approx(0.04), "tts_cost_usd": 0.0}
    assert usage.tts_cost(PRICING, "mystery", 10)["tts_credits"] is None
    s = usage.stt_cost(PRICING, "scribe_v3", 3600)
    assert s["stt_cost_usd"] == 0.0 and s["stt_list_usd"] == pytest.approx(0.20)


# ---- ledger and reports --------------------------------------------------------------------------------------

def test_ledger_is_owner_only_and_reports(db, monkeypatch):
    import time
    qid = usage.write_query({"ts": time.time(), "turn": "T1", "voice": 1, "claude_cost_usd": 0.01,
                             "claude_cost_status": "priced", "tts_chars": 40, "tts_key": "fourth", "tts_credits": 40.0},
                            [{"component": "whisper", "model": "m", "calls": 1, "wall_ms": 100.0, "cpu_ms": 300.0,
                              "units": 2.0, "energy_j": None, "energy_method": "unmeasured"}], path=db)
    assert qid and stat.S_IMODE(db.stat().st_mode) == 0o600
    assert usage.update_query("T1", {"add_tts_chars": 10, "prompt": "never a column"}, path=db)
    usage.add_background([{"component": "wake_word", "model": "w", "calls": 5, "wall_ms": 1.0, "cpu_ms": 2.0,
                           "units": 0.4, "energy_j": None, "energy_method": "unmeasured"}], path=db)
    usage.add_background([{"component": "wake_word", "model": "w", "calls": 5, "wall_ms": 1.0, "cpu_ms": 2.0,
                           "units": 0.4, "energy_j": 1.0, "energy_method": "estimated"}], path=db)
    rep = usage.report("today", path=db)
    assert rep["queries"] == 1 and rep["tts"]["chars"] == 50 and rep["claude"]["cost_usd"] == 0.01
    assert rep["claude"]["energy"] == "not measurable"
    assert rep["background"]["wake_word"]["calls"] == 10 and rep["background"]["wake_word"]["energy_method"] == "mixed"
    assert rep["quota"]["keys"]["fourth"]["free_credits"] == 10000
    assert "not measurable" in usage.render(rep)
    last = usage.report("last", path=db)
    assert last["queries"][0]["local"][0]["component"] == "whisper"
    assert "whisper" in usage.render(last)
    assert "Jarvis usage, week" in usage.render(usage.report("week", path=db))
    assert usage.report("today", path=db.parent / "none.db")["empty"]


def test_cli_usage_json(capsys, monkeypatch, tmp_path):
    from core import cli
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path))
    assert cli.main(["usage", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["empty"] is True
    assert cli.main(["usage", "last"]) == 0
    assert "No usage recorded" in capsys.readouterr().out


# ---- the feature, end to end ---------------------------------------------------------------------------------

@pytest.fixture
def jv(tmp_path, monkeypatch):
    cfg = json.loads(Path(os.environ["JARVIS_CONFIG"]).read_text())
    cfg["features"]["usage_tracking"] = {"enabled": True, "settings": {"settle_s": 0, "lookback_s": 30}}
    p = tmp_path / "features.json"
    p.write_text(json.dumps(cfg))
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    j = Jarvis(Registry(p), env={})
    j.speech = type("Q", (), {"request": lambda *a, **k: None, "busy": lambda s: False})()
    usage.METER.enabled = True
    yield j
    usage.METER.enabled = False
    usage.METER.take()


async def _drain(j):
    for _ in range(50):
        await asyncio.sleep(0.01)
        if not j.tasks:
            return


async def test_a_voice_turn_writes_one_row_with_counts_only(jv, tmp_path):
    sid = "sess-0001"
    tdir = tmp_path / "claude" / "projects" / "-w"
    tdir.mkdir(parents=True)
    (tdir / f"{sid}.jsonl").write_text(_line("old"))
    jv.publish(event("turn.start", {"voice": True, "prompt": "🎙 what is the secret plan"}, session=sid, turn="T1"))
    await _drain(jv)
    with (tdir / f"{sid}.jsonl").open("a") as f:
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        f.write(_line("m1", ts=now) + _line("m1", ts=now) + _line("m2", ts=now))
    usage.METER.cloud_stt(2.5, "scribe_v3")
    usage.METER.add("whisper", "small.en", wall_s=0.2, cpu_s=0.5, units=2.5)
    jv.publish(event("usage.report", {"phase": "start", "session_cost_usd": 1.0}, session=sid, turn="T1"))
    from features.usage_tracking import record_tts
    record_tts(jv, {"engine": "elevenlabs", "chars": len("The secret plan is ready, sir."), "model": "m", "key": "primary"}, {"turn": "T1"})
    jv.publish(event("usage.report", {"phase": "end", "session_cost_usd": 1.5, "usage": {"model": "x"}},
                     session=sid, turn="T1"))
    jv.publish(event("turn.end", {"voice": True, "answer": "secret answer", "duration_ms": 1200}, session=sid, turn="T1"))
    await _drain(jv)
    con = sqlite3.connect(tmp_path / "home" / "usage.db")
    con.row_factory = sqlite3.Row
    r = dict(con.execute("SELECT * FROM queries").fetchone())
    assert r["voice"] == 1 and r["claude_usage_source"] == "transcript" and r["claude_requests"] == 2
    assert r["claude_input_tokens"] == 20 and r["claude_cache_write_1h_tokens"] == 200
    assert r["claude_cost_status"] == "priced" and r["claude_cost_usd"] > 0
    assert r["claude_code_cost_usd"] == pytest.approx(0.5)
    assert r["tts_chars"] == len("The secret plan is ready, sir.") and r["tts_model"]
    assert r["stt_audio_s"] == 2.5 and r["stt_model"] == "scribe_v3"
    loc = con.execute("SELECT component, energy_method FROM local_usage").fetchall()
    # answer_cache (on by default, shadow mode) may also log its embedding call when the model is available.
    assert [tuple(x) for x in loc if x[0] != "answer_cache"] == [("whisper", "unmeasured")]
    dump = json.dumps([dict(x) for x in con.execute("SELECT * FROM queries")])
    assert "secret" not in dump
    assert jv.state != "error"
    # the reply's speech after the row is written is added to the same row
    record_tts(jv, {"engine": "elevenlabs", "chars": 9, "model": "m", "key": "primary"}, {"turn": "T1"})
    await _drain(jv)
    assert tuple(con.execute("SELECT tts_chars, tts_requests FROM queries").fetchone()) == (r["tts_chars"] + 9, 2)


async def test_mod_usage_is_the_fallback_and_marked_summed(jv, tmp_path):
    jv.publish(event("turn.start", {"prompt": "hi"}, session="sess-0002", turn="T2"))
    jv.publish(event("usage.report", {"phase": "end", "usage": {"model": "claude-haiku-5-5", "input_tokens": 5,
                                                                "output_tokens": 7}}, session="sess-0002", turn="T2"))
    jv.publish(event("turn.end", {"answer": "x"}, session="sess-0002", turn="T2"))
    await _drain(jv)
    con = sqlite3.connect(tmp_path / "home" / "usage.db")
    src, req, out = con.execute("SELECT claude_usage_source, claude_requests, claude_output_tokens FROM queries").fetchone()
    assert (src, req, out) == ("turn.complete", None, 7)


async def test_tracking_failure_never_breaks_the_turn(jv, monkeypatch):
    def boom(*a, **k):
        raise sqlite3.OperationalError("disk")
    monkeypatch.setattr(usage, "write_query", boom)
    jv.publish(event("turn.start", {"prompt": "hi"}, session="sess-0003", turn="T3"))
    jv.publish(event("turn.end", {"answer": "x"}, session="sess-0003", turn="T3"))
    await _drain(jv)
    assert jv.state != "error"


async def test_background_flush_moves_old_work_out_of_queries(jv, tmp_path):
    from features import usage_tracking
    import time
    usage.METER.add("wake_word", "w", cpu_s=0.01, at=time.time() - 100)
    await usage_tracking.flush(jv)
    rep = usage.report("today", path=tmp_path / "home" / "usage.db")
    assert rep["background"]["wake_word"]["calls"] == 1 and rep["queries"] == 0


# ---- HUD -------------------------------------------------------------------------------------------------------

async def test_hud_usage_endpoint_needs_the_token(monkeypatch, tmp_path):
    import aiohttp
    from aiohttp import web
    import hud.server as H
    from orb.server import free_port
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path))
    port, token = free_port(), "t" * 24
    runner = web.AppRunner(H.build(token, port))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        async with aiohttp.ClientSession() as c:
            url = f"http://127.0.0.1:{port}/api/usage"
            async with c.get(url) as r:
                assert r.status == 403
            async with c.get(url, headers={"Cookie": f"hud_t={token}"}) as r:
                assert r.status == 200 and (await r.json())["empty"] is True
            async with c.get(url + "?period=bad", headers={"Cookie": f"hud_t={token}"}) as r:
                assert r.status == 400
            async with c.post(url, headers={"Cookie": f"hud_t={token}", "Origin": f"http://127.0.0.1:{port}"}) as r:
                assert r.status == 405
    finally:
        await runner.cleanup()
