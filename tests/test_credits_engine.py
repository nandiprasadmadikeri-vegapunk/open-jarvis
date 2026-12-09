"""Real ElevenLabs credits (core/eleven_credits.py), engine-accurate usage ledger, speech.prefer auto/local."""
import json
import logging
import sqlite3
import urllib.error

import aiohttp
import pytest

from core import usage
from core.eleven import ElevenLabs, ElevenStt
from core.eleven_credits import REFRESH_S, Credits
from core.local_tts import with_fallback
from tests.test_speech_output import KEYS, client, key_api


def sub(count, limit=10000, reset=2_000_000_000):
    return {"character_count": count, "character_limit": limit, "next_character_count_reset_unix": reset}


def credits(answers: dict, clock, calls: list, tmp_path):
    def fetch(key):
        name = next(n for n, k in KEYS.items() if k == key)
        calls.append(name)
        a = answers[name]
        if isinstance(a, Exception):
            raise a
        return a
    return Credits(lambda: dict(KEYS), fetch=fetch, clock=clock, path=tmp_path / "c.json", background=False)


def test_credit_check_is_rate_limited_and_cached_without_key_values(tmp_path):
    now, calls = [1000.0], []
    c = credits({n: sub(9826 if n == "primary" else 10000) for n in KEYS}, lambda: now[0], calls, tmp_path)
    c.refresh()
    c.refresh()
    assert sorted(calls) == sorted(KEYS) and c.remaining("primary") == 174 and c.remaining("third") == 0
    now[0] += REFRESH_S - 1
    c.refresh()
    assert len(calls) == 4  # at most once per 30 min per key
    now[0] += 2
    c.refresh()
    assert len(calls) == 8
    saved = (tmp_path / "c.json").read_text()
    assert all(k not in saved for k in KEYS.values()) and json.loads(saved)["primary"]["remaining"] == 174


def test_failed_check_falls_back_to_unknown(tmp_path):
    calls = []
    c = credits({n: urllib.error.URLError("down") for n in KEYS}, lambda: 0.0, calls, tmp_path)
    c.refresh()
    assert c.remaining("primary") is None and c.empty_until("primary") is None
    assert c.view()["primary"]["error"] == "URLError"


def test_empty_key_stays_open_until_reset_and_a_check_confirms_credit(tmp_path):
    now, calls = [4000.0], []
    answers = {n: sub(10000, reset=5000) for n in KEYS}
    c = credits(answers, lambda: now[0], calls, tmp_path)
    c.refresh()
    assert c.empty_until("backup") == 5000
    now[0] = 5001  # reset passed, but the last check is < 30 min old: still empty until confirmed
    assert c.empty_until("backup") == 5000
    answers["backup"] = sub(0, reset=9_000_000)
    now[0] = 4000 + REFRESH_S
    c.empty_until("backup")  # nudges a refresh
    assert c.remaining("backup") == 10000 and c.empty_until("backup") is None


async def test_known_empty_keys_are_never_requested_and_auto_goes_local(tmp_path):
    calls, checked = [], []
    server = await key_api({}, calls)
    answers = {"primary": sub(9826), "backup": sub(9998), "third": sub(10000), "fourth": sub(10000)}
    c = credits(answers, lambda: 1000.0, checked, tmp_path)
    c.refresh()
    async with aiohttp.ClientSession() as http:
        el = client(server, http, credits=c)
        assert not el.all_short(100)  # primary has 174 left
        assert el.all_short(500)
        st = el.status()
        assert st["third"]["state"] == "cooling" and st["third"]["credits"]["remaining"] == 0
        assert st["primary"]["state"] == "ok" and "sk_" not in json.dumps(st)
        # the TTS request goes to the only key with credit; empty keys are skipped without a request
        out = b"".join([x async for x in el.tts("hi", "v")])
        assert out and calls == ["primary"] and el.last_key == "primary"

        done, fell = [], []

        async def local():
            yield b"piper"
        got = [x async for x in with_fallback(lambda: el.tts("x" * 500, "v"), local, log=logging.getLogger("t"),
                                              on_fallback=fell.append, on_done=lambda e, r: done.append((e, r)),
                                              skip_reason="auto: no key has enough credit")]
        assert got == [b"piper"] and calls == ["primary"] and fell == []
        assert done == [("piper", "auto: no key has enough credit")]
    await server.close()


async def test_stt_goes_straight_to_local_whisper_when_keys_are_known_empty(tmp_path):
    calls, checked = [], []
    server = await key_api({}, calls)
    c = credits({n: sub(10000) for n in KEYS}, lambda: 1000.0, checked, tmp_path)
    c.refresh()

    class Whisper:
        async def transcribe(self, pcm):
            return "local words"
    loaded = []
    async with aiohttp.ClientSession() as http:
        el = client(server, http, credits=c)
        stt = ElevenStt(el, lambda: {}, lambda: None, keyterms=lambda: [], prefer=lambda: "auto",
                        loader=lambda: loaded.append(1) or Whisper())
        sent = []
        el.http = type("H", (), {"post": lambda *a, **k: sent.append(1)})()  # any Scribe request would show here
        assert await stt.transcribe(b"\0" * 3200) == "local words"
        assert sent == [] and loaded == [1] and stt.last_engine == "whisper"
        stt.prefer = lambda: "elevenlabs"
        assert not stt.go_local()
    await server.close()


async def test_eleven_success_and_piper_fallback_report_the_real_engine():
    done = []

    async def cloud():
        yield b"a"

    async def broken():
        from core.eleven import ElevenError
        raise ElevenError("Every ElevenLabs key is cooling down (quota_exceeded)")
        yield b""

    async def local():
        yield b"p"
    log = logging.getLogger("t")
    [x async for x in with_fallback(cloud, local, log=log, on_done=lambda e, r: done.append((e, r)))]
    [x async for x in with_fallback(broken, local, log=log, on_done=lambda e, r: done.append((e, r)))]
    assert done[0] == ("elevenlabs", "") and done[1][0] == "piper" and "quota_exceeded" in done[1][1]


def test_ledger_counts_eleven_chars_only_when_elevenlabs_spoke(tmp_path):
    from features.usage_tracking import build_row
    pricing = {"elevenlabs": {"free_credits_per_month": 10000}}
    piper = {"t": 1, "chars": 0, "eleven": False, "model": "en_GB-x", "key": None, "engine": "piper:en_GB-x",
             "reason": "Every ElevenLabs key is cooling down (quota_exceeded)"}
    row, _ = build_row({"start": 1.0}, {"t": 2.0}, {}, [piper], None, pricing)
    assert row["tts_engine"] == "piper:en_GB-x" and "quota_exceeded" in row["tts_fallback_reason"]
    assert "tts_chars" not in row and "tts_key" not in row
    eleven = {"t": 3, "chars": 12, "eleven": True, "model": "eleven_multilingual_v2", "key": "primary",
              "engine": "elevenlabs:eleven_multilingual_v2", "reason": None}
    row, _ = build_row({"start": 1.0}, {"t": 4.0}, {}, [piper, eleven], None, pricing)
    assert row["tts_chars"] == 12 and row["tts_requests"] == 1 and row["tts_key"] == "primary"
    path = tmp_path / "u.db"
    usage.write_query({**row, "turn": "T"}, [], path)
    assert sqlite3.connect(path).execute("SELECT tts_engine FROM queries").fetchone()[0].startswith("elevenlabs")


def test_old_ledger_gains_the_engine_columns(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE queries(id INTEGER PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, turn TEXT UNIQUE,"
                " tts_chars INTEGER)")
    con.commit()
    con.close()
    con = usage.connect(path)
    cols = {r[1] for r in con.execute("PRAGMA table_info(queries)")}
    assert {"tts_engine", "tts_fallback_reason"} <= cols
