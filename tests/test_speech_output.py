"""Phase 1 speech output: sentence splitter, streamed reply queue, key circuit breaker, local TTS fallback."""
import asyncio
import logging
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.eleven import ElevenError, ElevenLabs
from core.jarvisd import event
from core.local_tts import with_fallback
from core.speech import SentenceFeed, SentenceSplitter, SpeechQueue
from features.speakable_reply import SpokenStream
from tests.conftest import drain


# ---- sentence splitter -------------------------------------------------------------------------------------------
def split_stream(text, step=3):
    s, out = SentenceSplitter(), []
    for i in range(0, len(text), step):  # arrives in small pieces, as a stream does
        out += s.feed(text[i:i + step])
    return out + s.flush()


@pytest.mark.parametrize("text, sentences", [
    ("All systems online. Power is nominal.", ["All systems online.", "Power is nominal."]),
    ("Power is at 98.5 percent. Shields up!", ["Power is at 98.5 percent.", "Shields up!"]),
    ("I checked e.g. the logs and Dr. Banner's notes. Done.", ["I checked e.g. the logs and Dr. Banner's notes.", "Done."]),
    ("Wait... it passed. Then it failed… Odd.", ["Wait... it passed.", "Then it failed…", "Odd."]),
    ("Edited core/eleven.py. Tests pass.", ["Edited core/eleven.py.", "Tests pass."]),
    ("Run `jarvis say. Now` please. Next one?", ["Run `jarvis say. Now` please.", "Next one?"]),
    ("Version 1.9.0 is in. See ~/.jarvis/models/piper. Ready.", ["Version 1.9.0 is in.", "See ~/.jarvis/models/piper.", "Ready."]),
    ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
    ("Is it done? Yes, sir.", ["Is it done?", "Yes, sir."]),
    ("J. Smith called. Twice.", ["J. Smith called.", "Twice."]),
])
def test_splitter_never_splits_mid_token(text, sentences):
    assert split_stream(text) == sentences
    assert split_stream(text, step=1) == sentences


def test_splitter_waits_for_the_next_character_before_deciding():
    s = SentenceSplitter()
    assert s.feed("Power is at 98.") == []  # could be 98.5
    assert s.feed("5 percent.") == []  # could be followed by more
    assert s.feed(" Next") == ["Power is at 98.5 percent."]


# ---- spoken block found in a stream ------------------------------------------------------------------------------
def spoken_from(parts, key=(0, 0)):
    p, out = SpokenStream(), []
    for part in parts:
        out += p.feed(part, key)
    return out + p.finish()


def test_only_the_lead_spoken_paragraph_is_streamed():
    parts = ["**Spoken ", "answer**\n\nAll systems ", "online. Power is at 98.5 ", "percent.\n\n## Detail\nNot. Spoken."]
    assert spoken_from(parts) == ["All systems online.", "Power is at 98.5 percent."]


@pytest.mark.parametrize("parts", [["Let me check. **Spoken answer**\n\nNo."], ["**Spoken answer** is late\n\nNo."],
                                   ["**Spoken yes/no question**\n\nShall I?"], ["Plain reply. Nothing marked."]])
def test_anything_but_a_lead_block_streams_nothing(parts):
    assert spoken_from(parts) == []


def test_a_lone_generic_line_is_held_and_dropped_but_kept_when_more_follows():
    assert spoken_from(["**Spoken answer**\n\nDone, sir.\n"]) == []
    assert spoken_from(["**Spoken answer**\n\nDone, sir. ", "The build is green.\n"]) == ["Done, sir.", "The build is green."]


# ---- the streamed line in the speech queue -----------------------------------------------------------------------
class Player:
    def __init__(self, log):
        self.log = log

    async def start(self):
        self.log.append(("start",))

    async def write(self, chunk):
        self.log.append(("write", chunk, time.monotonic()))

    async def finish(self):
        self.log.append(("finish",))

    def kill(self):
        self.log.append(("kill",))


def streaming_queue(latency=0.05):
    log, synth_calls, spoken = [], [], []

    async def synth(text, meta):
        synth_calls.append((text, time.monotonic()))
        await asyncio.sleep(latency)  # time to first byte
        yield text.encode()

    q = SpeechQueue(synth, lambda: Player(log), on_spoken=lambda t, m, s: spoken.append((t, s)))
    return q, log, synth_calls, spoken


async def test_first_sentence_plays_while_later_ones_are_still_written_through_one_player():
    q, log, calls, spoken = streaming_queue()
    runner = asyncio.ensure_future(q.run())
    feed = q.stream("reply", {"completed_reply": True})
    feed.put("First.")
    await asyncio.sleep(0.12)
    assert [e[1] for e in log if e[0] == "write"] == [b"First."]  # spoken before the rest exists
    feed.put("Second.")
    feed.put("Third.")
    feed.close()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if not q.busy():
            break
    assert [e[1] for e in log if e[0] == "write"] == [b"First.", b"Second.", b"Third."]
    assert [e[0] for e in log].count("start") == 1 and log[-1] == ("finish",)
    assert spoken[0][0] == "First. Second. Third."
    runner.cancel()


async def test_next_sentence_is_fetched_while_the_current_one_plays():
    q, log, calls, _ = streaming_queue(latency=0.05)
    gate = asyncio.Event()
    orig = Player.write

    async def slow_write(self, chunk):  # playback of the first sentence takes a while
        await orig(self, chunk)
        if chunk == b"A.":
            await gate.wait()
    Player.write = slow_write
    try:
        runner = asyncio.ensure_future(q.run())
        feed = q.stream()
        feed.put("A.")
        feed.put("B.")
        feed.close()
        await asyncio.sleep(0.2)
        assert [c[0] for c in calls] == ["A.", "B."]  # B synthesised while A is still playing
        gate.set()
        await asyncio.sleep(0.05)
    finally:
        Player.write = orig
    runner.cancel()


async def test_barge_in_stops_the_audio_and_drops_the_queued_sentences():
    q, log, calls, spoken = streaming_queue(latency=0.05)
    runner = asyncio.ensure_future(q.run())
    feed = q.stream()
    feed.put("One.")
    await asyncio.sleep(0.02)
    feed.put("Two.")
    await q.stop_all()
    assert ("kill",) in log and not q.busy()
    assert not feed.put("Three.")  # later sentences of the interrupted reply are refused
    await asyncio.sleep(0.15)
    assert b"Two." not in [e[1] for e in log if e[0] == "write"] and spoken == []
    runner.cancel()


async def test_daemon_streams_a_voice_turn_and_does_not_repeat_it_at_turn_end(jv):
    q, log, calls, spoken = streaming_queue(latency=0.01)
    jv.speech = q
    runner = asyncio.ensure_future(q.run())
    jv.publish(event("turn.start", {"voice": True}, session="S1", turn="T1"))
    for part in ["**Spoken answer**\n\nThe build ", "is green. Two tests ", "were flaky.\n\nDetails follow."]:
        jv.publish(event("reply.delta", {"text": part, "step": 0, "block": 0}, session="S1", turn="T1"))
        await drain(jv)
        await asyncio.sleep(0.03)
    assert [c[0] for c in calls] == ["The build is green.", "Two tests were flaky."]  # before turn.end
    answer = "**Spoken answer**\n\nThe build is green. Two tests were flaky.\n\nDetails follow."
    jv.publish(event("turn.end", {"voice": True, "answer": answer}, session="S1", turn="T1"))
    await drain(jv)
    await asyncio.sleep(0.05)
    assert len(calls) == 2 and spoken and spoken[0][0] == "The build is green. Two tests were flaky."
    runner.cancel()


async def test_an_interrupted_turn_speaks_no_further_deltas(jv):
    q, log, calls, _ = streaming_queue(latency=0.01)
    jv.speech = q
    runner = asyncio.ensure_future(q.run())
    jv.publish(event("turn.start", {"voice": True}, session="S1", turn="T1"))
    jv.publish(event("reply.delta", {"text": "**Spoken answer**\n\nFirst one. ", "step": 0, "block": 0},
                     session="S1", turn="T1"))
    await drain(jv)
    await jv.interrupt("S1")
    jv.publish(event("reply.delta", {"text": "Second one. Third", "step": 0, "block": 0}, session="S1", turn="T1"))
    await drain(jv)
    await asyncio.sleep(0.05)
    assert "Second one." not in [c[0] for c in calls]
    runner.cancel()


async def test_streaming_gives_earlier_first_audio_than_waiting_for_the_completed_reply():
    """A reply written at ~20 chars per 10 ms: streamed speech starts after its first sentence, not after the end."""
    reply = "The build is green. " + " ".join(f"Detail number {i} is fine." for i in range(30))
    pieces = [reply[i:i + 20] for i in range(0, len(reply), 20)]

    async def first_audio(streamed):
        q, log, _, _ = streaming_queue(latency=0.02)
        runner = asyncio.ensure_future(q.run())
        t0, splitter = time.monotonic(), SentenceSplitter()
        feed = q.stream() if streamed else None
        for p in pieces:
            await asyncio.sleep(0.01)
            if streamed:
                for s in splitter.feed(p):
                    feed.put(s)
        if streamed:
            for s in splitter.flush():
                feed.put(s)
            feed.close()
        else:
            q.request(reply)
        while not any(e[0] == "write" for e in log):
            await asyncio.sleep(0.005)
        runner.cancel()
        return next(e[2] for e in log if e[0] == "write") - t0

    streamed, completed = await first_audio(True), await first_audio(False)
    logging.getLogger("jarvis").info("first audio streamed=%.0fms completed=%.0fms", streamed * 1000, completed * 1000)
    assert streamed < completed / 3


# ---- key circuit breaker -----------------------------------------------------------------------------------------
KEYS = {n: f"sk_{n}_" + "0" * 40 for n in ("primary", "backup", "third", "fourth")}


async def key_api(behaviour: dict, calls: list):
    async def tts(req):
        name = next(n for n, k in KEYS.items() if k == req.headers.get("xi-api-key"))
        calls.append(name)
        b = behaviour.get(name, "ok")
        if b == "quota":
            return web.json_response({"detail": {"status": "quota_exceeded"}}, status=401)
        if b == "5xx":
            return web.json_response({"detail": "busy"}, status=503)
        return web.Response(body=b"\x01\x00" * 4)

    app = web.Application()
    app.router.add_post("/v1/text-to-speech/{voice}/stream", tts)
    server = TestServer(app)
    await server.start_server()
    return server


def client(server, http, **kw):
    return ElevenLabs(KEYS["primary"], http, base=str(server.make_url("")), backup=KEYS["backup"],
                      third=KEYS["third"], fourth=KEYS["fourth"], **kw)


async def say(el):
    return b"".join([c async for c in el.tts("hi", "v")])


async def test_no_request_ever_waits_on_a_key_known_to_be_exhausted():
    calls, now = [], [0.0]
    server = await key_api({"primary": "quota", "backup": "quota"}, calls)
    async with aiohttp.ClientSession() as http:
        el = client(server, http, clock=lambda: now[0])
        assert await say(el)
        assert calls == ["primary", "backup", "third"]
        for _ in range(5):
            now[0] += 60
            assert await say(el)
        assert calls[3:] == ["third"] * 5  # the open keys are never tried again inside their cooldown
        assert set(el.breaker()) == {"primary", "backup"}
    await server.close()


async def test_every_key_open_fails_at_once_without_a_request():
    calls, now = [], [0.0]
    server = await key_api({n: "quota" for n in KEYS}, calls)
    async with aiohttp.ClientSession() as http:
        el = client(server, http, clock=lambda: now[0])
        with pytest.raises(ElevenError):
            await say(el)
        assert len(calls) == 4
        t0 = time.monotonic()
        with pytest.raises(ElevenError, match="cooling down .*quota_exceeded") as err:
            await say(el)
        assert len(calls) == 4 and time.monotonic() - t0 < 0.05 and err.value.all_keys_failed
    await server.close()


async def test_transient_errors_back_off_exponentially_with_jitter_and_fail_over():
    calls, now = [], [0.0]
    behaviour = {"primary": "5xx"}
    server = await key_api(behaviour, calls)
    async with aiohttp.ClientSession() as http:
        el = client(server, http, clock=lambda: now[0], rand=lambda: 0.5)
        assert await say(el) and calls == ["primary", "backup"]
        assert el.breaker() == {"primary": 1.0}  # 0.5 jitter x 2 s
        now[0] += 1.0
        el.active = "primary"
        assert await say(el) and calls[-2:] == ["primary", "backup"]
        assert el.breaker() == {"primary": 2.0}  # second failure: 0.5 x 4 s
        behaviour["primary"] = "ok"
        now[0] += 2.0
        el.active = "primary"
        assert await say(el) and calls[-1] == "primary" and el._fails == {}
    await server.close()


async def test_network_failure_is_transient_and_moves_to_the_next_key():
    calls = []
    server = await key_api({}, calls)
    async with aiohttp.ClientSession() as http:
        el = client(server, http)
        el.keys["primary"] = KEYS["primary"]
        good = el.base
        el.base = "http://127.0.0.1:9"  # nothing listens: connection refused
        orig = el._attempts

        async def attempts(once):  # the first key's request goes to the dead port, the rest to the server
            first = [True]

            async def wrapped():
                if first[0]:
                    first[0] = False
                    return await once()
                el.base = good
                return await once()
            return await orig(wrapped)
        el._attempts = attempts
        assert await say(el)
        assert "primary" in el.breaker() and calls == ["backup"]
    await server.close()


async def test_the_healthy_key_with_most_remaining_credit_is_picked():
    calls = []
    left = {"primary": 50.0, "backup": 9000.0, "third": 4000.0, "fourth": 9000.0}
    server = await key_api({"backup": "quota"}, calls)
    async with aiohttp.ClientSession() as http:
        el = client(server, http, remaining=lambda: left, prefer="fourth")
        assert await say(el)
        assert calls == ["fourth"]  # tie with backup: the preferred key wins
        left["fourth"] = 10.0
        assert await say(el)
        assert calls[-2:] == ["backup", "third"]  # most left but out of quota, so the next-most remaining
        assert await say(el) and calls[-1] == "third"
    await server.close()


def test_remaining_credits_from_the_usage_ledger(tmp_path):
    from datetime import datetime
    from core import usage
    path = tmp_path / "usage.db"
    con = usage.connect(path)
    con.execute("INSERT INTO queries (ts, day, turn, tts_chars, tts_key, tts_credits) VALUES (?, ?, ?, ?, ?, ?)",
                (datetime(2026, 12, 5).timestamp(), "2026-12-05", "t1", 1200, "backup", 1200.0))
    con.commit()
    con.close()
    pricing = {"elevenlabs": {"free_credits_per_month": 10000}}
    left = usage.remaining_credits(path, datetime(2026, 12, 9), pricing)
    assert left == {"backup": 8800.0, "primary": 10000.0, "third": 10000.0, "fourth": 10000.0}
    assert usage.remaining_credits(tmp_path / "none.db") == {}


# ---- local fallback ----------------------------------------------------------------------------------------------
async def test_every_key_failing_falls_back_to_the_local_voice(monkeypatch):
    calls, fell = [], []
    monkeypatch.setenv("JARVIS_ELEVEN_FORCE_FAIL", "1")
    server = await key_api({}, calls)

    async def local():
        yield b"local-pcm"
    async with aiohttp.ClientSession() as http:
        el = client(server, http)
        out = [c async for c in with_fallback(lambda: el.tts("test", "v"), local,
                                              log=logging.getLogger("t"), on_fallback=fell.append)]
    await server.close()
    assert out == [b"local-pcm"] and calls == [] and fell and "quota_exceeded" in fell[0]


async def test_a_failure_after_audio_started_is_not_respoken_locally():
    async def cloud():
        yield b"a"
        raise aiohttp.ClientPayloadError("cut")

    async def local():
        yield b"local"
    with pytest.raises(aiohttp.ClientPayloadError):
        [c async for c in with_fallback(cloud, local, log=logging.getLogger("t"))]


async def test_network_and_timeout_errors_fall_back_too():
    for exc in (aiohttp.ClientConnectionError("down"), asyncio.TimeoutError()):
        async def cloud(exc=exc):
            raise exc
            yield b""

        async def local():
            yield b"local"
        assert [c async for c in with_fallback(cloud, local, log=logging.getLogger("t"))] == [b"local"]


def test_resample_keeps_duration():
    import numpy as np
    from core.local_tts import resample
    pcm = (np.sin(np.arange(22050) / 10) * 8000).astype(np.int16)
    assert len(resample(pcm, 22050, 24000)) == 24000 * 2


def _real_models():
    import os
    import pwd
    from pathlib import Path
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".jarvis" / "models" / "piper"


@pytest.mark.skipif(not __import__("core.local_tts", fromlist=["LocalTts"]).LocalTts(models=_real_models()).available(),
                    reason="Piper voice model not downloaded")
async def test_piper_voice_produces_audio():
    from core.local_tts import LocalTts
    chunks = [c async for c in LocalTts(models=_real_models()).synth("Test.", 24000)]
    assert sum(len(c) for c in chunks) > 24000  # well over half a second of audio
