import asyncio
import io
import json
import logging
import os

import pytest
from aiohttp.test_utils import TestClient, TestServer

from core.jarvisd import RUN, Redact, Registry, event, load_env, make_app, validate
from tests.conftest import FakeStt, attach_queue, drain, events, tone

KEY = "sk_" + "a1b2c3d4e5f6" * 4


def test_envelope_validation():
    assert validate({"v": 1, "type": "turn.end", "data": {}})["ts"] > 0
    for bad in ({"v": 2, "type": "turn.end"}, {"v": 1, "type": "nope"}, {"v": 1, "type": "turn.end", "data": []}, []):
        with pytest.raises(ValueError):
            validate(bad)


def test_key_is_loaded_but_never_logged(tmp_path):
    env = tmp_path / ".env.local"
    env.write_text(f"# comment\nexport ELEVENLABS_API_KEY='{KEY}'\n")
    assert load_env(env)["ELEVENLABS_API_KEY"] == KEY
    out = io.StringIO()
    log = logging.getLogger("jarvis-test-redact")
    handler = logging.StreamHandler(out)
    handler.addFilter(Redact([KEY]))
    log.addHandler(handler)
    log.warning("request failed with key %s", KEY)
    log.warning("pattern-shaped too: sk_zzzzzzzzzzzzzzzz")
    assert KEY not in out.getvalue() and "sk_zzzz" not in out.getvalue()
    assert out.getvalue().count("[redacted]") == 2


def test_features_json_hot_reloads(cfg):
    reg = Registry(cfg)
    reg.load()
    assert not reg.enabled("speak_typed") and reg.load() is False
    data = json.loads(cfg.read_text())
    data["features"]["speak_typed"]["enabled"] = True
    cfg.write_text(json.dumps(data))
    os.utime(cfg, (1, 1))  # a different mtime, as an editor's save gives
    assert reg.load() is True and reg.enabled("speak_typed")
    reg.update("voice_out", settings={"voice_id": "v123"})
    assert reg.settings("voice_out")["voice_id"] == "v123"
    assert reg.settings("voice_out")["model_id"] == "eleven_multilingual_v2"
    assert not cfg.with_suffix(".tmp").exists()


def test_log_lines_never_hold_what_was_said():
    from core.jarvisd import _summary
    line = _summary({"voice": True, "answer": "Hello, everyone.\n\nMore.", "text": "secret plan", "reason": "x"})
    assert "Hello" not in line and "secret" not in line and "\n" not in line
    assert "answer=<23 chars>" in line and "reason=x" in line


async def test_events_reach_the_right_session(jv):  # async: a feature (self_improvement) now handles voice.prompt
    a, b = attach_queue(jv, "A"), attach_queue(jv, "B")
    jv.emit("voice.prompt", {"text": "hi"}, session="A")
    jv.emit("ui.toast", {"text": "all"})
    assert [e["type"] for e in events(a)] == ["voice.prompt", "ui.toast"]
    assert [e["type"] for e in events(b)] == ["ui.toast"]


def test_instructions_follow_the_flags(jv):
    ins = jv.instructions()
    assert "Jarvis" in ins["system"] and "🎙" in ins["system"] and "sir" in ins["system"]
    assert "**Spoken answer**" in ins["voice_context"] and ins["typed_context"] == ""
    jv.registry.update("speak_typed", enabled=True)
    assert "**Spoken answer**" in jv.instructions()["typed_context"]


async def test_voice_turn_speaks_marked_summary_and_typed_turn_stays_silent(jv):
    q = attach_queue(jv)
    jv.publish(event("turn.start", {"voice": True}, session="S1", turn="T1"))
    assert jv.state == "thinking"
    jv.publish(event("turn.end", {"voice": True, "answer": "The full reply.\n\n**Spoken answer**\n\nHello, everyone.", "duration_ms": 1800},
                     session="S1", turn="T1"))
    await drain(jv)
    jv.publish(event("turn.start", {"voice": False}, session="S1", turn="T2"))
    jv.publish(event("turn.end", {"voice": False, "answer": "Typed answer."}, session="S1", turn="T2"))
    await drain(jv)
    assert [r[0] for r in jv.speech.requests] == ["Hello, everyone."]
    assert jv.speech.requests[0][2]["turn"] == "T1"
    assert jv.state == "idle"
    assert "state.change" in [e["type"] for e in events(q)]


async def test_empty_and_aborted_voice_replies_say_nothing(jv):
    jv.publish(event("turn.end", {"voice": True, "answer": ""}, session="S1"))
    jv.publish(event("turn.end", {"voice": True, "answer": "Partial", "aborted": True}, session="S1"))
    await drain(jv)
    assert not jv.speech.requests


async def test_speak_typed_and_mute(jv):
    jv.registry.update("speak_typed", enabled=True)
    jv.publish(event("turn.end", {"voice": False, "answer": "**Spoken answer**\n\nTyped, **spoken**."}, session="S1"))
    await drain(jv)
    assert [r[0] for r in jv.speech.requests] == ["Typed, spoken."]
    jv.muted = True
    jv.publish(event("turn.end", {"voice": True, "answer": "Muted."}, session="S1"))
    await drain(jv)
    assert len(jv.speech.requests) == 1 and jv.state == "idle"


async def test_talk_records_then_sends_the_transcript(jv):
    q = attach_queue(jv)
    jv.audio.pcm, jv.stt = tone(), FakeStt("Say hello to everyone")
    jv.emit("voice.talk", {"action": "toggle"}, session="S1")
    await drain(jv)
    assert jv.state == "listening" and jv.speech.stopped == 1  # Talk is barge-in
    jv.emit("voice.talk", {"action": "toggle"}, session="S1")
    await drain(jv)
    sent = [e for e in events(q) if e["type"] == "voice.prompt"]
    assert sent[0]["data"]["text"] == "Say hello to everyone" and sent[0]["data"]["auto_send"] is True
    assert sent[0]["session"] == "S1" and jv.state == "thinking"
    assert sent[0]["data"]["t_record_ms"] == 1500


async def test_silence_and_noise_are_never_sent(jv):
    q = attach_queue(jv)
    jv.audio.pcm = b"\x00\x00" * 16000
    jv.emit("voice.talk", {"action": "start"}, session="S1")
    jv.emit("voice.talk", {"action": "stop"}, session="S1")
    await drain(jv)
    jv.audio.pcm, jv.stt = tone(), FakeStt("(background noise)")
    jv.emit("voice.talk", {"action": "start"}, session="S1")
    jv.emit("voice.talk", {"action": "stop"}, session="S1")
    await drain(jv)
    got = events(q)
    assert not [e for e in got if e["type"] == "voice.prompt"]
    assert len([e for e in got if e["type"] == "ui.toast"]) == 2 and jv.state == "idle"
    assert jv.stt.calls == 1  # silence never reached STT


async def test_a_client_that_leaves_while_idle_is_detached(jv, tmp_path, monkeypatch):
    # Regression: the /events handler waited on an idle queue forever, so the session stayed attached after
    # `jarvis attach` died and jarvisd never idled out. Runs the production runner on a real Unix socket
    # (aiohttp's TestServer cancels handlers on disconnect by itself and would hide the bug).
    import aiohttp
    from aiohttp import web
    import core.jarvisd as jd
    monkeypatch.setattr(jd, "HEARTBEAT_S", 0.05)
    runner = jd.make_runner(jv)
    await runner.setup()
    sock = tmp_path / "j.sock"
    await web.UnixSite(runner, str(sock)).start()
    try:
        async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(sock))) as c:
            r = await c.get("http://jarvis/events", params={"session": "S9"})
            assert json.loads(await r.content.readline())["type"] == "state.change"
            assert "S9" in jv.sessions
            r.close()
        for _ in range(100):
            await asyncio.sleep(0.02)
            if "S9" not in jv.sessions:
                break
        assert "S9" not in jv.sessions
    finally:
        await asyncio.wait_for(runner.cleanup(), 3)  # a stuck handler would hold cleanup too


async def test_shutdown_is_quick_with_a_session_attached(jv, tmp_path):
    # Regression: aiohttp's graceful shutdown waited up to 60 s (then 60 more) for the never-ending /events
    # stream of an attached session, so jarvisd hung on stop while holding its lock and no new one could start.
    import aiohttp
    from aiohttp import web
    import core.jarvisd as jd
    runner = jd.make_runner(jv)
    await runner.setup()
    sock = tmp_path / "j.sock"
    await web.UnixSite(runner, str(sock)).start()
    async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(sock))) as c:
        r = await c.get("http://jarvis/events", params={"session": "S1"})
        await r.content.readline()
        await jv.close()
        await asyncio.wait_for(runner.cleanup(), 3)
        assert "S1" not in jv.sessions


async def test_socket_api(jv):
    async with TestClient(TestServer(make_app(jv))) as c:
        h = await (await c.get("/health")).json()
        assert h["ok"] and h["key_present"] is False and "ELEVENLABS" not in json.dumps(h)
        assert (await c.post("/event", json={"v": 9})).status == 400
        r = await (await c.put("/features", json={"id": "speak_typed", "enabled": True})).json()
        assert {f["id"]: f["enabled"] for f in r["features"]}["speak_typed"] is True
        assert "**Spoken answer**" in json.loads((RUN / "instructions.json").read_text())["typed_context"]
        assert (await c.put("/features", json={"id": "nope"})).status == 404
        await c.post("/talk", json={"session": "S1"})
        await drain(jv)
        assert jv.audio.starts == 1
        await c.post("/stop")
        assert jv.speech.stopped == 2 and not jv.audio.recording and jv.state == "idle"
