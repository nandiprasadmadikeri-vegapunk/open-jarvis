import asyncio
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.eleven import ElevenError, ElevenLabs

KEY = "sk_" + "f00dfeed" * 6


async def fake_api(seen):
    async def tts(req):
        seen["tts"] = {"voice": req.match_info["voice"], "params": dict(req.query), "key": req.headers.get("xi-api-key"),
                       "body": await req.json()}
        resp = web.StreamResponse()
        await resp.prepare(req)
        await resp.write(b"\x01\x00" * 1200)
        await asyncio.sleep(0.4)  # the rest of the stream comes later
        await resp.write(b"\x02\x00" * 1200)
        return resp

    async def stt(req):
        form = await req.post()
        seen["stt"] = {k: (v if isinstance(v, str) else v.file.read()) for k, v in form.items()}
        return web.json_response({"text": "Jarvis online."})

    async def bad(req):
        return web.json_response({"detail": {"status": "invalid_api_key", "message": f"bad key {KEY}"}}, status=401)

    app = web.Application()
    app.router.add_post("/v1/text-to-speech/{voice}/stream", tts)
    app.router.add_post("/v1/speech-to-text", stt)
    app.router.add_get("/v2/voices", bad)
    server = TestServer(app)
    await server.start_server()
    return server


@pytest.fixture
async def api():
    seen = {}
    server = await fake_api(seen)
    async with aiohttp.ClientSession() as http:
        yield ElevenLabs(KEY, http, base=str(server.make_url(""))), seen
    await server.close()


async def test_tts_streams_before_the_response_ends(api):
    el, seen = api
    t0, times, total = time.monotonic(), [], 0
    async for chunk in el.tts("Jarvis online.", "voice1", "eleven_flash_v2_5", "pcm_24000"):
        times.append(time.monotonic() - t0)
        total += len(chunk)
    assert total == 4800 and times[0] < 0.25 and times[-1] >= 0.35  # first audio long before the end
    assert seen["tts"]["params"] == {"output_format": "pcm_24000"} and seen["tts"]["key"] == KEY
    assert seen["tts"]["body"] == {"text": "Jarvis online.", "model_id": "eleven_flash_v2_5"}


async def test_stt_sends_raw_pcm_with_the_documented_fields(api):
    el, seen = api
    assert await el.stt(b"\x00\x01" * 100) == "Jarvis online."
    f = seen["stt"]
    assert f["model_id"] == "scribe_v3" and f["file_format"] == "pcm_s16le_16" and f["tag_audio_events"] == "false"
    assert f["file"] == b"\x00\x01" * 100 and "language_code" not in f


async def test_stt_is_english_only(api):
    # Kannada was removed 2026-12-08: every Scribe call through ElevenStt names English, even with no setting.
    import json
    from pathlib import Path
    from core.eleven import ElevenStt
    from core.jarvisd import Registry
    el, seen = api
    shipped = Path(__file__).resolve().parent.parent / "config" / "features.json"
    reg = Registry(shipped)
    reg.load()
    for settings in (reg.settings("voice_in"), {}, {"language_code": None}):
        seen.pop("stt", None)
        assert await ElevenStt(el, lambda: settings).transcribe(b"\x00\x01" * 100) == "Jarvis online."
        assert seen["stt"]["language_code"] == "en"
    assert reg.settings("voice_in")["language_code"] == "en"
    assert reg.settings("voice_out")["model_id"] == "eleven_multilingual_v2"  # restored 2026-12-08: the voice model in use 2026-12-04..12-08
    assert "kannada" not in json.loads(shipped.read_text())["features"]
    with pytest.raises(ModuleNotFoundError):
        __import__("features.kannada")


def test_audition_player_plays_raw_pcm_as_raw(monkeypatch):
    # Regression: a sniffing player took raw PCM starting at sample -1 (FF FF) for an MP3 frame.
    import subprocess
    from core.cli import _play
    argvs = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: argvs.append(argv))
    _play(b"\xff\xff\x00\x00" * 50)
    assert argvs[0][argvs[0].index("-f") + 1] == "s16le" and argvs[0][argvs[0].index("-ar") + 1] == "24000"


async def test_errors_never_carry_the_key(api):
    el, _ = api
    with pytest.raises(ElevenError) as err:
        await el.voices()
    assert "401" in str(err.value) and "invalid_api_key" in str(err.value) and KEY not in str(err.value)


async def test_no_key_and_no_voice_fail_clearly():
    async with aiohttp.ClientSession() as http:
        with pytest.raises(ElevenError, match="No ElevenLabs key"):
            await ElevenLabs("", http).stt(b"")
        with pytest.raises(ElevenError, match="jarvis voices"):
            async for _ in ElevenLabs(KEY, http).tts("x", ""):
                pass


# ---- backup-key failover ---------------------------------------------------
import logging

from core.eleven import ElevenStt

PRIMARY = "sk_" + "aaaa1111" * 6
BACKUP = "sk_" + "bbbb2222" * 6
THIRD = "sk_" + "cccc3333" * 6
FOURTH = "sk_" + "dddd4444" * 6


async def failover_api(exhausted: set, calls: list, plain_401=False):
    def gate(req):
        k = req.headers.get("xi-api-key")
        calls.append(k)
        if plain_401:
            return web.json_response({"detail": {"status": "invalid_api_key"}}, status=401)
        if k in exhausted:
            return web.json_response({"detail": {"status": "quota_exceeded", "message": f"used {k}"}}, status=401)
        return None

    async def stt(req):
        await req.post()
        return gate(req) or web.json_response({"text": "ok"})

    async def tts(req):
        if (r := gate(req)) is not None:
            return r
        return web.Response(body=b"\x01\x00" * 10)

    app = web.Application()
    app.router.add_post("/v1/speech-to-text", stt)
    app.router.add_post("/v1/text-to-speech/{voice}/stream", tts)
    server = TestServer(app)
    await server.start_server()
    return server


async def _client(server, http, switches, **kw):
    return ElevenLabs(PRIMARY, http, base=str(server.make_url("")), backup=BACKUP,
                      on_switch=lambda which, reason: switches.append((which, reason)), **kw)


async def test_quota_exceeded_switches_and_retries_once(caplog):
    caplog.set_level(logging.INFO)
    calls, switches = [], []
    server = await failover_api({PRIMARY}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches)
        assert await el.stt(b"\x00" * 10) == "ok"
        assert calls == [PRIMARY, BACKUP] and el.active == "backup" and switches == [("backup", "quota_exceeded")]
        assert await el.stt(b"\x00" * 10) == "ok" and calls[-1] == BACKUP  # stays on backup
        chunks = [c async for c in el.tts("hi", "v")]
        assert chunks and calls[-1] == BACKUP
    await server.close()
    assert "eleven key switched to backup reason=quota_exceeded" in caplog.text
    assert PRIMARY not in caplog.text and BACKUP not in caplog.text


async def test_tts_fails_over_before_streaming():
    calls, switches = [], []
    server = await failover_api({PRIMARY}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches)
        assert b"".join([c async for c in el.tts("hi", "v")]) == b"\x01\x00" * 10
        assert calls == [PRIMARY, BACKUP]
    await server.close()


async def test_plain_401_does_not_switch():
    calls, switches = [], []
    server = await failover_api(set(), calls, plain_401=True)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches)
        with pytest.raises(ElevenError, match="invalid_api_key"):
            await el.stt(b"\x00")
        assert calls == [PRIMARY] and el.active == "primary" and switches == []
    await server.close()


async def test_both_exhausted_surfaces_the_error_and_local_stt_fallback(caplog):
    caplog.set_level(logging.INFO)
    calls, switches = [], []
    server = await failover_api({PRIMARY, BACKUP}, calls)

    class Local:
        async def transcribe(self, pcm):
            return "local"
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches)
        with pytest.raises(ElevenError, match="quota_exceeded") as err:
            await el.stt(b"\x00")
        assert calls == [PRIMARY, BACKUP] and PRIMARY not in str(err.value) and BACKUP not in str(err.value)
        assert await ElevenStt(el, fallback=lambda: Local()).transcribe(b"\x00") == "local"
        with pytest.raises(ElevenError, match="quota_exceeded"):
            await ElevenStt(el).transcribe(b"\x00")
    await server.close()
    assert PRIMARY not in caplog.text and BACKUP not in caplog.text


async def test_preferred_backup_fails_over_to_primary_and_retries_preferred_after_6h():
    calls, switches, now = [], [], [0.0]
    server = await failover_api({BACKUP}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches, prefer="backup", clock=lambda: now[0])
        assert el.active == "backup"
        assert await el.stt(b"\x00") == "ok" and calls == [BACKUP, PRIMARY] and el.active == "primary"
        now[0] = 6 * 3600 + 1
        assert el.key == BACKUP and el.active == "backup"
    await server.close()


async def test_third_key_is_used_after_primary_and_backup_are_exhausted(caplog):
    caplog.set_level(logging.INFO)
    calls, switches = [], []
    server = await failover_api({PRIMARY, BACKUP}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches, third=THIRD)
        assert await el.stt(b"\x00" * 10) == "ok"
        assert calls == [PRIMARY, BACKUP, THIRD] and el.active == "third"
        assert switches == [("backup", "quota_exceeded"), ("third", "quota_exceeded")]
        assert await el.stt(b"\x00" * 10) == "ok" and calls[-1] == THIRD  # stays on the third key
    await server.close()
    assert "eleven key switched to third reason=quota_exceeded" in caplog.text
    assert THIRD not in caplog.text and PRIMARY not in caplog.text and BACKUP not in caplog.text


async def test_all_three_exhausted_surfaces_the_error_without_looping():
    calls, switches = [], []
    server = await failover_api({PRIMARY, BACKUP, THIRD}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches, third=THIRD)
        with pytest.raises(ElevenError, match="quota_exceeded"):
            await el.stt(b"\x00")
        assert calls == [PRIMARY, BACKUP, THIRD] and switches == [("backup", "quota_exceeded"), ("third", "quota_exceeded")]
    await server.close()


async def test_fourth_key_is_used_after_the_first_three_are_exhausted(caplog):
    caplog.set_level(logging.INFO)
    calls, switches = [], []
    server = await failover_api({PRIMARY, BACKUP, THIRD}, calls)
    async with aiohttp.ClientSession() as http:
        el = await _client(server, http, switches, third=THIRD, fourth=FOURTH)
        assert await el.stt(b"\x00" * 10) == "ok"
        assert calls == [PRIMARY, BACKUP, THIRD, FOURTH] and el.active == "fourth"
        assert switches[-1] == ("fourth", "quota_exceeded")
    await server.close()
    assert "eleven key switched to fourth reason=quota_exceeded" in caplog.text
    assert FOURTH not in caplog.text and THIRD not in caplog.text
