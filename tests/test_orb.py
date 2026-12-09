"""The orb window's server: access checks, transcript-free SSE, and a headless render check."""
import asyncio
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from orb.server import Orb, free_port, sanitize

TOKEN = "tok-" + "x" * 20
SECRET = "launch the missiles at noon"


async def fake_jarvisd(sock: Path) -> web.AppRunner:
    """A jarvisd stand-in on a Unix socket that streams every event type, transcripts included."""
    async def events(req):
        resp = web.StreamResponse()
        await resp.prepare(req)
        evs = [("state.change", {"state": "listening", "reason": SECRET}),
               ("voice.prompt", {"text": SECRET}), ("speech.spoken", {"text": SECRET}),
               ("audio.level", {"rms": 0.2}), ("timings", {"stt": 120, "note": SECRET}),
               ("features.changed", {"muted": False, "features": [{"id": "voice_out", "label": SECRET, "enabled": True}]}),
               ("reply.played", {"text": SECRET})]
        for t, d in evs:
            await resp.write((json.dumps({"v": 1, "type": t, "data": d}) + "\n").encode())
        await asyncio.sleep(30)
        return resp
    app = web.Application()
    app.router.add_get("/events", events)
    r = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.2)
    await r.setup()
    await web.UnixSite(r, str(sock)).start()
    return r


@pytest.fixture
async def orb_server():
    d = Path(tempfile.mkdtemp())
    jd = await fake_jarvisd(d / "j.sock")
    port = free_port()
    orb = Orb(d / "j.sock", TOKEN, port)
    runner = web.AppRunner(orb.make_app(), handler_cancellation=True, shutdown_timeout=0.2)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    relay = asyncio.ensure_future(orb.relay())
    yield port
    orb.stopping.set()
    relay.cancel()
    await runner.cleanup()
    await jd.cleanup()


async def get(port, path, method="GET", host=None, cookie=None):
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if cookie:
        headers["Cookie"] = cookie
    async with aiohttp.ClientSession() as c, c.request(method, f"http://127.0.0.1:{port}{path}", headers=headers,
                                                       allow_redirects=False) as r:
        return r.status, await r.read()


async def test_access_checks(orb_server):
    p = orb_server
    assert (await get(p, f"/?t={TOKEN}"))[0] == 200
    assert (await get(p, f"/app.js?t={TOKEN}"))[0] == 200
    assert (await get(p, "/app.js", cookie=f"orb_t={TOKEN}"))[0] == 200
    assert (await get(p, f"/?t={TOKEN}", host="evil.example:80"))[0] == 403
    assert (await get(p, f"/?t={TOKEN}", host=f"127.0.0.1:{p + 1}"))[0] == 403
    assert (await get(p, "/"))[0] == 403
    assert (await get(p, "/?t=wrong"))[0] == 403
    assert (await get(p, f"/?t={TOKEN}", method="POST"))[0] == 405
    for bad in ("/../server.py", "/%2e%2e/server.py", "/vendor/..%2f..%2fserver.py", "/..%2F..%2Fcore%2Fcli.py",
                "/nope.js"):
        assert (await get(p, bad + f"?t={TOKEN}"))[0] == 404, bad


async def test_sse_never_carries_text(orb_server):
    p = orb_server
    got = b""
    async with aiohttp.ClientSession() as c, c.get(f"http://127.0.0.1:{p}/events?t={TOKEN}") as r:
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/event-stream")
        try:
            async with asyncio.timeout(2):
                async for chunk in r.content.iter_any():
                    got += chunk
        except TimeoutError:
            pass
    msgs = [json.loads(l[6:]) for l in got.decode().splitlines() if l.startswith("data: ")]
    types = {m["type"] for m in msgs}
    assert {"state.change", "audio.level", "timings", "features.changed"} <= types
    assert not types & {"voice.prompt", "speech.spoken", "reply.played"}
    assert SECRET.encode() not in got and b"launch" not in got


def test_sanitize_drops_unknown():
    assert sanitize({"type": "voice.prompt", "data": {"text": "hi"}}) is None
    assert sanitize({"type": "state.change", "data": {"state": "bogus"}})["state"] == "error"


def _chrome():
    return shutil.which("google-chrome")


@pytest.mark.skipif(not _chrome(), reason="google-chrome not installed")
async def test_headless_render():
    d = Path(tempfile.mkdtemp())
    proc = await asyncio.create_subprocess_exec(
        str(Path(__file__).resolve().parent.parent / ".venv/bin/python"), "-m", "orb.server", "--sock", str(d / "none.sock"),
        cwd=str(Path(__file__).resolve().parent.parent), stdout=asyncio.subprocess.PIPE)
    try:
        url = json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))["url"]
        cmd = [_chrome(), "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               f"--user-data-dir={d / 'prof'}", "--no-first-run", "--window-size=520,520",
               "--timeout=6000", "--dump-dom", url]
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=90, text=True).stdout
        except (subprocess.TimeoutExpired, OSError):
            pytest.skip("headless Chrome did not run")
        if "<body" not in out:
            pytest.skip("headless Chrome produced no DOM")
        assert 'data-ready="48000 particles"' in out
    finally:
        proc.terminate()
        await proc.wait()
