"""Jarvis HUD: a local neon web face for the running Jarvis daemon.

The page never runs commands itself. It talks to jarvisd over the daemon's Unix socket, the same channel the
Claude Code mod uses: status and features come from the daemon, typed or spoken commands go to the daemon's
authenticated `/hud/command` route (the daemon addresses them to the active session only), and the daemon's event
stream is relayed to the browser as Server-Sent Events.

Run from the Jarvis checkout:  .venv/bin/python -m hud.server   then open the printed URL (it carries the
per-launch token once; the page then holds it in an HttpOnly cookie, as the orb window does).
Binds to 127.0.0.1 only. Access is checked by orb.server.local_guard: exact Host, the per-launch token on every
request (the stream included), and this HUD's own Origin on every write (a missing Origin is refused).
"""
import argparse
import secrets
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.jarvisd import INGRESS_FILE, INGRESS_HEADER, SOCK  # noqa: E402  shared with the daemon
from orb.server import local_guard  # noqa: E402  the same access check as the orb, vault and preview servers

HOST, PORT = "127.0.0.1", 8770
STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "hud_t"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
       "img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


def session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(SOCK)),
                                 timeout=aiohttp.ClientTimeout(total=20, sock_connect=3))


def offline() -> web.Response:
    return web.json_response({"ok": False, "error": "jarvisd is not running; start Claude Code in the Jarvis folder"},
                             status=503)


async def relay(method: str, path: str, payload=None, query=None, headers=None) -> web.Response:
    """Forward one JSON request to the daemon and return its answer unchanged."""
    try:
        async with session() as s:
            async with s.request(method, f"http://jarvisd{path}", json=payload, params=query,
                                 headers=headers) as r:
                text = await r.text()
                return web.Response(text=text or "{}", status=r.status, content_type="application/json")
    except (aiohttp.ClientError, OSError):
        return offline()


async def index(_):
    return web.FileResponse(STATIC / "index.html")


async def health(_):
    return await relay("GET", "/health")


async def stream(request: web.Request) -> web.StreamResponse:
    """Relay the daemon's NDJSON event stream as Server-Sent Events."""
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                       "X-Accel-Buffering": "no"})
    await resp.prepare(request)
    try:
        async with session() as s:
            # "watch-" marks a read-only viewer: it gets every event but never becomes the active session
            # and never keeps jarvisd alive (core/jarvisd.py WATCH_PREFIX).
            async with s.get("http://jarvisd/events", params={"session": "watch-hud"},
                             timeout=aiohttp.ClientTimeout(total=None, sock_read=None)) as upstream:
                async for raw in upstream.content:
                    line = raw.strip()
                    if line:
                        await resp.write(b"data: " + line + b"\n\n")
    except (aiohttp.ClientError, OSError, ConnectionResetError):
        await resp.write(b"event: offline\ndata: {}\n\n")
    return resp


def ingress_secret() -> str | None:
    """The daemon's per-boot secret (0600 run file); read per command so a daemon restart needs no HUD restart."""
    try:
        return INGRESS_FILE.read_text().strip() or None
    except OSError:
        return None


async def command(request: web.Request):
    """A typed or spoken command goes to the active Claude Code session, never to every session. The daemon
    builds the voice.prompt itself; it never counts as a guard confirmation."""
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text or len(text) > 4000:
        return web.json_response({"ok": False, "error": "say something first (up to 4000 characters)"}, status=400)
    secret = ingress_secret()
    if secret is None:
        return offline()
    return await relay("POST", "/hud/command", {"text": text}, headers={INGRESS_HEADER: secret})


async def talk(request: web.Request):
    return await relay("POST", "/talk", {"action": (await request.json()).get("action", "toggle")})


async def stop(_: web.Request):
    return await relay("POST", "/stop", {})


async def mute(request: web.Request):
    return await relay("POST", "/mute", {"on": bool((await request.json()).get("on"))})


async def features(request: web.Request):
    if request.method == "PUT":
        return await relay("PUT", "/features", await request.json())
    return await relay("GET", "/features")


async def panel(request: web.Request):
    """Read-only panels: ops briefing, tasks, stats. Only these paths are reachable from the page."""
    allowed = {"briefing": "/ops/briefing", "tasks": "/ops/tasks", "stats": "/ops/stats", "next": "/ops/next"}
    path = allowed.get(request.match_info["name"])
    if path is None:
        return web.json_response({"ok": False, "error": "unknown panel"}, status=404)
    return await relay("GET", path)


async def usage_panel(request: web.Request):
    """Read-only usage summary (core/usage.py), straight from ~/.jarvis/usage.db: counts and prices, no text."""
    import asyncio
    import json
    from core import usage
    period = request.query.get("period", "today")
    if period not in ("today", "week", "last"):
        return web.json_response({"ok": False, "error": "period: today, week or last"}, status=400)
    try:
        rep = await asyncio.to_thread(usage.report, period, limit=10)
    except Exception:  # noqa: BLE001
        return web.json_response({"ok": False, "error": "usage ledger unreadable"}, status=500)
    return web.Response(text=json.dumps(rep, default=sorted), content_type="application/json")


def build(token: str, port: int = PORT) -> web.Application:
    app = web.Application(client_max_size=64 * 1024,
                          middlewares=[local_guard(token, port, COOKIE, CSP, writes=("POST", "PUT"))])
    app.router.add_get("/", index)
    app.router.add_get("/favicon.ico", lambda _: web.Response(status=204))
    app.router.add_static("/static/", STATIC, show_index=False)
    app.router.add_get("/api/health", health)
    app.router.add_get("/api/stream", stream)
    app.router.add_post("/api/command", command)
    app.router.add_post("/api/talk", talk)
    app.router.add_post("/api/stop", stop)
    app.router.add_post("/api/mute", mute)
    app.router.add_get("/api/features", features)
    app.router.add_put("/api/features", features)
    app.router.add_get("/api/panel/{name}", panel)
    app.router.add_get("/api/usage", usage_panel)
    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hud")
    ap.add_argument("--port", type=int, default=PORT, help="0 picks a free port")
    a = ap.parse_args(argv)
    port = a.port
    if port == 0:
        from orb.server import free_port
        port = free_port()
    token = secrets.token_urlsafe(24)
    print(f"Jarvis HUD on http://{HOST}:{port}/?t={token} (daemon socket {SOCK})", flush=True)
    web.run_app(build(token, port), host=HOST, port=port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
