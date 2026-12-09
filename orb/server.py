"""The HD orb window's local server: static files plus one SSE stream of jarvisd's non-text events.

Binds 127.0.0.1 on a random port. Every request needs the per-launch token (query `t` once, then an
HttpOnly SameSite=Strict cookie) and the exact Host header. GET/HEAD only. Transcripts are never relayed:
only state, audio level, feature flags and numeric timings pass, rebuilt field by field.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

STATIC = (Path(__file__).resolve().parent / "static").resolve()
STATES = {"idle", "listening", "transcribing", "thinking", "speaking", "error"}
CTYPE = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".svg": "image/svg+xml", "": "text/plain"}


def _importmap_hash() -> str:
    """CSP hash of index.html's inline import map, so no other inline script can run."""
    m = re.search(r'<script type="importmap">(.*?)</script>', (STATIC / "index.html").read_text(), re.S)
    return f"'sha256-{base64.b64encode(hashlib.sha256(m.group(1).encode()).digest()).decode()}'" if m else ""


IDLE_CLIENT_EXIT_S = 20  # no window connected this long (after one was) -> stop
READS = ("GET", "HEAD")


def local_guard(token: str, port: int, cookie: str, csp: str, *, writes: tuple[str, ...] = ()):
    """aiohttp middleware shared by Jarvis's loopback web servers (the orb, the HUD).

    Exact Host (127.0.0.1 or localhost on this port, against DNS rebinding); the per-launch token (query `t`
    once, then an HttpOnly SameSite=Strict cookie named `cookie`); GET/HEAD plus only the `writes` methods; and
    every write must carry this server's own Origin. A missing Origin is refused, so a local process cannot
    write by simply leaving the header out."""
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}
    allowed = (*READS, *writes)

    @web.middleware
    async def guard(req: web.Request, handler):
        if req.host not in hosts:
            return web.Response(status=403, text="forbidden")
        if req.method not in allowed:
            return web.Response(status=405, text="method not allowed", headers={"Allow": ", ".join(allowed)})
        if req.method not in READS and req.headers.get("Origin") not in origins:
            return web.Response(status=403, text="forbidden")
        given = req.query.get("t") or req.cookies.get(cookie) or ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            return web.Response(status=403, text="forbidden")
        resp = await handler(req)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = csp
        if req.query.get("t") and not resp.prepared:
            resp.set_cookie(cookie, token, httponly=True, samesite="Strict", path="/")
        return resp

    return guard


def sanitize(ev: dict) -> dict | None:
    """Rebuild an event from whitelisted, non-text fields. Anything else is dropped."""
    t, d = ev.get("type"), ev.get("data") or {}
    if not isinstance(d, dict):
        return None
    if t == "state.change":
        st = d.get("state")
        return {"type": t, "state": st if st in STATES else "error", "down": bool(d.get("down"))}
    if t == "audio.level":
        try:
            return {"type": t, "rms": max(0.0, min(1.0, float(d.get("rms", 0))))}
        except (TypeError, ValueError):
            return None
    if t == "features.changed":
        feats = [{"id": str(f.get("id"))[:40], "enabled": bool(f.get("enabled"))}
                 for f in d.get("features", []) if isinstance(f, dict)]
        return {"type": t, "muted": bool(d.get("muted")), "features": feats}
    if t == "timings":
        return {"type": t, "ms": {str(k)[:24]: v for k, v in d.items()
                                  if isinstance(v, (int, float)) and not isinstance(v, bool)}}
    return None


class Orb:
    def __init__(self, sock: Path, token: str, port: int):
        self.sock, self.token, self.port = sock, token, port
        self.clients: set[asyncio.Queue] = set()
        self.last: dict[str, dict] = {}
        self.had_client = False
        self.no_client_since = time.monotonic()
        self.jarvisd_seen = False
        self.stopping = asyncio.Event()

    def push(self, msg: dict) -> None:
        if msg["type"] != "audio.level":
            self.last[msg["type"]] = msg
        for q in self.clients:
            if q.qsize() < 200:
                q.put_nowait(msg)

    async def relay(self) -> None:
        """Subscribe to jarvisd like `jarvis attach`, as a watcher session (never addressed, never keeps it alive)."""
        sid = "watch-orb-" + secrets.token_hex(4)
        fails = 0
        while not self.stopping.is_set():
            try:
                conn = aiohttp.UnixConnector(path=str(self.sock))
                async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as c, \
                        c.get("http://jarvis/events", params={"session": sid}) as r:
                    self.jarvisd_seen, fails = True, 0
                    async for line in r.content:
                        line = line.strip()
                        if not line:
                            continue
                        with contextlib.suppress(ValueError):
                            if (msg := sanitize(json.loads(line))) is not None:
                                self.push(msg)
            except (aiohttp.ClientError, OSError):
                pass
            self.push({"type": "state.change", "state": "error", "down": True})
            fails += 1
            if self.jarvisd_seen and fails >= 5:  # jarvisd went away and stayed away (~5 s): close too
                self.stopping.set()
                return
            await asyncio.sleep(1)

    async def watch_clients(self) -> None:
        while not self.stopping.is_set():
            await asyncio.sleep(1)
            if self.clients:
                self.no_client_since = time.monotonic()
            elif self.had_client and time.monotonic() - self.no_client_since > IDLE_CLIENT_EXIT_S:
                self.stopping.set()

    # ---- HTTP --------------------------------------------------------------------
    def make_app(self) -> web.Application:
        csp = ("default-src 'self'; script-src 'self' " + _importmap_hash() + "; style-src 'self' 'unsafe-inline'; "
               "connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'")
        guard = local_guard(self.token, self.port, "orb_t", csp)

        async def events(req: web.Request):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await resp.prepare(req)
            q: asyncio.Queue = asyncio.Queue()
            self.clients.add(q)
            self.had_client = True
            try:
                for msg in list(self.last.values()):
                    await resp.write(f"data: {json.dumps(msg)}\n\n".encode())
                while not self.stopping.is_set():
                    try:
                        msg = await asyncio.wait_for(q.get(), 5)
                        await resp.write(f"data: {json.dumps(msg)}\n\n".encode())
                    except asyncio.TimeoutError:
                        await resp.write(b": ka\n\n")
            except (ConnectionResetError, asyncio.CancelledError):
                pass
            finally:
                self.clients.discard(q)
            return resp

        async def static(req: web.Request):
            rel = req.match_info.get("path") or "index.html"
            try:
                p = (STATIC / rel).resolve()
            except (OSError, ValueError):
                raise web.HTTPNotFound()
            if not p.is_relative_to(STATIC) or not p.is_file() or p.suffix not in CTYPE:
                raise web.HTTPNotFound()
            return web.Response(body=p.read_bytes(), content_type=CTYPE[p.suffix],
                                headers={"Cache-Control": "no-store"})

        app = web.Application(middlewares=[guard])
        app.router.add_get("/events", events)
        app.router.add_get("/{path:.*}", static)
        return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def work_area() -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the desktop work area in XWayland coordinates (what an X11 Chrome sees); None if unknown."""
    try:
        out = subprocess.run(["xprop", "-root", "_NET_WORKAREA"], capture_output=True, text=True, timeout=3,
                             env={**os.environ, "DISPLAY": os.environ.get("DISPLAY") or ":0"}).stdout
        x, y, w, h = (int(v) for v in out.split("=", 1)[1].split(",")[:4])
        # Chrome's X11 flags are in DIPs = X pixels / (Xft.dpi / 96) (192 dpi -> 2 under GNOME scaling).
        dpi = subprocess.run(["xrdb", "-query"], capture_output=True, text=True, timeout=3,
                             env={**os.environ, "DISPLAY": os.environ.get("DISPLAY") or ":0"}).stdout
        m = re.search(r"Xft\.dpi:\s*(\d+)", dpi)
        s = int(m.group(1)) / 96 if m else 1.0
        x, y, w, h = (round(v / s) for v in (x, y, w, h))
        return (x, y, w, h) if w > 0 and h > 0 else None
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def window_geometry(area: tuple[int, int, int, int] | None) -> list[str]:
    """Right third of the work area at full height; a 520x520 window when the area is unknown."""
    if area is None:
        return ["--window-size=520,520"]
    x, y, w, h = area
    third = w // 3
    return [f"--window-size={third},{h}", f"--window-position={x + w - third},{y}"]


def chrome_cmd(url: str, profile: Path, area: tuple[int, int, int, int] | None = None) -> list[str]:
    # X11 (XWayland) on purpose: Wayland clients can't place their own windows, XWayland ones can.
    return [shutil.which("google-chrome") or "google-chrome", f"--app={url}", *window_geometry(area),
            f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
            "--class=JarvisOrb", "--ozone-platform=x11"]


async def serve(sock: Path, port: int, token: str, launch: bool, profile: Path) -> int:
    orb = Orb(sock, token, port)
    runner = web.AppRunner(orb.make_app(), handler_cancellation=True, shutdown_timeout=1.0)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    url = f"http://127.0.0.1:{port}/?t={token}"
    tasks = [asyncio.ensure_future(orb.relay()), asyncio.ensure_future(orb.watch_clients())]
    proc = None
    if launch:
        profile.mkdir(parents=True, exist_ok=True)
        os.chmod(profile, 0o700)
        proc = await asyncio.create_subprocess_exec(*chrome_cmd(url, profile, work_area()), stdin=subprocess.DEVNULL,
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tasks.append(asyncio.ensure_future(proc.wait()))  # the window closed -> stop
    else:
        print(json.dumps({"port": port, "url": url}), flush=True)
    await asyncio.wait([*tasks, asyncio.ensure_future(orb.stopping.wait())], return_when=asyncio.FIRST_COMPLETED)
    orb.stopping.set()
    if proc and proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    for t in tasks:
        t.cancel()
    await runner.cleanup()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orb")
    ap.add_argument("--sock", type=Path, default=None)
    ap.add_argument("--launch", action="store_true", help="open the Chrome app window and stop when it closes")
    a = ap.parse_args(argv)
    from core.jarvisd import HOME, SOCK
    return asyncio.run(serve(a.sock or SOCK, free_port(), secrets.token_urlsafe(24), a.launch, HOME / "orb-profile"))


if __name__ == "__main__":
    sys.exit(main())
