"""F10 vault companion server: read-only graph, note and search endpoints for the 3D notes map.

Same access model as orb/server.py: 127.0.0.1 on a random port, a per-launch token (query `t` once, then an
HttpOnly SameSite=Strict cookie), exact Host check, GET/HEAD only. Notes resolve strictly inside the vault
(no traversal, no symlinks), are opened O_RDONLY|O_NOFOLLOW, and render as escaped HTML with a tiny markdown
subset; the CSP allows no inline script. Nothing here writes to the vault.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import html
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

from aiohttp import web

from orb.server import free_port, work_area
from vault.index import DEFAULT_VAULT, EXTS, MAX_BYTES, WIKI, Vault, build

STATIC = (Path(__file__).resolve().parent / "static").resolve()
VENDOR = (Path(__file__).resolve().parent.parent / "orb" / "static" / "vendor").resolve()
CTYPE = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


def _importmap_hash() -> str:
    import base64
    import hashlib
    m = re.search(r'<script type="importmap">(.*?)</script>', (STATIC / "index.html").read_text(), re.S)
    return f"'sha256-{base64.b64encode(hashlib.sha256(m.group(1).encode()).digest()).decode()}'" if m else ""


# ---- safe note reading -------------------------------------------------------------
def safe_path(root: Path, rel: str) -> Path | None:
    """The note's path if `rel` names a regular vault file with no symlink anywhere on the way; else None."""
    if not rel or "\0" in rel or rel.startswith(("/", "\\")) or "\\" in rel:
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    p = root
    for seg in parts:
        p = p / seg
        if p.is_symlink():
            return None
    try:
        r = p.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not r.is_relative_to(root) or not r.is_file() or r.suffix.lower() not in EXTS:
        return None
    return r


def read_note(root: Path, rel: str) -> str | None:
    p = safe_path(root, rel)
    if p is None:
        return None
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        return f.read(MAX_BYTES).decode("utf-8", "replace")


# ---- markdown subset: escape everything first, then add a few known-safe tags ---------------
def _inline(s: str, v: Vault, src: str) -> str:
    """`s` is already HTML-escaped. Adds code, bold, italic, wikilinks and links (only http(s) or vault notes)."""
    codes: list[str] = []

    def keep(m):
        codes.append(f"<code>{m.group(1)}</code>")
        return f"\x00{len(codes) - 1}\x00"
    s = re.sub(r"`([^`]+)`", keep, s)

    def wiki(m):
        raw = html.unescape(m.group(0))
        mm = WIKI.match(raw)
        target, alias = (mm.group(1).strip(), (mm.group(2) or "").strip()) if mm else ("", "")
        hit = next((n["id"] for n in v.nodes.values() if n["kind"] == "note"
                    and (n["id"] == target or Path(n["id"]).stem.lower() == Path(target).stem.lower())), None)
        label = html.escape(alias or target)
        return f'<a class="note" data-note="{html.escape(hit, quote=True)}">{label}</a>' if hit else \
            f'<span class="missing">{label}</span>'
    s = re.sub(r"\[\[[^\[\]\n]+\]\]", wiki, s)

    def link(m):
        label, url = m.group(1), html.unescape(m.group(2))
        if re.match(r"https?://", url, re.I):
            return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{label}</a>'
        base = Path(src).parent.as_posix()
        target = os.path.normpath(os.path.join(base, url.split("#", 1)[0])).lstrip("./") if url[:1] != "#" else ""
        if target in v.nodes:
            return f'<a class="note" data-note="{html.escape(target, quote=True)}">{label}</a>'
        return label
    s = re.sub(r"!?\[([^\]\n]*)\]\(([^)\s]+)[^)]*\)", link, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", s)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)


def render(text: str, v: Vault, src: str) -> str:
    if src.endswith(".txt"):
        return f"<pre>{html.escape(text)}</pre>"
    out: list[str] = []
    lst: str | None = None
    para: list[str] = []
    lines = text.split("\n")

    def flush():
        nonlocal lst
        if para:
            out.append("<p>" + _inline(html.escape(" ".join(para)), v, src) + "</p>")
            para.clear()
        if lst:
            out.append(f"</{lst}>")
            lst = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^\s*(```|~~~)", ln):
            flush()
            fence, body = ln.strip()[:3], []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                body.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(body)) + "</code></pre>")
        elif m := re.match(r"^(#{1,6})\s+(.*)$", ln):
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(html.escape(m.group(2).rstrip('# ')), v, src)}</h{n}>")
        elif m := re.match(r"^\s*([-*+]|\d+[.)])\s+(.*)$", ln):
            if para:
                out.append("<p>" + _inline(html.escape(" ".join(para)), v, src) + "</p>")
                para.clear()
            kind = "ol" if m.group(1)[0].isdigit() else "ul"
            if lst != kind:
                if lst:
                    out.append(f"</{lst}>")
                out.append(f"<{kind}>")
                lst = kind
            out.append("<li>" + _inline(html.escape(m.group(2)), v, src) + "</li>")
        elif re.match(r"^\s*(---+|\*\*\*+)\s*$", ln):
            flush()
            out.append("<hr>")
        elif ln.startswith(">"):
            flush()
            out.append("<blockquote>" + _inline(html.escape(ln.lstrip("> ")), v, src) + "</blockquote>")
        elif ln.strip().startswith("|"):
            flush()
            out.append('<pre class="table">' + html.escape(ln) + "</pre>")
        elif not ln.strip():
            flush()
        else:
            if lst:
                flush()
            para.append(ln.strip())
        i += 1
    flush()
    return "\n".join(out)


# ---- HTTP ------------------------------------------------------------------------
def make_app(v: Vault, token: str, port: int) -> web.Application:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    csp = ("default-src 'self'; script-src 'self' " + _importmap_hash() + "; style-src 'self' 'unsafe-inline'; "
           "connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
           "form-action 'none'")
    graph_body = json.dumps(v.graph()).encode()

    @web.middleware
    async def guard(req: web.Request, handler):
        if req.host not in hosts:
            return web.Response(status=403, text="forbidden")
        if req.method not in ("GET", "HEAD"):
            return web.Response(status=405, text="method not allowed", headers={"Allow": "GET, HEAD"})
        given = req.query.get("t") or req.cookies.get("vault_t") or ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            return web.Response(status=403, text="forbidden")
        try:
            resp = await handler(req)
        except web.HTTPException as e:
            resp = web.Response(status=e.status, text=e.reason)
        resp.headers.update({"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                             "Content-Security-Policy": csp, "Cache-Control": "no-store"})
        if req.query.get("t"):
            resp.set_cookie("vault_t", token, httponly=True, samesite="Strict", path="/")
        return resp

    async def graph(req):
        return web.Response(body=graph_body, content_type="application/json")

    async def note(req):
        rel = req.query.get("id", "")
        text = read_note(v.root, rel)
        if text is None:
            raise web.HTTPNotFound()
        n = v.nodes.get(rel, {})
        return web.json_response({"id": rel, "title": n.get("title", rel), "links": n.get("links", 0),
                                  "html": render(text, v, rel)})

    async def search(req):
        return web.json_response({"results": v.search(req.query.get("q", ""))})

    def serve_from(base: Path, rel: str):
        try:
            p = (base / rel).resolve()
        except (OSError, ValueError):
            raise web.HTTPNotFound()
        if not p.is_relative_to(base) or not p.is_file() or p.suffix not in CTYPE:
            raise web.HTTPNotFound()
        return web.Response(body=p.read_bytes(), content_type=CTYPE[p.suffix])

    async def vendor(req):
        return serve_from(VENDOR, req.match_info["path"])

    async def static(req):
        return serve_from(STATIC, req.match_info.get("path") or "index.html")

    app = web.Application(middlewares=[guard])
    app.router.add_get("/api/graph", graph)
    app.router.add_get("/api/note", note)
    app.router.add_get("/api/search", search)
    app.router.add_get("/vendor/{path:.*}", vendor)
    app.router.add_get("/{path:.*}", static)
    return app


def chrome_cmd(url: str, profile: Path, area) -> list[str]:
    import shutil
    if area:
        x, y, w, h = area
        geo = [f"--window-size={w * 2 // 3},{h}", f"--window-position={x},{y}"]
    else:
        geo = ["--window-size=1200,800"]
    return [shutil.which("google-chrome") or "google-chrome", f"--app={url}", *geo, f"--user-data-dir={profile}",
            "--no-first-run", "--no-default-browser-check", "--class=JarvisVault", "--ozone-platform=x11"]


async def serve(root: Path, port: int, token: str, launch: bool, profile: Path) -> int:
    v = build(root)
    runner = web.AppRunner(make_app(v, token, port), handler_cancellation=True, shutdown_timeout=1.0)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    url = f"http://127.0.0.1:{port}/?t={token}"
    if launch:
        profile.mkdir(parents=True, exist_ok=True)
        os.chmod(profile, 0o700)
        proc = await asyncio.create_subprocess_exec(*chrome_cmd(url, profile, work_area()), stdin=subprocess.DEVNULL,
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        await proc.wait()  # the window closed -> stop
    else:
        print(json.dumps({"port": port, "url": url, "nodes": len(v.nodes), "edges": len(v.edges)}), flush=True)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
    await runner.cleanup()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vault")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("VAULT_PATH") or DEFAULT_VAULT))
    ap.add_argument("--launch", action="store_true", help="open the Chrome app window and stop when it closes")
    a = ap.parse_args(argv)
    from core.jarvisd import HOME
    return asyncio.run(serve(a.root.resolve(), free_port(), secrets.token_urlsafe(24), a.launch,
                             HOME / "vault-profile"))


if __name__ == "__main__":
    sys.exit(main())
