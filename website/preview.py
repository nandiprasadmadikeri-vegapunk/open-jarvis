"""Token-protected localhost preview for generated Jarvis websites."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

from aiohttp import web

from orb.server import free_port

TYPES = {
    ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".avif": "image/avif", ".svg": "image/svg+xml",
}


def safe_file(root: Path, rel: str) -> Path | None:
    if not rel or "\0" in rel or rel.startswith(("/", "\\")) or "\\" in rel:
        return None
    parts = rel.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    candidate = root
    for part in parts:
        candidate = candidate / part
        if candidate.is_symlink():
            return None
    try:
        candidate = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return candidate if candidate.is_relative_to(root) and candidate.is_file() and candidate.suffix in TYPES else None


def make_app(root: Path, token: str, port: int) -> web.Application:
    root = Path(root).resolve()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    csp = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'none'; "
           "font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")

    @web.middleware
    async def guard(req: web.Request, handler):
        if req.host not in hosts:
            return web.Response(status=403, text="forbidden")
        if req.method not in {"GET", "HEAD"}:
            return web.Response(status=405, text="method not allowed", headers={"Allow": "GET, HEAD"})
        given = req.query.get("t") or req.cookies.get("jarvis_site_t") or ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            return web.Response(status=403, text="forbidden")
        response = await handler(req)
        response.headers.update({
            "Content-Security-Policy": csp, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
        })
        if req.query.get("t") and not response.prepared:
            response.set_cookie("jarvis_site_t", token, httponly=True, samesite="Strict", path="/")
        return response

    async def static(req: web.Request):
        rel = req.match_info.get("path") or "index.html"
        path = safe_file(root, rel)
        if path is None:
            raise web.HTTPNotFound()
        return web.Response(body=path.read_bytes(), content_type=TYPES[path.suffix])

    app = web.Application(middlewares=[guard])
    app.router.add_get("/{path:.*}", static)
    return app


async def serve(root: Path, *, launch: bool = True) -> int:
    root = Path(root).resolve()
    if not (root / "index.html").is_file() or not (root / "site-manifest.json").is_file():
        raise ValueError("preview root is not a generated Jarvis website")
    port, token = free_port(), secrets.token_urlsafe(24)
    runner = web.AppRunner(make_app(root, token, port), handler_cancellation=True, shutdown_timeout=1.0)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    url = f"http://127.0.0.1:{port}/?t={token}"
    if launch:
        browser = shutil.which("google-chrome") or shutil.which("chromium")
        if not browser:
            raise RuntimeError(f"no browser launcher found; open {url}")
        with tempfile.TemporaryDirectory(prefix="jarvis-site-preview-") as profile:
            os.chmod(profile, 0o700)
            argv = [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
                    "--no-default-browser-check", "--class=JarvisWebsitePreview"]
            proc = await asyncio.create_subprocess_exec(
                *argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            await proc.wait()
    else:
        print(json.dumps({"url": url, "root": str(root)}), flush=True)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
    await runner.cleanup()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis-website-preview")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(serve(args.root, launch=not args.no_launch))


if __name__ == "__main__":
    sys.exit(main())
