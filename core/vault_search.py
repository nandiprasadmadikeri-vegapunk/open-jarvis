"""Semantic search over the vault for `GET /vault/search` and `jarvis vault-search`.

Reuses core/semantic.py (heading chunks, cosine top-k). Results under SCORE_FLOOR are dropped; when nothing is
left the reply says so. If the MiniLM model is missing or fails, it falls back to keyword search. Keyword hits
carry no score, so the floor cannot apply to them. The vault is only read.

The listener is a separate aiohttp app bound to 127.0.0.1 on a random port. Every request must carry the
per-launch token (Authorization: Bearer) and an exact Host header of 127.0.0.1:<port> or localhost:<port>.
"""
from __future__ import annotations

import hmac
import logging
import os
import secrets
import socket
from pathlib import Path

from core import embed, semantic

log = logging.getLogger("jarvis")

SCORE_FLOOR = 0.35
MAX_K = 10
NOTHING = "I found nothing relevant in your notes."


def search_vault(q: str, k: int = 5, home: Path | None = None, vault: Path | None = None) -> dict:
    """Top hits for q: {"mode", "reason", "hits": [{"path", "heading", "score"}], "line1"}. Never raises."""
    q = (q or "").strip()
    k = max(1, min(int(k), MAX_K))
    home = home or embed.HOME
    vault = vault or semantic.vault_root()
    if not q:
        return _reply("keyword", "empty query", [], line1="Ask me what to look for in your notes.")
    try:
        ok, why = embed.available()
        if not ok:
            raise embed.EmbedError(why)
        emb = embed.get_embedder()
        with semantic._lock:
            semantic.vault_sync(vault, home, emb)
            idx = semantic.Index(semantic.index_dir(home), "vault")
            idx.load()
            qv = emb.embed([q])[0]
            ranked = semantic.search(idx, qv, k, min_score=SCORE_FLOOR)
        hits = [{"path": rec["key"], "heading": rec["heading"], "score": round(s, 4)} for s, rec in ranked]
        return _reply("semantic", "ok", hits)
    except Exception as e:  # noqa: BLE001 - the voice path must never crash on a search
        reason = str(e) if isinstance(e, embed.EmbedError) else type(e).__name__
        log.warning("vault search unavailable (%s); keyword fallback", reason)
        try:
            kw = semantic.keyword_vault(vault, q, k)
        except Exception as e2:  # noqa: BLE001
            log.warning("vault keyword fallback failed (%s)", type(e2).__name__)
            kw = []
        hits = [{"path": h["src"], "heading": h["heading"], "score": None} for h in kw]
        return _reply("keyword", reason, hits)


def warm(home: Path | None = None, vault: Path | None = None) -> dict:
    """Build or refresh the vault index in the background so the first question does not wait for it."""
    home = home or embed.HOME
    vault = vault or semantic.vault_root()
    try:
        ok, why = embed.available()
        if not ok:
            return {"ok": False, "reason": why}
        emb = embed.get_embedder()
        with semantic._lock:
            report = semantic.vault_sync(vault, home, emb)
        log.info("vault index warm changed=%s removed=%s chunks=%s seconds=%s",
                 report["changed"], report["removed"], report["chunks"], report["seconds"])
        return {"ok": True, **report}
    except Exception as e:  # noqa: BLE001
        log.warning("vault index warm failed (%s)", type(e).__name__)
        return {"ok": False, "reason": str(e) or type(e).__name__}


def _reply(mode: str, reason: str, hits: list[dict], line1: str | None = None) -> dict:
    if line1 is None:
        if hits:
            first = hits[0]
            line1 = f"The best match is {first['path']}" + (f", under {first['heading']}" if first["heading"] else "") + "."
        else:
            line1 = NOTHING
    return {"ok": True, "mode": mode, "reason": reason, "hits": hits, "line1": line1}


# ---- guarded listener -----------------------------------------------------------------------------------

def make_vault_app(search, token: str, port: int):
    """aiohttp app with one route, GET /vault/search?q=&k=. `search(q, k)` is run off the event loop."""
    import asyncio
    from aiohttp import web

    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @web.middleware
    async def guard(req, handler):
        if req.headers.get("Host", "") not in hosts:
            return web.json_response({"ok": False, "error": "bad host"}, status=403)
        auth = req.headers.get("Authorization", "")
        given = auth[7:] if auth.startswith("Bearer ") else ""
        if not given or not hmac.compare_digest(given.encode(), token.encode()):
            return web.json_response({"ok": False, "error": "token required"}, status=401)
        return await handler(req)

    async def vault_search(req):
        q = req.query.get("q", "")
        try:
            k = int(req.query.get("k", "5"))
        except ValueError:
            return web.json_response({"ok": False, "error": "k must be an integer"}, status=400)
        result = await asyncio.to_thread(search, q, k)
        return web.json_response(result)

    app = web.Application(middlewares=[guard])
    app.router.add_get("/vault/search", vault_search)
    return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def new_token() -> str:
    return secrets.token_urlsafe(24)
