"""Vault semantic search: paraphrase recall, score floor, keyword fallback, guarded endpoint, read-only vault."""
import hashlib
import json
import socket

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from core import embed, vault_search as VS

TOKEN = "tok-" + "s" * 24

NOTES = {
    "eng/deploy.md": "# Release rollout\n\nWe ship the service by moving canary traffic to the new build in stages.\n",
    "finance/budget.md": "# Quarterly budget\n\nTravel and software spend are capped at the planning level each quarter.\n",
    "people/onboarding.md": "# New hire setup\n\nLaptop, badge and accounts are prepared before the first day.\n",
}


def _make_vault(root):
    for rel, text in NOTES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def _snapshot(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*") if p.is_file()}


def _real_model_ready():
    return embed.available()[0]


class _FakeEmbedder:
    """Deterministic hashed bag-of-words vectors, so the floor and ranking are testable without the model."""

    def embed(self, texts, batch=32):
        out = np.zeros((len(texts), embed.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                w = "".join(c for c in w if c.isalnum())
                if w:
                    out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % embed.DIM] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(n, 1e-12, None)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(embed, "available", lambda: (True, "model ready"))
    monkeypatch.setattr(embed, "get_embedder", lambda: _FakeEmbedder())


def test_paraphrase_finds_right_note(tmp_path, monkeypatch):
    from pathlib import Path
    real = Path.home() / ".jarvis" / "models" / "all-MiniLM-L6-v2"
    if not ((real / "model.onnx").is_file() and (real / "tokenizer.json").is_file()):
        pytest.skip("MiniLM model not installed")
    # The suite's JARVIS_HOME is a temp dir, so point the embedder at the installed model explicitly.
    monkeypatch.setattr(embed, "MODEL_DIR", real)
    monkeypatch.setattr(embed, "_shared", embed.Embedder(real))
    vault = _make_vault(tmp_path / "vault")
    home = tmp_path / "home"
    r = VS.search_vault("how do we roll out new versions gradually", k=3, home=home, vault=vault)
    assert r["mode"] == "semantic"
    assert r["hits"] and r["hits"][0]["path"] == "eng/deploy.md"
    assert r["hits"][0]["score"] >= VS.SCORE_FLOOR
    assert "eng/deploy.md" in r["line1"]


def test_below_floor_query_returns_nothing(tmp_path, fake_model):
    vault = _make_vault(tmp_path / "vault")
    r = VS.search_vault("zxqv blorp wibble", k=3, home=tmp_path / "home", vault=vault)
    assert r["mode"] == "semantic"
    assert r["hits"] == []
    assert r["line1"] == VS.NOTHING


def test_hits_are_dropped_when_below_floor(tmp_path, fake_model):
    # A query sharing one word with a note scores well under 0.35 against that chunk.
    vault = _make_vault(tmp_path / "vault")
    r = VS.search_vault("laptop unrelated astronomy lecture planets", k=3, home=tmp_path / "home", vault=vault)
    assert all(h["score"] >= VS.SCORE_FLOOR for h in r["hits"])


def test_keyword_fallback_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "available", lambda: (False, "model missing"))
    vault = _make_vault(tmp_path / "vault")
    r = VS.search_vault("budget travel spend", k=3, home=tmp_path / "home", vault=vault)
    assert r["mode"] == "keyword"
    assert r["reason"] == "model missing"
    assert r["hits"] and r["hits"][0]["path"] == "finance/budget.md"


def test_fallback_when_embedder_raises(tmp_path, monkeypatch):
    class Broken:
        def embed(self, texts, batch=32):
            raise embed.EmbedError("inference failed")

    monkeypatch.setattr(embed, "available", lambda: (True, "model ready"))
    monkeypatch.setattr(embed, "get_embedder", lambda: Broken())
    vault = _make_vault(tmp_path / "vault")
    r = VS.search_vault("laptop badge accounts", k=3, home=tmp_path / "home", vault=vault)
    assert r["mode"] == "keyword"
    assert r["hits"][0]["path"] == "people/onboarding.md"


def test_empty_query(tmp_path, fake_model):
    r = VS.search_vault("   ", home=tmp_path / "home", vault=_make_vault(tmp_path / "vault"))
    assert r["hits"] == [] and r["ok"] is True


def test_vault_is_never_written(tmp_path, fake_model):
    vault = _make_vault(tmp_path / "vault")
    before = _snapshot(vault)
    VS.search_vault("staged rollout of the service", home=tmp_path / "home", vault=vault)
    VS.search_vault("zxqv nothing here", home=tmp_path / "home", vault=vault)
    assert _snapshot(vault) == before
    assert not (vault / ".jarvis").exists()


def _free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _serve(search, token=TOKEN):
    port = _free()
    runner = web.AppRunner(VS.make_vault_app(search, token, port))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner, port


@pytest.mark.asyncio
async def test_endpoint_returns_hits_and_guards_host_and_token():
    calls = []

    def search(q, k):
        calls.append((q, k))
        return {"ok": True, "mode": "semantic", "hits": [{"path": "a.md", "heading": "A", "score": 0.9}],
                "line1": "ok", "reason": "ok"}

    runner, port = await _serve(search)
    try:
        async with aiohttp.ClientSession() as c:
            good = {"Authorization": f"Bearer {TOKEN}"}
            url = f"http://127.0.0.1:{port}/vault/search"
            async with c.get(url, params={"q": "anything", "k": "2"}, headers=good) as r:
                assert r.status == 200
                body = await r.json()
            assert body["hits"][0] == {"path": "a.md", "heading": "A", "score": 0.9}
            assert calls == [("anything", 2)]

            async with c.get(url, params={"q": "x"}) as r:
                assert r.status == 401

            async with c.get(url, params={"q": "x"}, headers={"Authorization": "Bearer wrong"}) as r:
                assert r.status == 401

            async with c.get(url, params={"q": "x"}, headers={**good, "Host": "evil.example:80"}) as r:
                assert r.status == 403
            assert len(calls) == 1
    finally:
        await runner.cleanup()


def test_cli_payload_shape_is_json_with_line1():
    # The CLI prints the endpoint reply unchanged; the reply always carries line1 and ok.
    r = VS._reply("semantic", "ok", [])
    assert json.loads(json.dumps(r))["line1"] == VS.NOTHING
    assert r["ok"] is True
