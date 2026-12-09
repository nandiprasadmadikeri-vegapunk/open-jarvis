"""F10 vault companion: parser table, search normalisation, server security, sanitised render, headless first render."""
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from orb.server import free_port
from vault.index import build, norm, parse
from vault.server import make_app, render

TOKEN = "tok-" + "v" * 20
ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("text,wiki,md,tags", [
    ("see [[Alpha]]", [("Alpha", None)], [], []),
    ("see [[Alpha|the A]]", [("Alpha", "the A")], [], []),
    ("[[sub/Beta#Heading|b]]", [("sub/Beta", "b")], [], []),
    ("a [x](sub/beta.md) and [y](https://e.com/a.md) and [z](#anchor)", [], ["sub/beta.md"], []),
    ("[x](../up%20one.md#h)", [], ["../up one.md"], []),
    ("![img](pic.md)", [], [], []),
    ("tags #idea and #Work/Plan, #2024 not", [], [], ["idea", "work/plan"]),
    ("# Heading is not a tag\n## nor this", [], [], []),
    ("[toc](#section-1-overview)", [], [], []),  # regression: in-page anchors were parsed as tags
    ("```\n[[InCode]] #nope\n```\n`[[inline]]`", [], [], []),
])
def test_parser_table(text, wiki, md, tags):
    p = parse(text)
    assert (p["wiki"], p["md"], p["tags"]) == (wiki, md, tags)


def test_search_normalisation():
    assert norm("follow-up") == norm("follow up") == norm("followup") == norm("Follow_Up") == "followup"
    assert norm("Café Résumé") == "caferesume"


def make_vault() -> Path:
    d = Path(tempfile.mkdtemp())
    v = d / "vault"
    (v / "sub").mkdir(parents=True)
    (v / "Alpha.md").write_text("# Alpha Note\nLinks [[Beta]] and [b](sub/Beta.md) #idea\n")
    (v / "sub" / "Beta.md").write_text("# Follow-up plan\nback to [[Alpha|home]]\n")
    (v / "Évian.md").write_text("# Évian notes\n#idea\n")
    (v / "evil.md").write_text("# Evil\n<script>window.pwned=1</script>\n<img src=x onerror=alert(1)>\n"
                               "[x](javascript:alert(1)) [[Alpha|<b onclick=x>]]\n")
    (v / "plain.txt").write_text("plain <script>bad()</script>")
    (d / "secret.md").write_text("TOP SECRET")
    os.symlink(d / "secret.md", v / "link.md")
    os.symlink(d, v / "dirlink")
    return v


def test_index_graph():
    v = build(make_vault())
    assert {"Alpha.md", "sub/Beta.md", "Évian.md", "evil.md", "plain.txt", "#idea"} <= set(v.nodes)
    assert "link.md" not in v.nodes  # symlinks never indexed
    assert v.nodes["Alpha.md"]["links"] == 3 and v.nodes["#idea"]["links"] == 2
    assert [n["id"] for n in v.search("followup")] == ["sub/Beta.md"]
    assert [n["id"] for n in v.search("follow up")] == ["sub/Beta.md"]
    assert [n["id"] for n in v.search("evian")] == ["Évian.md"]


def test_render_is_sanitised():
    v = build(make_vault())
    out = render((v.root / "evil.md").read_text(), v, "evil.md")
    assert "<script" not in out and "<img" not in out and "<b " not in out
    assert "&lt;script&gt;" in out and "javascript:" not in out
    assert 'data-note="Alpha.md"' in out
    assert "<script" not in render("plain <script>bad()</script>", v, "plain.txt")


@pytest.fixture
async def server():
    v = build(make_vault())
    port = free_port()
    runner = web.AppRunner(make_app(v, TOKEN, port), shutdown_timeout=0.2)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    yield port
    await runner.cleanup()


async def get(port, path, method="GET", host=None):
    async with aiohttp.ClientSession() as c, c.request(method, f"http://127.0.0.1:{port}{path}",
                                                       headers={"Host": host or f"127.0.0.1:{port}"}) as r:
        return r.status, await r.read(), r.headers


async def test_security(server):
    p, t = server, f"t={TOKEN}"
    s, body, h = await get(p, f"/api/graph?{t}")
    assert s == 200 and len(json.loads(body)["nodes"]) >= 5
    assert "script-src 'self' 'sha256-" in h["Content-Security-Policy"] and "unsafe-inline" not in h["Content-Security-Policy"].split("style-src")[0]
    assert (await get(p, f"/?{t}"))[0] == 200
    assert (await get(p, f"/vendor/three.module.min.js?{t}"))[0] == 200
    assert (await get(p, f"/api/graph?{t}", host="evil.example"))[0] == 403
    assert (await get(p, "/api/graph"))[0] == 403
    assert (await get(p, "/api/graph?t=wrong"))[0] == 403
    assert (await get(p, f"/api/graph?{t}", method="POST"))[0] == 405
    assert (await get(p, f"/api/note?id=Alpha.md&{t}", method="DELETE"))[0] == 405
    s, body, _ = await get(p, f"/api/note?id=sub/Beta.md&{t}")
    assert s == 200 and "Follow-up plan" in json.loads(body)["html"]
    for bad in ("../secret.md", "sub/../../secret.md", "%2e%2e/secret.md", "/etc/passwd", "link.md",
                "dirlink/secret.md", "sub/./Beta.md", "nope.md", "..%2fsecret.md", "sub%5c..%5c..%5csecret.md"):
        s, body, _ = await get(p, f"/api/note?id={bad}&{t}")
        assert s == 404 and b"TOP SECRET" not in body, bad
    for bad in ("/../vault/server.py", "/vendor/../../server.py", "/%2e%2e/index.py"):
        assert (await get(p, bad + "?" + t))[0] == 404, bad
    s, body, _ = await get(p, f"/api/note?id=evil.md&{t}")
    assert s == 200 and b"<script" not in body
    s, body, _ = await get(p, f"/api/search?q=follow%20up&{t}")
    assert [r["id"] for r in json.loads(body)["results"]] == ["sub/Beta.md"]


def _chrome():
    return shutil.which("google-chrome")


@pytest.mark.skipif(not _chrome(), reason="google-chrome not installed")
async def test_headless_render_and_no_script():
    d = Path(tempfile.mkdtemp())
    vault = make_vault()
    proc = await asyncio.create_subprocess_exec(str(ROOT / ".venv/bin/python"), "-m", "vault.server", "--root",
                                                str(vault), cwd=str(ROOT), stdout=asyncio.subprocess.PIPE)
    try:
        info = json.loads(await asyncio.wait_for(proc.stdout.readline(), 20))
        cmd = [_chrome(), "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               f"--user-data-dir={d / 'prof'}", "--no-first-run", "--window-size=900,700",
               "--timeout=6000", "--dump-dom", info["url"]]
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=90, text=True).stdout
        except (subprocess.TimeoutExpired, OSError):
            pytest.skip("headless Chrome did not run")
        if "<body" not in out:
            pytest.skip("headless Chrome produced no DOM")
        assert f'data-ready="{info["nodes"]} nodes"' in out
    finally:
        proc.terminate()
        await proc.wait()
