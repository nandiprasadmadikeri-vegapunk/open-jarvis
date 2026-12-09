import json
import os
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from core.website_builder import RestaurantSiteBuilder, template_spec, validate_spec
from orb.server import free_port
from website.preview import make_app, safe_file


TOKEN = "site-" + "x" * 24


def verified_spec() -> dict:
    spec = template_spec()
    spec["site"] = {"language": "en", "title": "Ember & Rice", "description": "Seasonal regional dining."}
    spec["business"] = {
        "name": "Ember & Rice", "tagline": "Regional cooking over fire", "description": "A seasonal dining room.",
        "cuisine": "Regional Indian", "address": "12 Market Street", "phone": "", "email": "",
        "hours": [{"days": "Tue–Sun", "hours": "6–11 PM"}],
    }
    spec["hero"] = {
        "eyebrow": "Regional Indian", "heading": "Ember & Rice", "body": "A seasonal dining room.",
        "primary_cta": "Reserve a table", "secondary_cta": "Explore the menu",
    }
    spec["menu"] = [{"name": "Dinner", "description": "Seasonal", "items": [
        {"name": "Coal-roasted pumpkin", "description": "Sesame and chilli", "price": "₹620"},
    ]}]
    spec["dining"] = [{"title": "Counter", "description": "An open-kitchen counter.", "image": ""}]
    source = "https://restaurant.example/official"
    spec["research"] = {
        "status": "verified", "sources": [
            {"url": source, "title": "Official website", "kind": "primary", "accessed": "2026-11-29"},
        ],
        "verified_fields": {path: source for path in (
            "business.name", "business.tagline", "business.description", "business.cuisine", "business.address",
            "business.hours", "menu", "dining",
        )},
    }
    spec["reservation"] = {"mode": "preview", "url": "", "email": "", "note": "Booking opens soon."}
    return spec


def test_research_validation_separates_valid_draft_from_publish_ready():
    draft = validate_spec(template_spec())
    assert draft["valid"] and not draft["publish_ready"] and draft["warnings"]
    ready = validate_spec(verified_spec())
    assert ready == {"valid": True, "publish_ready": True, "errors": [], "warnings": [], "source_count": 1}


def test_research_validation_rejects_unlisted_sources_and_unsafe_booking():
    spec = verified_spec()
    spec["research"]["verified_fields"]["business.name"] = "https://unlisted.example"
    spec["reservation"] = {"mode": "link", "url": "http://booking.example"}
    report = validate_spec(spec)
    assert not report["valid"]
    assert any("not present" in error for error in report["errors"])
    assert any("must be https" in error for error in report["errors"])


def test_builder_generates_complete_responsive_escaped_site(tmp_path):
    builder = RestaurantSiteBuilder([tmp_path])
    spec = verified_spec()
    spec["business"]["tagline"] = "Regional <script>alert(1)</script> cooking"
    # The owner explicitly provided this changed copy; the provenance path remains valid.
    result = builder.build(spec, tmp_path / "site", spec_dir=tmp_path)
    root = Path(result["output"])
    markup = (root / "index.html").read_text()
    css = (root / "assets/styles.css").read_text()
    script = (root / "assets/site.js").read_text()
    manifest = json.loads((root / "site-manifest.json").read_text())
    assert result["publish_ready"] and manifest["publish_ready"]
    assert {"index.html", "research.json", "site-manifest.json"} <= {p.name for p in root.iterdir()}
    assert '<section class="hero"' in markup and 'id="menu"' in markup
    assert 'id="dining"' in markup and 'id="reserve"' in markup and 'id="visit"' in markup
    assert "Coal-roasted pumpkin" in markup and "₹620" in markup
    assert "<script>alert(1)</script>" not in markup and "&lt;script&gt;" in markup
    assert '<script src="assets/site.js" defer></script>' in markup
    assert "@media(max-width:800px)" in css and "booking-form" in script
    assert (root / "assets/images/hero.svg").is_file()


def test_draft_output_is_visibly_blocked_from_publish_claim(tmp_path):
    result = RestaurantSiteBuilder([tmp_path]).build(template_spec(), tmp_path / "draft")
    markup = (tmp_path / "draft/index.html").read_text()
    assert not result["publish_ready"]
    assert "Research draft" in markup and "connect a verified booking" in (tmp_path / "draft/assets/site.js").read_text()


def test_builder_copies_allowlisted_raster_and_rejects_svg_or_outside_paths(tmp_path):
    assets = tmp_path / "inputs"
    assets.mkdir()
    (assets / "hero.png").write_bytes(b"\x89PNG\r\n\x1a\nplaceholder")
    (assets / "bad.svg").write_text("<svg><script>alert(1)</script></svg>")
    spec = verified_spec()
    spec["images"] = {"hero": "inputs/hero.png"}
    result = RestaurantSiteBuilder([tmp_path]).build(spec, tmp_path / "raster", spec_dir=tmp_path)
    assert result["images"]["hero"] == "assets/images/hero.png"
    assert (tmp_path / "raster/assets/images/hero.png").read_bytes().startswith(b"\x89PNG")

    unsafe = verified_spec()
    unsafe["images"] = {"hero": "inputs/bad.svg"}
    with pytest.raises(ValueError, match="raster"):
        RestaurantSiteBuilder([tmp_path]).build(unsafe, tmp_path / "svg", spec_dir=tmp_path)


def test_builder_is_allowlisted_atomic_and_never_overwrites(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    builder = RestaurantSiteBuilder([root])
    output = root / "site"
    builder.build(verified_spec(), output)
    with pytest.raises(FileExistsError, match="already exists"):
        builder.build(verified_spec(), output)
    with pytest.raises(ValueError, match="allowlist"):
        builder.build(verified_spec(), tmp_path / "outside")
    with pytest.raises(ValueError, match="allowlist"):
        builder.write_template(tmp_path / "spec.json")


def test_template_write_refuses_existing_file(tmp_path):
    builder = RestaurantSiteBuilder([tmp_path])
    path = builder.write_template(tmp_path / "restaurant.json")
    assert json.loads(path.read_text())["reservation"]["mode"] == "preview"
    with pytest.raises(FileExistsError):
        builder.write_template(path)


def test_preview_safe_file_rejects_traversal_and_symlinks(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("safe")
    secret = tmp_path / "secret.html"
    secret.write_text("secret")
    os.symlink(secret, site / "link.html")
    assert safe_file(site.resolve(), "index.html") == site / "index.html"
    for value in ("../secret.html", "/etc/passwd", "./index.html", "link.html", "a\\b"):
        assert safe_file(site.resolve(), value) is None


@pytest.fixture
async def preview_server(tmp_path):
    RestaurantSiteBuilder([tmp_path]).build(verified_spec(), tmp_path / "site")
    port = free_port()
    runner = web.AppRunner(make_app(tmp_path / "site", TOKEN, port), shutdown_timeout=.2)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    yield port
    await runner.cleanup()


async def request(port, path, *, method="GET", host=None, cookie=None):
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if cookie:
        headers["Cookie"] = cookie
    async with aiohttp.ClientSession() as client, client.request(
        method, f"http://127.0.0.1:{port}{path}", headers=headers,
    ) as response:
        return response.status, await response.read(), response.headers


async def test_preview_is_token_host_and_method_protected(preview_server):
    port = preview_server
    status, body, headers = await request(port, f"/?t={TOKEN}")
    assert status == 200 and b"Ember &amp; Rice" in body
    assert "object-src 'none'" in headers["Content-Security-Policy"]
    assert "unsafe-inline" not in headers["Content-Security-Policy"]
    assert (await request(port, "/assets/styles.css", cookie=f"jarvis_site_t={TOKEN}"))[0] == 200
    assert (await request(port, "/"))[0] == 403
    assert (await request(port, f"/?t={TOKEN}", host="evil.example"))[0] == 403
    assert (await request(port, f"/?t={TOKEN}", method="POST"))[0] == 405
    for bad in ("/../core/cli.py", "/%2e%2e/core/cli.py", "/nope.js", "/site-manifest.json/extra"):
        assert (await request(port, bad + f"?t={TOKEN}"))[0] == 404
