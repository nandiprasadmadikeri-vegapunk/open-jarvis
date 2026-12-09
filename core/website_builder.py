"""Local, accuracy-first static restaurant website generation.

Claude/Jarvis performs research and content drafting; this module validates the resulting evidence pack and renders
the site without a hosted builder, database, template service, or runtime dependency.  A draft can always be
previewed, but it is publish-ready only when factual business fields have explicit provenance.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse


VERSION = 1
MAX_SPEC_BYTES = 2_000_000
MAX_IMAGE_BYTES = 12_000_000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".avif"}
SOURCE_KINDS = {"primary", "secondary", "owner"}
FACT_PATHS = (
    "business.name", "business.tagline", "business.description", "business.cuisine", "business.address",
    "business.phone", "business.email", "business.hours", "menu", "dining",
    "reservation.url", "reservation.email",
)
THEMES = {
    "saffron": {"primary": "#8C2F1B", "accent": "#E9A23B", "ink": "#241B17", "paper": "#FFF8EE"},
    "noir": {"primary": "#191919", "accent": "#C7A66B", "ink": "#F4EFE6", "paper": "#111111"},
    "coastal": {"primary": "#144B59", "accent": "#E7A86E", "ink": "#17323A", "paper": "#F2F7F5"},
    "garden": {"primary": "#31543B", "accent": "#D7A84A", "ink": "#203126", "paper": "#F5F2E8"},
}
TYPE_PRESETS = {
    "editorial": ("Georgia, 'Times New Roman', serif", "Inter, Arial, sans-serif"),
    "modern": ("Avenir Next, Avenir, Arial, sans-serif", "Inter, Arial, sans-serif"),
    "warm": ("Iowan Old Style, Palatino, Georgia, serif", "Avenir Next, Arial, sans-serif"),
    "classic": ("Baskerville, Georgia, serif", "Helvetica Neue, Arial, sans-serif"),
}
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _inside(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve(strict=False)
    return any(resolved == root or root in resolved.parents for root in roots)


def _url(value: object, *, https_only: bool = False) -> str:
    text = str(value or "").strip()
    parsed = urlparse(text)
    schemes = {"https"} if https_only else {"http", "https"}
    return text if parsed.scheme in schemes and bool(parsed.netloc) else ""


def _text(value: object, limit: int = 500) -> str:
    return " ".join(str(value or "").split())[:limit]


def _nested(spec: dict, path: str):
    value = spec
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def template_spec() -> dict:
    """A complete, safe starting point. Ellipses remain obvious draft values rather than fabricated facts."""
    return {
        "site": {"language": "en", "title": "Restaurant name", "description": "A concise search description."},
        "business": {
            "name": "Restaurant name", "tagline": "A distinctive, truthful promise", "description": "",
            "cuisine": "", "address": "", "phone": "", "email": "", "hours": [],
        },
        "research": {
            "status": "draft",
            "sources": [{"url": "https://example.com", "title": "Official business website",
                         "kind": "primary", "accessed": "YYYY-MM-DD"}],
            "verified_fields": {"business.name": "https://example.com"},
        },
        "theme": {"preset": "saffron", "type_preset": "editorial"},
        "hero": {"eyebrow": "Seasonal dining", "heading": "Restaurant name", "body": "",
                 "primary_cta": "Reserve a table", "secondary_cta": "Explore the menu"},
        "menu": [{"name": "Dinner", "description": "", "items": [
            {"name": "Dish name", "description": "Short description", "price": ""},
        ]}],
        "dining": [{"title": "The dining room", "description": "Describe only verified facilities or ambience.",
                    "image": ""}],
        "reservation": {"mode": "preview", "url": "", "email": "", "note": "Reservations coming soon."},
        "images": {"hero": ""},
    }


def load_spec(path: Path) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SPEC_BYTES:
        raise ValueError("website spec must be a regular JSON file under 2 MB")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid website spec: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("website spec must be a JSON object")
    return value


def validate_spec(spec: dict) -> dict:
    errors, warnings = [], []
    business = spec.get("business")
    if not isinstance(business, dict) or not _text(business.get("name"), 120):
        errors.append("business.name is required")
    if not isinstance(spec.get("site", {}), dict):
        errors.append("site must be an object")
    menu = spec.get("menu", [])
    dining = spec.get("dining", [])
    if not isinstance(menu, list):
        errors.append("menu must be a list")
    if not isinstance(dining, list):
        errors.append("dining must be a list")
    research = spec.get("research", {})
    if not isinstance(research, dict):
        errors.append("research must be an object")
        research = {}
    sources, source_urls = research.get("sources", []), set()
    if not isinstance(sources, list):
        errors.append("research.sources must be a list")
        sources = []
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or not _url(source.get("url")):
            errors.append(f"research.sources[{index}] needs an http(s) URL")
            continue
        if source.get("kind") not in SOURCE_KINDS:
            errors.append(f"research.sources[{index}].kind must be primary, secondary or owner")
        source_urls.add(str(source["url"]).strip())
    verified = research.get("verified_fields", {})
    if not isinstance(verified, dict):
        errors.append("research.verified_fields must be an object")
        verified = {}
    for field, provenance in verified.items():
        if provenance != "owner" and provenance not in source_urls:
            errors.append(f"{field} cites a source not present in research.sources")
    for path in FACT_PATHS:
        value = _nested(spec, path)
        if value and path not in verified:
            warnings.append(f"{path} has content but no verified provenance")
    reservation = spec.get("reservation", {})
    if not isinstance(reservation, dict):
        errors.append("reservation must be an object")
    else:
        mode = reservation.get("mode", "preview")
        if mode not in {"preview", "link", "email"}:
            errors.append("reservation.mode must be preview, link or email")
        elif mode == "link" and not _url(reservation.get("url"), https_only=True):
            errors.append("reservation.url must be https for link mode")
        elif mode == "email" and not EMAIL.fullmatch(str(reservation.get("email", "")).strip()):
            errors.append("reservation.email is invalid")
    theme = spec.get("theme", {})
    if not isinstance(theme, dict):
        errors.append("theme must be an object")
    else:
        if theme.get("preset", "saffron") not in THEMES:
            errors.append(f"theme.preset must be one of {', '.join(THEMES)}")
        if theme.get("type_preset", "editorial") not in TYPE_PRESETS:
            errors.append(f"theme.type_preset must be one of {', '.join(TYPE_PRESETS)}")
        for name in ("primary", "accent", "ink", "paper"):
            if theme.get(name) and not HEX.fullmatch(str(theme[name])):
                errors.append(f"theme.{name} must be a six-digit hex colour")
    publish_ready = not errors and not warnings and research.get("status") == "verified"
    if not errors and research.get("status") != "verified":
        warnings.append("research.status is not verified; generated output remains a preview draft")
    return {"valid": not errors, "publish_ready": publish_ready, "errors": errors, "warnings": warnings,
            "source_count": len(source_urls)}


class RestaurantSiteBuilder:
    def __init__(self, allowed_roots: list[str | Path]):
        self.roots = [Path(root).resolve() for root in allowed_roots]
        if not self.roots:
            raise ValueError("at least one website project root is required")

    def write_template(self, path: Path) -> Path:
        path = Path(path).resolve(strict=False)
        if not _inside(path, self.roots):
            raise ValueError("template path is outside the website project allowlist")
        if path.exists():
            raise FileExistsError("template path already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(template_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def build(self, spec: dict, output: Path, *, spec_dir: Path | None = None) -> dict:
        report = validate_spec(spec)
        if not report["valid"]:
            raise ValueError("; ".join(report["errors"]))
        output = Path(output).resolve(strict=False)
        if not _inside(output, self.roots):
            raise ValueError("website output is outside the project allowlist")
        if output.exists():
            raise FileExistsError("website output already exists; choose a new directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        try:
            assets, images = stage / "assets", stage / "assets" / "images"
            images.mkdir(parents=True)
            resolved_images = self._images(spec.get("images", {}), images, spec_dir)
            business = spec["business"]
            theme = self._theme(spec.get("theme", {}))
            (stage / "index.html").write_text(
                self._html(spec, report, resolved_images), encoding="utf-8",
            )
            (assets / "styles.css").write_text(self._css(theme), encoding="utf-8")
            (assets / "site.js").write_text(self._js(), encoding="utf-8")
            (stage / "research.json").write_text(
                json.dumps(spec.get("research", {}), indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            manifest = {
                "format": VERSION, "kind": "jarvis-restaurant-site", "name": _text(business.get("name"), 120),
                "generated_at": int(time.time()), "publish_ready": report["publish_ready"],
                "warnings": report["warnings"], "source_count": report["source_count"],
                "files": ["index.html", "assets/styles.css", "assets/site.js", "research.json"],
            }
            (stage / "site-manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            os.replace(stage, output)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return {"output": str(output), **report, "images": resolved_images,
                "files": ["index.html", "assets/styles.css", "assets/site.js", "research.json", "site-manifest.json"]}

    def _images(self, configured: object, destination: Path, spec_dir: Path | None) -> dict[str, str]:
        configured = configured if isinstance(configured, dict) else {}
        result = {}
        for slot, raw in configured.items():
            name = re.sub(r"[^a-z0-9_-]", "-", str(slot).casefold())[:40].strip("-")
            if not name or not raw:
                continue
            source = Path(str(raw))
            if not source.is_absolute() and spec_dir:
                source = spec_dir / source
            source = source.resolve(strict=False)
            if (not _inside(source, self.roots) or source.is_symlink() or not source.is_file()
                    or source.suffix.casefold() not in IMAGE_EXTS or source.stat().st_size > MAX_IMAGE_BYTES):
                raise ValueError(f"image {slot} must be an allowlisted raster file under 12 MB")
            target = destination / f"{name}{source.suffix.casefold()}"
            shutil.copyfile(source, target)
            result[name] = f"assets/images/{target.name}"
        if "hero" not in result:
            target = destination / "hero.svg"
            target.write_text(self._placeholder_svg(), encoding="utf-8")
            result["hero"] = "assets/images/hero.svg"
        return result

    @staticmethod
    def _theme(value: object) -> dict:
        value = value if isinstance(value, dict) else {}
        theme = {**THEMES[value.get("preset", "saffron")]}
        for name in theme:
            if HEX.fullmatch(str(value.get(name, ""))):
                theme[name] = value[name]
        heading, body = TYPE_PRESETS[value.get("type_preset", "editorial")]
        return {**theme, "heading_font": heading, "body_font": body}

    @staticmethod
    def _placeholder_svg() -> str:
        return """<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1000" viewBox="0 0 1600 1000" role="img" aria-label="Abstract restaurant preview artwork"><defs><radialGradient id="a"><stop stop-color="#e9a23b"/><stop offset="1" stop-color="#301813"/></radialGradient><filter id="b"><feTurbulence baseFrequency=".008" numOctaves="3"/><feBlend mode="soft-light" in="SourceGraphic"/></filter></defs><rect width="1600" height="1000" fill="url(#a)"/><circle cx="1170" cy="260" r="370" fill="#fff" opacity=".12"/><circle cx="330" cy="820" r="480" fill="#000" opacity=".18"/><rect width="1600" height="1000" filter="url(#b)" opacity=".4"/></svg>"""

    def _html(self, spec: dict, report: dict, images: dict[str, str]) -> str:
        esc = lambda value, limit=600: html.escape(_text(value, limit), quote=True)
        business, hero = spec["business"], spec.get("hero", {})
        site, reservation = spec.get("site", {}), spec.get("reservation", {})
        menu, dining = spec.get("menu", []), spec.get("dining", [])
        lang = re.sub(r"[^A-Za-z-]", "", str(site.get("language", "en")))[:12] or "en"
        name = esc(business.get("name"), 120)
        sections = [("home", "Home")]
        if menu:
            sections.append(("menu", "Menu"))
        if dining:
            sections.append(("dining", "Dining"))
        sections.extend((("reserve", "Reservations"), ("visit", "Visit")))
        nav = "".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in sections)
        menu_html = "".join(
            f'<article class="menu-card"><header><p class="eyebrow">{esc(group.get("description"), 240)}</p>'
            f'<h3>{esc(group.get("name"), 100)}</h3></header><div class="menu-items">' + "".join(
                f'<div class="menu-item"><div><h4>{esc(item.get("name"), 120)}</h4>'
                f'<p>{esc(item.get("description"), 260)}</p></div><strong>{esc(item.get("price"), 30)}</strong></div>'
                for item in group.get("items", []) if isinstance(item, dict)
            ) + "</div></article>" for group in menu if isinstance(group, dict)
        )
        dining_html = "".join(
            f'<article class="dining-card"><span>{index:02d}</span><div><h3>{esc(item.get("title"), 120)}</h3>'
            f'<p>{esc(item.get("description"), 500)}</p></div></article>'
            for index, item in enumerate((item for item in dining if isinstance(item, dict)), 1)
        )
        hours = "".join(
            f'<li><span>{esc(item.get("days"), 80)}</span><strong>{esc(item.get("hours"), 80)}</strong></li>'
            for item in business.get("hours", []) if isinstance(item, dict)
        ) or "<li><span>Hours</span><strong>Confirm with the restaurant</strong></li>"
        mode = reservation.get("mode", "preview")
        if mode == "link":
            action = f'<a class="button button-light" href="{html.escape(_url(reservation.get("url"), https_only=True), quote=True)}" target="_blank" rel="noopener noreferrer">Open secure booking</a>'
        else:
            address = esc(reservation.get("email"), 200) if mode == "email" else ""
            action = (
                f'<form class="booking-form" data-mode="{mode}" data-email="{address}">'
                '<label>Date<input name="date" type="date" required></label>'
                '<label>Time<input name="time" type="time" required></label>'
                '<label>Guests<select name="guests"><option>2</option><option>3</option><option>4</option><option>5</option><option>6+</option></select></label>'
                '<label>Name<input name="name" autocomplete="name" required></label>'
                '<label>Email<input name="email" type="email" autocomplete="email" required></label>'
                '<button class="button button-light" type="submit">Request a table</button>'
                '<p class="form-status" role="status" aria-live="polite"></p></form>'
            )
        banner = "" if report["publish_ready"] else (
            '<div class="draft-banner" role="status">Research draft — verify business facts and booking before publishing.</div>'
        )
        address = esc(business.get("address"), 300) or "Address to be confirmed"
        phone = esc(business.get("phone"), 80)
        email_addr = esc(business.get("email"), 200)
        contact = " · ".join(value for value in (phone, email_addr) if value) or "Contact details to be confirmed"
        title = esc(site.get("title") or business.get("name"), 160)
        description = esc(site.get("description") or business.get("description"), 240)
        return f"""<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="{description}"><title>{title}</title><link rel="stylesheet" href="assets/styles.css">
<script src="assets/site.js" defer></script></head><body>{banner}
<header class="site-header"><a class="brand" href="#home">{name}</a><button class="nav-toggle" type="button" aria-expanded="false" aria-controls="site-nav"><span></span><span></span></button><nav id="site-nav">{nav}</nav><a class="nav-cta" href="#reserve">Reserve</a></header>
<main><section class="hero" id="home"><img src="{images['hero']}" alt="" fetchpriority="high"><div class="hero-shade"></div><div class="hero-copy"><p class="eyebrow">{esc(hero.get('eyebrow') or business.get('cuisine'), 100)}</p><h1>{esc(hero.get('heading') or business.get('name'), 180)}</h1><p>{esc(hero.get('body') or business.get('description'), 600)}</p><div class="hero-actions"><a class="button" href="#reserve">{esc(hero.get('primary_cta') or 'Reserve a table', 60)}</a><a class="text-link" href="#menu">{esc(hero.get('secondary_cta') or 'Explore the menu', 60)} →</a></div></div><div class="hero-note"><span>Open for dining</span><strong>{esc(business.get('tagline'), 140)}</strong></div></section>
<section class="intro"><p class="eyebrow">The restaurant</p><h2>{esc(business.get('tagline') or 'A considered dining experience', 180)}</h2><p>{esc(business.get('description'), 800)}</p></section>
{f'<section class="section" id="menu"><div class="section-heading"><p class="eyebrow">Food & drink</p><h2>The menu</h2><p>Seasonal selections may change. Confirm availability and prices when booking.</p></div><div class="menu-grid">{menu_html}</div></section>' if menu else ''}
{f'<section class="section dining" id="dining"><div class="section-heading"><p class="eyebrow">The experience</p><h2>Dining, your way</h2></div><div class="dining-grid">{dining_html}</div></section>' if dining else ''}
<section class="reservation" id="reserve"><div><p class="eyebrow">Reservations</p><h2>Join us at the table</h2><p>{esc(reservation.get('note') or 'Choose your preferred date and party size.', 300)}</p></div>{action}</section>
<section class="visit" id="visit"><div><p class="eyebrow">Visit</p><h2>{address}</h2><p>{contact}</p></div><ul>{hours}</ul></section></main>
<footer><a class="brand" href="#home">{name}</a><p>© <span data-year></span> {name}. Crafted with care.</p><a href="#home">Back to top ↑</a></footer></body></html>"""

    @staticmethod
    def _css(theme: dict) -> str:
        return f""":root{{--primary:{theme['primary']};--accent:{theme['accent']};--ink:{theme['ink']};--paper:{theme['paper']};--heading:{theme['heading_font']};--body:{theme['body_font']};--line:color-mix(in srgb,var(--ink) 18%,transparent)}}*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);line-height:1.6}}a{{color:inherit}}.draft-banner{{padding:.55rem 5vw;background:#fff1b8;color:#392a00;text-align:center;font-size:.82rem;font-weight:700}}.site-header{{height:78px;padding:0 5vw;display:flex;align-items:center;gap:2rem;border-bottom:1px solid var(--line);position:sticky;top:0;background:color-mix(in srgb,var(--paper) 91%,transparent);backdrop-filter:blur(16px);z-index:20}}.brand{{font:700 1.2rem/1 var(--heading);text-decoration:none;letter-spacing:.04em}}nav{{display:flex;gap:1.6rem;margin-left:auto}}nav a,.nav-cta{{text-decoration:none;font-size:.78rem;text-transform:uppercase;letter-spacing:.13em}}.nav-cta{{padding:.7rem 1rem;border:1px solid currentColor}}.nav-toggle{{display:none;margin-left:auto;border:0;background:none}}.nav-toggle span{{display:block;width:24px;border-top:2px solid;margin:6px}}.hero{{min-height:calc(100vh - 78px);position:relative;display:grid;align-items:end;padding:9vw 7vw;color:#fff;overflow:hidden}}.hero>img,.hero-shade{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}}.hero-shade{{background:linear-gradient(90deg,rgba(16,8,5,.82),rgba(16,8,5,.14) 68%),linear-gradient(0deg,rgba(0,0,0,.4),transparent 55%)}}.hero-copy{{position:relative;max-width:760px;z-index:1}}.eyebrow{{text-transform:uppercase;letter-spacing:.19em;font-weight:700;font-size:.72rem}}h1,h2,h3,h4,p{{margin-top:0}}h1,h2,h3{{font-family:var(--heading);font-weight:500;line-height:.96}}h1{{font-size:clamp(4rem,10vw,9rem);letter-spacing:-.055em;margin:.2em 0}}h2{{font-size:clamp(2.7rem,6vw,5.7rem);letter-spacing:-.04em}}h3{{font-size:2rem}}.hero-copy>p:not(.eyebrow){{font-size:1.1rem;max-width:590px}}.hero-actions{{display:flex;gap:1.4rem;align-items:center;margin-top:2rem}}.button{{display:inline-flex;border:0;background:var(--accent);color:#17100b;padding:1rem 1.35rem;text-decoration:none;font-weight:800;text-transform:uppercase;letter-spacing:.08em;font-size:.75rem;cursor:pointer}}.text-link{{text-underline-offset:5px}}.hero-note{{position:absolute;right:5vw;bottom:5vw;z-index:2;display:grid;text-align:right}}.hero-note span{{font-size:.7rem;text-transform:uppercase;letter-spacing:.15em}}.intro,.section,.visit,.reservation{{padding:9vw 7vw}}.intro{{display:grid;grid-template-columns:1fr 2fr;gap:4vw;border-bottom:1px solid var(--line)}}.intro h2{{grid-column:2;margin-bottom:.3em}}.intro>p:last-child{{grid-column:2;max-width:720px;font-size:1.05rem}}.section-heading{{display:grid;grid-template-columns:1fr 2fr;gap:3vw;align-items:end;margin-bottom:4rem}}.section-heading h2{{margin:0}}.menu-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2rem}}.menu-card{{border-top:2px solid;padding-top:1.5rem}}.menu-item{{display:flex;justify-content:space-between;gap:2rem;padding:1.2rem 0;border-top:1px solid var(--line)}}.menu-item h4{{font-size:1rem;margin-bottom:.2rem}}.menu-item p{{font-size:.9rem;opacity:.72;margin:0}}.dining{{background:var(--primary);color:var(--paper)}}.dining-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:color-mix(in srgb,var(--paper) 25%,transparent)}}.dining-card{{background:var(--primary);padding:2.5rem;min-height:300px;display:flex;flex-direction:column;justify-content:space-between}}.dining-card>span{{font-family:var(--heading);font-size:3rem;color:var(--accent)}}.reservation{{display:grid;grid-template-columns:1fr 1.2fr;gap:7vw;background:var(--accent);color:#21150d}}.booking-form{{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem}}.booking-form label{{font-size:.72rem;text-transform:uppercase;letter-spacing:.1em}}input,select{{display:block;width:100%;margin-top:.35rem;padding:.9rem;border:1px solid rgba(0,0,0,.25);background:rgba(255,255,255,.65);font:inherit}}.button-light{{background:#17100b;color:#fff;align-self:end;justify-content:center}}.form-status{{grid-column:1/-1;font-weight:700}}.visit{{display:grid;grid-template-columns:1.4fr 1fr;gap:8vw}}.visit ul{{list-style:none;padding:0;margin:0}}.visit li{{display:flex;justify-content:space-between;gap:2rem;padding:1rem 0;border-bottom:1px solid var(--line)}}footer{{padding:2rem 5vw;display:flex;justify-content:space-between;align-items:center;border-top:1px solid var(--line);font-size:.8rem}}@media(max-width:800px){{.site-header{{height:68px}}.nav-toggle{{display:block}}.nav-cta{{display:none}}nav{{display:none;position:absolute;left:0;right:0;top:68px;background:var(--paper);padding:2rem 5vw;flex-direction:column;border-bottom:1px solid var(--line)}}nav.open{{display:flex}}.hero{{min-height:76vh;padding:7rem 6vw 4rem}}.hero-note{{display:none}}.intro,.section,.visit,.reservation{{padding:5rem 6vw}}.intro,.section-heading,.reservation,.visit{{grid-template-columns:1fr}}.intro h2,.intro>p:last-child{{grid-column:1}}.menu-grid,.dining-grid{{grid-template-columns:1fr}}.booking-form{{grid-template-columns:1fr}}footer{{align-items:flex-start;gap:1rem;flex-direction:column}}}}@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}*{{animation:none!important;transition:none!important}}}}"""

    @staticmethod
    def _js() -> str:
        return """const toggle=document.querySelector('.nav-toggle');const nav=document.querySelector('#site-nav');toggle?.addEventListener('click',()=>{const open=nav.classList.toggle('open');toggle.setAttribute('aria-expanded',String(open))});nav?.addEventListener('click',()=>{nav.classList.remove('open');toggle?.setAttribute('aria-expanded','false')});document.querySelector('[data-year]').textContent=String(new Date().getFullYear());document.querySelectorAll('.booking-form').forEach(form=>form.addEventListener('submit',event=>{event.preventDefault();const status=form.querySelector('.form-status');if(!form.reportValidity())return;if(form.dataset.mode==='email'&&form.dataset.email){const data=new FormData(form);const subject=encodeURIComponent('Table request from '+data.get('name'));const body=encodeURIComponent(`Requested date: ${data.get('date')}\nTime: ${data.get('time')}\nGuests: ${data.get('guests')}\nGuest email: ${data.get('email')}`);status.textContent='Opening your email app. The restaurant must confirm the reservation.';window.location.href=`mailto:${form.dataset.email}?subject=${subject}&body=${body}`}else{status.textContent='Preview only — connect a verified booking link or restaurant email before publishing.'}}));"""
