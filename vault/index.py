"""F10 vault index: a read-only link graph of the markdown/text notes under the vault.

Nodes are notes (id = relative POSIX path) and tags (id = "#tag"). Edges come from [[wikilinks]],
[[link|alias]], markdown links to local .md files, and #tags. Nothing here ever writes to the vault.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

DEFAULT_VAULT = Path(os.path.expanduser(os.environ.get("VAULT_PATH") or "~/notes"))
EXTS = {".md", ".markdown", ".txt"}
MAX_BYTES = 2_000_000

WIKI = re.compile(r"\[\[([^\[\]\n|#]*)(?:#[^\[\]\n|]*)?(?:\|([^\[\]\n]*))?\]\]")
MDLINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
TAG = re.compile(r"(?:^|(?<=[\s,;]))#([A-Za-z][\w/-]*)", re.M)
FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.M | re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
H1 = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.M)


def norm(s: str) -> str:
    """Search key: casefold, strip diacritics, and drop hyphens/underscores/spaces ("follow-up" == "followup")."""
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[\s\-_‐-―]+", "", s)


def strip_code(text: str) -> str:
    return INLINE_CODE.sub("", FENCE.sub("", text))


def parse(text: str) -> dict:
    """Raw link targets in one note: wikilinks (with alias), local markdown links, and tags."""
    body = strip_code(text)
    wikis = [(m.group(1).strip(), (m.group(2) or "").strip() or None) for m in WIKI.finditer(body)
             if m.group(1).strip()]
    md = []
    for m in MDLINK.finditer(body):
        t = unquote(m.group(1).split("#", 1)[0])
        if t and "://" not in t and not t.startswith(("mailto:", "#")) and t.lower().endswith((".md", ".markdown", ".txt")):
            md.append(t)
    tags = sorted({t.rstrip("/-").lower() for t in TAG.findall(body)} - {""})
    return {"wiki": wikis, "md": md, "tags": tags}


@dataclass
class Vault:
    root: Path
    nodes: dict[str, dict] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)  # node id -> normalised title+path

    def graph(self) -> dict:
        return {"nodes": list(self.nodes.values()), "links": [{"source": a, "target": b} for a, b in self.edges]}

    def search(self, q: str, limit: int = 30) -> list[dict]:
        k = norm(q)
        if not k:
            return []
        hits = [(0 if norm(n["title"]).startswith(k) else 1, -n["links"], nid)
                for nid, n in self.nodes.items() if k in self.keys[nid]]
        return [self.nodes[nid] for *_, nid in sorted(hits)[:limit]]


def iter_files(root: Path):
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns[:] = sorted(d for d in dns if not d.startswith(".") and d != "node_modules")
        for fn in sorted(fns):
            p = Path(dp) / fn
            if p.suffix.lower() in EXTS and not p.is_symlink() and not fn.startswith("."):
                yield p


def build(root: Path = DEFAULT_VAULT) -> Vault:
    root = root.resolve()
    v = Vault(root)
    texts: dict[str, str] = {}
    by_stem: dict[str, list[str]] = {}
    for p in iter_files(root):
        rel = p.relative_to(root).as_posix()
        try:
            if p.stat().st_size > MAX_BYTES:
                continue
            with open(p, "rb") as f:  # read-only
                text = f.read().decode("utf-8", "replace")
        except OSError:
            continue
        texts[rel] = text
        m = H1.search(text) if p.suffix != ".txt" else None
        v.nodes[rel] = {"id": rel, "title": (m.group(1).strip() if m else p.stem)[:120], "kind": "note", "links": 0}
        by_stem.setdefault(norm(p.stem), []).append(rel)
        by_stem.setdefault(norm(PurePosixPath(rel).with_suffix("").as_posix()), []).append(rel)

    def resolve_wiki(src: str, target: str) -> str | None:
        t = target.replace("\\", "/").strip("/")
        if t in v.nodes:
            return t
        cands = by_stem.get(norm(re.sub(r"\.(md|markdown|txt)$", "", t, flags=re.I))) or \
            by_stem.get(norm(PurePosixPath(t).stem))
        if not cands:
            return None
        here = PurePosixPath(src).parent.as_posix()
        return min(cands, key=lambda c: (PurePosixPath(c).parent.as_posix() != here, len(c), c))

    def resolve_md(src: str, target: str) -> str | None:
        parts: list[str] = []
        base = [] if target.startswith("/") else list(PurePosixPath(src).parent.parts)
        for seg in base + target.split("/"):
            if seg in ("", "."):
                continue
            if seg == "..":
                if not parts and not base:
                    return None
                if parts:
                    parts.pop()
                continue
            parts.append(seg)
        rel = "/".join(parts)
        return rel if rel in v.nodes else None

    seen: set[tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        if a != b and (a, b) not in seen and (b, a) not in seen:
            seen.add((a, b))
            v.edges.append((a, b))
            v.nodes[a]["links"] += 1
            v.nodes[b]["links"] += 1

    for rel, text in texts.items():
        if rel.endswith(".txt"):
            continue
        p = parse(text)
        for target, _alias in p["wiki"]:
            if (dst := resolve_wiki(rel, target)):
                add(rel, dst)
        for target in p["md"]:
            if (dst := resolve_md(rel, target)):
                add(rel, dst)
        for tag in p["tags"]:
            tid = "#" + tag
            v.nodes.setdefault(tid, {"id": tid, "title": tid, "kind": "tag", "links": 0})
            add(rel, tid)
    v.keys = {nid: norm(n["title"]) + "\0" + norm(nid) for nid, n in v.nodes.items()}
    return v
