"""Semantic index and retrieval for memory records and vault notes.

A vault index can be stored under ~/.jarvis/index. Memory vectors and IDs stay in process, with the original
records in memory.jsonl. A file is re-chunked and re-embedded
only when its (mtime_ns, size) signature changes; records of deleted files are dropped. The vault is read
only: nothing here writes under the vault root.

query() is the one entry point. It embeds the question, runs cosine top-k, adds any keyword hits the
embedding missed, and returns {"mode", "hits", "reason"}. If the model is missing or fails, it returns the
keyword results and logs the reason (never the query or any note text).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from core import embed
from core.memory import Memory, tokens

log = logging.getLogger("jarvis")

CHUNK_MAX = 1200          # characters per chunk (split on paragraphs past this)
MIN_SCORE = 0.30          # cosine floor: below it a hit is treated as "nothing relevant"
SNIPPET = 300
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
_lock = threading.Lock()


# ---- chunking --------------------------------------------------------------------------------------------

def _split_long(body: str) -> list[str]:
    """Pack paragraphs into pieces of at most CHUNK_MAX characters; hard-split a paragraph that is still too long."""
    pieces, cur = [], ""
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        while len(para) > CHUNK_MAX:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(para[:CHUNK_MAX])
            para = para[CHUNK_MAX:]
        if not para:
            continue
        if cur and len(cur) + len(para) + 2 > CHUNK_MAX:
            pieces.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pieces.append(cur)
    return pieces


def chunk_markdown(text: str, title: str = "") -> list[tuple[str, str]]:
    """Split a note at its headings. Returns (heading, body) pairs; a heading line inside a code fence is text.

    Text before the first heading gets the heading `title` (the file stem). Empty sections are dropped."""
    sections: list[tuple[str, list[str]]] = [(title, [])]
    fenced = False
    for line in (text or "").splitlines():
        if FENCE.match(line):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    out: list[tuple[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for piece in _split_long(body):
            out.append((heading, piece))
    return out


def chunk_file(path: Path, text: str) -> list[tuple[str, str]]:
    stem = path.stem
    if path.suffix.lower() == ".txt":
        return [(stem, p) for p in _split_long(text.strip())] if text.strip() else []
    return chunk_markdown(text, stem)


# ---- index storage ---------------------------------------------------------------------------------------

def index_dir(home: Path | None = None) -> Path:
    return (home or embed.HOME) / "index"


def _write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


class Index:
    def __init__(self, folder: Path, name: str):
        self.meta_path = folder / f"{name}.json"
        self.vec_path = folder / f"{name}.npy"
        self.files: dict[str, list] = {}   # key -> signature
        self.recs: list[dict] = []         # {key, heading, text}
        self.vecs = np.zeros((0, embed.DIM), dtype=np.float32)

    def load(self) -> None:
        try:
            meta = json.loads(self.meta_path.read_text())
            vecs = np.load(self.vec_path, allow_pickle=False)
            recs = meta["recs"]
            if vecs.shape == (len(recs), embed.DIM):
                self.files, self.recs, self.vecs = meta["files"], recs, vecs.astype(np.float32)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # missing or corrupt: start empty, the next sync rebuilds it

    def save(self) -> None:
        buf = io.BytesIO()
        np.save(buf, self.vecs, allow_pickle=False)
        _write_private(self.vec_path, buf.getvalue())
        _write_private(self.meta_path, json.dumps({"files": self.files, "recs": self.recs}).encode())


def sync(index: Index, current: dict[str, list], chunks_for: Callable[[str], list[tuple[str, str]]],
         emb: embed.Embedder, *, persist: bool = True) -> dict:
    """Bring the index in line with `current` ({key: signature}). Re-embeds only changed keys."""
    t0 = time.monotonic()
    changed = [k for k, sig in current.items() if index.files.get(k) != sig]
    removed = [k for k in index.files if k not in current]
    if not changed and not removed:
        return {"changed": 0, "removed": 0, "chunks": len(index.recs), "seconds": 0.0}
    drop = set(changed) | set(removed)
    keep = [i for i, r in enumerate(index.recs) if r["key"] not in drop]
    new_recs: list[dict] = []
    for k in changed:
        for heading, text in chunks_for(k):
            new_recs.append({"key": k, "heading": heading, "text": text})
    texts = [f"{r['heading']}\n{r['text']}" if r["heading"] else r["text"] for r in new_recs]
    new_vecs = emb.embed(texts)  # raises EmbedError before anything is saved
    index.vecs = np.concatenate([index.vecs[np.asarray(keep, dtype=np.intp)], new_vecs]).astype(np.float32)
    index.recs = [index.recs[i] for i in keep] + new_recs
    index.files = {k: sig for k, sig in index.files.items() if k not in drop}
    index.files.update({k: current[k] for k in changed})
    if persist:
        index.save()
    return {"changed": len(changed), "removed": len(removed), "chunks": len(index.recs),
            "seconds": round(time.monotonic() - t0, 3)}


# ---- the two corpora -------------------------------------------------------------------------------------

def vault_root() -> Path:
    from vault.index import DEFAULT_VAULT
    return Path(os.environ.get("VAULT_PATH") or DEFAULT_VAULT).resolve()


def _vault_files(root: Path):
    from vault.index import MAX_BYTES, iter_files
    for p in iter_files(root):
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size <= MAX_BYTES:
            yield p, st


def _read(p: Path) -> str:
    with open(p, "rb") as f:  # read-only
        return f.read().decode("utf-8", "replace")


def vault_sync(root: Path, home: Path | None = None, emb: embed.Embedder | None = None) -> dict:
    current, paths = {}, {}
    for p, st in _vault_files(root):
        rel = p.relative_to(root).as_posix()
        current[rel] = [st.st_mtime_ns, st.st_size]
        paths[rel] = p

    def chunks_for(rel: str):
        try:
            return chunk_file(paths[rel], _read(paths[rel]))
        except OSError:
            return []

    idx = Index(index_dir(home), "vault")
    idx.load()
    return sync(idx, current, chunks_for, emb or embed.get_embedder())


_memory_cache: tuple[Path, Index] | None = None


def _memory_index(path: Path, recs: dict, emb: embed.Embedder) -> Index:
    global _memory_cache
    current = {rid: [hashlib.sha256(r["text"].encode()).hexdigest()[:16]] for rid, r in recs.items()}

    def chunks_for(rid: str):
        return [("", recs[rid]["text"])]

    if _memory_cache is None or _memory_cache[0] != path:
        _memory_cache = (path, Index(path.parent, "memory"))
    idx = _memory_cache[1]
    sync(idx, current, chunks_for, emb, persist=False)
    for r in idx.recs:
        r["text"] = ""
    return idx


def clear_memory_cache(path: Path) -> None:
    global _memory_cache
    with _lock:
        if _memory_cache is not None and _memory_cache[0] == path:
            _memory_cache = None


# ---- retrieval -------------------------------------------------------------------------------------------

def search(idx: Index, qvec: np.ndarray, k: int = 5, min_score: float = MIN_SCORE) -> list[tuple[float, dict]]:
    """Top-k chunks by cosine, at most one per source key, scores below min_score dropped."""
    if not len(idx.recs):
        return []
    scores = idx.vecs @ qvec
    order = np.argsort(-scores)[:64]
    out, seen = [], set()
    for i in order:
        s = float(scores[i])
        if s < min_score:
            break
        r = idx.recs[int(i)]
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        out.append((s, r))
        if len(out) >= k:
            break
    return out


def keyword_vault(root: Path, q: str, k: int = 5) -> list[dict]:
    """Token overlap over the vault's chunks: the fallback when the model cannot run."""
    want = tokens(q)
    if not want:
        return []
    scored = []
    for p, _st in _vault_files(root):
        rel = p.relative_to(root).as_posix()
        for heading, text in chunk_file(p, _read(p)):
            n = len(want & tokens(f"{heading} {text}"))
            if n:
                scored.append((n, rel, heading, text))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out, seen = [], set()
    for n, rel, heading, text in scored:
        if rel in seen:
            continue
        seen.add(rel)
        out.append(_vault_hit(rel, heading, text, None))
        if len(out) >= k:
            break
    return out


def _vault_hit(src: str, heading: str, text: str, score: float | None) -> dict:
    return {"src": src, "heading": heading, "snippet": text[:SNIPPET], "score": None if score is None else round(score, 4)}


def _memory_hit(r: dict, score: float | None) -> dict:
    return {"src": f"memory:{r['id']}", "id": r["id"], "text": r["text"], "created": r.get("created"),
            "score": None if score is None else round(score, 4)}


def query(kind: str, q: str, k: int = 5, home: Path | None = None, vault: Path | None = None,
          memory_path: Path | None = None) -> dict:
    """Semantic top-k for kind "vault" or "memory", plus keyword hits the embedding missed.

    Returns {"mode": "semantic"|"keyword", "hits": [...], "reason": str}. Never raises."""
    q = (q or "").strip()
    if not q:
        return {"mode": "keyword", "hits": [], "reason": "empty query"}
    home = home or embed.HOME
    memory_path = memory_path or home / "memory.jsonl"
    vault = vault or vault_root()

    def keyword() -> list[dict]:
        if kind == "memory":
            return [_memory_hit(r, None) for r in Memory(memory_path).search(q, k)]
        return keyword_vault(vault, q, k)

    try:
        ok, why = embed.available()
        if not ok:
            raise embed.EmbedError(why)
        emb = embed.get_embedder()
        with _lock:
            if kind == "memory":
                by_id = {r["id"]: r for r in Memory(memory_path).load()}
                if not by_id:
                    return {"mode": "keyword", "hits": [], "reason": "empty memory"}
                idx = _memory_index(memory_path, by_id, emb)
            else:
                vault_sync(vault, home, emb)
                idx = Index(index_dir(home), "vault")
                idx.load()
            qv = emb.embed([q])[0]
            ranked = search(idx, qv, k)
        if kind == "memory":
            hits = [_memory_hit(by_id[rec["key"]], s) for s, rec in ranked if rec["key"] in by_id]
        else:
            hits = [_vault_hit(rec["key"], rec["heading"], rec["text"], s) for s, rec in ranked]
        have = {h["src"] for h in hits}
        extra = [h for h in keyword() if h["src"] not in have][:2]
        return {"mode": "semantic", "hits": hits + extra, "reason": "ok"}
    except Exception as e:  # noqa: BLE001 - never crash the daemon over recall
        reason = str(e) if isinstance(e, embed.EmbedError) else type(e).__name__
        log.warning("semantic %s search unavailable (%s); keyword fallback", kind, reason)
        return {"mode": "keyword", "hits": keyword(), "reason": reason}
