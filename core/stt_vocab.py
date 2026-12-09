"""Learned STT vocabulary: weighted keyterms, keyterm biasing for Scribe and local Whisper, fuzzy corrections.

- Scoring: every misheard -> correct pair in ~/.jarvis/traces.db (signals `correction`, `repeat`) adds weight to the
  correct term: kind weight x recency decay x phonetic closeness of the pair. Closeness mixes Double Metaphone (the
  `metaphone` package, 0.6, BSD, pure Python: a faithful port of Lawrence Philips' algorithm, ~1k lines we would
  otherwise have to write and test ourselves) with normalised Levenshtein distance.
- `keyterm_candidates` turns the top N into one `jarvis improve` proposal (vocab_merge, keyterms only). Nothing is
  sent to any STT engine until the owner applies it.
- `approved_keyterms` reads config/stt_vocab.json `keyterms`, filtered to ElevenLabs' documented limits
  (https://elevenlabs.io/docs/api-reference/speech-to-text/convert: at most 50 characters, at most 5 words, none of
  < > { } [ ] \\). We cap at 100 terms: above 100 Scribe bills a 20 s minimum per request.
- `apply_fuzzy` rewrites approved corrections whose spoken form is phonetically identical and within a small edit
  distance (high bar), and remembers each rewrite so a following "no, I said X" logs `vocab_false_rewrite`.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

from metaphone import doublemetaphone

MAX_TERMS = 100  # documented hard limit 1000; >100 terms triggers Scribe's 20 s minimum billable duration
MAX_CHARS, MAX_WORDS = 50, 5
FORBIDDEN = re.compile(r"[<>{}\[\]\\]")
KEYTERM_MODELS = ("scribe_v2", "scribe_v3")  # "Keyterm prompting is available with Scribe v3 ... Scribe v2 ..."
HALF_LIFE_DAYS = 14.0
KIND_WEIGHT = {"correction": 2.0, "repeat": 1.0}  # explicit corrections count double (as in improve.py)
TOP_N = 20
FUZZY_MIN_LEN = 4  # never fuzzy-match short words ("a", "it", "cue")
FUZZY_MAX_EDIT = 0.25  # normalised edit distance; together with an identical Double Metaphone code
REWRITE_MEMORY_S = 60.0


# ---- similarity (pure) ----------------------------------------------------------------------------------
def edit_ratio(a: str, b: str) -> float:
    """Levenshtein distance / length of the longer string; 0 = identical, 1 = nothing in common."""
    a, b = a.casefold(), b.casefold()
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for jx, cb in enumerate(b, 1):
            cur.append(min(prev[jx] + 1, cur[jx - 1] + 1, prev[jx - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def codes(text: str) -> set[str]:
    """Double Metaphone codes of a phrase (word codes joined), primary and alternate."""
    words = re.findall(r"[a-z0-9']+", text.casefold())
    if not words:
        return set()
    prim = "".join(doublemetaphone(w)[0] for w in words)
    alt = "".join(doublemetaphone(w)[1] or doublemetaphone(w)[0] for w in words)
    return {c for c in (prim, alt) if c}


def phonetic_sim(a: str, b: str) -> float:
    ca, cb = codes(a), codes(b)
    if not ca or not cb:
        return 0.0
    if ca & cb:
        return 1.0
    return max(1.0 - edit_ratio(x, y) for x in ca for y in cb)


def closeness(a: str, b: str) -> float:
    return 0.6 * phonetic_sim(a, b) + 0.4 * (1.0 - edit_ratio(a, b))


def is_close(said: str, key: str) -> bool:
    """The high bar for a fuzzy rewrite: long enough, same sound, and only a letter or so apart."""
    if said.casefold() == key.casefold():
        return True
    if min(len(said), len(key)) < FUZZY_MIN_LEN:
        return False
    return bool(codes(said) & codes(key)) and edit_ratio(said, key) <= FUZZY_MAX_EDIT


# ---- weighted keyterms ----------------------------------------------------------------------------------
def valid_term(t: str) -> bool:
    t = (t or "").strip()
    return bool(t) and len(t) <= MAX_CHARS and len(t.split()) <= MAX_WORDS and not FORBIDDEN.search(t)


def score_terms(signals: list[dict], now: float | None = None) -> dict[str, dict]:
    now = now or time.time()
    out: dict[str, dict] = defaultdict(lambda: {"score": 0.0, "pairs": 0, "heard_as": set(), "last": 0.0})
    for s in signals:
        a, b = (s.get("a") or "").strip(), (s.get("b") or "").strip()
        if s.get("kind") not in KIND_WEIGHT or not a or not b or not valid_term(b):
            continue
        age = max(0.0, now - s["ts"]) / 86400
        r = out[b]
        r["score"] += KIND_WEIGHT[s["kind"]] * 0.5 ** (age / HALF_LIFE_DAYS) * (0.5 + 0.5 * closeness(a, b))
        r["pairs"] += 1
        r["heard_as"].add(a)
        r["last"] = max(r["last"], s["ts"])
    return dict(out)


def keyterm_candidates(d: dict, vocab: dict, min_ev: int = 2, top_n: int = TOP_N) -> list[dict]:
    """One draft proposal holding the top N new keyterms (analyzer hook for core/improve.py)."""
    have = {k.casefold() for k in (vocab.get("keyterms") or [])}
    scored = score_terms(d.get("signals") or [])
    ranked = sorted(((t, r) for t, r in scored.items() if r["pairs"] >= min_ev and t.casefold() not in have),
                    key=lambda x: -x[1]["score"])[:top_n]
    if not ranked:
        return []
    terms = [t for t, _ in ranked]
    return [{
        "kind": "stt_keyterms", "title": f"STT: bias speech-to-text towards {len(terms)} learned term(s)",
        "change": {"type": "vocab_merge", "target": "vocab", "corrections": {}, "keyterms": terms},
        "evidence": {t: {"score": round(r["score"], 2), "pairs": r["pairs"], "heard_as": sorted(r["heard_as"])[:5],
                         "last": time.strftime("%Y-%m-%d", time.localtime(r["last"]))} for t, r in ranked},
        "replay": {"note": "score = sum(kind weight x 0.5^(age/14 d) x (0.5 + 0.5 x closeness)); closeness = "
                           "0.6 Double Metaphone + 0.4 (1 - normalised edit distance). Keyterms bias, never rewrite."},
    }]


# ---- approved keyterms for the engines -------------------------------------------------------------------
_CACHE: dict = {"key": None, "terms": []}


def _paths() -> tuple[Path, Path]:
    from core import jarvisd, traces
    cfg = Path(jarvisd.CONFIG)
    return cfg, cfg.parent / traces.VOCAB_FILE


def _feature_on(cfg: Path) -> bool:
    try:
        from core import traces
        return bool(json.loads(cfg.read_text())["features"][traces.FEATURE_ID].get("enabled"))
    except Exception:  # noqa: BLE001
        return False


def clean(terms) -> list[str]:
    out, seen = [], set()
    for t in terms or []:
        t = str(t).strip()
        if valid_term(t) and t.casefold() not in seen:
            seen.add(t.casefold())
            out.append(t)
    return out[:MAX_TERMS]


def approved_keyterms() -> list[str]:
    """Owner-approved keyterms, empty while self_improvement is off or on any error."""
    try:
        cfg, vp = _paths()
        if not vp.exists() or not _feature_on(cfg):
            return []
        st = vp.stat()
        key = (str(vp), st.st_mtime_ns, st.st_size)
        if _CACHE["key"] != key:
            _CACHE.update(key=key, terms=clean(json.loads(vp.read_text()).get("keyterms")))
        return list(_CACHE["terms"])
    except Exception:  # noqa: BLE001
        return []


def hotwords_text(terms: list[str]) -> str:
    return ", ".join(terms)


# ---- fuzzy post-transcription correction ---------------------------------------------------------------
_TOKEN = re.compile(r"[\w']+")
_RECENT: list[dict] = []  # recent rewrites: {"ts", "said", "to"}


def apply_fuzzy(text: str, mapping: dict, clock=time.time) -> tuple[str, int, int]:
    """Rewrite approved misheard forms (casefolded keys -> correct form). Returns (text, rewrites, fuzzy ones)."""
    if not text or not mapping:
        return text, 0, 0
    spans = [(m.start(), m.end()) for m in _TOKEN.finditer(text)]
    keys = sorted(mapping, key=lambda k: (-len(k.split()), -len(k)))
    out, i, last, n, fuzzy = [], 0, 0, 0, 0
    while i < len(spans):
        hit = None
        for k in keys:
            w = len(k.split())
            if i + w > len(spans):
                continue
            s, e = spans[i][0], spans[i + w - 1][1]
            said = " ".join(text[a:b] for a, b in spans[i:i + w])
            target = mapping[k]
            if said.casefold() == target.casefold():
                continue
            if said.casefold() == k or is_close(said, k):
                hit = (s, e, w, target, said, said.casefold() != k)
                break
        if hit:
            s, e, w, target, said, was_fuzzy = hit
            out.append(text[last:s] + target)
            last, i, n, fuzzy = e, i + w, n + 1, fuzzy + was_fuzzy
            _RECENT.append({"ts": clock(), "said": said, "to": target})
            del _RECENT[:-20]
        else:
            i += 1
    out.append(text[last:])
    return "".join(out), n, fuzzy


def false_rewrite(a: str, b: str, now: float | None = None) -> dict | None:
    """A correction pair (a was in the sent prompt, b is what the owner says it should be) that undoes a recent
    rewrite: the owner meant what was heard. Returns that rewrite, once."""
    now = now or time.time()
    for r in reversed(_RECENT):
        if now - r["ts"] > REWRITE_MEMORY_S:
            break
        if a and b and r["to"].casefold() in a.casefold() and closeness(r["said"], b) >= 0.8:
            _RECENT.remove(r)
            return r
    return None
