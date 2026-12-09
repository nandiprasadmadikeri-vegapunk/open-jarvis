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
_RECENT: list[dict] = []  # recent rewrites: {"ts", "said", "to", "key"}
LAST_KEYS: list[str] = []  # correction keys used by the latest apply_fuzzy call (for the vocab_applied signal)


def apply_fuzzy(text: str, mapping: dict, clock=time.time) -> tuple[str, int, int]:
    """Rewrite approved misheard forms (casefolded keys -> correct form). Returns (text, rewrites, fuzzy ones)."""
    LAST_KEYS.clear()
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
                hit = (s, e, w, target, said, said.casefold() != k, k)
                break
        if hit:
            s, e, w, target, said, was_fuzzy, key = hit
            out.append(text[last:s] + target)
            last, i, n, fuzzy = e, i + w, n + 1, fuzzy + was_fuzzy
            _RECENT.append({"ts": clock(), "said": said, "to": target, "key": key})
            LAST_KEYS.append(key)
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


# ---- automatic retraction of bad corrections ---------------------------------------------------------------
# Each approved correction (misheard key -> target) gets a Beta(alpha, beta) reliability posterior.
#   alpha = PRIOR_A + decayed uses the owner did not correct;  beta = PRIOR_B + decayed false rewrites.
# Every event is weighted 0.5^(age / RETRACT_HALF_LIFE_DAYS). A correction is suspended (no longer applied, at
# once, in memory) when mean = alpha / (alpha + beta) < SUSPEND_MEAN and it has >= SUSPEND_MIN_FALSE raw false
# rewrites. Suspension only removes an automatic rewrite, so it needs no confirmation; deleting it from
# config/stt_vocab.json for good still goes through a `jarvis improve` proposal (vocab_remove).
PRIOR_A, PRIOR_B = 1.0, 1.0
RETRACT_HALF_LIFE_DAYS = 14.0
SUSPEND_MEAN = 0.5
SUSPEND_MIN_FALSE = 3
SUSPEND_CACHE_S = 30.0
_PENDING_FALSE: list[dict] = []  # false rewrites seen by this process, before the trace writer stores them
_SUSPEND_CACHE: dict = {"at": 0.0, "keys": frozenset()}


def _key_of_false(sig: dict, mapping: dict) -> str | None:
    k = ((sig.get("meta") or {}).get("key") or "").casefold()
    if k in mapping:
        return k
    a = (sig.get("a") or "").casefold()  # older rows without meta.key: the rewritten target was in the prompt
    hits = [k for k, v in mapping.items() if v.casefold() and v.casefold() in a]
    return hits[0] if len(hits) == 1 else None


def reliability(signals: list[dict], mapping: dict, now: float | None = None) -> dict[str, dict]:
    """Beta posterior per correction key (casefolded keys -> target). Pure; signals as in traces.db."""
    now = now or time.time()
    mapping = {str(k).casefold(): str(v) for k, v in (mapping or {}).items()}
    out = {k: {"to": v, "uses": 0, "false": 0, "good_w": 0.0, "false_w": 0.0} for k, v in mapping.items()}
    for s in signals:
        w = 0.5 ** (max(0.0, now - s.get("ts", now)) / 86400 / RETRACT_HALF_LIFE_DAYS)
        if s.get("kind") == "vocab_applied":
            for k in (s.get("meta") or {}).get("keys") or []:
                if k in out:
                    out[k]["uses"] += 1
                    out[k]["good_w"] += w
        elif s.get("kind") == "vocab_false_rewrite":
            k = _key_of_false(s, mapping)
            if k:
                out[k]["false"] += 1
                out[k]["false_w"] += w
    for k, r in out.items():
        a = PRIOR_A + max(0.0, r["good_w"] - r["false_w"])  # a corrected use is not a good use
        b = PRIOR_B + r["false_w"]
        r.update(alpha=round(a, 3), beta=round(b, 3), mean=round(a / (a + b), 3),
                 suspended=a / (a + b) < SUSPEND_MEAN and r["false"] >= SUSPEND_MIN_FALSE)
        r.pop("good_w"), r.pop("false_w")
    return out


def suspended(signals: list[dict], mapping: dict, now: float | None = None) -> set[str]:
    return {k for k, r in reliability(signals, mapping, now).items() if r["suspended"]}


def note_false(rewrite: dict, now: float) -> None:
    """Called when a false rewrite is logged, so the next transcript sees it before the trace write lands."""
    _PENDING_FALSE.append({"kind": "vocab_false_rewrite", "ts": now, "a": rewrite.get("to", ""),
                           "meta": {"key": rewrite.get("key", "")}})
    del _PENDING_FALSE[:-50]
    _SUSPEND_CACHE["at"] = 0.0


def active_mapping(mapping: dict, load_signals, clock=time.time) -> dict:
    """`mapping` without suspended corrections. `load_signals()` returns trace signals; any error keeps all."""
    if not mapping:
        return mapping
    now = clock()
    if now - _SUSPEND_CACHE["at"] > SUSPEND_CACHE_S:
        try:
            sig = [s for s in load_signals() if s.get("kind") in ("vocab_applied", "vocab_false_rewrite")]
            seen = {(round(s["ts"], 3), (s.get("meta") or {}).get("key")) for s in sig
                    if s["kind"] == "vocab_false_rewrite"}
            sig += [p for p in _PENDING_FALSE if (round(p["ts"], 3), p["meta"]["key"]) not in seen]
            _SUSPEND_CACHE.update(at=now, keys=frozenset(suspended(sig, mapping, now)))
        except Exception:  # noqa: BLE001
            return mapping
    return {k: v for k, v in mapping.items() if k not in _SUSPEND_CACHE["keys"]}


def retraction_candidates(d: dict, vocab: dict) -> list[dict]:
    """One `vocab_remove` draft per suspended correction (analyzer hook for core/improve.py)."""
    corr = vocab.get("corrections") or {}
    rel = reliability(d.get("signals") or [], corr)
    out = []
    for orig, to in corr.items():
        r = rel.get(str(orig).casefold())
        if not r or not r["suspended"]:
            continue
        out.append({
            "kind": "stt_vocab_retract", "title": f'STT: stop treating "{orig}" as "{to}" (suspended)',
            "change": {"type": "vocab_remove", "target": "vocab", "corrections": {orig: to}, "keyterms": []},
            "evidence": {"uses": r["uses"], "false_rewrites": r["false"], "alpha": r["alpha"], "beta": r["beta"],
                         "p_reliable": r["mean"]},
            "replay": {"note": f"Beta({PRIOR_A:g},{PRIOR_B:g}) prior; alpha += uncorrected uses, beta += false "
                               f"rewrites, each x 0.5^(age/{RETRACT_HALF_LIFE_DAYS:g} d). Suspended when mean < "
                               f"{SUSPEND_MEAN} with >= {SUSPEND_MIN_FALSE} false rewrites; already not applied."},
        })
    return out
