"""Self-improvement traces: per-turn outcome signals in ~/.jarvis/traces.db (0600), for `jarvis improve`.

What is kept is the minimum needed to tune local settings: counts, timings, scores, salted hashes of transcript
words (so a replay can ask "did this word appear in a turn that went fine?" without storing the turn), and short
normalised misheard -> corrected token pairs. No audio, no full transcripts, no reply text.

Capture never breaks or slows a voice turn: every entry point catches its own errors, logs once, and returns.
Database writes run on one background thread, in order. Nothing here changes behaviour except `correct()`, which
applies STT vocabulary corrections the owner approved with `jarvis improve apply` (config/stt_vocab.json).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

FEATURE_ID = "self_improvement"
SCHEMA_VERSION = 1
RETENTION_DAYS = 90
REPEAT_WINDOW_S = 30.0  # a repeat or rephrase of the same request within this long counts as a retry
CONTINUATION_S = 15.0  # a prompt this soon after a cut-off one may be the rest of the sentence
WAKE_RESOLVE_S = 75.0  # a wake with no command sent within this long was a false accept (max command 60 s + STT)
FEEDBACK_LINK_S = 600.0  # voice feedback ("good job") refers to a turn at most this old
STT_SOURCES = frozenset({"talk", "wake", "conversation", "owner"})  # transcripts; "hud" is typed text
ENDPOINT_FEATURE = {"wake": "wake_word", "conversation": "conversation", "owner": "always_listen"}  # Talk is manual
KINDS = frozenset({
    "interrupt", "barge_in", "repeat", "rephrase", "correction", "wake_accept", "wake_false_accept",
    "wake_near_miss", "endpoint_cutoff", "endpoint_continuation", "feedback_good", "feedback_bad", "speaker",
    "vocab_applied", "endpoint_pause", "endpoint_end", "vocab_false_rewrite",
    "wake_adaptive",  # features/adaptive_wake.py: what the adaptive threshold decided (or would have, in shadow)
})
TURN_FIELDS = frozenset({"outcome", "interrupted", "retried", "is_retry", "feedback"})

log = logging.getLogger("jarvis")


# ---- text helpers (pure, unit-tested) ------------------------------------------------------------------
STOP = frozenset({
    "a", "an", "the", "to", "of", "for", "in", "on", "at", "and", "or", "is", "are", "was", "it", "it's", "its",
    "me", "my", "i", "you", "your", "please", "can", "could", "would", "will", "what", "what's", "that", "this",
    "do", "does", "with", "about", "up", "now", "just", "so", "hey", "ok", "okay", "uh", "um",
})
_WAKE_WORDS = frozenset({"jarvis"})
_LEAD = frozenset({"hey", "hi", "ok", "okay"})


def norm_tokens(text: str) -> list[str]:
    """Lower-case words, apostrophes kept, punctuation dropped, the name "Jarvis" and a leading "hey" removed."""
    t = re.sub(r"[^a-z0-9' ]+", " ", (text or "").casefold().replace("’", "'"))
    words = [w.strip("'") for w in t.split()]
    words = [w for w in words if w and w not in _WAKE_WORDS]
    while words and words[0] in _LEAD:
        words.pop(0)
    return words


def content(tokens: list[str]) -> set[str]:
    return {t for t in tokens if t not in STOP}


def similarity(a: list[str], b: list[str]) -> float:
    """Jaccard overlap of content words (all words when either side has none)."""
    sa, sb = content(a), content(b)
    if not sa or not sb:
        sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def _short(tokens: list[str]) -> str:
    return " ".join(tokens)[:40]


def _pair(a: list[str], b: list[str]) -> tuple[str, str] | None:
    if not a or not b or a == b or len(a) > 3 or len(b) > 3:
        return None
    if not content(a) or not content(b):
        return None
    return _short(a), _short(b)


def substitution(prev: list[str], cur: list[str]) -> tuple[str, str] | None:
    """The one span that differs between two otherwise identical requests, as (was, now); else None."""
    ops = [op for op in difflib.SequenceMatcher(None, prev, cur, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(ops) != 1 or ops[0][0] != "replace":
        return None
    _, i1, i2, j1, j2 = ops[0]
    return _pair(prev[i1:i2], cur[j1:j2])


def closest_span(prev: list[str], corrected: list[str]) -> tuple[str, str] | None:
    """For "I said <corrected>": the span of the previous request that sounds most like it (char similarity)."""
    if not prev or not corrected or len(corrected) > 3:
        return None
    target = " ".join(corrected)
    best, best_ratio = None, 0.0
    for n in range(1, 4):
        for i in range(len(prev) - n + 1):
            window = prev[i:i + n]
            if window == corrected:
                return None  # the word was heard right: nothing was misheard
            ratio = difflib.SequenceMatcher(None, " ".join(window), target).ratio()
            if ratio > best_ratio:
                best, best_ratio = window, ratio
    return _pair(best, corrected) if best and best_ratio >= 0.4 else None


_CORRECTION = (
    re.compile(r"^(?:(?:no|nope|sorry|wrong|that's wrong|that is wrong) )*(?:i said|i meant|i asked for) "
               r"(?P<b>.+?)(?: not (?P<a>.+))?$"),
    re.compile(r"^(?:no |nope )+(?:it's|its|it is) (?P<b>.+?)(?: not (?P<a>.+))?$"),
    re.compile(r"(?:you misheard(?: me)?|that's not what i said|that is not what i said)"
               r"(?: i said (?P<b>.+?)(?: not (?P<a>.+))?)?$"),
)
_GOOD = re.compile(r"^(?:good job|well done|nice work|great job|nice one|spot on|perfect|exactly|that was "
                   r"(?:right|correct|good|great|perfect|helpful)|that's (?:right|correct|perfect))(?: thanks| "
                   r"thank you)?$")
_BAD = re.compile(r"^(?:no )?(?:that was wrong|that's wrong|that is wrong|wrong answer|bad answer|that was bad|"
                  r"not helpful|that's not right|that was not right|you got that wrong|that was not helpful)$")


def feedback_of(tokens: list[str]) -> int:
    """+1 for a short "good job", -1 for a short "that was wrong", else 0."""
    if not tokens or len(tokens) > 8:
        return 0
    s = " ".join(tokens)
    return 1 if _GOOD.match(s) else -1 if _BAD.match(s) else 0


def classify(prev: list[str] | None, cur: list[str]) -> dict:
    """How a prompt relates to the one before it: correction / repeat / rephrase / None, plus any token pair."""
    s = " ".join(cur)
    for rx in _CORRECTION:
        m = rx.search(s)
        if not m:
            continue
        a, b = (m.group("a") or "").split(), (m.group("b") or "").split()
        pair = None
        if a and b:
            pair = _pair(a[:3], b[:3])
        elif b and prev:
            pair = substitution(prev, b) if len(b) >= 3 else closest_span(prev, b)
        return {"kind": "correction", "pair": pair}
    if not prev or len(cur) < 2 or feedback_of(cur):
        return {"kind": None, "pair": None}
    pair = substitution(prev, cur)
    if pair and difflib.SequenceMatcher(None, *pair).ratio() < 0.5:
        pair = None  # "London" -> "Paris" is a new request, not a mishearing
    if pair and len(prev) >= 3:
        return {"kind": "repeat", "pair": pair}  # the same request with one word heard differently
    sim = similarity(prev, cur)
    if sim >= 0.75:
        return {"kind": "repeat", "pair": None}
    if sim >= 0.4 and len(content(prev) & content(cur)) >= 2:
        return {"kind": "rephrase", "pair": None}
    return {"kind": None, "pair": None}


def trails_off(text: str) -> bool:
    from core.endpoint import sounds_finished
    return sounds_finished(text) is False


# ---- the store -------------------------------------------------------------------------------------------
class TraceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.path.exists():
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        os.chmod(self.path, 0o600)
        self._salt: bytes | None = None
        self._init()

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=2.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=2000")
        con.execute("PRAGMA journal_mode=WAL")
        for p in (self.path, Path(f"{self.path}-wal"), Path(f"{self.path}-shm")):
            try:
                os.chmod(p, 0o600)
            except FileNotFoundError:
                pass
        return con

    def _init(self) -> None:
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS turns(
                id TEXT PRIMARY KEY, ts REAL NOT NULL, session TEXT NOT NULL, source TEXT NOT NULL,
                n_words INTEGER NOT NULL, tok TEXT NOT NULL DEFAULT '', trailing INTEGER NOT NULL DEFAULT 0,
                tail_ms INTEGER, record_ms INTEGER, stt_ms INTEGER, outcome TEXT NOT NULL DEFAULT '',
                interrupted INTEGER NOT NULL DEFAULT 0, retried INTEGER NOT NULL DEFAULT 0,
                is_retry INTEGER NOT NULL DEFAULT 0, feedback INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS turns_ts ON turns(ts);
            CREATE TABLE IF NOT EXISTS signals(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,
                turn_id TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '', value REAL,
                a TEXT NOT NULL DEFAULT '', b TEXT NOT NULL DEFAULT '', meta TEXT NOT NULL DEFAULT '{}');
            CREATE INDEX IF NOT EXISTS signals_kind_ts ON signals(kind, ts);
            """)
            con.execute("INSERT OR IGNORE INTO meta VALUES('schema', ?)", (str(SCHEMA_VERSION),))
            con.execute("INSERT OR IGNORE INTO meta VALUES('salt', ?)", (secrets.token_hex(16),))

    def salt(self) -> bytes:
        if self._salt is None:
            with self.connect() as con:
                self._salt = bytes.fromhex(con.execute("SELECT value FROM meta WHERE key='salt'").fetchone()[0])
        return self._salt

    def hash_token(self, token: str) -> str:
        return hashlib.blake2b(token.encode(), key=self.salt(), digest_size=6).hexdigest()

    def hashes(self, tokens) -> str:
        return " ".join(sorted({self.hash_token(t) for t in tokens}))

    def add_turn(self, row: dict) -> None:
        cols = ("id", "ts", "session", "source", "n_words", "tok", "trailing", "tail_ms", "record_ms", "stt_ms")
        with self.connect() as con:
            con.execute(f"INSERT OR IGNORE INTO turns({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                        tuple(row.get(c, "" if c == "tok" else 0 if c == "trailing" else None) for c in cols))

    def update_turn(self, turn_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in TURN_FIELDS}
        if not turn_id or not fields:
            return
        with self.connect() as con:
            con.execute(f"UPDATE turns SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                        (*fields.values(), turn_id))

    def add_signal(self, kind: str, *, ts: float | None = None, turn_id: str = "", source: str = "",
                   value: float | None = None, a: str = "", b: str = "", meta: dict | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown signal kind {kind!r}")
        with self.connect() as con:
            con.execute("INSERT INTO signals(ts,kind,turn_id,source,value,a,b,meta) VALUES(?,?,?,?,?,?,?,?)",
                        (ts or time.time(), kind, turn_id or "", source or "", value, a[:40], b[:40],
                         json.dumps(meta or {}, separators=(",", ":"))))

    def recent_values(self, kind: str, source: str, limit: int) -> list[float]:
        """The newest `limit` values of one signal kind from one source, oldest first."""
        with self.connect() as con:
            rows = con.execute("SELECT value FROM signals WHERE kind=? AND source=? AND value IS NOT NULL "
                               "ORDER BY ts DESC, id DESC LIMIT ?", (kind, source, int(limit))).fetchall()
        return [float(r[0]) for r in reversed(rows)]

    def signals(self, since: float = 0.0) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT * FROM signals WHERE ts>=? ORDER BY ts, id", (since,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d["meta"] or "{}")
            except json.JSONDecodeError:
                d["meta"] = {}
            out.append(d)
        return out

    def turns(self, since: float = 0.0) -> list[dict]:
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM turns WHERE ts>=? ORDER BY ts", (since,))]

    def last_turn(self, max_age_s: float = 2 * 3600) -> dict | None:
        with self.connect() as con:
            r = con.execute("SELECT * FROM turns WHERE ts>=? ORDER BY ts DESC LIMIT 1",
                            (time.time() - max_age_s,)).fetchone()
        return dict(r) if r else None

    def prune(self, days: float = RETENTION_DAYS) -> None:
        cutoff = time.time() - days * 86400
        with self.connect() as con:
            con.execute("DELETE FROM signals WHERE ts<?", (cutoff,))
            con.execute("DELETE FROM turns WHERE ts<?", (cutoff,))


def db_path() -> Path:
    from core import jarvisd
    return jarvisd.HOME / "traces.db"


# ---- background writer ----------------------------------------------------------------------------------
_EXEC: ThreadPoolExecutor | None = None
_PENDING: list[Future] = []
_LOCK = threading.Lock()
_STORES: dict[Path, TraceStore] = {}
_FAILED_ONCE: set[str] = set()


def store(path: Path | None = None) -> TraceStore:
    path = Path(path or db_path())
    with _LOCK:
        if path not in _STORES:
            _STORES[path] = TraceStore(path)
            try:
                _STORES[path].prune()
            except sqlite3.Error:
                pass
        return _STORES[path]


def _warn(where: str) -> None:
    if where not in _FAILED_ONCE:  # one stack trace per failure site, then quiet: never flood the log
        _FAILED_ONCE.add(where)
        log.exception("self-improvement trace failed in %s (voice turn unaffected)", where)
    else:
        log.warning("self-improvement trace failed in %s", where)


def _submit(fn, *args, **kw) -> None:
    global _EXEC
    def run():
        try:
            fn(*args, **kw)
        except Exception:  # noqa: BLE001
            _warn(getattr(fn, "__name__", "write"))
    with _LOCK:
        if _EXEC is None:
            _EXEC = ThreadPoolExecutor(1, thread_name_prefix="jarvis-traces")
        _PENDING[:] = [f for f in _PENDING if not f.done()]
        _PENDING.append(_EXEC.submit(run))


def flush(timeout: float = 5.0) -> None:
    """Wait for queued writes (tests and the CLI; the daemon never waits)."""
    with _LOCK:
        pending = list(_PENDING)
    for f in pending:
        f.result(timeout=timeout)


# ---- the live tracer (one per daemon) -------------------------------------------------------------------
def enabled(j) -> bool:
    try:
        return bool(j.registry.enabled(FEATURE_ID))
    except Exception:  # noqa: BLE001
        return False


def _session_key(session) -> str:
    return hashlib.sha256(str(session or "-").encode()).hexdigest()[:10]


class Tracer:
    def __init__(self, path: Path | None = None, clock=time.time):
        self.path, self.clock = path, clock
        self.last: dict[str, dict] = {}  # per session: the previous prompt, in memory only
        self.voice_turn: dict[str, str] = {}  # session -> trace id of the running Claude turn
        self.wakes: list[dict] = []  # wakes waiting for a command
        self.vad_end: dict[str, dict] = {}  # source -> the last VAD end-of-turn decision (core/vad.py)

    def _store(self) -> TraceStore:
        return store(self.path)

    def write(self, method: str, *args, **kw) -> None:
        _submit(lambda: getattr(self._store(), method)(*args, **kw))

    # -- events --
    def voice_prompt(self, j, data: dict, session) -> None:
        now = self.clock()
        self.expire_wakes(now)
        source = str(data.get("source", ""))
        text = str(data.get("text", ""))
        turn_id = str(data.get("id") or "")
        if not turn_id or not text:
            return
        sk = _session_key(session)
        tokens = norm_tokens(text)
        record_ms, stt_ms = int(data.get("t_record_ms") or 0), int(data.get("t_stt_ms") or 0)
        tail_ms = None
        try:  # the daemon's own measured trailing silence for this request, while it is still queued
            tail_ms = int(j.voice_requests.get(session, {}).get(turn_id, {}).get("timing", {}).get("endpoint"))
        except (TypeError, ValueError, AttributeError):
            tail_ms = None
        stt = source in STT_SOURCES
        trailing = stt and source in ENDPOINT_FEATURE and trails_off(text)
        row = {"id": turn_id, "ts": now, "session": sk, "source": source, "n_words": len(tokens),
               "trailing": int(trailing), "tail_ms": tail_ms, "record_ms": record_ms, "stt_ms": stt_ms}
        _submit(lambda: (st := self._store()).add_turn({**row, "tok": st.hashes(tokens)}))

        prev = self.last.get(sk)
        fresh = prev and now - prev["ts"] <= REPEAT_WINDOW_S
        fb = feedback_of(tokens)
        if fb and prev and now - prev["ts"] <= FEEDBACK_LINK_S:
            self.feedback(j, fb, prev["id"], via="voice")
        if stt and fresh and prev["stt"]:
            rel = classify(prev["tokens"], tokens)
            if rel["kind"]:
                a, b = rel["pair"] or ("", "")
                self.write("add_signal", rel["kind"], ts=now, turn_id=prev["id"], source=source, a=a, b=b,
                           meta={"sim": round(similarity(prev["tokens"], tokens), 2)})
                self._false_rewrite(a, b, now, prev["id"], source)
                self.write("update_turn", prev["id"], retried=1)
                self.write("update_turn", turn_id, is_retry=1)
        elif stt and prev and prev["stt"] and fb == 0:
            rel = classify(prev["tokens"], tokens)  # an explicit correction may come a little later
            if rel["kind"] == "correction" and now - prev["ts"] <= 2 * REPEAT_WINDOW_S:
                a, b = rel["pair"] or ("", "")
                self.write("add_signal", "correction", ts=now, turn_id=prev["id"], source=source, a=a, b=b)
                self._false_rewrite(a, b, now, prev["id"], source)
                self.write("update_turn", prev["id"], retried=1)
        if stt and prev and prev.get("trailing") and now - prev["ts"] <= CONTINUATION_S:
            start = now - (record_ms + stt_ms) / 1000
            prev_end = prev["ts"] - (prev["stt_ms"] + (prev["tail_ms"] or 0)) / 1000
            self.write("add_signal", "endpoint_continuation", ts=now, turn_id=prev["id"], source=prev["source"],
                       value=round(max(0.0, start - prev_end), 2))
        if trailing:
            fid = ENDPOINT_FEATURE[source]
            s = _settings(j, fid)
            self.write("add_signal", "endpoint_cutoff", ts=now, turn_id=turn_id, source=source,
                       value=tail_ms, meta={"feature": fid, **{k: s.get(k) for k in ("silence_s", "long_s", "quick_s")
                                                               if s.get(k) is not None},
                                            **({"engine": "vad", "vad": self.vad_end.pop(source)}
                                               if source in self.vad_end else {})})
        if source in ("wake", "owner"):
            self.resolve_wake(now, turn_id, source)
        self.last[sk] = {"id": turn_id, "ts": now, "tokens": tokens, "stt": stt, "source": source,
                         "trailing": trailing, "stt_ms": stt_ms, "tail_ms": tail_ms, "ended": None}

    def _false_rewrite(self, a: str, b: str, now: float, turn_id: str, source: str) -> None:
        """Phase 3: the owner corrected a word our vocabulary rewrote -> the rewrite was wrong."""
        from core import stt_vocab
        r = stt_vocab.false_rewrite(a, b, now)
        if r is not None:
            stt_vocab.note_false(r, now)  # retraction: counts against this correction at once
            self.write("add_signal", "vocab_false_rewrite", ts=now, turn_id=turn_id, source=source, a=a, b=b,
                       meta={"key": r.get("key", "")})

    def turn_start(self, data: dict, session) -> None:
        vid = str(data.get("voice_id") or "")
        sk = _session_key(session)
        prev = self.last.get(sk)
        if vid and prev and prev["id"] == vid:
            self.voice_turn[sk] = vid

    def turn_end(self, data: dict, session) -> None:
        sk = _session_key(session)
        vid = self.voice_turn.pop(sk, None)
        if not vid:
            return
        outcome = ("aborted" if data.get("aborted") else "superseded" if data.get("superseded")
                   else str(data.get("reason") or "answer"))[:20]
        self.write("update_turn", vid, outcome=outcome)
        if (prev := self.last.get(sk)) and prev["id"] == vid:
            prev["ended"] = self.clock()

    def interrupt(self, session, via: str = "stop") -> None:
        now = self.clock()
        sk = _session_key(session)
        prev = self.last.get(sk)
        if not prev:
            return
        if prev["ended"] is None:
            phase = "thinking" if sk in self.voice_turn else "idle"
        else:
            phase = "reply" if now - prev["ended"] <= 120 else "idle"
        if phase == "idle":
            return
        self.write("add_signal", "interrupt", ts=now, turn_id=prev["id"], source=prev["source"],
                   meta={"phase": phase, "via": via})
        self.write("update_turn", prev["id"], interrupted=1)

    def barge_in(self, session, via: str) -> None:
        now = self.clock()
        prev = self.last.get(_session_key(session))
        self.write("add_signal", "barge_in", ts=now, turn_id=prev["id"] if prev else "", a=via[:20])
        if prev:
            self.write("update_turn", prev["id"], interrupted=1)

    def feedback(self, j, value: int, turn_id: str, via: str) -> None:
        kind = "feedback_good" if value > 0 else "feedback_bad"
        self.write("add_signal", kind, turn_id=turn_id, source=via)
        self.write("update_turn", turn_id, feedback=1 if value > 0 else -1)
        if j is not None:  # the existing ops feedback (state.db), never durable or confirmed from a voice phrase
            _submit(lambda: j.state_store().add_feedback(
                "positive" if value > 0 else "negative", f"{'good' if value > 0 else 'bad'} (voice)",
                request_hash=f"turn:{turn_id}"))

    # -- wake word --
    def wake(self, score: float, source: str) -> None:
        now = self.clock()
        self.expire_wakes(now)
        self.wakes.append({"ts": now, "score": float(score), "source": source})
        del self.wakes[:-8]

    def near_miss(self, score: float, threshold: float | None, source: str) -> None:
        self.write("add_signal", "wake_near_miss", ts=self.clock(), source=source, value=round(float(score), 3),
                   meta={"threshold": threshold})

    def resolve_wake(self, now: float, turn_id: str, source: str) -> None:
        pending = [w for w in self.wakes if now - w["ts"] <= WAKE_RESOLVE_S]
        if not pending:
            return
        w = pending[-1]
        self.wakes.remove(w)
        self.write("add_signal", "wake_accept", ts=w["ts"], turn_id=turn_id, source=w["source"],
                   value=round(w["score"], 3))

    def expire_wakes(self, now: float) -> None:
        for w in [w for w in self.wakes if now - w["ts"] > WAKE_RESOLVE_S]:
            self.wakes.remove(w)
            self.write("add_signal", "wake_false_accept", ts=w["ts"], source=w["source"], value=round(w["score"], 3))

    def speaker(self, who: str, score: float, action: str, threshold) -> None:
        self.write("add_signal", "speaker", ts=self.clock(), value=round(float(score), 3), a=who[:10],
                   b=action[:20], meta={"threshold": threshold})


def _settings(j, fid: str) -> dict:
    try:
        return dict(j.registry.settings(fid))
    except Exception:  # noqa: BLE001
        return {}


def tracer(j) -> Tracer:
    t = getattr(j, "_self_improvement_tracer", None)
    if t is None:
        t = Tracer()
        setattr(j, "_self_improvement_tracer", t)
    return t


def on_event(j, ev: dict) -> None:
    """The feature's event handler. Never raises."""
    try:
        t, kind, data, session = tracer(j), ev.get("type"), ev.get("data") or {}, ev.get("session")
        if kind == "voice.prompt":
            t.voice_prompt(j, data, session)
        elif kind == "turn.start":
            t.turn_start(data, session)
        elif kind == "turn.end":
            t.turn_end(data, session)
        elif kind == "voice.interrupt":
            t.interrupt(session)
    except Exception:  # noqa: BLE001
        _warn(f"event {ev.get('type')}")


def note(j, kind: str, **kw) -> None:
    """A hook for code outside the event bus (wake word, always-listen). Cheap, in memory, and never raises."""
    try:
        if not enabled(j):
            return
        t = tracer(j)
        if kind == "wake":
            t.wake(kw["score"], kw.get("source", ""))
            try:
                import asyncio
                asyncio.get_running_loop().call_later(WAKE_RESOLVE_S + 1, lambda: _safe(t.expire_wakes, t.clock()))
            except RuntimeError:
                pass  # no loop (tests): resolved lazily on the next prompt
        elif kind == "wake_near_miss":
            t.near_miss(kw["score"], kw.get("threshold"), kw.get("source", ""))
        elif kind == "barge_in":
            t.barge_in(getattr(j, "active_session", None), str(kw.get("via", "")))
        elif kind == "endpoint_pause":
            t.write("add_signal", "endpoint_pause", ts=t.clock(), source=str(kw.get("source", "")),
                    value=float(kw["value"]))
        elif kind == "endpoint_end":
            src = str(kw.get("source", ""))
            meta = {k: kw.get(k) for k in ("reason", "timeout", "incomplete")}
            t.vad_end[src] = {**meta, "silence": kw.get("value")}
            t.write("add_signal", "endpoint_end", ts=t.clock(), source=src, value=kw.get("value"),
                    meta={"engine": "vad", **meta})
        elif kind == "wake_adaptive":
            t.write("add_signal", "wake_adaptive", ts=t.clock(), source=str(kw.get("source", "")),
                    value=round(float(kw["score"]), 3), meta=dict(kw.get("meta") or {}))
        elif kind == "speaker":
            if kw.get("who") in ("owner", "other"):
                t.speaker(kw["who"], kw["score"], str(kw.get("action", "")), kw.get("threshold"))
    except Exception:  # noqa: BLE001
        _warn(f"note {kind}")


def recent_values(kind: str, source: str, limit: int = 300) -> list[float]:
    """For core/vad.py: the user's own recent endpoint pauses (seconds) for one source."""
    return store().recent_values(kind, source, limit)


def _safe(fn, *args) -> None:
    try:
        fn(*args)
    except Exception:  # noqa: BLE001
        _warn(getattr(fn, "__name__", "timer"))


# ---- approved STT vocabulary corrections ----------------------------------------------------------------
VOCAB_FILE = "stt_vocab.json"
_VOCAB_CACHE: dict = {"key": None, "rx": None, "map": {}}


def vocab_path(j=None) -> Path:
    if j is not None and getattr(getattr(j, "registry", None), "path", None):
        return Path(j.registry.path).parent / VOCAB_FILE
    from core import jarvisd
    return Path(jarvisd.CONFIG).parent / VOCAB_FILE


def _vocab(path: Path):
    try:
        st = path.stat()
    except FileNotFoundError:
        return None, {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _VOCAB_CACHE["key"] != key:
        data = json.loads(path.read_text())
        mapping = {str(k).casefold(): str(v) for k, v in (data.get("corrections") or {}).items() if k and v}
        rx = None
        if mapping:
            alts = sorted(mapping, key=len, reverse=True)
            rx = re.compile(r"(?<![\w'])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w'])", re.I)
        _VOCAB_CACHE.update(key=key, rx=rx, map=mapping)
    return _VOCAB_CACHE["rx"], _VOCAB_CACHE["map"]


def apply_vocab(text: str, rx, mapping: dict) -> tuple[str, int]:
    if not rx or not text:
        return text, 0
    count = 0

    def sub(m):
        nonlocal count
        count += 1
        return mapping[m.group(1).casefold()]
    return rx.sub(sub, text), count


def _retract_signals() -> list[dict]:
    db = db_path()
    return store(db).signals(time.time() - RETENTION_DAYS * 86400) if db.exists() else []


def correct(j, text: str) -> str:
    """Rewrite misheard words the owner approved (config/stt_vocab.json `corrections`). Returns `text` unchanged
    when the feature is off, the file is empty or anything goes wrong."""
    try:
        if not text or not enabled(j):
            return text
        _rx, mapping = _vocab(vocab_path(j))
        from core import stt_vocab  # Phase 3: exact or phonetic + edit-distance match (high bar)
        mapping = stt_vocab.active_mapping(mapping, lambda: _retract_signals())  # drop suspended corrections
        fixed, n, fuzzy = stt_vocab.apply_fuzzy(text, mapping)
        if n:
            tracer(j).write("add_signal", "vocab_applied", value=n,
                            meta={"fuzzy": fuzzy, "keys": list(stt_vocab.LAST_KEYS)})
        return fixed
    except Exception:  # noqa: BLE001
        _warn("correct")
        return text
