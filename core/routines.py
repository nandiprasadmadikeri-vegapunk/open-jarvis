"""Routine detection: learn recurring requests by hour-of-week and "after X you usually ask Y", then offer them.

Privacy: no transcript is stored. Each request is reduced to an intent key: a fixed canonical name when the
request names one of a small set of known topics (briefing, weather, reminders, ...), otherwise a keyed hash
(blake2b, per-install salt) of its sorted content words. Only (ts, session hash, intent key) rows are kept, for
RETENTION_DAYS.

Algorithm (all pure functions over the event rows, see `analyse`):
- Time patterns: for every intent and slot (weekday group, weekend group, or one day of the week) x hour, count the
  distinct days the intent was asked in that hour (support) and divide by the distinct active days of that slot
  type (confidence). A pattern needs support >= min_days and confidence >= min_confidence. A single-day pattern
  ("Mondays") is dropped when the matching group pattern already exists.
- Sequences: a first-order Markov chain over consecutive intents in the same session within chain_gap_s.
  P(Y | X) = count(X->Y) / count(X->anything). Reported when count >= min_transitions and P >= min_chain_conf.

Suggestions are offers only (a toast; one spoken line only if `speak` is on), at most one per pattern per window
and never more often than cooldown_s overall. Nothing is ever run automatically.
"""
from __future__ import annotations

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
from datetime import datetime
from pathlib import Path

log = logging.getLogger("jarvis")

FEATURE_ID = "routines"
RETENTION_DAYS = 120
DEFAULTS = {
    "suggest": False,        # learning on, offers off until the owner turns them on
    "speak": False,          # offers are a toast; True allows one spoken line per window
    "min_days": 4,           # distinct days an intent must recur in the slot
    "min_confidence": 0.6,   # share of active days in that slot type
    "min_transitions": 4,    # X -> Y seen at least this often
    "min_chain_conf": 0.6,   # P(Y | X)
    "chain_gap_s": 600,      # consecutive requests further apart than this are not a sequence
    "cooldown_s": 1800,      # at most one offer per this long, overall
}
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# Canonical intents: (name, label for the offer, any of these words). The first match wins.
CANON = (
    ("briefing", "the briefing", {"briefing", "brief", "rundown", "morning"}),
    ("weather", "the weather", {"weather", "forecast", "rain", "temperature"}),
    ("reminders", "your reminders", {"reminder", "reminders", "remind"}),
    ("calendar", "your calendar", {"calendar", "schedule", "meeting", "meetings", "agenda"}),
    ("email", "your email", {"email", "emails", "inbox", "mail", "gmail"}),
    ("news", "the news", {"news", "headlines"}),
    ("usage", "usage and costs", {"usage", "cost", "costs", "credits", "spend"}),
    ("tasks", "your tasks", {"task", "tasks", "todo", "priorities", "goals"}),
    ("status", "project status", {"status", "projects", "git", "build", "tests"}),
    ("time", "the time", {"time", "date", "day"}),
)
LABELS = {name: label for name, label, _ in CANON}


# ---- intent normalisation (pure) ------------------------------------------------------------------------
def tokens(text: str) -> set[str]:
    from core.traces import content, norm_tokens
    return content(norm_tokens(text))


def canonical(words: set[str]) -> str | None:
    for name, _, keys in CANON:
        if words & keys:
            return name
    return None


def intent_key(text: str, salt: bytes) -> str | None:
    """A stable key for the request, never the words themselves (unless a canonical topic name)."""
    words = tokens(text)
    if not words:
        return None
    if (c := canonical(words)) is not None:
        return c
    stems = sorted({w[:6] for w in words})[:6]  # crude stemming: "reminding" ~ "remind"
    return "h:" + hashlib.blake2b(" ".join(stems).encode(), key=salt, digest_size=6).hexdigest()


def label(intent: str) -> str:
    return LABELS.get(intent, f"request #{intent[2:8]}" if intent.startswith("h:") else intent)


# ---- analysis (pure) ------------------------------------------------------------------------------------
def _slots(dow: int) -> tuple[str, ...]:
    return (("weekdays" if dow < 5 else "weekends"), DAYS[dow])


def _slot_name(slot: str) -> str:
    return slot if slot in ("weekdays", "weekends") else slot + "s"


def time_patterns(events: list[tuple[float, str, str]], cfg: dict) -> list[dict]:
    """events: (ts, session, intent). Returns strong hour-of-week patterns, strongest first."""
    active: dict[str, set[str]] = {}       # slot -> active dates
    hits: dict[tuple[str, int, str], set[str]] = {}  # (slot, hour, intent) -> dates
    for ts, _, intent in events:
        d = datetime.fromtimestamp(ts)
        date = d.date().isoformat()
        for slot in _slots(d.weekday()):
            active.setdefault(slot, set()).add(date)
            hits.setdefault((slot, d.hour, intent), set()).add(date)
    out = []
    for (slot, hour, intent), dates in hits.items():
        support, days = len(dates), len(active[slot])
        conf = support / days if days else 0.0
        if support >= cfg["min_days"] and conf >= cfg["min_confidence"]:
            out.append({"kind": "time", "intent": intent, "slot": slot, "hour": hour,
                        "support": support, "days": days, "confidence": round(conf, 2)})
    groups = {(p["intent"], p["hour"], p["slot"]) for p in out if p["slot"] in ("weekdays", "weekends")}
    out = [p for p in out if p["slot"] in ("weekdays", "weekends")
           or (p["intent"], p["hour"], "weekdays" if DAYS.index(p["slot"]) < 5 else "weekends") not in groups]
    return sorted(out, key=lambda p: (-p["confidence"], -p["support"]))


def chain_patterns(events: list[tuple[float, str, str]], cfg: dict) -> list[dict]:
    """First-order Markov chain over consecutive intents per session."""
    last: dict[str, tuple[float, str]] = {}
    out_n: dict[str, int] = {}
    pair_n: dict[tuple[str, str], int] = {}
    for ts, session, intent in sorted(events):
        prev = last.get(session)
        if prev and ts - prev[0] <= cfg["chain_gap_s"] and prev[1] != intent:
            out_n[prev[1]] = out_n.get(prev[1], 0) + 1
            pair_n[(prev[1], intent)] = pair_n.get((prev[1], intent), 0) + 1
        last[session] = (ts, intent)
    out = []
    for (a, b), n in pair_n.items():
        p = n / out_n[a]
        if n >= cfg["min_transitions"] and p >= cfg["min_chain_conf"]:
            out.append({"kind": "chain", "after": a, "intent": b, "support": n, "confidence": round(p, 2)})
    return sorted(out, key=lambda p: (-p["confidence"], -p["support"]))


def analyse(events, cfg: dict | None = None) -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    return {"time": time_patterns(events, cfg), "chain": chain_patterns(events, cfg)}


def describe(p: dict) -> str:
    if p["kind"] == "time":
        return (f"{_slot_name(p['slot']).capitalize()} around {p['hour']:02d}:00: {label(p['intent'])} "
                f"({p['support']} of {p['days']} days, {int(p['confidence'] * 100)}%)")
    return (f"After {label(p['after'])} you usually ask for {label(p['intent'])} "
            f"({p['support']} times, {int(p['confidence'] * 100)}%)")


def offer(p: dict, address: str = "sir") -> str:
    if p["kind"] == "time":
        when = "on weekdays" if p["slot"] == "weekdays" else "at weekends" if p["slot"] == "weekends" \
            else f"on {_slot_name(p['slot'])}"
        return f"You usually ask for {label(p['intent'])} around {p['hour']} {when}, {address}. Want it now?"
    return f"After {label(p['after'])} you usually ask for {label(p['intent'])}, {address}. Want it?"


def due_time(patterns: list[dict], now: datetime, asked_today: set[str]) -> list[dict]:
    """Time patterns for this hour that the owner has not already asked for today."""
    slots = _slots(now.weekday())
    return [p for p in patterns if p["kind"] == "time" and p["hour"] == now.hour and p["slot"] in slots
            and p["intent"] not in asked_today]


# ---- store ----------------------------------------------------------------------------------------------
def db_path() -> Path:
    home = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))
    return home / "routines.db"


class Store:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or db_path())
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.path.exists():
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(ts REAL NOT NULL, session TEXT NOT NULL, intent TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
            """)
            con.execute("INSERT OR IGNORE INTO meta VALUES('salt', ?)", (secrets.token_hex(16),))
            self.salt = bytes.fromhex(con.execute("SELECT value FROM meta WHERE key='salt'").fetchone()[0])

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=2.0)
        con.execute("PRAGMA busy_timeout=2000")
        return con

    def add(self, ts: float, session: str, intent: str) -> None:
        with self.connect() as con:
            con.execute("INSERT INTO events VALUES(?,?,?)", (ts, session, intent))

    def events(self, since: float = 0.0) -> list[tuple[float, str, str]]:
        with self.connect() as con:
            return [tuple(r) for r in con.execute(
                "SELECT ts, session, intent FROM events WHERE ts >= ? ORDER BY ts", (since,))]

    def prune(self, now: float | None = None) -> None:
        with self.connect() as con:
            con.execute("DELETE FROM events WHERE ts < ?", ((now or time.time()) - RETENTION_DAYS * 86400,))


# ---- live learner (one per daemon; all work on one background thread) -----------------------------------
class Learner:
    def __init__(self, path: Path | None = None, clock=time.time):
        self.path, self.clock = path, clock
        self._store: Store | None = None
        self._exec = ThreadPoolExecutor(1, thread_name_prefix="jarvis-routines")
        self._pending: list[Future] = []
        self._lock = threading.Lock()
        self.patterns: dict = {"time": [], "chain": []}
        self.analysed_at = 0.0
        self.last_offer = 0.0
        self.offered: set[str] = set()   # pattern keys offered in their current window
        self.last_intent: dict[str, tuple[float, str]] = {}

    def store(self) -> Store:
        if self._store is None:
            self._store = Store(self.path)
            self._store.prune()
        return self._store

    def submit(self, fn, *a) -> None:
        def run():
            try:
                fn(*a)
            except Exception:  # noqa: BLE001
                log.warning("routines: background step failed (voice turn unaffected)", exc_info=True)
        with self._lock:
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(self._exec.submit(run))

    def flush(self, timeout: float = 5.0) -> None:
        with self._lock:
            pending = list(self._pending)
        for f in pending:
            f.result(timeout=timeout)

    def observe(self, text: str, session: str, cfg: dict, on_offer=None) -> None:
        """Called on the event loop: returns at once; hashing, the write and any offer run in the background."""
        self.submit(self._observe, text, hashlib.sha256(str(session or "-").encode()).hexdigest()[:10],
                    self.clock(), cfg, on_offer)

    def _observe(self, text: str, sk: str, now: float, cfg: dict, on_offer) -> None:
        st = self.store()
        intent = intent_key(text, st.salt)
        if intent is None:
            return
        st.add(now, sk, intent)
        self.last_intent[sk] = (now, intent)
        if not cfg.get("suggest") or on_offer is None:
            return
        self.refresh(cfg)
        for p in self.patterns["chain"]:
            if p["after"] == intent:
                self._maybe_offer(p, f"chain:{intent}>{p['intent']}:{int(now // 3600)}", now, cfg, on_offer)
                break

    def refresh(self, cfg: dict, max_age_s: float = 900.0) -> dict:
        now = self.clock()
        if now - self.analysed_at >= max_age_s:
            self.patterns = analyse(self.store().events(now - RETENTION_DAYS * 86400), cfg)
            self.analysed_at = now
        return self.patterns

    def tick(self, cfg: dict, on_offer) -> None:
        """Idle check (feature loop): offer a time pattern for this hour, once per window."""
        now = self.clock()
        self.refresh(cfg)
        d = datetime.fromtimestamp(now)
        day_start = datetime(d.year, d.month, d.day).timestamp()
        asked = {i for _, _, i in self.store().events(day_start)}
        for p in due_time(self.patterns["time"], d, asked):
            if self._maybe_offer(p, f"time:{p['intent']}:{d.date()}:{d.hour}", now, cfg, on_offer):
                break

    def _maybe_offer(self, p: dict, key: str, now: float, cfg: dict, on_offer) -> bool:
        if key in self.offered or now - self.last_offer < cfg.get("cooldown_s", DEFAULTS["cooldown_s"]):
            return False
        self.offered.add(key)
        self.last_offer = now
        on_offer(p)
        return True


# ---- CLI: `jarvis routines [list|off|on|suggest on|off] [--json]` -----------------------------------------
def _config_path() -> Path:
    from core.jarvisd import CONFIG
    return Path(CONFIG)


def set_flag(key: str, value: bool, path: Path | None = None) -> None:
    """Flip features.routines.enabled or .settings.suggest, keeping the rest of the file as it is."""
    path = path or _config_path()
    data = json.loads(path.read_text())
    entry = data.setdefault("features", {}).setdefault(FEATURE_ID, {"enabled": True, "settings": {}})
    if key == "enabled":
        entry["enabled"] = value
    else:
        entry.setdefault("settings", {})[key] = value
    tmp = path.with_suffix(".routines.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def _cfg_from_file() -> tuple[bool, dict]:
    try:
        entry = json.loads(_config_path().read_text()).get("features", {}).get(FEATURE_ID, {})
    except (OSError, ValueError):
        entry = {}
    return bool(entry.get("enabled", True)), {**DEFAULTS, **entry.get("settings", {})}


def cli(rest: list[str]) -> int:
    args = [a for a in rest if a != "--json"]
    as_json = "--json" in rest
    if args[:1] in (["off"], ["on"]):
        set_flag("enabled", args[0] == "on")
        print(f"routine learning {args[0]}")
        return 0
    if args[:1] == ["suggest"] and args[1:2] in (["on"], ["off"]):
        set_flag("suggest", args[1] == "on")
        print(f"routine suggestions {args[1]}")
        return 0
    if args and args != ["list"]:
        print("usage: jarvis routines [list] [--json] | on | off | suggest on|off")
        return 2
    enabled, cfg = _cfg_from_file()
    events = Store().events(time.time() - RETENTION_DAYS * 86400) if db_path().exists() else []
    pats = analyse(events, cfg)
    if as_json:
        print(json.dumps({"enabled": enabled, "suggest": cfg["suggest"], "events": len(events), **pats}))
        return 0
    print(f"learning {'on' if enabled else 'off'}, suggestions {'on' if cfg['suggest'] else 'off'}, "
          f"{len(events)} requests recorded")
    lines = [describe(p) for p in pats["time"] + pats["chain"]]
    print("\n".join(f"- {ln}" for ln in lines) if lines else "no strong routines yet")
    return 0
