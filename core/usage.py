"""Per-query usage ledger: Claude tokens and cost, ElevenLabs characters and audio seconds, local compute and energy.

One row per main Claude Code turn in ~/.jarvis/usage.db (0600). It stores counts, lengths, timings and prices,
never what was said. Modelled on OpenJarvis's "energy per query", adapted to Jarvis's split:

- Claude (cloud): exact token counts per API request from the session transcript Claude Code writes
  (~/.claude/projects/*/<session>.jsonl, assistant `message.usage`, deduplicated by message id), else the summed
  `turn.complete` usage the mod reports. Dollars are priced here from config/pricing.json (list price, an estimate),
  and Claude Code's own /cost running total is recorded beside it as a second estimate.
- ElevenLabs (cloud): TTS characters (with model and key) and Scribe audio seconds; cost from config/pricing.json.
- Local models (wake word, speaker ID, Whisper, embeddings): wall time, process CPU time and energy. Energy is the
  RAPL package counter when this user can read it (never root, never a permission change), else CPU-seconds x
  `cpu_watts` flagged `estimated`, else null.
- Cloud energy is not measurable from this machine and is never estimated.

Every entry point swallows its own errors: tracking must never break or slow a voice turn.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
POWERCAP = Path("/sys/class/powercap")
CLOUD_ENERGY = "not measurable"
log = logging.getLogger("jarvis")


def home() -> Path:
    return Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))


def db_path() -> Path:
    return home() / "usage.db"


def pricing_path() -> Path:
    return Path(os.environ.get("JARVIS_PRICING", ROOT / "config" / "pricing.json"))


# ---- local energy: RAPL ------------------------------------------------------------------------------------

class Rapl:
    """Package energy counters under /sys/class/powercap. `status`: readable | unreadable | absent.

    Since 2020 `energy_uj` is usually root-only (a power side channel); then this stays `unreadable` and callers
    fall back to an estimate. Counters wrap at `max_energy_range_uj`."""

    def __init__(self, base: Path = POWERCAP):
        self.zones: list[tuple[Path, int]] = []
        self.status = "absent"
        seen: set[Path] = set()
        try:
            dirs = sorted(base.iterdir())
        except OSError:
            return
        for d in dirs:
            try:
                real = d.resolve()
                if real in seen or not (d / "name").is_file():
                    continue
                seen.add(real)
                if not (d / "name").read_text().strip().startswith("package"):
                    continue  # package domains only: core/uncore are inside the package figure
                try:
                    max_uj = int((d / "max_energy_range_uj").read_text())
                except (OSError, ValueError):
                    max_uj = 0
                try:
                    int((d / "energy_uj").read_text())
                except PermissionError:
                    self.status = "unreadable"
                    continue
                self.zones.append((d / "energy_uj", max_uj))
            except (OSError, ValueError):
                continue
        if self.zones:
            self.status = "readable"

    def read(self) -> list[int] | None:
        if not self.zones:
            return None
        try:
            return [int(p.read_text()) for p, _ in self.zones]
        except (OSError, ValueError):
            return None

    @staticmethod
    def delta_uj(before: int, after: int, max_uj: int) -> int | None:
        d = after - before
        if d < 0:  # the counter wrapped once (a window long enough to wrap twice is not plausible here)
            if max_uj <= 0:
                return None
            d += max_uj
        return d

    def joules(self, before: list[int] | None, after: list[int] | None) -> float | None:
        if before is None or after is None or len(before) != len(after):
            return None
        total = 0
        for (_, max_uj), b, a in zip(self.zones, before, after):
            d = self.delta_uj(b, a, max_uj)
            if d is None:
                return None
            total += d
        return total / 1e6


# ---- the in-process meter ----------------------------------------------------------------------------------

def _acc() -> dict:
    return {"calls": 0, "wall_s": 0.0, "cpu_s": 0.0, "units": 0.0, "rapl_j": 0.0, "rapl_calls": 0,
            "unmeasured_cpu_s": 0.0}


class Meter:
    """Collects measurements in per-second bins keyed by (second, component, model). Off (a bool check, nothing
    else) until features/usage_tracking.py turns it on. Thread-safe: Whisper and embeddings run in threads."""

    MAX_BINS = 20_000

    def __init__(self):
        self.lock = threading.Lock()
        self.enabled = False
        self.cpu_watts: float | None = None
        self._rapl: Rapl | None = None
        self.bins: dict[tuple[int, str, str], dict] = {}

    @property
    def rapl(self) -> Rapl:
        if self._rapl is None:
            self._rapl = Rapl()
        return self._rapl

    @contextlib.contextmanager
    def measure(self, component: str, model: str = "", *, units: float = 0.0, energy: bool = True) -> Iterator[None]:
        """Wrap one piece of local model work. `units`: audio seconds or items. `energy=False` skips the RAPL read
        (the wake word runs 12 times a second); its energy is then only ever an estimate."""
        if not self.enabled:
            yield
            return
        try:
            rapl = self.rapl if energy else None
            e0 = rapl.read() if rapl is not None and rapl.status == "readable" else None
            w0, c0 = time.perf_counter(), time.process_time()
        except Exception:  # noqa: BLE001
            yield
            return
        try:
            yield
        finally:
            try:
                wall, cpu = time.perf_counter() - w0, time.process_time() - c0
                joules = rapl.joules(e0, rapl.read()) if e0 is not None else None
                self.add(component, model, wall_s=wall, cpu_s=cpu, units=units, rapl_j=joules)
            except Exception:  # noqa: BLE001
                log.debug("usage measure failed", exc_info=True)

    def add(self, component: str, model: str = "", *, wall_s: float = 0.0, cpu_s: float = 0.0, units: float = 0.0,
            rapl_j: float | None = None, at: float | None = None) -> None:
        if not self.enabled:
            return
        try:
            key = (int(time.time() if at is None else at), str(component), str(model or ""))
            with self.lock:
                if key not in self.bins and len(self.bins) >= self.MAX_BINS:
                    return  # nobody is draining (should not happen while enabled): drop rather than grow
                a = self.bins.setdefault(key, _acc())
                a["calls"] += 1
                a["wall_s"] += wall_s
                a["cpu_s"] += cpu_s
                a["units"] += units
                if rapl_j is not None:
                    a["rapl_j"] += rapl_j
                    a["rapl_calls"] += 1
                else:
                    a["unmeasured_cpu_s"] += cpu_s
        except Exception:  # noqa: BLE001
            log.debug("usage add failed", exc_info=True)

    def cloud_stt(self, audio_s: float, model: str) -> None:
        """One successful ElevenLabs Scribe call: billed by audio duration."""
        self.add("stt", model, units=audio_s)

    def take(self, since: float | None = None, before: float | None = None) -> dict[tuple[str, str], dict]:
        """Remove and return the bins in [since, before), merged by (component, model)."""
        out: dict[tuple[str, str], dict] = {}
        with self.lock:
            keys = [k for k in self.bins
                    if (since is None or k[0] >= int(since)) and (before is None or k[0] < int(before))]
            for k in keys:
                a = self.bins.pop(k)
                m = out.setdefault((k[1], k[2]), _acc())
                for f, v in a.items():
                    m[f] += v
        return out


METER = Meter()
measure = METER.measure


def energy_of(acc: dict, cpu_watts: float | None) -> tuple[float | None, str]:
    """(joules, method). method: rapl | estimated | rapl+estimated | partial | unmeasured."""
    calls, rapl_calls, rapl_j = acc.get("calls", 0), acc.get("rapl_calls", 0), acc.get("rapl_j", 0.0)
    if calls and rapl_calls == calls:
        return rapl_j, "rapl"
    if cpu_watts:
        est = acc.get("unmeasured_cpu_s", 0.0) * float(cpu_watts)
        return (rapl_j + est, "rapl+estimated") if rapl_calls else (est, "estimated")
    return (rapl_j, "partial") if rapl_calls else (None, "unmeasured")


# ---- Claude usage from Claude Code ---------------------------------------------------------------------------

_SESSION = re.compile(r"[A-Za-z0-9_-]{6,128}")


def transcript_path(session: str | None) -> Path | None:
    """The transcript Claude Code writes for this session id, if this user has one."""
    if not session or not _SESSION.fullmatch(session):
        return None
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects"
    try:
        hits = [p for p in root.glob(f"*/{session}.jsonl") if p.is_file()]
    except OSError:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _ts(value) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def transcript_requests(path: Path, offset: int = 0, until: float | None = None) -> list[dict]:
    """Main-thread API responses written after byte `offset`: [{"model", "usage"}], one per message id.

    Claude Code writes one line per content block and repeats the response's usage on each, so lines are
    deduplicated by message id. Subagent (sidechain) and synthetic records are skipped. Text is never kept."""
    seen: dict[str, dict] = {}
    with open(path, "rb") as f:
        f.seek(max(0, offset))
        for raw in f:
            if b'"assistant"' not in raw or b'"usage"' not in raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue  # a line cut by the offset or still being written
            msg = rec.get("message") if isinstance(rec, dict) else None
            if rec.get("type") != "assistant" or rec.get("isSidechain") or not isinstance(msg, dict):
                continue
            usage, model = msg.get("usage"), str(msg.get("model") or "")
            if not isinstance(usage, dict) or not model or model.startswith("<"):
                continue
            t = _ts(rec.get("timestamp"))
            if until is not None and t is not None and t > until:
                continue
            seen[str(msg.get("id") or rec.get("requestId") or rec.get("uuid") or len(seen))] = {
                "model": model, "usage": usage}
    return list(seen.values())


def norm_usage(u: dict) -> dict:
    """The API's usage (transcript) or the mod's TurnUsage, as one shape of plain counts."""
    u = u or {}
    cc = u.get("cache_creation") if isinstance(u.get("cache_creation"), dict) else {}
    write = int(u.get("cache_creation_input_tokens") or 0)
    w1h = int(cc.get("ephemeral_1h_input_tokens", u.get("ephemeral_1h_input_tokens", 0)) or 0)
    w5m = int(cc.get("ephemeral_5m_input_tokens", u.get("ephemeral_5m_input_tokens", 0)) or 0)
    w5m += max(0, write - w1h - w5m)  # a write with no stated lifetime is priced as five minutes, as /cost does
    stu = u.get("server_tool_use") if isinstance(u.get("server_tool_use"), dict) else {}
    return {"input": int(u.get("input_tokens") or 0), "output": int(u.get("output_tokens") or 0),
            "cache_read": int(u.get("cache_read_input_tokens") or 0), "cache_write_5m": w5m, "cache_write_1h": w1h,
            "web_searches": int(stu.get("web_search_requests") or 0),
            "fast": str(u.get("speed") or "") == "fast", "us_geo": str(u.get("inference_geo") or "") == "us"}


# ---- pricing ---------------------------------------------------------------------------------------------------

_PRICING_CACHE: dict = {"mtime": None, "data": {}}


def load_pricing(path: Path | None = None) -> dict:
    p = path or pricing_path()
    try:
        mtime = p.stat().st_mtime
        if path is None and _PRICING_CACHE["mtime"] == mtime:
            return _PRICING_CACHE["data"]
        data = json.loads(p.read_text())
        if path is None:
            _PRICING_CACHE.update(mtime=mtime, data=data)
        return data
    except (OSError, ValueError):
        return {}


def _model_prices(pricing: dict, model: str) -> dict | None:
    models = (pricing.get("anthropic") or {}).get("models") or {}
    best = None
    for key in models:  # exact id, or the id with a suffix such as a date or a context tag
        if model == key or model.startswith(key + "-") or model.startswith(key + "["):
            best = key if best is None or len(key) > len(best) else best
    return models.get(best) if best else None


_KINDS = ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output")


def price_request(pricing: dict, model: str, usage: dict, *, summed: bool = False) -> tuple[float | None, str]:
    """USD for one API response (or a turn's summed counts), at list price. (None, reason) when unknown."""
    prices = _model_prices(pricing, model)
    if not prices:
        return None, "unknown_price"
    n = norm_usage(usage)
    status = "priced"
    rates = dict(prices)
    long = prices.get("long_prompt")
    if isinstance(long, dict):
        prompt = n["input"] + n["cache_read"] + n["cache_write_5m"] + n["cache_write_1h"]
        if prompt > int(long.get("over_prompt_tokens", 0)):
            if summed:
                status = "lower_bound"  # summed over requests: which ones crossed the threshold is unknown
            else:
                rates = dict(long)
    if n["fast"]:
        fast = prices.get("fast")
        if not isinstance(fast, dict) or fast.get("input") is None or fast.get("output") is None:
            return None, "unknown_price"
        base = rates.get("input")
        scale = {k: (rates[k] / base) * fast["input"] for k in ("cache_write_5m", "cache_write_1h", "cache_read")
                 if rates.get(k) is not None and base}
        rates = {**rates, **scale, "input": fast["input"], "output": fast["output"]}
    if any(rates.get(k) is None for k in _KINDS if n[k]):
        return None, "unknown_price"
    usd = sum(n[k] * float(rates.get(k) or 0) for k in _KINDS) / 1e6
    if n["web_searches"]:
        per = (pricing.get("anthropic") or {}).get("web_search_usd_per_1000")
        if per is None:
            return None, "unknown_price"
        usd += n["web_searches"] * float(per) / 1000
    if n["us_geo"]:
        usd *= float((pricing.get("anthropic") or {}).get("us_inference_geo_multiplier") or 1.0)
    return usd, status


def claude_summary(requests: list[dict], pricing: dict, *, summed: bool = False) -> dict:
    """Token totals and priced cost for a turn's responses."""
    out = {"claude_model": None, "claude_requests": 0, "claude_input_tokens": 0, "claude_output_tokens": 0,
           "claude_cache_read_tokens": 0, "claude_cache_write_5m_tokens": 0, "claude_cache_write_1h_tokens": 0,
           "claude_web_searches": 0, "claude_cost_usd": None, "claude_cost_status": "no_usage"}
    if not requests:
        return out
    cost, statuses = 0.0, set()
    for r in requests:
        n = norm_usage(r["usage"])
        out["claude_model"] = r["model"]
        out["claude_requests"] += 1
        for k in ("input", "output"):
            out[f"claude_{k}_tokens"] += n[k]
        out["claude_cache_read_tokens"] += n["cache_read"]
        out["claude_cache_write_5m_tokens"] += n["cache_write_5m"]
        out["claude_cache_write_1h_tokens"] += n["cache_write_1h"]
        out["claude_web_searches"] += n["web_searches"]
        usd, status = price_request(pricing, r["model"], r["usage"], summed=summed)
        statuses.add(status)
        if usd is not None:
            cost += usd
    if "unknown_price" in statuses:
        out["claude_cost_usd"], out["claude_cost_status"] = None, "unknown_price"
    else:
        out["claude_cost_usd"] = cost
        out["claude_cost_status"] = "lower_bound" if "lower_bound" in statuses else "priced"
    return out


def tts_cost(pricing: dict, model: str, chars: int) -> dict:
    el = pricing.get("elevenlabs") or {}
    p = (el.get("tts") or {}).get(model or "") or {}
    cpc, per1k = p.get("credits_per_char"), p.get("usd_per_1k_chars")
    list_usd = chars * float(per1k) / 1000 if per1k is not None else None
    free = el.get("plan") == "free"
    return {"tts_credits": chars * float(cpc) if cpc is not None else None,
            "tts_list_usd": list_usd, "tts_cost_usd": 0.0 if free else list_usd}


def stt_cost(pricing: dict, model: str, audio_s: float) -> dict:
    el = pricing.get("elevenlabs") or {}
    p = (el.get("stt") or {}).get(model or "") or {}
    per_h = p.get("usd_per_hour")
    list_usd = audio_s / 3600 * float(per_h) if per_h is not None else None
    return {"stt_list_usd": list_usd, "stt_cost_usd": 0.0 if el.get("plan") == "free" else list_usd}


# ---- the ledger --------------------------------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, session TEXT, turn TEXT UNIQUE,
  voice INTEGER, source TEXT, outcome TEXT, duration_ms INTEGER, prompt_chars INTEGER, answer_chars INTEGER,
  claude_model TEXT, claude_requests INTEGER, claude_input_tokens INTEGER, claude_output_tokens INTEGER,
  claude_cache_read_tokens INTEGER, claude_cache_write_5m_tokens INTEGER, claude_cache_write_1h_tokens INTEGER,
  claude_web_searches INTEGER, claude_usage_source TEXT, claude_cost_usd REAL, claude_cost_status TEXT,
  claude_code_cost_usd REAL,
  tts_chars INTEGER DEFAULT 0, tts_requests INTEGER DEFAULT 0, tts_model TEXT, tts_key TEXT, tts_credits REAL,
  tts_cost_usd REAL, tts_list_usd REAL, tts_engine TEXT, tts_fallback_reason TEXT,
  stt_audio_s REAL DEFAULT 0, stt_requests INTEGER DEFAULT 0, stt_model TEXT, stt_cost_usd REAL, stt_list_usd REAL,
  local_wall_ms REAL, local_cpu_ms REAL, local_energy_j REAL, local_energy_method TEXT);
CREATE INDEX IF NOT EXISTS queries_ts ON queries(ts);
CREATE TABLE IF NOT EXISTS local_usage(
  query_id INTEGER NOT NULL REFERENCES queries(id) ON DELETE CASCADE, component TEXT NOT NULL, model TEXT,
  calls INTEGER, wall_ms REAL, cpu_ms REAL, units REAL, energy_j REAL, energy_method TEXT);
CREATE TABLE IF NOT EXISTS background(
  day TEXT NOT NULL, component TEXT NOT NULL, model TEXT NOT NULL, calls INTEGER, wall_ms REAL, cpu_ms REAL,
  units REAL, energy_j REAL, energy_method TEXT, PRIMARY KEY(day, component, model));
CREATE TABLE IF NOT EXISTS router(
  ts REAL NOT NULL, day TEXT NOT NULL, session TEXT, turn TEXT, voice INTEGER, mode TEXT, label TEXT,
  raw_label TEXT, model TEXT, floor INTEGER, confidence REAL);
"""
QUERY_COLUMNS = ("ts", "day", "session", "turn", "voice", "source", "outcome", "duration_ms", "prompt_chars",
                 "answer_chars", "claude_model", "claude_requests", "claude_input_tokens", "claude_output_tokens",
                 "claude_cache_read_tokens", "claude_cache_write_5m_tokens", "claude_cache_write_1h_tokens",
                 "claude_web_searches", "claude_usage_source", "claude_cost_usd", "claude_cost_status",
                 "claude_code_cost_usd", "tts_chars", "tts_requests", "tts_model", "tts_key", "tts_credits",
                 "tts_cost_usd", "tts_list_usd", "tts_engine", "tts_fallback_reason", "stt_audio_s", "stt_requests", "stt_model", "stt_cost_usd",
                 "stt_list_usd", "local_wall_ms", "local_cpu_ms", "local_energy_j", "local_energy_method")
_DB_LOCK = threading.Lock()


def connect(path: Path | None = None, *, create: bool = True) -> sqlite3.Connection | None:
    p = path or db_path()
    if not p.exists():
        if not create:
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600))  # born owner-only; journals inherit its mode
    with contextlib.suppress(OSError):
        if p.stat().st_mode & 0o077:
            os.chmod(p, 0o600)
    con = sqlite3.connect(p, timeout=5)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    if create:
        con.executescript(SCHEMA)
        have = {r[1] for r in con.execute("PRAGMA table_info(queries)")}
        for col in ("tts_engine", "tts_fallback_reason"):  # added 2026-12-09 to older ledgers
            if col not in have:
                con.execute(f"ALTER TABLE queries ADD COLUMN {col} TEXT")
    return con


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts).date().isoformat()


def local_rows(local: dict[tuple[str, str], dict], cpu_watts: float | None) -> list[dict]:
    rows = []
    for (component, model), a in sorted(local.items()):
        energy, method = energy_of(a, cpu_watts)
        rows.append({"component": component, "model": model, "calls": a["calls"], "wall_ms": a["wall_s"] * 1000,
                     "cpu_ms": a["cpu_s"] * 1000, "units": a["units"], "energy_j": energy, "energy_method": method})
    return rows


def _combine_methods(methods: set[str]) -> str | None:
    methods.discard(None)
    if not methods:
        return None
    return next(iter(methods)) if len(methods) == 1 else "mixed"


def write_query(row: dict, local: list[dict], path: Path | None = None) -> int:
    """Insert one query row and its local component rows; returns the row id. `local` excludes cloud STT."""
    row = dict(row)
    row.setdefault("day", _day(row["ts"]))
    if local:
        row["local_wall_ms"] = sum(r["wall_ms"] for r in local)
        row["local_cpu_ms"] = sum(r["cpu_ms"] for r in local)
        known = [r["energy_j"] for r in local if r["energy_j"] is not None]
        row["local_energy_j"] = sum(known) if known else None
        method = _combine_methods({r["energy_method"] for r in local})
        if known and len(known) < len(local):
            method = "partial"
        row["local_energy_method"] = method
    cols = [c for c in QUERY_COLUMNS if c in row]
    with _DB_LOCK:
        con = connect(path)
        try:
            with con:
                cur = con.execute(f"INSERT OR REPLACE INTO queries({','.join(cols)}) VALUES "
                                  f"({','.join('?' * len(cols))})", [row[c] for c in cols])
                qid = cur.lastrowid
                con.executemany("INSERT INTO local_usage(query_id, component, model, calls, wall_ms, cpu_ms, units,"
                                " energy_j, energy_method) VALUES (?,?,?,?,?,?,?,?,?)",
                                [(qid, r["component"], r["model"], r["calls"], r["wall_ms"], r["cpu_ms"], r["units"],
                                  r["energy_j"], r["energy_method"]) for r in local])
            return qid
        finally:
            con.close()


def update_query(turn: str, fields: dict, path: Path | None = None) -> bool:
    """Late data for a written row (a reply's speech, the mod's report). Counters in `add_` keys are added."""
    sets, vals = [], []
    for k, v in fields.items():
        add = k.startswith("add_")
        col = k[4:] if add else k
        if col not in QUERY_COLUMNS or col in ("ts", "day", "turn"):
            continue
        sets.append(f"{col} = COALESCE({col}, 0) + ?" if add else f"{col} = ?")
        vals.append(v)
    if not sets or not turn:
        return False
    with _DB_LOCK:
        con = connect(path)
        try:
            with con:
                return con.execute(f"UPDATE queries SET {', '.join(sets)} WHERE turn = ?", [*vals, turn]).rowcount > 0
        finally:
            con.close()


def add_background(local: list[dict], ts: float | None = None, path: Path | None = None) -> None:
    """Local work (and cloud STT) outside any query window: the always-on wake word, start-up doctor, indexing."""
    if not local:
        return
    day = _day(ts or time.time())
    with _DB_LOCK:
        con = connect(path)
        try:
            with con:
                for r in local:
                    con.execute(
                        "INSERT INTO background(day, component, model, calls, wall_ms, cpu_ms, units, energy_j,"
                        " energy_method) VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(day, component, model) DO UPDATE SET"
                        " calls = calls + excluded.calls, wall_ms = wall_ms + excluded.wall_ms,"
                        " cpu_ms = cpu_ms + excluded.cpu_ms, units = units + excluded.units,"
                        " energy_j = CASE WHEN energy_j IS NULL THEN excluded.energy_j"
                        "   WHEN excluded.energy_j IS NULL THEN energy_j ELSE energy_j + excluded.energy_j END,"
                        " energy_method = CASE WHEN energy_method IS excluded.energy_method THEN energy_method"
                        "   ELSE 'mixed' END",
                        (day, r["component"], r["model"] or "", r["calls"], r["wall_ms"], r["cpu_ms"], r["units"],
                         r["energy_j"], r["energy_method"]))
        finally:
            con.close()



def write_route(row: dict, path: Path | None = None) -> None:
    """Model router decision (features/model_router.py): labels and model only, never the prompt text."""
    cols = ("ts", "day", "session", "turn", "voice", "mode", "label", "raw_label", "model", "floor", "confidence")
    row = {**row, "day": row.get("day") or _day(row["ts"])}
    with _DB_LOCK:
        con = connect(path)
        try:
            with con:
                con.execute(f"INSERT INTO router({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [row.get(c) for c in cols])
        finally:
            con.close()


# ---- reports -------------------------------------------------------------------------------------------------------

def _since(period: str, now: datetime) -> datetime:
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight - timedelta(days=6) if period == "week" else midnight


def _sum(rows, key) -> float:
    return sum(r[key] or 0 for r in rows)


def _local_totals(rows: list[sqlite3.Row]) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        c = out.setdefault(r["component"], {"calls": 0, "wall_ms": 0.0, "cpu_ms": 0.0, "units": 0.0,
                                             "energy_j": None, "energy_methods": set(), "models": set()})
        c["calls"] += r["calls"] or 0
        c["wall_ms"] += r["wall_ms"] or 0
        c["cpu_ms"] += r["cpu_ms"] or 0
        c["units"] += r["units"] or 0
        if r["energy_j"] is not None:
            c["energy_j"] = (c["energy_j"] or 0) + r["energy_j"]
        c["energy_methods"].add(r["energy_method"] or "unmeasured")
        if r["model"]:
            c["models"].add(r["model"])
    for c in out.values():
        c["energy_method"] = _combine_methods(c.pop("energy_methods")) or "unmeasured"
        c["models"] = sorted(c["models"])
        for k in ("wall_ms", "cpu_ms", "units"):
            c[k] = round(c[k], 3)
        if c["energy_j"] is not None:
            c["energy_j"] = round(c["energy_j"], 4)
    return out


def _query_view(r: sqlite3.Row, local: list[sqlite3.Row]) -> dict:
    d = dict(r)
    d["time"] = datetime.fromtimestamp(d["ts"]).isoformat(timespec="seconds")
    d["local"] = [{k: x[k] for k in ("component", "model", "calls", "wall_ms", "cpu_ms", "units", "energy_j",
                                     "energy_method")} for x in local]
    d["cloud_energy"] = CLOUD_ENERGY
    return d


def report(period: str = "today", *, limit: int = 10, now: datetime | None = None, path: Path | None = None) -> dict:
    """What `jarvis usage` prints. period: today | week | last."""
    now = now or datetime.now()
    pricing = load_pricing()
    out: dict = {"ok": True, "period": period, "db": str(path or db_path()), "rapl": METER.rapl.status,
                 "cloud_energy": CLOUD_ENERGY,
                 "notes": ["Dollar figures are list-price estimates, not a bill. Claude usage inside a "
                           "subscription is not billed in dollars.",
                           "Cloud energy (Claude, ElevenLabs) is not measurable from this machine."],
                 "prices": {"anthropic": {k: (pricing.get("anthropic") or {}).get(k) for k in ("source", "accessed")},
                            "elevenlabs": {k: (pricing.get("elevenlabs") or {}).get(k)
                                           for k in ("source", "accessed", "plan")}}}
    con = connect(path, create=False)
    if con is None:
        out.update(queries=[] if period == "last" else 0, empty=True)
        return out
    try:
        if period == "last":
            rows = con.execute("SELECT * FROM queries ORDER BY ts DESC, id DESC LIMIT ?", (max(1, limit),)).fetchall()
            out["queries"] = [_query_view(r, con.execute("SELECT * FROM local_usage WHERE query_id = ?",
                                                         (r["id"],)).fetchall()) for r in rows]
            return out
        since = _since(period, now)
        rows = con.execute("SELECT * FROM queries WHERE ts >= ? ORDER BY ts", (since.timestamp(),)).fetchall()
        ids = [r["id"] for r in rows]
        local = con.execute(f"SELECT * FROM local_usage WHERE query_id IN ({','.join('?' * len(ids))})",
                            ids).fetchall() if ids else []
        bg = con.execute("SELECT * FROM background WHERE day >= ?", (since.date().isoformat(),)).fetchall()
        priced = [r for r in rows if r["claude_cost_usd"] is not None]
        cc = [r for r in rows if r["claude_code_cost_usd"] is not None]
        out.update({
            "since": since.isoformat(timespec="seconds"),
            "queries": len(rows), "voice_queries": sum(1 for r in rows if r["voice"]),
            "claude": {
                "requests": int(_sum(rows, "claude_requests")),
                "input_tokens": int(_sum(rows, "claude_input_tokens")),
                "output_tokens": int(_sum(rows, "claude_output_tokens")),
                "cache_read_tokens": int(_sum(rows, "claude_cache_read_tokens")),
                "cache_write_tokens": int(_sum(rows, "claude_cache_write_5m_tokens")
                                          + _sum(rows, "claude_cache_write_1h_tokens")),
                "cost_usd": round(_sum(priced, "claude_cost_usd"), 6) if priced else None,
                "cost_unknown_queries": sum(1 for r in rows if r["claude_cost_status"] in ("unknown_price",)),
                "cost_lower_bound_queries": sum(1 for r in rows if r["claude_cost_status"] == "lower_bound"),
                "no_usage_queries": sum(1 for r in rows if r["claude_cost_status"] in (None, "no_usage")),
                "claude_code_cost_usd": round(_sum(cc, "claude_code_cost_usd"), 6) if cc else None,
                "models": sorted({r["claude_model"] for r in rows if r["claude_model"]}),
                "energy": CLOUD_ENERGY,
            },
            "tts": {"chars": int(_sum(rows, "tts_chars")), "requests": int(_sum(rows, "tts_requests")),
                    "credits": round(_sum(rows, "tts_credits"), 1),
                    "cost_usd": round(_sum(rows, "tts_cost_usd"), 6),
                    "list_usd": round(_sum(rows, "tts_list_usd"), 6),
                    "models": sorted({r["tts_model"] for r in rows if r["tts_model"]}), "energy": CLOUD_ENERGY},
            "stt": {"audio_s": round(_sum(rows, "stt_audio_s"), 2), "requests": int(_sum(rows, "stt_requests")),
                    "cost_usd": round(_sum(rows, "stt_cost_usd"), 6), "list_usd": round(_sum(rows, "stt_list_usd"), 6),
                    "models": sorted({r["stt_model"] for r in rows if r["stt_model"]}), "energy": CLOUD_ENERGY},
            "local": _local_totals(local),
            "background": _local_totals(bg),
            "quota": quota(con, now, pricing),
        })
        if period == "week":
            days: dict[str, dict] = {}
            for r in rows:
                d = days.setdefault(r["day"], {"queries": 0, "claude_cost_usd": 0.0, "tts_chars": 0,
                                               "stt_audio_s": 0.0, "local_energy_j": None})
                d["queries"] += 1
                d["claude_cost_usd"] += r["claude_cost_usd"] or 0
                d["tts_chars"] += r["tts_chars"] or 0
                d["stt_audio_s"] += r["stt_audio_s"] or 0
                if r["local_energy_j"] is not None:
                    d["local_energy_j"] = (d["local_energy_j"] or 0) + r["local_energy_j"]
            out["days"] = days
        return out
    finally:
        con.close()


def quota(con: sqlite3.Connection, now: datetime, pricing: dict) -> dict:
    """ElevenLabs credits Jarvis used this calendar month, per key, against the free tier's monthly credits."""
    el = pricing.get("elevenlabs") or {}
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    rows = con.execute("SELECT tts_key, SUM(tts_chars) AS chars, SUM(tts_credits) AS credits FROM queries "
                       "WHERE ts >= ? AND tts_chars > 0 GROUP BY tts_key", (start,)).fetchall()
    per = el.get("free_credits_per_month")
    keys = {(r["tts_key"] or "unknown"): {"chars": int(r["chars"] or 0),
                                          "credits": round(r["credits"], 1) if r["credits"] is not None else None,
                                          "free_credits": per} for r in rows}
    return {"plan": el.get("plan"), "month_start": datetime.fromtimestamp(start).date().isoformat(), "keys": keys,
            "note": "Jarvis's own calls only, calendar month; the ElevenLabs dashboard is authoritative."}


def remaining_credits(path: Path | None = None, now: datetime | None = None,
                      pricing: dict | None = None) -> dict[str, float]:
    """Free-tier credits left this month per ElevenLabs key name, as far as Jarvis's own ledger knows.
    A key with no rows this month counts as unused (full). {} when there is no ledger."""
    try:
        con = connect(path, create=False)
        if con is None:
            return {}
        try:
            q = quota(con, now or datetime.now(), pricing if pricing is not None else load_pricing())
        finally:
            con.close()
    except (sqlite3.Error, OSError, ValueError):
        return {}
    out = {}
    for name, k in q["keys"].items():
        if k.get("free_credits") is not None:
            used = k["credits"] if k.get("credits") is not None else k["chars"]
            out[name] = float(k["free_credits"]) - float(used or 0)
    free = (pricing or {}).get("elevenlabs", {}).get("free_credits_per_month") if pricing is not None else \
        (load_pricing().get("elevenlabs") or {}).get("free_credits_per_month")
    if free is not None:
        for name in ("primary", "backup", "third", "fourth"):
            out.setdefault(name, float(free))
    return out


def _usd(v) -> str:
    return "unknown" if v is None else f"${v:.4f}"


def _j(v, method) -> str:
    return "null (unmeasured)" if v is None else f"{v:.2f} J ({method})"


def render(rep: dict) -> str:
    if rep.get("empty"):
        return f"No usage recorded yet ({rep['db']}). Turn on the usage_tracking feature and use Jarvis."
    if rep["period"] == "last":
        lines = [f"Last {len(rep['queries'])} queries (newest first). Cloud energy: {CLOUD_ENERGY}."]
        for q in rep["queries"]:
            lines.append(f"- {q['time']} {'voice' if q['voice'] else 'typed'} {q.get('source') or ''} "
                         f"{q.get('outcome') or ''} {q.get('duration_ms') or 0} ms, prompt {q.get('prompt_chars')} "
                         f"chars".replace("  ", " "))
            lines.append(f"    Claude {q.get('claude_model') or '-'}: in {q.get('claude_input_tokens') or 0}, out "
                         f"{q.get('claude_output_tokens') or 0}, cache read {q.get('claude_cache_read_tokens') or 0}, "
                         f"cache write {(q.get('claude_cache_write_5m_tokens') or 0) + (q.get('claude_cache_write_1h_tokens') or 0)}"
                         f" ({q.get('claude_requests') or 0} req, {q.get('claude_usage_source') or 'no data'}); "
                         f"priced {_usd(q.get('claude_cost_usd'))} [{q.get('claude_cost_status')}], "
                         f"Claude Code /cost {_usd(q.get('claude_code_cost_usd'))}")
            lines.append(f"    TTS {q.get('tts_engine') or 'elevenlabs'}"
                         + (f" (fallback: {q['tts_fallback_reason']})" if q.get('tts_fallback_reason') else "")
                         + f", ElevenLabs {q.get('tts_chars') or 0} chars {q.get('tts_model') or ''} key "
                         f"{q.get('tts_key') or '-'}; STT {q.get('stt_audio_s') or 0:.1f} s {q.get('stt_model') or ''}")
            for c in q["local"]:
                lines.append(f"    {c['component']}: {c['calls']} calls, wall {c['wall_ms']:.0f} ms, CPU "
                             f"{c['cpu_ms']:.0f} ms, energy {_j(c['energy_j'], c['energy_method'])}")
        return "\n".join(lines)
    c, t, s = rep["claude"], rep["tts"], rep["stt"]
    lines = [f"Jarvis usage, {rep['period']} (since {rep['since']}): {rep['queries']} queries, "
             f"{rep['voice_queries']} by voice.",
             f"Claude: {c['requests']} requests; tokens in {c['input_tokens']}, out {c['output_tokens']}, cache read "
             f"{c['cache_read_tokens']}, cache write {c['cache_write_tokens']}. Priced {_usd(c['cost_usd'])} at list "
             f"price; Claude Code /cost {_usd(c['claude_code_cost_usd'])}."
             + (f" {c['cost_unknown_queries']} queries have no price." if c["cost_unknown_queries"] else "")
             + (f" {c['cost_lower_bound_queries']} are lower bounds." if c["cost_lower_bound_queries"] else ""),
             f"ElevenLabs TTS: {t['chars']} chars, {t['credits']} credits, cost {_usd(t['cost_usd'])} "
             f"(list {_usd(t['list_usd'])}). STT: {s['audio_s']} s audio, cost {_usd(s['cost_usd'])} "
             f"(list {_usd(s['list_usd'])}).",
             f"Cloud energy: {CLOUD_ENERGY}. RAPL: {rep['rapl']}."]
    for title, block in (("Local, in queries", rep["local"]), ("Local, outside queries", rep["background"])):
        for name, v in sorted(block.items()):
            lines.append(f"{title}: {name}: {v['calls']} calls, wall {v['wall_ms']:.0f} ms, CPU {v['cpu_ms']:.0f} ms,"
                         f" energy {_j(v['energy_j'], v['energy_method'])}")
    for key, q in rep["quota"]["keys"].items():
        lines.append(f"ElevenLabs {key} key this month: {q['chars']} chars = {q['credits']} of {q['free_credits']} "
                     f"free credits (Jarvis's own calls only).")
    for key, v in (rep.get("credits") or {}).items():
        if "remaining" in v:
            lines.append(f"ElevenLabs {key} key, real (checked {v.get('checked')}"
                         + ("" if v.get("ok") else f", last check failed: {v.get('error')}")
                         + f"): {v['remaining']} of {v['limit']} chars left, resets {v.get('resets')}.")
        else:
            lines.append(f"ElevenLabs {key} key, real: unknown ({v.get('error') or v.get('state')}).")
    if rep.get("days"):
        for day, d in sorted(rep["days"].items()):
            lines.append(f"  {day}: {d['queries']} queries, Claude {_usd(d['claude_cost_usd'])}, TTS "
                         f"{d['tts_chars']} chars, STT {d['stt_audio_s']:.1f} s, local energy "
                         + ("null" if d["local_energy_j"] is None else f"{d['local_energy_j']:.2f} J"))
    return "\n".join(lines)


def _jsonable(o):
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o).__name__)


def cli(period: str = "today", as_json: bool = False, limit: int = 10) -> int:
    """`jarvis usage [today|week|last] [--json]`: reads the ledger directly; needs no daemon."""
    try:
        rep = report(period, limit=limit)
        from core.eleven_credits import load_cached
        rep["credits"] = load_cached()  # the daemon's last real subscription check per key (no key values)
    except (sqlite3.Error, OSError) as exc:
        rep = {"ok": False, "error": f"usage ledger unreadable: {type(exc).__name__}"}
        print(json.dumps(rep) if as_json else rep["error"])
        return 1
    if not as_json:
        try:
            from core.anomaly import summary_line
            line = summary_line()
        except Exception:  # noqa: BLE001  the anomaly line never breaks the report
            line = None
        if line:
            rep = {**rep, "_anomaly_line": line}
    print(json.dumps(rep, indent=2, default=_jsonable) if as_json else render(rep))
    if not as_json and rep.get("_anomaly_line"):
        print(rep["_anomaly_line"])
    return 0
