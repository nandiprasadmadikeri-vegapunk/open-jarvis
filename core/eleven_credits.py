"""Real ElevenLabs credits per key, from GET /v1/user/subscription.

Each key is checked at most once per REFRESH_S, on a background thread, and the answer is cached in memory and in
~/.jarvis/eleven_credits.json (key *names* and numbers only, never a key value) so `jarvis usage` can show it without
the daemon. When a check fails, `remaining()` returns None for that key and callers fall back to the ledger estimate.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

API = "https://api.elevenlabs.io"
REFRESH_S = 30 * 60
TIMEOUT_S = 8.0


def cache_path() -> Path:
    return Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis")) / "eleven_credits.json"


def _fetch(key: str, base: str = API, timeout: float = TIMEOUT_S) -> dict:
    """One subscription lookup. Errors name only their type or HTTP status, never the key."""
    req = urllib.request.Request(f"{base.rstrip('/')}/v1/user/subscription", headers={"xi-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URL)
        return json.loads(r.read().decode())


class Credits:
    """`keys()` -> {name: key value} (from the existing loader); values are used only as the request header."""

    def __init__(self, keys: Callable[[], dict], *, fetch: Callable[[str], dict] = _fetch, clock=time.time,
                 path: Path | None = None, log: logging.Logger | None = None, background: bool = True):
        self.keys, self.fetch, self.clock = keys, fetch, clock
        self.path = path
        self.log = log or logging.getLogger("jarvis")
        self.background = background
        self._data: dict[str, dict] = {}  # name -> {count, limit, reset, checked, ok, error}
        self._busy: set[str] = set()
        self._lock = threading.Lock()

    # ---- refresh -------------------------------------------------------------------------------------------
    def _due(self, name: str) -> bool:
        d = self._data.get(name)
        return d is None or self.clock() - d.get("attempted", 0) >= REFRESH_S

    def refresh(self, force: bool = False) -> None:
        """Start a check for every set key that is due (at most once per REFRESH_S each). Never blocks."""
        for name, key in (self.keys() or {}).items():
            if not key or name in self._busy or not (force or self._due(name)):
                continue
            with self._lock:
                self._busy.add(name)
                self._data.setdefault(name, {})["attempted"] = self.clock()
            if self.background:
                threading.Thread(target=self._check, args=(name, key), name=f"jarvis-credits-{name}",
                                 daemon=True).start()
            else:
                self._check(name, key)

    def _check(self, name: str, key: str) -> None:
        try:
            body = self.fetch(key)
            entry = {"count": int(body["character_count"]), "limit": int(body["character_limit"]),
                     "reset": float(body.get("next_character_count_reset_unix") or 0) or None, "ok": True,
                     "error": "", "checked": self.clock()}
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", None)
            entry = {"ok": False, "error": f"HTTP {code}" if code else type(exc).__name__, "checked": self.clock()}
            self.log.warning("eleven credit check for %s failed: %s", name, entry["error"])
        with self._lock:
            prev = self._data.get(name, {})
            if not entry["ok"]:  # keep the last good numbers for display, but stop trusting them
                entry = {**{k: prev[k] for k in ("count", "limit", "reset") if k in prev}, **entry}
            self._data[name] = {**entry, "attempted": prev.get("attempted", self.clock())}
            self._busy.discard(name)
        self._save()

    def _save(self) -> None:
        p = self.path or cache_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.view(), indent=1))
            os.chmod(tmp, 0o600)
            os.replace(tmp, p)
        except OSError:
            pass

    # ---- answers -------------------------------------------------------------------------------------------
    def remaining(self, name: str) -> int | None:
        """Characters left on `name` by the last successful check; None when unknown or the last check failed."""
        d = self._data.get(name) or {}
        if not d.get("ok"):
            return None
        return max(0, d["limit"] - d["count"])

    def all_remaining(self) -> dict[str, int]:
        return {n: r for n in self._data if (r := self.remaining(n)) is not None}

    def empty_until(self, name: str) -> float | None:
        """Wall time `name` refills if it is known to have 0 left; None otherwise. After the reset passes it stays
        empty until a fresh check confirms credit (refresh() is nudged to make that check)."""
        r = self.remaining(name)
        if r is None or r > 0:
            return None
        reset = self._data[name].get("reset") or 0
        if reset and self.clock() >= reset:
            self.refresh()  # due again 30 min after the last check at most
        return reset or float("inf")

    def view(self) -> dict:
        """Per key name: remaining/limit/reset/checked/ok/error. No key values."""
        out = {}
        for n, d in sorted(self._data.items()):
            if "checked" not in d:
                out[n] = {"state": "checking"}
                continue
            v = {"ok": d.get("ok", False), "checked": _iso(d.get("checked"))}
            if "limit" in d:
                v.update(remaining=max(0, d["limit"] - d["count"]), used=d["count"], limit=d["limit"],
                         resets=_iso(d.get("reset")))
            if d.get("error"):
                v["error"] = d["error"]
            out[n] = v
        return out


def _iso(t) -> str | None:
    if not t:
        return None
    return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(t))


def load_cached(path: Path | None = None) -> dict:
    """The daemon's last saved view, for `jarvis usage` ({} when none)."""
    try:
        return json.loads((path or cache_path()).read_text())
    except (OSError, ValueError):
        return {}
