"""Semantic answer cache for stable-fact questions (Phase 2, 2026-12-09).

A new question whose MiniLM cosine to a recent cached question is >= THRESHOLD reuses that answer. Only stable
facts are cached: anything time-sensitive (time, date, status, reminders, schedules, live state) and any answer that
came from a tool action is refused at store time, and time-sensitive questions never look up.

Feature flag `answer_cache` in config/features.json. With `enabled: false` (the default) the cache runs in shadow
mode: it still stores and matches, logs what it would have served and counts it, but `lookup` returns None. Counters
go to the usage ledger as local components `answer_cache/<hit|miss|shadow_hit|skip>` (one unit each) when usage
tracking is on. Entries live in memory only (no question or answer text is written to disk).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Callable

import numpy as np

log = logging.getLogger("jarvis")

THRESHOLD = 0.95
TTL_S = 6 * 3600
MAX_ENTRIES = 256

_LIVE = re.compile(
    r"\b(?:time|date|day|today|tonight|tomorrow|yesterday|now|currently|current|latest|recent|status|state|"
    r"remind\w*|reminders?|timer|alarm|schedule\w*|calendar|meeting|weather|news|price|stock|quota|usage|"
    r"running|live|online|battery|screen|camera|look|see|open|this week|this month|minutes?|hours?|seconds?|"
    r"left|remaining|pending|progress|deploy\w*|build|tests?|log|logs|error|errors|clock|o'clock|am|pm|"
    r"queue|inbox|email|mail|unread|playing|listening|last|next)\b",
    re.I,
)
_DIGIT_TIME = re.compile(r"\b\d{1,2}[:.]\d{2}\b|\b\d{4}-\d{2}-\d{2}\b")


def time_sensitive(text: str) -> bool:
    """Conservative: any live, dated or stateful wording means never cache."""
    text = text or ""
    return bool(_LIVE.search(text) or _DIGIT_TIME.search(text))


def _ledger(kind: str) -> None:
    try:
        from core.usage import METER
        METER.add("answer_cache", kind, units=1)
    except Exception:  # noqa: BLE001 - stats never break a turn
        pass


class AnswerCache:
    def __init__(self, embed_fn: Callable[[list[str]], np.ndarray] | None = None, *, enabled: bool = False,
                 threshold: float = THRESHOLD, ttl_s: float = TTL_S, max_entries: int = MAX_ENTRIES,
                 clock: Callable[[], float] = time.time):
        self._embed_fn = embed_fn
        self.enabled = enabled
        self.threshold, self.ttl_s, self.max_entries = threshold, ttl_s, max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, dict] = OrderedDict()
        self._next = 0
        self.stats = {"hit": 0, "miss": 0, "shadow_hit": 0, "skip": 0, "stored": 0, "refused": 0}

    def _embed(self, text: str) -> np.ndarray | None:
        try:
            if self._embed_fn is None:
                from core import embed
                if not embed.get_embedder().loaded:  # never load a model on the prompt path
                    return None
                self._embed_fn = embed.get_embedder().embed
            vec = np.asarray(self._embed_fn([text])[0], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm else None
        except Exception as exc:  # noqa: BLE001
            log.debug("answer cache embed unavailable (%s)", type(exc).__name__)
            return None

    def _count(self, kind: str) -> None:
        self.stats[kind] += 1
        _ledger(kind)

    def _expire(self, now: float) -> None:
        for key in [k for k, e in self._entries.items() if now - e["at"] > self.ttl_s]:
            del self._entries[key]

    def lookup(self, question: str) -> dict | None:
        """Best fresh match >= threshold. Returns {"answer", "score", "age_s"} only when enabled (else shadow)."""
        if time_sensitive(question):
            self._count("skip")
            return None
        vec = self._embed(question)
        if vec is None:
            self._count("skip")
            return None
        now = self._clock()
        with self._lock:
            self._expire(now)
            best, best_score = None, -1.0
            for entry in self._entries.values():
                score = float(entry["vec"] @ vec)
                if score > best_score:
                    best, best_score = entry, score
        if best is None or best_score < self.threshold:
            self._count("miss")
            return None
        found = {"answer": best["answer"], "score": round(best_score, 4), "age_s": round(now - best["at"], 1)}
        if not self.enabled:
            self._count("shadow_hit")
            log.info("answer cache shadow hit score=%.3f age_s=%.0f", best_score, found["age_s"])
            return None
        self._count("hit")
        return found

    def store(self, question: str, answer: str, *, tool_used: bool = False) -> bool:
        """Cache a stable-fact answer. Refuses tool-action answers and anything time-sensitive."""
        if tool_used or not (answer or "").strip() or time_sensitive(question) or time_sensitive(answer):
            self.stats["refused"] += 1
            return False
        vec = self._embed(question)
        if vec is None:
            self.stats["refused"] += 1
            return False
        with self._lock:
            self._expire(self._clock())
            self._entries[self._next] = {"vec": vec, "answer": answer, "at": self._clock()}
            self._next += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        self.stats["stored"] += 1
        return True

    def hit_rate(self) -> float:
        looked = self.stats["hit"] + self.stats["shadow_hit"] + self.stats["miss"]
        return round((self.stats["hit"] + self.stats["shadow_hit"]) / looked, 3) if looked else 0.0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
