"""Memory: things the owner asked Jarvis to remember, verbatim, in ~/.jarvis/memory.jsonl (0600, not encrypted).

Records: {id, text, created, source, kind}. A missing kind is an older plain note. Forget rewrites the file
atomically. jarvisd is the only writer, and only through gate(): the text must be the owner's own words.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

from core.reminders import write_private
from vault.index import norm

STOP = {"a", "an", "the", "my", "is", "are", "was", "of", "to", "in", "on", "at", "for", "and", "or", "that",
        "what", "whats", "i", "me", "you", "it", "do", "did", "remember", "about", "where", "when", "which",
        "who", "should", "can", "how", "this", "please", "prefer", "active", "project", "interest"}
KINDS = (
    "note", "preference", "communication_preference", "interest", "project", "priority", "decision",
    "constraint", "fact", "task",
)
_SAVE_REQUEST = re.compile(
    r"^(?:🎙\s*)?(?:please\s+)?(?:remember|save|note|keep in mind|"
    r"my\s+(?:(?:top|highest|current|main)\s+)?priority\s+is|"
    r"i\s+prefer|i(?:'m|\s+am)\s+working\s+on)\b",
    re.I,
)
_FOCUS_QUERY = re.compile(r"\b(?:my\s+(?:interests|projects|priorities)|what should i (?:work on|focus on|prioriti[sz]e))\b", re.I)


def tokens(text: str) -> set[str]:
    return {k for w in re.findall(r"[\w'-]+", text or "") if (k := norm(w.replace("'", ""))) and k not in STOP}


def gate(text: str, turn: dict | None, *, allow_unverified=False) -> str | None:
    """None when a write may go ahead, else the reason. A turn: {"prompt", "voice", "source"}.

    Only a typed turn or the owner's verified voice (always_listen, source "owner") may write, and only words
    that appear in that turn's prompt: what a web page, file or tool result says can never become a memory."""
    if not turn:
        return "no turn in progress"
    if turn.get("voice") and turn.get("source") != "owner" and not allow_unverified:
        return "not the owner's voice"
    phrase = " ".join(norm(word) for word in re.findall(r"[\w']+", text or ""))
    if not phrase:
        return "empty"
    prompt = turn.get("prompt", "")
    words = " ".join(norm(word) for word in re.findall(r"[\w']+", prompt))
    if f" {phrase} " not in f" {words} ":
        return "not in the prompt"
    return None


def asks_to_save(prompt: str) -> bool:
    return bool(_SAVE_REQUEST.match(prompt.strip()))


class Memory:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[dict]:
        out = []
        try:
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and isinstance(r.get("id"), str) and isinstance(r.get("text"), str):
                    out.append(r)
        except OSError:
            pass
        return out

    def _save(self, rs: list[dict]) -> None:
        write_private(self.path, "".join(json.dumps(r) + "\n" for r in rs))

    def add(self, text: str, source: str, kind: str = "note") -> dict:
        rs = self.load()
        if previous := next((r for r in rs if r.get("kind", "note") == kind and norm(r["text"]) == norm(text)), None):
            return previous
        r = {"id": uuid.uuid4().hex[:8], "text": text.strip(), "created": time.time(), "source": source, "kind": kind}
        self._save(rs + [r])
        return r

    def search(self, query: str, limit: int = 5) -> list[dict]:
        q = tokens(query)
        if not q:
            return []
        phrase = " ".join(re.findall(r"\w+", query.casefold()))
        scored = []
        for r in self.load():
            text = " ".join(re.findall(r"\w+", r["text"].casefold()))
            hit = q & tokens(r["text"])
            if hit or r["id"] == query.strip():
                exact = 2 if r["id"] == query.strip() or phrase == text else int(f" {phrase} " in f" {text} ")
                scored.append((exact, len(hit), r))
        return [r for _, _, r in sorted(reversed(scored), key=lambda item: item[:2], reverse=True)[:limit]]

    def preferences(self, query: str) -> list[dict]:
        wanted = tokens(query)
        records = self.load()
        matched = {r["id"] for r in records if r.get("kind") in ("interest", "project") and wanted & tokens(r["text"])}
        broad = not matched and bool(_FOCUS_QUERY.search(query))
        selected = []
        for r in reversed(records):
            kind = r.get("kind")
            text = r["text"]
            if kind == "preference" or (kind in ("interest", "project") and (broad or r["id"] in matched)):
                selected.append({"kind": kind, "text": text[:400]})
                if len(selected) == 5:
                    break
        return selected

    def forget(self, rid: str) -> dict | None:
        rs = self.load()
        hit = next((r for r in rs if r["id"] == rid), None)
        if hit:
            self._save([r for r in rs if r["id"] != rid])
        return hit


def strip_end(text: str) -> str:
    return text.strip().rstrip(".!?")


def line_noted(text: str, a: str = "sir") -> str:
    return f"Noted, {a}: {strip_end(text)}."


def line_recall(text: str) -> str:
    return f"You asked me to remember: {strip_end(text)}."


def line_nothing(a: str = "sir") -> str:
    return f"I have nothing on that, {a}."


def line_echo(text: str) -> str:
    return f"I'll forget that {strip_end(text)}. Shall I?"


def line_forgotten(a: str = "sir") -> str:
    return f"Forgotten, {a}."


def line_refused(a: str = "sir") -> str:
    return f"I can only note your own words, {a}."
