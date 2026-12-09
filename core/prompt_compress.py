"""Prompt compression for the memory/retrieval context Jarvis injects per turn.

`compress(items, query, token_budget)` keeps the retriever's top `keep_top` items in rank order (so recall@3 of the
injected context cannot drop), then fills the rest of a token budget by MMR: relevance (rank position) against
redundancy (word-set Jaccard with items already kept). Items that would overflow the budget are truncated once to
the remaining room or dropped. Tokens are estimated as chars/4 (no tokenizer on the prompt path). Pure, no I/O.
"""
from __future__ import annotations

import json
import re

DEFAULT_TOKENS = 500
KEEP_TOP = 3
LAMBDA = 0.7
DUPLICATE = 0.8  # word-set Jaccard at or above this to a kept item: dropped
_WORD = re.compile(r"[a-z0-9]{3,}")


def tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _overhead(item: dict) -> int:
    """Tokens of a record's JSON other than its text (ids, kind, evidence, trust...), as injected."""
    rest = {k: v for k, v in item.items() if k != "text" and v not in (None, [], "")}
    return tokens(json.dumps(rest, ensure_ascii=False, separators=(",", ":"))) + 3


def _words(text: str) -> set[str]:
    return set(_WORD.findall((text or "").casefold()))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def compress(items: list[dict], token_budget: int = DEFAULT_TOKENS, *, keep_top: int = KEEP_TOP,
             lam: float = LAMBDA) -> list[dict]:
    """Items in, a subset (texts possibly shortened) out. Input order is the retriever's rank order."""
    if not items:
        return []
    budget = max(100, int(token_budget))
    n = len(items)
    words = [_words(it.get("text", "")) for it in items]
    chosen: list[int] = []
    used = 0
    out: dict[int, dict] = {}

    def take(i: int) -> bool:
        nonlocal used
        it = items[i]
        overhead = _overhead(it)
        cost = tokens(it.get("text", "")) + overhead
        if used + cost <= budget:
            out[i] = it
        else:
            room = (budget - used - overhead) * 4
            if room < 120:
                return False
            out[i] = {**it, "text": it.get("text", "")[:room].rstrip() + "…"}
            cost = tokens(out[i]["text"]) + overhead
        used += cost
        chosen.append(i)
        return True

    for i in range(min(keep_top, n)):
        take(i)
    left = [i for i in range(n) if i not in chosen and i not in out]
    while left and used < budget:
        def score(i: int) -> float:
            rel = 1.0 - i / n
            red = max((_jaccard(words[i], words[c]) for c in chosen), default=0.0)
            return lam * rel - (1 - lam) * red
        best = max(left, key=score)
        left.remove(best)
        if max((_jaccard(words[best], words[c]) for c in chosen), default=0.0) >= DUPLICATE:
            continue  # near-duplicate of something kept
        take(best)
    return [out[i] for i in sorted(out)]
