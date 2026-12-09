"""Answer-cache serve mode (features/answer_cache.serve_voice) and prompt compression (core/prompt_compress.py)."""
import logging

import numpy as np

from core.answer_cache import AnswerCache
from core.prompt_compress import compress, tokens
from features import answer_cache as fac


def fake_embed(texts):
    table = {"what is the capital of france": [1.0, 0.0], "whats the capital of france": [0.99, 0.05]}
    return np.array([table.get(t.casefold().strip("?"), [0.0, 1.0]) for t in texts], dtype=np.float32)


class Registry:
    def __init__(self, enabled=True, mode="serve"):
        self._enabled, self.mode = enabled, mode

    def enabled(self, fid):
        return self._enabled

    def settings(self, fid):
        return {"mode": self.mode}


class J:
    def __init__(self, **kw):
        self.registry = Registry(**kw)
        self.events = []
        self.log = logging.getLogger("test")
        self.__dict__["_answer_cache"] = AnswerCache(fake_embed)
        self.__dict__["_answer_cache_tools"] = set()

    def emit(self, type_, data=None, **kw):
        self.events.append((type_, data))


def test_serve_speaks_cached_answer_and_skips_claude():
    j = J()
    fac._cache(j).store("What is the capital of France?", "Paris, sir.\n\nDetail: it has been since 987.")
    assert fac.serve_voice(j, "Whats the capital of France?", "s1") is True
    kinds = [e[0] for e in j.events]
    assert kinds == ["speak.request", "ui.toast"]
    assert j.events[0][1]["text"] == "Paris, sir."
    assert fac._cache(j).stats["hit"] == 1


def test_shadow_and_disabled_never_serve():
    for j in (J(mode="shadow"), J(enabled=False)):
        fac._cache(j).store("What is the capital of France?", "Paris.")
        assert fac.serve_voice(j, "Whats the capital of France?", "s1") is False
        assert j.events == []


def test_serve_refuses_time_sensitive_and_misses():
    j = J()
    fac._cache(j).store("What is the capital of France?", "Paris.")
    assert fac.serve_voice(j, "What time is it now?", "s1") is False
    assert fac.serve_voice(j, "Who wrote Hamlet?", "s1") is False
    assert j.events == []


def _items(n, size=800, same=False):
    return [{"id": f"doc:{i}", "source": "doc", "text": ("alpha beta gamma " if same else f"topic{i} word{i} ") * (size // 17)}
            for i in range(n)]


def test_compress_keeps_top3_and_respects_budget():
    items = _items(8)
    out = compress(items, 500)
    assert [o["id"] for o in out[:3]] == ["doc:0", "doc:1", "doc:2"]
    assert sum(tokens(o["text"]) for o in out) <= 500
    assert len(out) < len(items)


def test_compress_drops_near_duplicates_and_passes_small_input():
    out = compress(_items(6, size=100, same=True), 2000, keep_top=1)
    assert len(out) == 1
    small = _items(2, size=100)
    assert compress(small, 2000) == small
    assert compress([], 500) == []
