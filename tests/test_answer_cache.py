import numpy as np

from core.answer_cache import AnswerCache, time_sensitive

VECS = {
    "what is the capital of france": [1.0, 0.0, 0.0],
    "whats the capital of france": [0.99, 0.05, 0.0],
    "who wrote hamlet": [0.0, 1.0, 0.0],
}


def fake_embed(texts):
    return np.array([VECS.get(t.casefold().strip("?"), [0.0, 0.0, 1.0]) for t in texts], dtype=np.float32)


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def test_serves_near_duplicate_when_enabled():
    c = AnswerCache(fake_embed, enabled=True)
    assert c.store("What is the capital of France?", "Paris, sir.")
    hit = c.lookup("Whats the capital of France?")
    assert hit and hit["answer"] == "Paris, sir." and hit["score"] >= 0.95
    assert c.lookup("Who wrote Hamlet?") is None
    assert c.stats["hit"] == 1 and c.stats["miss"] == 1


def test_shadow_mode_counts_but_never_serves():
    c = AnswerCache(fake_embed, enabled=False)
    c.store("What is the capital of France?", "Paris.")
    assert c.lookup("Whats the capital of France?") is None
    assert c.stats["shadow_hit"] == 1 and c.hit_rate() == 1.0


def test_ttl_expires_entries():
    clock = Clock()
    c = AnswerCache(fake_embed, enabled=True, ttl_s=60, clock=clock)
    c.store("What is the capital of France?", "Paris.")
    clock.t += 61
    assert c.lookup("What is the capital of France?") is None


def test_refuses_tool_answers_and_time_sensitive_content():
    c = AnswerCache(fake_embed, enabled=True)
    assert not c.store("What is the capital of France?", "Paris.", tool_used=True)
    assert not c.store("What time is it?", "It is 9:04, sir.")
    assert not c.store("Who wrote Hamlet?", "Checked the status: done.")
    assert c.lookup("What's the date today?") is None and c.stats["skip"] == 1
    for q in ("remind me in 5 minutes", "what's the status of the build", "is the daemon running",
              "what's on my screen", "what's the weather", "any reminders pending"):
        assert time_sensitive(q), q
    assert not time_sensitive("Who wrote Hamlet?")


def test_no_model_means_no_cache():
    c = AnswerCache(enabled=True)  # real embedder not loaded in tests: never loads on the prompt path
    assert not c.store("Who wrote Hamlet?", "Shakespeare.")
    assert c.lookup("Who wrote Hamlet?") is None
