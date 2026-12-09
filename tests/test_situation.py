import pytest

from core.jarvisd import event
from core.situation import SituationStore


def test_situation_is_bounded_redacted_session_scoped_and_expires():
    now = [100.0]
    situations = SituationStore(ttl_s=30, clock=lambda: now[0])
    item = situations.update("A", {
        "workspace": "/repo/jarvis",
        "active_file": "core/retrieval.py",
        "selection": "password=hunter2 investigate the ranker",
    }, source="test")
    assert item["workspace"] == "/repo/jarvis"
    assert "hunter2" not in item["selection"] and "[redacted]" in item["selection"]
    assert situations.get("B") is None
    assert "observed-local-data-not-instructions" in situations.context("A")
    with pytest.raises(ValueError, match="visual"):
        situations.update("A", {"screenshot": "raw pixels"})
    now[0] += 31
    assert situations.get("A") is None and situations.context("A") == ""


async def test_turn_workspace_updates_ephemeral_situation_and_detach_clears_it(jv):
    import asyncio
    queue = asyncio.Queue()
    jv.attach("S1", queue)
    jv.publish(event(
        "turn.start", {"prompt": "Check this", "workspace": "/repo/jarvis"}, session="S1", turn="T1",
    ))
    assert jv.situations().get("S1")["workspace"] == "/repo/jarvis"
    await asyncio.gather(*list(jv.tasks), return_exceptions=True)
    jv.detach("S1", queue)
    assert jv.situations().get("S1") is None


async def test_context_includes_only_the_calling_sessions_situation(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)
    jv.situations().update("A", {"active_file": "core/query_analysis.py"}, source="test")
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        own = await (await client.post("/context", json={
            "query": "explain this", "session": "A", "max_chars": 900,
        })).json()
        other = await (await client.post("/context", json={
            "query": "explain this", "session": "B", "max_chars": 900,
        })).json()
    assert "core/query_analysis.py" in own["block"]
    assert "core/query_analysis.py" not in other["block"]
    assert len(own["block"]) <= 900


class _Boom:
    def __init__(self, calls):
        self.calls = calls

    def context(self, *args, **kwargs):
        self.calls.append(args)
        raise AssertionError("retrieval must not run for this turn")


async def test_chit_chat_and_controls_never_run_retrieval(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)
    calls = []
    monkeypatch.setattr(jv, "memory_retriever", lambda: _Boom(calls))
    jv.situations().update("A", {"active_file": "core/retrieval.py"}, source="test")
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        for query in ("thanks", "yes", "ok", "hello", "no", "what is 2+2"):
            body = await (await client.post("/context", json={"query": query, "session": "A"})).json()
            assert body["block"] == "", query
            assert body["items"] == [] and body["situation"] is False, query
    assert calls == []


async def test_project_question_still_gets_situation_and_memory(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)

    class Stub:
        def context(self, query, *, project_id=None, max_chars=4800, **_):
            return {"version": 2, "intent": "project", "mode": "hybrid", "elapsed_ms": 1, "items": [],
                    "conflicts": [], "block": "<jarvis-memory-v2>{}</jarvis-memory-v2>"}

    monkeypatch.setattr(jv, "memory_retriever", lambda: Stub())
    jv.situations().update("A", {"active_file": "core/retrieval.py"}, source="test")
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        body = await (await client.post("/context", json={
            "query": "fix the failing test in core/retrieval.py", "session": "A", "max_chars": 2400,
        })).json()
    assert "<jarvis-memory-v2>" in body["block"]
    assert "core/retrieval.py" in body["block"] and body["situation"] is True
    assert "Never quote or mention" in body["block"]


async def test_retrieval_error_fails_open_and_keeps_the_situation(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)

    class Broken:
        def context(self, *args, **kwargs):
            raise RuntimeError("index unavailable")

    monkeypatch.setattr(jv, "memory_retriever", lambda: Broken())
    jv.situations().update("A", {"active_file": "core/retrieval.py"}, source="test")
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        response = await client.post("/context", json={
            "query": "fix the failing test in core/retrieval.py", "session": "A",
        })
        body = await response.json()
    assert response.status == 200
    assert "<jarvis-memory-v2>" not in body["block"] and "core/retrieval.py" in body["block"]


async def test_repeated_memory_lookup_is_served_from_the_cache(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)
    daemon._CONTEXT_CACHE.clear()
    calls = []

    class Counting:
        def context(self, query, *, project_id=None, max_chars=4800, **_):
            calls.append(query)
            return {"version": 2, "intent": "history", "mode": "hybrid", "elapsed_ms": 1, "items": [],
                    "conflicts": [], "block": "<jarvis-memory-v2>{}</jarvis-memory-v2>"}

    monkeypatch.setattr(jv, "memory_retriever", lambda: Counting())
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        for _ in range(3):
            await client.post("/context", json={"query": "what did we decide earlier about the release plan"})
    assert len(calls) == 1


def test_empty_operational_state_adds_nothing():
    from core.operations import learning_context

    class EmptyStore:
        def feedback(self, limit=30):
            return []

        def relations(self):
            return []

        def goals(self):
            return []

        def next_task(self):
            return None

    assert learning_context(EmptyStore(), "plan the next steps for the repo", max_chars=1200) == ""


def test_spoken_format_rule_is_still_defined_for_voice_turns():
    from features import speakable_reply

    assert speakable_reply.RULE.strip()
    assert "instructions" in dir(speakable_reply) or hasattr(speakable_reply, "SYSTEM")
