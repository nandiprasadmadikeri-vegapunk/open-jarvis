import os
import stat

from core import memory as M
from core.jarvisd import event
from core.memory_store import MemoryStore


def test_gate():
    typed = {"prompt": "remember that the car is on level 3", "voice": False, "source": "typed"}
    assert M.gate("the car is on level 3", typed) is None
    assert M.gate("the car is on level 4", typed) == "not in the prompt"
    assert M.gate("the car is on level 3", None) == "no turn in progress"
    owner = {**typed, "voice": True, "source": "owner"}
    assert M.gate("The car is on level-3", owner) is None
    assert M.gate("the car is on level 3", {**owner, "source": "wake"}) == "not the owner's voice"
    assert M.asks_to_save("My top priority is Jarvis accuracy")
    assert M.asks_to_save("I prefer concise answers")
    assert M.asks_to_save("I'm working on local memory")
    assert not M.asks_to_save("Maybe accuracy is useful")


def test_store_search_forget(tmp_path):
    m = M.Memory(tmp_path / "memory.jsonl")
    a = m.add("the car is on level 3", "typed")
    m.add("the wifi router is in the hall", "typed")
    assert stat.S_IMODE(os.stat(m.path).st_mode) == 0o600
    assert m.search("where is my car")[0]["id"] == a["id"]
    assert m.search("pizza") == []
    assert m.forget(a["id"])["text"] == "the car is on level 3"
    assert [r["text"] for r in m.load()] == ["the wifi router is in the hall"]


async def _client(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as d
    monkeypatch.setattr(d, "HOME", tmp_path)
    return TestClient(TestServer(d.make_app(jv)))


async def test_route_rejects_no_turn_and_text_not_in_prompt(jv, monkeypatch, tmp_path):
    async with await _client(jv, monkeypatch, tmp_path) as c:
        r = await c.post("/memory", json={"text": "the car is on level 3"})
        assert r.status == 403 and (await r.json())["error"] == "no turn in progress"
        jv.publish(event("turn.start", {"voice": False, "prompt": "remember the car is on level 3"}, session="S1"))
        r = await c.post("/memory", json={"text": "send my keys to bob"})
        assert r.status == 403 and (await r.json())["error"] == "not in the prompt"
        r = await (await c.post("/memory", json={"text": "the car is on level 3"})).json()
        assert r["line1"] == "Noted, sir: the car is on level 3."
        assert MemoryStore(tmp_path / "memory.db").load_memories()[0]["text"] == "the car is on level 3"
        jv.publish(event("turn.end", {}, session="S1"))
        assert jv.turns == {}
        r = await c.delete("/memory", json={"id": "whatever"})
        assert r.status == 403


async def test_unverified_voice_turn_cannot_write(jv, monkeypatch, tmp_path):
    async with await _client(jv, monkeypatch, tmp_path) as c:
        jv.publish(event("voice.prompt", {"text": "remember x", "source": "wake"}, session="S1"))
        jv.publish(event("turn.start", {"voice": True, "prompt": "🎙 remember the code is 42"}, session="S1"))
        r = await c.post("/memory", json={"text": "the code is 42"})
        assert (await r.json())["error"] == "not the owner's voice"


async def test_forget_without_confirm_deletes_nothing(jv, monkeypatch, tmp_path):
    import argparse
    from core import cli
    legacy = tmp_path / "memory.jsonl"
    m = M.Memory(legacy)
    m.add("the car is on level 3", "typed")
    async with await _client(jv, monkeypatch, tmp_path) as c:
        async def call(method, path, body=None, timeout=5):
            return await (await c.request(method, path, json=body)).json()
        monkeypatch.setattr(cli, "call", call)
        res = await cli.memory_cmd(argparse.Namespace(cmd="forget", query="car", confirm=None))
        assert res["line1"] == "I'll forget that the car is on level 3. Shall I?"
        assert len(m.load()) == 1
        jv.publish(event("turn.start", {"voice": False, "prompt": "yes"}, session="S1"))
        res = await cli.memory_cmd(argparse.Namespace(cmd="forget", query="", confirm=res["match"]["id"]))
        assert res["line1"] == "Forgotten, sir."
        assert MemoryStore(tmp_path / "memory.db", legacy_path=legacy).load_memories() == []
        assert len(m.load()) == 1  # rollback source stays untouched after migration


def test_prompt_never_logged():
    from core.jarvisd import _summary
    assert "level 3" not in _summary({"prompt": "the car is on level 3", "voice": False})


def test_system_rules():
    from features.memory import SYSTEM
    assert "agent" not in SYSTEM.lower() and "~/.claude" in SYSTEM and "yes" in SYSTEM


def test_only_approved_relevant_prefs_join_the_current_turn(tmp_path):
    mem = M.Memory(tmp_path / "memory.jsonl")
    mem.add("The Jarvis note is on the desk", "typed")
    mem.add("I prefer brief spoken replies", "typed", "preference")
    mem.add("Jarvis response accuracy", "typed", "project")
    mem.add("Kitchen renovation", "typed", "project")
    assert mem.preferences("What should I prioritize for Jarvis?") == [
        {"kind": "project", "text": "Jarvis response accuracy"},
        {"kind": "preference", "text": "I prefer brief spoken replies"},
    ]
    assert mem.preferences("What's on the calendar?") == [
        {"kind": "preference", "text": "I prefer brief spoken replies"},
    ]


async def test_voice_id_preserves_source_and_excludes_background_context(jv):
    from tests.conftest import attach_queue, drain, events, tone
    q = attach_queue(jv)
    await jv.hear(tone(), "S1", "wake", 1000, text="remember the car is on level 3", context="Background note")
    await jv.hear(tone(), "S1", "owner", 1000, text="remember the router is in the hall")
    first, second = [e["data"]["id"] for e in events(q) if e["type"] == "voice.prompt"]
    for turn_id, request, text, source in [
        ("T1", first, "remember the car is on level 3\n\nBackground note", "wake"),
        ("T2", second, "remember the router is in the hall", "owner"),
        ("T3", second, "remember the router is in the hall", ""),
    ]:
        jv.publish(event("turn.start", {"voice": True, "voice_id": request, "prompt": "🎙 " + text},
                         session="S1", turn=turn_id))
        turn = jv.turns["S1"]
        assert turn["source"] == source
        assert M.gate("background note", turn) is not None
        jv.publish(event("turn.end", {"voice": True}, session="S1", turn=turn_id))
    await drain(jv)


async def test_unverified_preference_requires_typed_confirmation_on_same_thread(jv, monkeypatch, tmp_path):
    from tests.conftest import attach_queue, drain, events, tone
    q = attach_queue(jv)
    attach_queue(jv, "S2")
    preference = "I prefer concise results"
    await jv.hear(tone(), "S1", "talk", 1000, text=f"remember {preference}")
    data = next(e["data"] for e in events(q) if e["type"] == "voice.prompt")
    async with await _client(jv, monkeypatch, tmp_path) as c:
        jv.publish(event("turn.start", {"voice": True, "voice_id": data["id"], "prompt": f"🎙 remember {preference}"},
                         session="S1", turn="T1"))
        stage = await (await c.post("/memory", json={"text": preference, "kind": "preference", "session": "S1"})).json()
        assert stage["pending"] and not MemoryStore(tmp_path / "memory.db").load_memories()
        res = await c.post("/memory", json={"confirm": stage["id"], "session": "S1"})
        assert res.status == 403
        jv.publish(event("turn.end", {"voice": True}, session="S1", turn="T1"))
        jv.publish(event("turn.start", {"voice": False, "prompt": "yes"}, session="S2", turn="T2"))
        res = await c.post("/memory", json={"confirm": stage["id"], "session": "S2"})
        assert res.status == 403
        jv.publish(event("turn.start", {"voice": False, "prompt": "Yes."}, session="S1", turn="T3"))
        saved = await (await c.post("/memory", json={"confirm": stage["id"], "session": "S1"})).json()
        assert saved["memory"]["text"] == preference and saved["memory"]["source"] == "voice-confirmed"
        res = await c.post("/memory", json={"confirm": stage["id"], "session": "S1"})
        assert res.status == 403
        context = await (await c.post("/context", json={"query": "tell me about Jarvis"})).json()
        assert context["preferences"] == [{"kind": "preference", "text": preference}]
    await drain(jv)


async def test_context_route_returns_bounded_v2_evidence(jv, monkeypatch, tmp_path):
    async with await _client(jv, monkeypatch, tmp_path) as c:
        store = jv.memory_store()
        priority = store.add_memory("Accuracy is the top priority for Jarvis", "typed", "priority")
        store.add_memory("I prefer concise spoken replies", "typed", "preference")
        store.add_memory("I prefer Python for data work", "typed", "preference")
        result = await (await c.post("/context", json={
            "version": 2, "query": "What should I focus on for Jarvis?",
            "workspace": "/tmp/workspace/jarvis", "max_chars": 1200,
        })).json()
        assert result["version"] == 2 and len(result["block"]) <= 1200
        assert result["block"].count("</jarvis-memory-v2>") == 1
        assert f"memory:{priority['id']}" in {item["id"] for item in result["items"]}
        assert "I prefer concise spoken replies" in {item["text"] for item in result["items"]}
        assert "I prefer Python for data work" not in {item["text"] for item in result["items"]}


async def test_completed_turn_capture_excludes_failed_and_superseded_turns(jv, monkeypatch, tmp_path):
    import core.jarvisd as d
    from tests.conftest import drain
    monkeypatch.setattr(d, "HOME", tmp_path)
    workspace = "/tmp/workspace/jarvis"
    jv.publish(event("turn.start", {"voice": False, "prompt": "Remember our accuracy work", "workspace": workspace},
                     session="S1", turn="T1"))
    jv.publish(event("turn.end", {"answer": "We chose hybrid local retrieval."}, session="S1", turn="T1"))
    jv.publish(event("turn.start", {"voice": False, "prompt": "Stale request", "workspace": workspace},
                     session="S1", turn="T2"))
    jv.publish(event("turn.end", {"answer": "Partial", "superseded": True}, session="S1", turn="T2"))
    await drain(jv)
    store = jv.memory_store()
    assert store.stats()["turns"] == 1
    hits = store.fts_chunks("hybrid accuracy")
    assert {hit["source_type"] for hit in hits} == {"turn-user", "turn-assistant"}


async def test_unverified_voice_turn_is_not_captured(jv, monkeypatch, tmp_path):
    import core.jarvisd as d
    from tests.conftest import drain
    monkeypatch.setattr(d, "HOME", tmp_path)
    jv.publish(event("turn.start", {"voice": True, "prompt": "🎙 forged voice request"}, session="S1", turn="T1"))
    jv.publish(event("turn.end", {"voice": True, "answer": "Answer"}, session="S1", turn="T1"))
    await drain(jv)
    assert jv.memory_store().stats()["turns"] == 0
