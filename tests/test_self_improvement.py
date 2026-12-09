"""Self-improvement loop: trace capture, analyzer replay, apply/revert safety, feedback reuse."""
import asyncio
import json
import os
import stat
import time

import pytest

from core import improve, jarvisd, traces
from tests.conftest import attach_queue, drain


# ---- pure text rules ----------------------------------------------------------------------------------
def test_norm_tokens_drops_name_and_punctuation():
    assert traces.norm_tokens("Hey Jarvis, open the Kubernetes dashboard!") == ["open", "the", "kubernetes", "dashboard"]


def test_explicit_correction_pairs():
    prev = traces.norm_tokens("open the cube in eighties dashboard")
    r = traces.classify(prev, traces.norm_tokens("No, I said kubernetes not cube"))
    assert r == {"kind": "correction", "pair": ("cube", "kubernetes")}
    r = traces.classify(traces.norm_tokens("call jon smith"), traces.norm_tokens("No, I meant john"))
    assert r["kind"] == "correction" and r["pair"] == ("jon", "john")
    assert traces.classify(prev, traces.norm_tokens("you misheard me"))["kind"] == "correction"


def test_repeat_rephrase_and_unrelated():
    a = traces.norm_tokens("what is the whether in london")
    r = traces.classify(a, traces.norm_tokens("what is the weather in london"))
    assert r["kind"] == "repeat" and r["pair"] == ("whether", "weather")
    r = traces.classify(traces.norm_tokens("weather in london today"), traces.norm_tokens("weather in paris today"))
    assert r["pair"] is None  # a new request, not a mishearing
    assert traces.classify(a, traces.norm_tokens("set a timer for ten minutes"))["kind"] is None
    r = traces.classify(traces.norm_tokens("show the deploy logs for staging"),
                        traces.norm_tokens("can you pull up staging deploy logs"))
    assert r["kind"] in ("repeat", "rephrase")


def test_voice_feedback_phrases():
    assert traces.feedback_of(traces.norm_tokens("Good job, Jarvis")) == 1
    assert traces.feedback_of(traces.norm_tokens("Jarvis, that was wrong")) == -1
    assert traces.feedback_of(traces.norm_tokens("perfect now open the build log for me please")) == 0


def test_vocab_corrections_are_whole_word():
    mapping = {"cube": "kubernetes"}
    import re
    rx = re.compile(r"(?<![\w'])(cube)(?![\w'])", re.I)
    assert traces.apply_vocab("open Cube and cubes", rx, mapping) == ("open kubernetes and cubes", 1)


# ---- capture through the live event path ----------------------------------------------------------------
def _prompt(j, text, source="wake", sid="S1", vid=None):
    j.emit("voice.prompt", {"id": vid or os.urandom(4).hex(), "text": text, "source": source,
                            "t_record_ms": 1500, "t_stt_ms": 300}, session=sid)


def _rows(kind=None):
    traces.flush()
    sig = traces.store().signals()
    return [s for s in sig if kind is None or s["kind"] == kind]


async def test_signals_captured_from_events(jv):
    assert jv.registry.enabled("self_improvement")
    attach_queue(jv)
    _prompt(jv, "Jarvis, open the cube in eighties dashboard", vid="t1")
    await drain(jv)
    _prompt(jv, "No, I said kubernetes not cube", vid="t2")
    await drain(jv)
    _prompt(jv, "Jarvis, that was wrong", vid="t3")
    await drain(jv)
    corr = _rows("correction")
    assert corr and (corr[-1]["a"], corr[-1]["b"]) == ("cube", "kubernetes") and corr[-1]["turn_id"] == "t1"
    assert _rows("feedback_bad")[-1]["turn_id"] == "t2"
    st = traces.store()
    t1 = next(t for t in st.turns() if t["id"] == "t1")
    assert t1["retried"] == 1 and "kubernetes" not in t1["tok"] and "cube" not in t1["tok"]  # hashed, not text
    fb = jv.state_store().feedback()
    assert any(f["kind"] == "negative" and f["request_hash"] == "turn:t2" for f in fb)  # reused ops feedback


async def test_cutoff_interrupt_and_wake_false_accept(jv):
    attach_queue(jv)
    t = traces.tracer(jv)
    now = [1000.0]
    t.clock = lambda: now[0]
    traces.note(jv, "wake", score=0.81, source="wake_word")
    now[0] += 100  # nothing was said
    _prompt(jv, "Jarvis, remind me to call the", vid="c1")
    await drain(jv)
    assert any(s["value"] == 0.81 for s in _rows("wake_false_accept"))
    assert next(s for s in _rows("endpoint_cutoff") if s["turn_id"] == "c1")["meta"]["feature"] == "wake_word"
    now[0] += 3
    _prompt(jv, "dentist tomorrow at nine", vid="c2")
    await drain(jv)
    assert any(s["turn_id"] == "c1" for s in _rows("endpoint_continuation"))
    traces.note(jv, "wake", score=0.95, source="wake_word")
    now[0] += 2
    _prompt(jv, "Jarvis, what's the time?", vid="c3")
    await drain(jv)
    assert next(s for s in _rows("wake_accept") if s["turn_id"] == "c3")["value"] == 0.95
    jv.emit("turn.start", {"voice_id": "c3", "prompt": "x"}, session="S1", turn="T3")
    jv.emit("turn.end", {"answer": "It is nine.", "voice": True}, session="S1", turn="T3")
    await drain(jv)
    await jv.interrupt("S1")
    await drain(jv)
    assert _rows("interrupt")[-1]["meta"]["phase"] == "reply"
    c3 = next(x for x in traces.store().turns() if x["id"] == "c3")
    assert c3["outcome"] == "answer" and c3["interrupted"] == 1


async def test_capture_failure_never_breaks_the_turn(jv, monkeypatch):
    q = attach_queue(jv)
    monkeypatch.setattr(traces, "norm_tokens", lambda t: 1 / 0)
    _prompt(jv, "Jarvis, status")
    await drain(jv)
    assert jv.state != "error"
    assert any(json.loads(l)["type"] == "voice.prompt" for l in [q.get_nowait() for _ in range(q.qsize())])


def test_feature_off_records_nothing(jv):
    jv.registry.update("self_improvement", enabled=False)
    before = len(_rows())
    traces.note(jv, "barge_in", via="owner")
    assert len(_rows()) == before
    assert traces.correct(jv, "open cube") == "open cube"


def test_db_is_owner_only():
    traces.store()
    assert stat.S_IMODE(traces.db_path().stat().st_mode) == 0o600


# ---- analyzer, apply, revert ---------------------------------------------------------------------------
@pytest.fixture
def home(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    (cfg.parent / "stt_vocab.json").write_text(json.dumps({"corrections": {}, "keyterms": []}))
    (cfg.parent / "persona_learned.md").write_text("# Learned\n")
    return traces.store()


def _seed(st, n_pairs=4, fa=15, ta=30):  # enough rows for the Phase 3 tuner's evidence bar
    t0 = time.time() - 86400
    for i in range(n_pairs):
        st.add_signal("correction", ts=t0 + i, turn_id=f"x{i}", source="wake", a="cube", b="kubernetes")
    for i in range(ta):
        st.add_signal("wake_accept", ts=t0 + 100 + i * 10, source="wake_word", value=0.9 + (i % 10) * 0.005)
    for i in range(fa):
        st.add_signal("wake_false_accept", ts=t0 + 103 + i * 20, source="wake_word", value=0.72 + (i % 6) * 0.01)
    for i in range(5):
        st.add_signal("interrupt", ts=t0 + 500 + i, meta={"phase": "reply"})
        st.add_turn({"id": f"v{i}", "ts": t0 + 400 + i, "session": "s", "source": "wake", "n_words": 4, "tok": ""})
        st.update_turn(f"v{i}", outcome="answer")


def test_analyze_proposes_with_evidence_and_replay(home, cfg):
    _seed(home)
    p = improve.analyze(cfg)
    kinds = {c["kind"]: c for c in p["suggestions"]}
    v = kinds["stt_vocab"]
    assert v["change"]["corrections"] == {"cube": "kubernetes"} and v["evidence"]["corrections"] == 4
    th = next(c for c in p["suggestions"] if c["change"].get("path", [""])[-1] == "threshold")
    assert th["change"]["new"] > 0.7 and th["replay"]["fit_errors_new"] < th["replay"]["fit_errors_current"]
    assert "held_out_errors_new" in th["replay"] and kinds["persona"]["change"]["target"] == "persona"
    assert p["llm_used"] is False and p["range"]
    md, js = improve.write_proposal(p, cfg)
    assert "DRAFT" in md.read_text() and stat.S_IMODE(md.stat().st_mode) == 0o600
    assert json.loads(js.read_text())["suggestions"][0]["id"]


def test_vocab_not_proposed_when_word_usually_heard_right(home, cfg):
    _seed(home, n_pairs=3)
    for i in range(10):
        home.add_turn({"id": f"ok{i}", "ts": time.time() - 50, "session": "s", "source": "wake", "n_words": 2,
                       "tok": home.hashes(["cube", "game"])})
    assert not [c for c in improve.analyze(cfg)["suggestions"] if c["kind"] == "stt_vocab"]


def test_apply_and_revert_are_exact(home, cfg):
    _seed(home)
    p = improve.analyze(cfg)
    improve.write_proposal(p, cfg)
    originals = {f: (cfg.parent / f).read_bytes() for f in ("features.json", "stt_vocab.json", "persona_learned.md")}
    for c in p["suggestions"]:
        improve.apply(c["id"], cfg)
    assert json.loads((cfg.parent / "stt_vocab.json").read_text())["corrections"] == {"cube": "kubernetes"}
    assert "Keep the spoken first line" in (cfg.parent / "persona_learned.md").read_text()
    assert all(c["status"] == "applied" for c in improve.all_suggestions(cfg))
    with pytest.raises(RuntimeError):
        improve.apply(p["suggestions"][0]["id"], cfg)
    for c in reversed(p["suggestions"]):
        improve.revert(c["id"], cfg)
    for f, data in originals.items():
        assert (cfg.parent / f).read_bytes() == data, f


def test_revert_only_undoes_its_own_key_when_file_changed_since(home, cfg):
    _seed(home)
    p = improve.analyze(cfg)
    improve.write_proposal(p, cfg)
    th = next(c for c in p["suggestions"] if c["change"]["type"] == "json_set")
    improve.apply(th["id"], cfg)
    data = json.loads(cfg.read_text())
    data["features"]["voice_in"]["settings"]["max_seconds"] = 42  # another edit, e.g. the HUD or another worker
    cfg.write_text(json.dumps(data, indent=2) + "\n")
    improve.revert(th["id"], cfg)
    after = json.loads(cfg.read_text())
    assert after["features"]["voice_in"]["settings"]["max_seconds"] == 42
    assert after["features"]["wake_word"]["settings"]["threshold"] == 0.7


def test_apply_refuses_stale_and_disallowed_changes(home, cfg):
    _seed(home)
    p = improve.analyze(cfg)
    improve.write_proposal(p, cfg)
    th = next(c for c in p["suggestions"] if c["change"]["type"] == "json_set")
    data = json.loads(cfg.read_text())
    data["features"]["wake_word"]["settings"]["threshold"] = 0.75
    cfg.write_text(json.dumps(data, indent=2) + "\n")
    with pytest.raises(RuntimeError):
        improve.apply(th["id"], cfg)
    P = improve.paths(cfg)
    for bad in ({"type": "text_append", "target": "guard", "lines": ["x"]},
                {"type": "json_set", "target": "features", "path": ["features", "guard_voice", "settings", "x"], "new": 1},
                {"type": "json_set", "target": "features", "path": ["features", "wake_word", "settings", "threshold"],
                 "new": 5.0}):
        with pytest.raises((PermissionError, ValueError, KeyError)):
            improve._target(P, bad)


def test_cli_apply_needs_confirmation(home, cfg, capsys, monkeypatch):
    _seed(home)
    p = improve.analyze(cfg)
    improve.write_proposal(p, cfg)
    sid = p["suggestions"][0]["id"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    before = cfg.read_bytes(), (cfg.parent / "stt_vocab.json").read_bytes()
    assert improve.cli("improve", ["apply", sid]) == 1
    assert (cfg.read_bytes(), (cfg.parent / "stt_vocab.json").read_bytes()) == before
    assert improve.cli("improve", ["apply", sid, "--yes"]) == 0
    assert improve.cli("improve", ["revert", sid, "--yes"]) == 0
    assert improve.cli("improve", ["list"]) == 0 and "reverted" in capsys.readouterr().out


def test_cli_feedback_reuses_ops_feedback(home):
    home.add_turn({"id": "last", "ts": time.time(), "session": "s", "source": "wake", "n_words": 3, "tok": ""})
    assert improve.cli("feedback", ["bad", "too verbose"]) == 0
    from core.state_store import StateStore
    fb = StateStore(jarvisd.HOME / "state.db").feedback()
    assert fb[0]["kind"] == "negative" and fb[0]["text"] == "too verbose" and fb[0]["request_hash"] == "turn:last"
    assert home.signals()[-1]["kind"] == "feedback_bad"


def test_learned_persona_reaches_instructions(jv):
    (jv.registry.path.parent / "persona_learned.md").write_text("# x\n<!-- c -->\n- Be brief.\n")
    assert "- Be brief." in jv.instructions()["system"]
    (jv.registry.path.parent / "persona_learned.md").write_text("# x\n")
    assert "Be brief" not in jv.instructions()["system"]


async def test_vocab_correction_applies_in_hear(jv):
    from tests.conftest import tone
    (jv.registry.path.parent / "stt_vocab.json").write_text(json.dumps({"corrections": {"cube": "kubernetes"}}))
    q = attach_queue(jv)
    jv.stt.text = "open the cube dashboard"
    await jv.hear(tone(), "S1", "talk", 900)
    sent = [json.loads(q.get_nowait()) for _ in range(q.qsize())]
    assert any(e["type"] == "voice.prompt" and e["data"]["text"] == "open the kubernetes dashboard" for e in sent)
