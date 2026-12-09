"""Router learning (core/router_learn.py) on synthetic ledger + trace data. Cheap features only (no model download)."""
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from core import model_router as MR
from core import router_learn as RL
from core import traces, usage

NOW = 1_000_000.0
OLD = NOW - 3600  # settled


@pytest.fixture
def dbs(tmp_path):
    return {"usage_db": tmp_path / "usage.db", "traces_db": tmp_path / "traces.db", "learn_db": tmp_path / "learn.db"}


@pytest.fixture
def clf():
    return MR.Classifier(None).fit(*MR.load_seed())


def add_turn(dbs, clf, turn, text, *, ran="claude-opus-5-5", mode="shadow", trace=None, ts=OLD, cost=0.10,
             outcome="answer"):
    d = MR.route(text, clf=clf, keep_x=True)
    usage.write_route({"ts": ts, "turn": turn, "voice": 1, "mode": mode, "label": d["label"],
                       "raw_label": d["raw_label"], "model": d["model"], "floor": int(d["floor"]),
                       "confidence": d["confidence"]}, dbs["usage_db"])
    usage.write_query({"ts": ts, "turn": turn, "voice": 1, "outcome": outcome, "claude_model": ran,
                       "claude_input_tokens": 2000, "claude_output_tokens": 500, "claude_cost_usd": cost}, [],
                      dbs["usage_db"])
    RL.record(turn, d["x"], voice_id="v" + turn, floor=d["floor"], ts=ts, path=dbs["learn_db"])
    st = traces.TraceStore(dbs["traces_db"])
    st.add_turn({"id": "v" + turn, "ts": ts, "session": "s", "source": "wake", "n_words": 3})
    if trace:
        st.update_turn("v" + turn, **trace)
    return d


# ---- the labelling rule --------------------------------------------------------------------------------------
def test_cheap_success_labels_cheap():
    r = RL.label_turn("hard", 0, {"feedback": 0}, "answer")
    assert r["label"] == "simple" and r["weight"] == RL.W_CHEAP_OK


def test_success_at_or_above_prediction_is_weak_confirmation():
    r = RL.label_turn("simple", 2, {}, "answer")
    assert r["label"] == "simple" and r["weight"] == RL.W_CONFIRM


@pytest.mark.parametrize("trace,outcome", [({"retried": 1}, "answer"), ({"interrupted": 1}, "answer"),
                                           ({}, "aborted")])
def test_failure_on_cheap_pushes_up(trace, outcome):
    r = RL.label_turn("simple", 0, trace, outcome)
    assert r["label"] == "normal" and r["weight"] == RL.W_FAIL * 1.5


def test_explicit_bad_feedback_pushes_hardest():
    bad = RL.label_turn("normal", 1, {"feedback": -1})
    fail = RL.label_turn("normal", 1, {"retried": 1})
    assert bad["label"] == "hard" and bad["weight"] > fail["weight"]


def test_unknown_model_learns_nothing():
    assert RL.label_turn("simple", None, {}) is None
    assert RL.model_rank("claude-haiku-5-5") == 0 and RL.model_rank("claude-fable-5-2") == 2


# ---- join ----------------------------------------------------------------------------------------------------
def test_collect_joins_ledger_traces_and_vectors(dbs, clf):
    add_turn(dbs, clf, "a", "what's the time", ran="claude-haiku-5-5")
    add_turn(dbs, clf, "b", "what's the weather", ran="claude-haiku-5-5", trace={"feedback": -1})
    add_turn(dbs, clf, "c", "what's on my calendar", ts=NOW - 5)  # not settled yet
    rows = {r["turn"]: r for r in RL.collect(now=NOW, **dbs)}
    assert set(rows) == {"a", "b"}
    assert rows["a"]["label"] == "simple" and rows["a"]["has_trace"] and rows["a"]["has_vector"]
    assert rows["b"]["label"] in ("normal", "hard") and "feedback_bad" in rows["b"]["reason"]


def test_enforce_mode_uses_routed_model(dbs, clf):
    add_turn(dbs, clf, "e", "what's the time", ran="claude-opus-5-5", mode="enforce", trace={"retried": 1})
    (r,) = RL.collect(now=NOW, **dbs)
    assert r["ran_model"] == r["routed_model"]


# ---- retrain -------------------------------------------------------------------------------------------------
def test_seed_weight_decays_to_floor():
    assert RL.seed_weight(0) == RL.SEED_W
    assert RL.seed_weight(40) == pytest.approx(0.5)
    assert RL.seed_weight(10_000) == RL.SEED_MIN_W


def test_retrain_learns_from_failures(dbs, clf, tmp_path):
    q = "summarise my unread messages"
    before = clf.proba(q)["simple"]
    for i in range(30):  # haiku kept failing on this kind of request
        add_turn(dbs, clf, f"f{i}", q, ran="claude-haiku-5-5", trace={"feedback": -1})
    res = RL.retrain(clf=clf, save_to=tmp_path / "m.npz", now=NOW, **dbs)
    assert res["n_real"] == 30 and res["seed_weight"] < 1
    learned = MR.Classifier(None).load(tmp_path / "m.npz")
    assert learned.proba(q)["simple"] < before
    assert RL.last_retrain(dbs["learn_db"])["n_real"] == 30
    MR.reset_shared(None)


def test_retrain_skips_vectors_of_other_width(dbs, clf, tmp_path):
    add_turn(dbs, clf, "a", "what's the time", ran="claude-haiku-5-5")
    RL.record("a", np.zeros(20, dtype=np.float32), path=dbs["learn_db"])  # e.g. stored with embeddings on
    res = RL.retrain(clf=clf, save_to=tmp_path / "m.npz", now=NOW, **dbs)
    assert res["n_real"] == 0 and res["skipped"] == 1
    MR.reset_shared(None)


def test_due_respects_cooldown_and_min_new(dbs, clf, tmp_path):
    assert not RL.due(NOW, 2, dbs["learn_db"])
    assert RL.due(NOW, RL.MIN_NEW, dbs["learn_db"])
    RL.retrain(clf=clf, learned=[], save_to=tmp_path / "m.npz", learn_db=dbs["learn_db"], now=NOW)
    assert not RL.due(NOW + 60, 100, dbs["learn_db"])
    assert RL.due(NOW + RL.COOLDOWN_S + 1, 100, dbs["learn_db"])
    MR.reset_shared(None)


# ---- the safety floor cannot be learned away -----------------------------------------------------------------
FLOOR_TEXTS = ["fix the typo in the readme", "commit that", "push to main", "deploy it", "delete the old logs",
               "git rebase onto main", "drop the staging table", "restart the daemon"]


def test_floor_survives_adversarial_learning(dbs, clf, tmp_path):
    # Poison: every floor-type request "succeeded on Haiku", heavily, so the classifier learns simple for them.
    for i, t in enumerate(FLOOR_TEXTS * 6):
        add_turn(dbs, clf, f"p{i}", t, ran="claude-haiku-5-5", trace={"feedback": 1})
    rows = RL.collect(now=NOW, **dbs)
    assert all(r["label"] == "simple" for r in rows)  # the learned labels really are cheap
    RL.retrain(clf=clf, learned=rows, save_to=tmp_path / "m.npz", learn_db=dbs["learn_db"], now=NOW)
    learned = MR.Classifier(None).load(tmp_path / "m.npz")
    raw = [learned.predict(t) for t in FLOOR_TEXTS]
    assert raw.count("simple") >= len(FLOOR_TEXTS) // 2  # the poison took hold in the classifier itself
    for t in FLOOR_TEXTS:
        d = MR.route(t, clf=learned)
        assert d["floor"] and d["label"] != "simple" and "haiku" not in d["model"], t
    MR.reset_shared(None)


def test_shared_loads_learned_model_and_floor_still_holds(tmp_path, monkeypatch, clf):
    always_simple = MR.Classifier(None).fit(["a", "bb b", "ccc c c"], ["simple"] * 3)
    p = tmp_path / "router_model.npz"
    always_simple.save(p)
    monkeypatch.setattr(MR, "learned_path", lambda: p)
    monkeypatch.setattr(MR, "default_embed", lambda: None)
    MR.reset_shared(None)
    try:
        assert MR.shared().W.shape == always_simple.W.shape
        d = MR.route("deploy it")
        assert d["raw_label"] == "simple" and d["label"] == "normal" and d["model"] == "claude-sonnet-5-5"
    finally:
        MR.reset_shared(None)


# ---- never enables enforce -----------------------------------------------------------------------------------
def test_retrain_and_report_never_touch_features_config(dbs, clf, tmp_path):
    cfg = Path(__file__).resolve().parent.parent / "config" / "features.json"
    before = cfg.read_bytes()
    add_turn(dbs, clf, "a", "what's the time", ran="claude-haiku-5-5")
    RL.retrain(clf=clf, save_to=tmp_path / "m.npz", now=NOW, **dbs)
    RL.report(now=NOW, pricing={}, **dbs)
    assert cfg.read_bytes() == before
    mr = json.loads(before)["features"]["model_router"]
    assert mr["enabled"] is False and mr["settings"]["mode"] == "shadow"
    MR.reset_shared(None)


def test_idle_retrain_keeps_mode(monkeypatch, tmp_path):
    from features import model_router as F
    calls = []
    monkeypatch.setattr(RL, "collect", lambda: [{"label": "simple", "x": np.zeros(8)}] * 10)
    monkeypatch.setattr(RL, "due", lambda *a, **k: True)
    monkeypatch.setattr(RL, "retrain", lambda **k: calls.append(k) or {"n_real": 10})

    class J:
        import logging
        log = logging.getLogger("t")

    j = J()
    s = {"mode": "shadow", "retrain_idle_s": 0}

    async def nosleep(_):
        return None

    assert asyncio.run(F.idle_retrain(j, s, sleep=nosleep)) == {"n_real": 10}
    assert calls and calls[0]["reason"] == "idle" and s["mode"] == "shadow"


# ---- report --------------------------------------------------------------------------------------------------
def test_report_agreement_saving_and_labels(dbs, clf):
    pricing = usage.load_pricing()
    add_turn(dbs, clf, "a", "what's the time", ran="claude-opus-5-5", cost=0.10)  # router says haiku, opus ran
    add_turn(dbs, clf, "b", "what's the date", ran="claude-haiku-5-5", trace={"retried": 1})
    rep = RL.report(now=NOW, pricing=pricing, **dbs)
    assert rep["routed_turns"] == 2 and rep["labelled"] == 2
    assert rep["shadow_agreement"] == 0.5 and rep["router_too_cheap"] == 1
    assert 0 < rep["est_saved_usd"] < 0.10 and rep["priced_turns"] == 2
    assert sum(rep["labels"].values()) == 2
    text = RL.render(rep)
    assert "Shadow agreement: 50%" in text and "Estimated saving" in text


def test_report_empty(dbs):
    rep = RL.report(now=NOW, pricing={}, **dbs)
    assert rep["routed_turns"] == 0 and rep["shadow_agreement"] is None
    assert "never" in RL.render(rep)


def test_feature_records_vector_without_text(monkeypatch, tmp_path, clf):
    import logging
    import sqlite3
    from features import model_router as F
    monkeypatch.setattr(MR, "_shared", clf)
    monkeypatch.setattr(usage, "db_path", lambda: tmp_path / "usage.db")
    monkeypatch.setattr(RL, "learn_path", lambda: tmp_path / "learn.db")

    class Reg:
        features = {"model_router": None}
        enabled = staticmethod(lambda fid: True)
        settings = staticmethod(lambda fid: {"mode": "shadow"})

    class J:
        registry, log = Reg(), logging.getLogger("t")

    asyncio.run(F.on_turn_start(J(), {"turn": "t1", "session": "s",
                                      "data": {"voice": True, "voice_id": "v1", "prompt": "what's the secret word"}}))
    raw = (tmp_path / "learn.db").read_bytes()
    assert b"secret" not in raw
    row = sqlite3.connect(tmp_path / "learn.db").execute("SELECT turn, voice_id, dim FROM examples").fetchone()
    assert row == ("t1", "v1", MR.N_CHEAP)
