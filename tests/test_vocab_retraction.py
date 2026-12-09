"""Automatic retraction of bad STT corrections: Beta reliability, suspension, vocab_remove proposal."""
import json
import time

import pytest

from core import improve, jarvisd, stt_vocab, traces


def _applied(ts, key):
    return {"kind": "vocab_applied", "ts": ts, "a": "", "b": "", "meta": {"keys": [key]}}


def _false(ts, key):
    return {"kind": "vocab_false_rewrite", "ts": ts, "a": "x", "b": "y", "meta": {"key": key}}


@pytest.fixture(autouse=True)
def _reset():
    stt_vocab._PENDING_FALSE.clear()
    stt_vocab._SUSPEND_CACHE.update(at=0.0, keys=frozenset())
    yield
    stt_vocab._PENDING_FALSE.clear()
    stt_vocab._SUSPEND_CACHE.update(at=0.0, keys=frozenset())


def test_reversed_correction_is_suspended_good_one_survives():
    now = time.time()
    m = {"cube": "kubernetes", "jarvis": "Jarvis"}
    sig = [_applied(now - i, "cube") for i in range(4)] + [_false(now - i, "cube") for i in range(3)]
    sig += [_applied(now - i, "jarvis") for i in range(10)]
    rel = stt_vocab.reliability(sig, m, now)
    assert rel["cube"]["suspended"] and rel["cube"]["mean"] < 0.5 and rel["cube"]["false"] == 3
    assert not rel["jarvis"]["suspended"] and rel["jarvis"]["mean"] > 0.9
    assert stt_vocab.suspended(sig, m, now) == {"cube"}


def test_needs_three_false_rewrites_and_old_ones_fade():
    now = time.time()
    m = {"cube": "kubernetes"}
    assert not stt_vocab.suspended([_false(now, "cube")] * 2, m, now)  # mean low, evidence too thin
    old = [_false(now - 90 * 86400, "cube")] * 3 + [_applied(now - i, "cube") for i in range(5)]
    assert not stt_vocab.suspended(old, m, now)  # 90-day-old reversals are outweighed by recent good uses


def test_old_rows_without_key_attributed_by_target():
    now = time.time()
    sig = [{"kind": "vocab_false_rewrite", "ts": now, "a": "open kubernetes", "b": "cube", "meta": {}}] * 3
    assert stt_vocab.suspended(sig, {"cube": "kubernetes"}, now) == {"cube"}


def test_live_false_rewrites_suspend_immediately():
    m = {"cube": "kubernetes"}
    for _ in range(3):
        out, n, _f = stt_vocab.apply_fuzzy("show the cube", stt_vocab.active_mapping(m, lambda: []))
        assert n == 1 and stt_vocab.LAST_KEYS == ["cube"]
        r = stt_vocab.false_rewrite(out, "cube")
        assert r and r["key"] == "cube"
        stt_vocab.note_false(r, time.time())
    assert stt_vocab.active_mapping(m, lambda: []) == {}  # no DB round trip needed
    assert stt_vocab.apply_fuzzy("show the cube", stt_vocab.active_mapping(m, lambda: []))[0] == "show the cube"


def test_correct_skips_suspended_and_logs_keys(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    (cfg.parent / "stt_vocab.json").write_text(json.dumps(
        {"corrections": {"cube": "kubernetes", "jarvice": "Jarvis"}, "keyterms": []}))
    st = traces.store()
    now = time.time()
    for i in range(3):
        st.add_signal("vocab_false_rewrite", ts=now - 10 - i, a="kubernetes", b="cube", meta={"key": "cube"})

    class J:
        class registry:
            path = str(cfg)

            @staticmethod
            def enabled(fid):
                return True
    assert traces.correct(J, "show the cube pods") == "show the cube pods"
    assert traces.correct(J, "hey jarvice") == "hey Jarvis"


def test_proposal_lists_applies_and_reverts(tmp_path, monkeypatch, cfg, capsys):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    vp = cfg.parent / "stt_vocab.json"
    start = {"corrections": {"cube": "kubernetes", "jarvice": "Jarvis"}, "keyterms": ["kubernetes"]}
    vp.write_text(json.dumps(start, indent=2) + "\n")
    (cfg.parent / "persona_learned.md").write_text("# Learned\n")
    st = traces.store()
    now = time.time() - 60
    for i in range(3):
        st.add_signal("vocab_applied", ts=now + i, value=1, meta={"keys": ["cube"]})
        st.add_signal("vocab_false_rewrite", ts=now + i, a="kubernetes", b="cube", meta={"key": "cube"})
    for i in range(5):
        st.add_signal("vocab_applied", ts=now + i, value=1, meta={"keys": ["jarvice"]})
    before = vp.read_bytes()
    p = improve.analyze(cfg)
    rs = [c for c in p["suggestions"] if c["kind"] == "stt_vocab_retract"]
    assert len(rs) == 1 and rs[0]["change"] == {"type": "vocab_remove", "target": "vocab",
                                                "corrections": {"cube": "kubernetes"}, "keyterms": []}
    assert rs[0]["evidence"]["false_rewrites"] == 3
    improve.write_proposal(p, cfg)
    assert "cube -> kubernetes" in improve.suspended_text(config=cfg)
    assert "jarvice" not in improve.suspended_text(config=cfg)
    improve.apply(rs[0]["id"], cfg)
    after = json.loads(vp.read_text())
    assert after["corrections"] == {"jarvice": "Jarvis"} and after["keyterms"] == ["kubernetes"]
    with pytest.raises(RuntimeError):
        improve.apply(rs[0]["id"], cfg)
    improve.revert(rs[0]["id"], cfg)
    assert vp.read_bytes() == before


def test_revert_after_other_edit_restores_only_this_one(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    vp = cfg.parent / "stt_vocab.json"
    vp.write_text(json.dumps({"corrections": {"cube": "kubernetes"}, "keyterms": []}))
    (cfg.parent / "persona_learned.md").write_text("# Learned\n")
    st = traces.store()
    for i in range(3):
        st.add_signal("vocab_false_rewrite", ts=time.time() - i, a="kubernetes", b="cube", meta={"key": "cube"})
    p = improve.analyze(cfg)
    improve.write_proposal(p, cfg)
    sid = next(c["id"] for c in p["suggestions"] if c["kind"] == "stt_vocab_retract")
    improve.apply(sid, cfg)
    v = json.loads(vp.read_text())
    v["corrections"]["pot"] = "postgres"
    vp.write_text(json.dumps(v))
    rec = improve.revert(sid, cfg)
    assert rec["how"] == "undid only this change"
    assert json.loads(vp.read_text())["corrections"] == {"pot": "postgres", "cube": "kubernetes"}


def test_remove_type_is_allowlisted_only_for_vocab(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    with pytest.raises(PermissionError):
        improve._target(improve.paths(cfg), {"type": "vocab_remove", "target": "features"})
