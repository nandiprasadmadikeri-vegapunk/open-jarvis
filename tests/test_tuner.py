"""Phase 3: the Thompson-sampling threshold tuner and the GEPA-lite persona optimiser on synthetic traces
whose optimum is known by construction."""
import json
import random

import pytest

from core import improve, jarvisd, traces, tuner


def _sig(kind, ts, value, source, a="", b="", meta=None):
    return {"kind": kind, "ts": ts, "value": value, "source": source, "a": a, "b": b, "meta": meta or {},
            "turn_id": ""}


def _d(signals, cfg=None, turns=(), notes=()):
    return {"signals": signals, "turns": list(turns), "notes": list(notes), "config": cfg or {"features": {}}}


def _wake(n_ta=60, n_fa=30, seed=0):
    rng = random.Random(seed)
    rows = [_sig("wake_accept", 0, rng.uniform(0.80, 0.98), "wake_word") for _ in range(n_ta)]
    rows += [_sig("wake_false_accept", 0, rng.uniform(0.40, 0.70), "wake_word") for _ in range(n_fa)]
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["ts"] = 1e9 + i * 60
    return rows


def test_wake_threshold_finds_the_gap_between_false_and_true_accepts():
    cfg = {"features": {"wake_word": {"settings": {"threshold": 0.5}}}}
    rows = _wake()
    (c,) = improve.wake_candidates(_d(rows, cfg), 3)
    fit, _ = tuner.split(rows)  # fitted on the oldest 80% only
    fa_max = max(r["value"] for r in fit if r["kind"] == "wake_false_accept")
    ta_min = min(r["value"] for r in fit if r["kind"] == "wake_accept")
    assert fa_max < c["change"]["new"] <= ta_min  # the zero-cost band, by construction
    r = c["replay"]
    assert r["held_out_errors_new"] <= 1 and r["held_out_errors_current"] > 0 and r["posterior_win_share"] > 0.5


def test_wake_threshold_already_optimal_is_not_proposed():
    d = _d(_wake(), {"features": {"wake_word": {"settings": {"threshold": 0.76}}}})
    assert improve.wake_candidates(d, 3) == []
    assert d["insufficient"][0]["status"] == "no held-out gain"


def test_sparse_traces_report_insufficient_data():
    d = _d(_wake(n_ta=6, n_fa=4), {"features": {"wake_word": {"settings": {"threshold": 0.5}}}})
    assert improve.wake_candidates(d, 3) == []
    assert d["insufficient"] == [dict(d["insufficient"][0], tunable="wake_word.threshold",
                                      status="insufficient data")]


def test_speaker_margin_weighs_other_voices_double():
    rng = random.Random(2)
    rows = []
    for i in range(120):
        t = 1e9 + i * 60
        if i % 3 == 0:  # someone else (TV, guest): scores 0.0-0.40, never followed by an owner command
            rows.append(_sig("speaker", t, rng.uniform(0.0, 0.40), "", a="other", b="reject"))
        else:
            rows.append(_sig("speaker", t, rng.uniform(0.45, 0.9), "", a="owner", b="command"))
    cfg = {"features": {"always_listen": {"settings": {"margin": 0.3}}}}
    (c,) = improve.speaker_candidates(_d(rows, cfg), 3)
    other_max = max(r["value"] for r in rows if r["a"] == "other")
    assert other_max < c["change"]["new"] <= 0.45  # every other voice out, every owner in
    assert c["change"]["path"] == ["features", "always_listen", "settings", "margin"]


def _pauses(source="owner", n=200, cut_every=10, cut_s=1.2, seed=1):
    rng = random.Random(seed)
    rows = [_sig("endpoint_pause", 1e9 + i, rng.uniform(0.2, 0.6), source) for i in range(n)]
    for i in range(0, n, cut_every):
        rows[i] = _sig("endpoint_continuation", 1e9 + i, cut_s, source)
    return rows


def test_vad_floor_lands_just_above_the_long_pause_cluster():
    # 10% of pauses are 1.2 s and get cut at the 0.9 s floor; waiting 1.2 s costs 0.03 per pause, a cut costs 1
    cands = improve.endpoint_candidates(_d(_pauses()), 3)
    floor = next(c for c in cands if c["change"]["path"][-1] == "vad_floor_s")
    assert floor["change"]["new"] == pytest.approx(1.2)
    assert floor["replay"]["held_out_errors_new"] < floor["replay"]["held_out_errors_current"]


def test_learned_pause_multiplier_is_tuned_when_floor_is_low():
    # with a 0.6 s floor the learned wait (p90 x margin + 0.15) decides; the 1.2 s cluster needs a larger margin
    cfg = {"features": {"always_listen": {"settings": {"vad_floor_s": 0.6}}}}
    d = _d(_pauses(cut_every=12), cfg)
    cands = improve.endpoint_candidates(d, 3)
    m = [c for c in cands if c["change"]["path"] == ["endpointing", "margin"]]
    assert m and m[0]["change"]["new"] > 1.25
    p90 = tuner.learned_wait([0.2 + 0.4 * k / 100 for k in range(100)], 90, m[0]["change"]["new"], 0.6)
    assert p90 >= 1.2 - 0.06  # the tuned wait now covers (nearly) the long pauses


def test_pause_tuning_insufficient_on_sparse_traces():
    d = _d(_pauses(n=20))
    assert improve.endpoint_candidates(d, 3) == []
    assert {r["status"] for r in d["insufficient"]} == {"insufficient data"}


def test_thompson_is_deterministic_and_ties_go_to_current():
    import numpy as np
    m = np.zeros((20, 3))
    assert tuner.thompson(m, [0.5, 0.6, 0.7], 0.6) == (0.6, 1.0)


# ---- persona ----------------------------------------------------------------------------------------------
def _notes(texts):
    return [{"text": t, "created_at": 1e9 + i * 100, "kind": "negative"} for i, t in enumerate(texts)]


def test_persona_pareto_and_best_draft():
    notes = _notes(["too verbose"] * 6 + ["that was wrong"] * 3 + ["robotic"])
    d = _d([], notes=notes)
    (c,) = [c for c in improve.persona_candidates(d, 3, "") if c["kind"] == "persona"]
    lines = c["change"]["lines"]
    assert any("short sentence" in ln for ln in lines) and c["change"]["target"] == "persona"
    front = c["replay"]["pareto"]
    assert all(not (o["fix_rate"] >= p["fix_rate"] and o["length"] < p["length"]) for p in front for o in front)
    assert c["replay"]["llm_rewrite"] is False and d["llm_used"] is False


def test_persona_interrupts_and_rephrases_map_to_themes():
    sig = [_sig("barge_in", 1e9 + i, None, "") for i in range(5)]
    turns = [{"ts": 1e9 + 50 + i, "retried": 1, "feedback": 0, "interrupted": 0} for i in range(4)]
    res = tuner.optimise_persona(_d(sig, turns=turns), sig, "", 3)
    assert res["status"] == "propose" and set(res["best"]["themes"]) == {"brevity", "clarity"}


def test_persona_insufficient_and_existing_lines_skipped():
    assert tuner.optimise_persona(_d([], notes=_notes(["too long"])), [], "", 3)["status"] == "insufficient data"
    full = tuner.PERSONA["brevity"][1]
    res = tuner.optimise_persona(_d([], notes=_notes(["too long"] * 5)), [], full, 3)
    assert res["status"] == "no new line"


def test_llm_rewrite_only_behind_flag(monkeypatch):
    called = []
    monkeypatch.setattr(tuner, "llm_rewrite", lambda lines: called.append(lines) or ["- Be brief."])
    d = _d([], notes=_notes(["too verbose"] * 5))
    improve.persona_candidates(d, 3, "")
    assert not called
    d["config"] = {"features": {"self_improvement": {"settings": {"persona_llm_rewrite": True}}}}
    (c,) = improve.persona_candidates(d, 3, "")
    assert called and c["change"]["lines"] == ["- Be brief."] and d["llm_used"] is True


# ---- through the proposal / apply / revert flow --------------------------------------------------------
@pytest.fixture
def home(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    (cfg.parent / "stt_vocab.json").write_text(json.dumps({"corrections": {}, "keyterms": []}))
    (cfg.parent / "persona_learned.md").write_text("# Learned\n")
    return traces.store()


def test_empty_traces_say_insufficient_data(home, cfg):
    p = improve.analyze(cfg)
    assert p["suggestions"] == [] and any(r["status"] == "insufficient data" for r in p["insufficient"])
    assert "insufficient data" in improve.render(p)


def test_endpointing_change_applies_and_reverts_exactly(home, cfg):
    data = json.loads(cfg.read_text())
    data.setdefault("features", {}).setdefault("always_listen", {}).setdefault("settings", {})["vad_floor_s"] = 0.6
    cfg.write_text(json.dumps(data, indent=2) + "\n")
    for r in _pauses(cut_every=12):
        home.add_signal(r["kind"], ts=r["ts"] + 1.7e9 - 1e9, source="owner", value=r["value"])
    original = cfg.read_bytes()
    p = improve.analyze(cfg, since_days=365 * 30)
    improve.write_proposal(p, cfg)
    m = next(c for c in p["suggestions"] if c["change"]["path"] == ["endpointing", "margin"])
    improve.apply(m["id"], cfg)
    assert json.loads(cfg.read_text())["endpointing"]["margin"] == m["change"]["new"]
    improve.revert(m["id"], cfg)
    assert cfg.read_bytes() == original
    P = improve.paths(cfg)
    for bad in ({"type": "json_set", "target": "features", "path": ["endpointing", "engine"], "new": 1},
                {"type": "json_set", "target": "features", "path": ["endpointing", "margin"], "new": 9.0}):
        with pytest.raises((PermissionError, ValueError)):
            improve._target(P, bad)
