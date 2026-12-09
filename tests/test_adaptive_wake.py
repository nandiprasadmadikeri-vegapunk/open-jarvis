"""Adaptive wake threshold on synthetic score streams (features/adaptive_wake.py)."""
import numpy as np

from features import adaptive_wake as aw

BASE = 0.7


def stream(rng, n, level, bg_mean, bg_sd):
    """n background frames: mic RMS around `level`, scores ~ |N(bg_mean, bg_sd)| capped below a wake."""
    for _ in range(n):
        yield float(np.clip(rng.normal(bg_mean, bg_sd), 0, 0.09)), float(abs(rng.normal(level, level * 0.2)))


def run(at, events, rng, level, bg=(0.01, 0.01), gap=60):
    """Feed background with `events` (wake-candidate scores) spaced `gap` frames apart; return
    (base accepts, adaptive accepts) per event."""
    for s, lv in stream(rng, 200, level, *bg):
        at.observe(s, lv)
    out = []
    for e in events:
        d = at.observe(e, level * 3)
        out.append((d.base_accept, d.adaptive_accept))
        for s, lv in stream(rng, gap, level, *bg):
            at.observe(s, lv)
    return out


def test_noise_rejects_more_false_accepts():
    rng = np.random.default_rng(1)
    at = aw.AdaptiveThreshold(BASE)
    spikes = list(rng.uniform(0.71, 0.82, 40))  # noise-driven false triggers just above the fixed bar
    res = run(at, spikes, rng, level=0.06, bg=(0.04, 0.03))
    base_fa = sum(b for b, _ in res)
    ada_fa = sum(a for _, a in res)
    assert base_fa == 40 and ada_fa < base_fa // 4
    assert at.effective() > BASE


def test_noise_keeps_real_wakes():
    rng = np.random.default_rng(2)
    at = aw.AdaptiveThreshold(BASE)
    res = run(at, list(rng.uniform(0.9, 0.99, 20)), rng, level=0.06, bg=(0.02, 0.02))
    assert all(a for _, a in res)


def test_quiet_never_misses_what_base_accepts():
    rng = np.random.default_rng(3)
    at = aw.AdaptiveThreshold(BASE)
    wakes = list(rng.uniform(BASE, 0.99, 50))
    res = run(at, wakes, rng, level=0.002, bg=(0.005, 0.005))
    assert all(b and a for b, a in res)
    assert at.effective() == BASE


def test_bounds_hold():
    at = aw.AdaptiveThreshold(BASE, max_up=0.15, max_down=0.1)
    for _ in range(300):
        at.observe(0.0, 0.5)  # deafening room
    assert at.effective() <= BASE + 0.15 + 1e-9
    assert at.effective(speaker=0.1) <= BASE + 0.15 + 1e-9
    quiet = aw.AdaptiveThreshold(BASE)
    assert quiet.effective(speaker=0.99) >= BASE - 0.1 - 1e-9
    assert aw.AdaptiveThreshold(0.06).bounds[0] == aw.HARD_MIN


def test_speaker_score_moves_threshold():
    at = aw.AdaptiveThreshold(BASE)
    assert at.effective(speaker=0.8) < BASE < at.effective(speaker=0.2)
    assert at.effective(speaker=0.45) == BASE  # in between: no change


def test_mode_and_shadow_log():
    assert aw.mode_of({}) == "shadow" and aw.mode_of({"adaptive": "ON"}) == "on"
    assert aw.mode_of({"adaptive": "bogus"}) == "shadow"
    log, at = aw.ShadowLog(gap_frames=3), aw.AdaptiveThreshold(BASE)
    out = [log.push(at.observe(s, 0.01)) for s in (0.75, 0.9, 0.8, 0.0, 0.0, 0.0, 0.0)]
    got = [d for d in out if d]
    assert len(got) == 1 and got[0].score == 0.9


def test_report_scores_shadow_against_outcomes():
    sig = []
    for i in range(12):
        fa = i % 2 == 0
        sig.append({"kind": "wake_adaptive", "ts": i * 100.0, "source": "wake_word", "value": 0.75,
                    "meta": {"base_accept": True, "adaptive_accept": not fa}})
        sig.append({"kind": "wake_false_accept" if fa else "wake_accept", "ts": i * 100.0 + 0.5,
                    "source": "wake_word", "value": 0.75, "meta": {}})
    r = aw.report(sig)
    assert r["n"] == 12 and r["fa_avoided"] == 6 and r["ta_lost"] == 0
    assert r["adaptive"] < r["base"] and r["verdict"] == "adaptive better"


def test_trace_kind_registered():
    from core import traces
    assert "wake_adaptive" in traces.KINDS
