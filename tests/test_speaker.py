"""Speaker verification front end, profile file and (with the real models) owner vs other voices."""
import stat
import wave
from pathlib import Path

import numpy as np
import pytest

from core import speaker

FX = Path(__file__).parent / "fixtures"
REAL = Path.home() / ".jarvis"  # tests run with a temporary JARVIS_HOME
REAL_MODEL = REAL / "models" / "voxceleb_resnet34.onnx"
REAL_VOICE = REAL / "voice"


def _noise(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * 16000)) * 3000).astype(np.int16)


def test_fbank_is_80_bins_at_10ms_with_the_mean_removed():
    f = speaker.fbank(_noise(2.0))
    assert f.shape == (198, 80)  # (32000 - 400) // 160 + 1 frames, snip_edges
    assert np.allclose(f.mean(axis=0), 0, atol=1e-3)


def test_float_audio_is_scaled_to_int16_range_before_fbank():
    clip = _noise(1.0)
    as_float = clip.astype(np.float32) / 32768.0
    assert np.allclose(speaker.fbank(clip), speaker.fbank(as_float), atol=1e-3)
    assert np.allclose(speaker.fbank(clip), speaker.fbank(clip.tobytes()), atol=1e-5)


def test_score_is_cosine():
    a = np.array([1.0, 0.0, 0.0])
    assert speaker.score(a, a * 5) == pytest.approx(1.0)
    assert speaker.score(a, np.array([0.0, 2.0, 0.0])) == pytest.approx(0.0)


def test_threshold_from_the_users_own_spread_is_clamped():
    assert speaker.pick_threshold([0.8] * 20) == pytest.approx(0.75)
    assert speaker.pick_threshold([0.2] * 20) == pytest.approx(0.30)
    own = list(np.linspace(0.6, 0.9, 41))
    assert speaker.pick_threshold(own) == pytest.approx(np.percentile(own, 5) - 0.05)


def test_windows_cover_a_clip():
    assert len(speaker.windows(np.zeros(10 * 16000, np.int16))) == 7  # 2.5 s windows every 1.25 s
    assert len(speaker.windows(np.zeros(2 * 16000, np.int16))) == 1
    assert speaker.windows(np.zeros(16000, np.int16)) == []


def test_profile_is_private_and_round_trips(tmp_path):
    path = tmp_path / "voice" / "speaker.npz"
    embs = [np.ones(256, np.float32), np.ones(256, np.float32) * 3]
    prof = speaker.save_profile(embs, 0.61, path)
    assert np.linalg.norm(prof) == pytest.approx(1.0)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    loaded, thr = speaker.load_profile(path)
    assert np.allclose(loaded, prof) and thr == pytest.approx(0.61)
    assert speaker.load_profile(tmp_path / "none.npz") is None


def test_too_short_is_never_the_owner():
    class E:
        def embed(self, pcm):
            raise ValueError("too short to embed")
    assert speaker.Verifier(E(), np.ones(256), 0.5).score(b"\0\0" * 100) == -1.0


def _wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


@pytest.mark.skipif(not (REAL_MODEL.is_file() and (REAL_VOICE / "other_speech.wav").is_file()
                         and any(REAL_VOICE.glob("hey_jarvis_*.wav"))), reason="models or the user's takes absent")
def test_the_users_own_takes_score_above_another_voice():
    emb = speaker.Embedder(REAL_MODEL)
    other = _wav(REAL_VOICE / "other_speech.wav")
    prof = speaker.l2(np.mean([speaker.l2(emb.embed(w)) for w in speaker.windows(other)], axis=0))
    near_miss = speaker.score(emb.embed(np.frombuffer((FX / "near_miss.pcm").read_bytes(), "<i2")), prof)
    own = [speaker.score(emb.embed(_wav(p)), prof) for p in sorted(REAL_VOICE.glob("hey_jarvis_*.wav"))]
    assert min(own) > near_miss, f"own {min(own):.3f}..{max(own):.3f} vs near miss {near_miss:.3f}"
    assert emb.embed(other[:32000]).shape == (256,)


# ---- Phase 1b: multi-centroid profile, voice-check, threshold suggestion ----

def _unit(d, i):
    v = np.zeros(d, np.float32)
    v[i] = 1.0
    return v


def test_owner_matches_the_best_centroid():
    # three speaking styles along different axes: the mean sits between them, each style matches its centroid
    rng = np.random.default_rng(1)
    embs = [_unit(16, j) + rng.normal(0, 0.05, 16).astype(np.float32) for j in range(3) for _ in range(8)]
    cents = speaker.kmeans(embs, k=3)
    assert cents.shape == (3, 16) and np.allclose(np.linalg.norm(cents, axis=1), 1, atol=1e-5)
    mean = speaker.l2(np.mean([speaker.l2(e) for e in embs], axis=0))
    stack = np.vstack([mean[None], cents])
    loud = _unit(16, 2)
    assert speaker.score(loud, stack) == pytest.approx(max(speaker.score(loud, c) for c in cents))
    assert speaker.score(loud, stack) > 0.99 > 0.6 > speaker.score(loud, mean)
    assert speaker.Verifier(type("E", (), {"embed": lambda s, p: loud})(), stack, 0.5).score(b"") > 0.99


def test_kmeans_uses_fewer_centroids_for_few_points():
    assert speaker.kmeans([_unit(8, 0)] * 5, k=3).shape == (1, 8)


def test_older_profile_files_still_load_and_new_ones_keep_the_mean(tmp_path):
    old = tmp_path / "old.npz"
    np.savez(old, profile=speaker.l2(np.ones(256, np.float32)), threshold=np.float32(0.45), n=46)
    p, thr = speaker.load_profile(old)
    assert p.shape == (256,) and thr == pytest.approx(0.45)
    assert "legacy_mean" in speaker.load_extra(old)
    new = tmp_path / "new.npz"
    embs = [_unit(256, j % 3) for j in range(12)]
    mean = speaker.save_profile(embs, 0.4, new, centroids=speaker.kmeans(embs), keep_embs=True, own_p5=0.5)
    with np.load(new) as z:  # an older reader's keys are unchanged
        assert np.allclose(z["profile"], mean) and float(z["threshold"]) == pytest.approx(0.4)
    p, _ = speaker.load_profile(new)
    assert p.shape == (4, 256) and np.allclose(p[0], mean)
    extra = speaker.load_extra(new)
    assert extra["embs"].shape == (12, 256) and float(extra["own_p5"]) == pytest.approx(0.5)


def test_threshold_suggestion_is_the_midpoint():
    imp = list(np.linspace(0.0, 0.2, 101))  # 95th percentile 0.19
    assert speaker.suggest_threshold(imp, 0.39) == pytest.approx((0.19 + 0.39) / 2)
    from core import cli
    lines = cli.voice_report(imp, 0.33, 0.39)
    assert any("suggested bar: 0.290" in x for x in lines) and any("jarvis set-margin 0.290" in x for x in lines)
    assert any("above your bar (0.330): 0%" in x for x in lines)


def test_voice_check_never_writes_audio(tmp_path, monkeypatch):
    import asyncio
    import os
    import wave as wave_mod
    from core import cli

    def boom(*a, **k):
        raise AssertionError("voice-check tried to write")
    for mod, name in ((wave_mod, "open"), (np, "save"), (np, "savez"), (np, "savez_compressed")):
        monkeypatch.setattr(mod, name, boom)

    class Reg:
        def load(self): pass
        def settings(self, fid): return {"margin": 0.33}
    monkeypatch.setattr(cli, "Registry", Reg)

    class Emb:
        def embed(self, pcm): return _unit(256, 1)
    monkeypatch.setattr(speaker, "Embedder", Emb)
    monkeypatch.setattr(speaker, "load_profile", lambda: (_unit(256, 0), 0.45))
    monkeypatch.setattr(speaker, "load_extra", lambda: {"own_p5": np.float32(0.4)})

    async def rec(s): return _noise(s).astype(np.int16)
    async def ready(p): pass
    async def pause(r): return []
    monkeypatch.setattr(cli, "_record", rec)
    monkeypatch.setattr(cli, "_ready", ready)
    monkeypatch.setattr(cli, "_pause_listeners", pause)
    monkeypatch.setattr(cli, "_resume_listeners", lambda r, p: None)
    monkeypatch.setattr(cli, "_play", lambda *a: None)
    home = Path(os.environ.get("JARVIS_HOME", tmp_path))
    before = {p: p.stat().st_mtime_ns for p in home.rglob("*") if p.is_file()}
    monkeypatch.chdir(tmp_path)
    assert asyncio.run(cli.voice_check(4.0)) == 0
    after = {p: p.stat().st_mtime_ns for p in home.rglob("*") if p.is_file()}
    assert after == before and not list(tmp_path.iterdir())
