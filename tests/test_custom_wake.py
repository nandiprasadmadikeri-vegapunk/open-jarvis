"""Custom plain-"Jarvis" pipeline on synthetic (and, when Piper is installed, TTS) audio. Never the microphone."""
import asyncio
import json
import stat
from pathlib import Path

import numpy as np
import pytest

from features import custom_wake as cw

REAL_MODELS = Path.home() / ".jarvis" / "models"
HAVE = (REAL_MODELS / "melspectrogram.onnx").is_file() and (REAL_MODELS / "embedding_model.onnx").is_file()
needs_models = pytest.mark.skipif(not HAVE, reason="openWakeWord feature models not downloaded")
SR = 16000


def chirp(rng):
    """A stand-in "word": a falling-rising two-syllable sweep, with jitter, placed in a 1.5 s clip."""
    t = np.arange(int(0.25 * SR)) / SR
    f0 = rng.uniform(0.95, 1.05)
    a = np.sin(2 * np.pi * (900 * f0 - 600 * t) * t)
    b = np.sin(2 * np.pi * (500 * f0 + 1400 * t) * t)
    w = np.concatenate([a * np.hanning(t.size), np.zeros(800), b * np.hanning(t.size)])
    clip = np.zeros(int(1.5 * SR))
    at = rng.integers(1000, 6000)
    clip[at:at + w.size] = w * rng.uniform(0.3, 0.6)
    clip += rng.normal(0, 0.003, clip.size)
    return (clip * 32767).astype(np.int16)


def ambient(rng, k):
    n = int(1.5 * SR)
    kind = k % 3
    if kind == 0:
        x = rng.normal(0, rng.uniform(0.01, 0.05), n)
    elif kind == 1:
        t = np.arange(n) / SR
        x = 0.2 * np.sin(2 * np.pi * rng.uniform(150, 300) * t) * (np.sin(2 * np.pi * 3 * t) > 0)
    else:
        x = np.cumsum(rng.normal(0, 0.002, n))
        x = x - x.mean()
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def make_data(root, n_pos=16, n_neg=12, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n_pos):
        cw.save_wav(root / "positive" / f"p{i:02d}.wav", chirp(rng))
    for i in range(n_neg):
        cw.save_wav(root / "negative" / f"n{i:02d}.wav", ambient(rng, i))


def test_wav_files_and_dirs_are_private(tmp_path):
    p = tmp_path / "d" / "positive" / "x.wav"
    cw.save_wav(p, np.zeros(100, np.int16))
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    assert len(cw.load_wav(p)) == 100


def test_record_waits_for_each_prompt_and_uses_injected_frames(tmp_path):
    prompts = []

    async def fake_frames():  # stands in for the mic: the test never opens a real device
        while True:
            yield np.full(cw.FRAME, 7, np.int16)

    pos, neg = asyncio.run(cw.record(3, 2, frames_factory=fake_frames, data=tmp_path,
                                     ask=lambda m: prompts.append(m), say=lambda *_: None))
    assert (pos, neg) == (3, 2) and len(prompts) == 5
    assert len(cw.clips("positive", tmp_path)) == 3 and len(cw.clips("negative", tmp_path)) == 2
    clip = cw.load_wav(cw.clips("positive", tmp_path)[0])
    assert abs(len(clip) / SR - cw.CLIP_S) < 0.1


def test_train_refuses_too_little_data(tmp_path):
    make_data(tmp_path, n_pos=3, n_neg=2)
    with pytest.raises(RuntimeError, match="need >= 8"):
        cw.train(tmp_path, tmp_path / "m.npz", REAL_MODELS)


@needs_models
def test_train_eval_and_enable_gate(tmp_path):
    data, model = tmp_path / "data", tmp_path / "models" / "jarvis_custom.npz"
    make_data(data)
    meta = cw.train(data, model, REAL_MODELS)
    assert stat.S_IMODE(model.stat().st_mode) == 0o600
    assert meta["held_out"]["positive"] and not set(meta["held_out"]["positive"]) & set(meta["fit"]["positive"])
    assert cw.load_enabled(model) is None  # trained but not evaluated: never usable
    res = cw.evaluate(data, model, REAL_MODELS)
    assert res["false_reject_rate"] <= 0.25 and res["false_accept_rate"] <= 0.34
    if res["passed"]:
        clf = cw.load_enabled(model)
        assert clf is not None
        model.write_bytes(model.read_bytes() + b"x")  # tampered / retrained file: the old eval no longer counts
        assert cw.load_enabled(model) is None


@needs_models
def test_failed_eval_never_enables(tmp_path):
    data, model = tmp_path / "data", tmp_path / "m" / "jarvis_custom.npz"
    make_data(data)
    cw.train(data, model, REAL_MODELS)
    meta = json.loads(cw.meta_path(model).read_text())
    meta["eval"] = {"passed": False, "sha256": meta["sha256"]}
    cw.meta_path(model).write_text(json.dumps(meta))
    assert cw.load_enabled(model) is None


@needs_models
def test_streaming_score_matches_offline_windows(tmp_path):
    data, model = tmp_path / "data", tmp_path / "m" / "c.npz"
    make_data(data)
    cw.train(data, model, REAL_MODELS)
    clf, pre = cw.Classifier.load(model), cw.audio_features(REAL_MODELS)
    clip = cw.load_wav(cw.clips("positive", data)[0])
    w = cw.windows(pre, clip)
    assert abs(clf.score(pre.get_features(16)) - float(clf.proba(w[-1:])[0])) < 1e-5


def _piper_say(text):
    piper = pytest.importorskip("piper")
    voice_path = REAL_MODELS / "piper" / "en_GB-northern_english_male-medium.onnx"
    if not voice_path.is_file():
        pytest.skip("no Piper voice")
    from scipy.signal import resample_poly
    v = piper.PiperVoice.load(str(voice_path))
    chunks = list(v.synthesize(text))
    audio = np.concatenate([c.audio_int16_array for c in chunks])
    sr = chunks[0].sample_rate
    return resample_poly(audio.astype(np.float32), SR, sr).astype(np.int16)


@needs_models
def test_tts_jarvis_scores_above_other_words(tmp_path):
    try:
        jarvis = _piper_say("Jarvis.")
    except Exception as exc:  # noqa: BLE001 - Piper API differences: this check is optional
        pytest.skip(f"piper synth unavailable: {exc}")
    rng = np.random.default_rng(5)
    data = tmp_path / "data"
    for i in range(12):
        g = rng.uniform(0.5, 1.2)
        noisy = np.clip(jarvis * g + rng.normal(0, 200, jarvis.size), -32768, 32767).astype(np.int16)
        cw.save_wav(data / "positive" / f"p{i}.wav", noisy)
    for i, w in enumerate(["Travis.", "Harvest.", "Hello there.", "Good morning.", "Open the file.",
                           "Garbage.", "Service.", "Thank you."]):
        cw.save_wav(data / "negative" / f"n{i}.wav", _piper_say(w))
    model = tmp_path / "m" / "c.npz"
    cw.train(data, model, REAL_MODELS)
    clf, pre = cw.Classifier.load(model), cw.audio_features(REAL_MODELS)
    assert clf.clip_peak(pre, jarvis) > clf.clip_peak(pre, _piper_say("Good evening."))
