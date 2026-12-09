"""Local VAD end-of-turn (core/vad.py): hysteresis, adaptive timeout, learned pauses, no cloud call."""
import asyncio
from pathlib import Path

import numpy as np
import pytest

import features.wake_word as wake
from core import improve, traces, vad
from tests.conftest import FakeStt
from tests.test_wake import SILENCE, TONE

FIXTURE = Path(__file__).parent / "fixtures" / "hey_jarvis.pcm"
REAL_MODEL = Path.home() / ".jarvis" / "models" / "silero-vad" / "silero_vad.onnx"


class EnergyVad:
    """A stand-in for Silero on synthetic audio: probability from loudness."""

    def __init__(self):
        self.calls = 0

    def prob(self, chunk):
        self.calls += 1
        return 0.95 if float(np.sqrt(np.mean(chunk ** 2))) > 0.01 else 0.02


@pytest.fixture(autouse=True)
def fresh_pauses(monkeypatch):
    monkeypatch.setattr(vad, "PAUSES", vad.PauseStats())


async def live(*parts):
    for frame, seconds in parts:
        for _ in range(round(seconds / wake.FRAME_S)):
            await asyncio.sleep(0)
            yield frame


def ender(local, source="wake", vad_model=None, **s):
    return vad.VadEnd(vad_model or EnergyVad(), local, {**vad.DEFAULTS, **s}, source=source, silence_s=1.8)


async def record(e, *parts):
    pcm = await wake.command(live(*parts), floor=0.001, silence_s=1.8, cap_s=60, ender=e)
    return len(pcm) / 32000


async def test_no_cutoff_on_700ms_mid_sentence_pause():
    local = FakeStt("Take a photo and")  # unfinished: a conjunction, no final punctuation
    e = ender(local)
    secs = await record(e, (TONE, 1.6), (SILENCE, 0.7), (TONE, 1.0), (SILENCE, 4.0))
    assert secs > 1.6 + 0.7 + 1.0  # the second half of the sentence was recorded
    assert e.reason == "unfinished" and e.timeout == pytest.approx(1.6)


async def test_no_cutoff_on_700ms_pause_without_any_words():
    e = ender(None)  # no local Whisper loaded: base timeout only
    secs = await record(e, (TONE, 1.6), (SILENCE, 0.7), (TONE, 1.0), (SILENCE, 4.0))
    assert secs > 3.3 and e.reason == "no-words"


async def test_end_of_turn_within_600ms_after_complete_sentence():
    e = ender(FakeStt("Run the tests."))
    secs = await record(e, (TONE, 1.6), (SILENCE, 4.0))
    assert e.reason == "finished" and e.stopped_finished
    assert 0.2 <= secs - 1.6 <= 0.6, secs - 1.6


async def test_hysteresis_keeps_a_dip_between_words_as_speech():
    probs = iter([0.9] * 10 + [0.4] * 30 + [0.9] * 5 + [0.0] * 200)

    class Dip:
        def prob(self, chunk):
            return next(probs, 0.0)
    e = ender(FakeStt("Run the tests."), vad_model=Dip())
    pcm = np.zeros(vad.CHUNK * 60, "<i2").tobytes()
    e._feed(pcm)
    assert e.pause == 0 and e.speech_s == pytest.approx(45 * vad.FRAME_S)  # 0.4 is above neg_threshold 0.35


def test_learned_timeout_is_a_bounded_running_percentile():
    p, s = vad.PauseStats(), dict(vad.DEFAULTS)
    assert p.incomplete_s("owner", s, 0.9) == 1.6  # too few pauses: the default
    for _ in range(50):
        p.add("owner", 0.4)
    assert p.incomplete_s("owner", s, 0.9) == 0.9  # short pauser: clamped to the floor
    for _ in range(300):
        p.add("owner", 1.2)
    assert p.incomplete_s("owner", s, 0.9) == pytest.approx(1.2 * 1.25 + 0.15)
    for _ in range(300):
        p.add("owner", 5.0)
    assert p.incomplete_s("owner", s, 0.9) == 3.0  # long pauser: clamped to incomplete_max_s
    assert p.incomplete_s("wake", s, 0.9) == 1.6  # per source


async def test_mid_utterance_pauses_are_learned():
    seen = []
    e = vad.VadEnd(EnergyVad(), None, dict(vad.DEFAULTS), source="talk", silence_s=1.8,
                   on_pause=lambda src, s: seen.append((src, s)))
    await record(e, (TONE, 1.0), (SILENCE, 0.48), (TONE, 1.0), (SILENCE, 3.0))
    assert len(seen) == 1 and seen[0][0] == "talk" and 0.4 <= seen[0][1] <= 0.6
    assert list(vad.PAUSES.by["talk"]) == [pytest.approx(seen[0][1])]


async def test_vad_engine_makes_no_cloud_call(jv):
    jv.registry.cfg["endpointing"] = {"engine": "vad"}
    cloud, local = FakeStt("Run the tests."), FakeStt("Run the tests.")
    e = vad.make_ender(jv, source="wake", feature="wake_word", fs={}, silence_s=1.8, cloud_stt=cloud, local=local)
    assert isinstance(e, vad.VadEnd)
    e.vad = EnergyVad()  # the test home has no model file
    await record(e, (TONE, 1.6), (SILENCE, 4.0))
    assert cloud.calls == 0 and local.calls >= 1


def test_scribe_engine_is_the_fallback(jv):
    from core.endpoint import SmartEnd
    jv.registry.cfg["endpointing"] = {"engine": "scribe"}
    assert isinstance(vad.make_ender(jv, source="wake", feature="wake_word", fs={}, silence_s=1.8,
                                     cloud_stt=FakeStt()), SmartEnd)


def test_default_engine_is_vad():
    import json
    cfg = json.loads((Path(__file__).parents[1] / "config" / "features.json").read_text())
    assert cfg["endpointing"]["engine"] == "vad" and vad.DEFAULTS["engine"] == "vad"


async def test_missing_model_falls_back_to_plain_silence():
    e = vad.VadEnd(None, None, dict(vad.DEFAULTS), source="wake", silence_s=1.8)
    assert not e.should_stop(1.0, lambda: b"") and e.should_stop(1.8, lambda: b"")


def test_pauses_go_to_traces_and_seed_the_learner(jv, tmp_path, monkeypatch):
    monkeypatch.setattr(traces, "db_path", lambda: tmp_path / "traces.db")
    jv.registry.cfg["features"].setdefault("self_improvement", {})["enabled"] = True
    for v in (0.3, 0.5, 0.7):
        traces.note(jv, "endpoint_pause", source="owner", value=v)
    traces.note(jv, "endpoint_end", source="owner", value=0.33, reason="finished", timeout=0.3, incomplete=1.6)
    traces.flush()
    assert traces.recent_values("endpoint_pause", "owner") == [0.3, 0.5, 0.7]
    kinds = [s["kind"] for s in traces.store().signals()]
    assert kinds.count("endpoint_pause") == 3 and "endpoint_end" in kinds
    vad._seed_from_traces(jv, "owner")
    assert list(vad.PAUSES.by["owner"]) == [0.3, 0.5, 0.7]


def test_improve_tunes_the_vad_floor_from_replayed_pauses():
    """Phase 3: the floor comes from replaying recorded pauses (tests/test_tuner.py has the full fixtures)."""
    import random
    rng = random.Random(1)
    sig = [{"kind": "endpoint_pause", "source": "owner", "ts": 1e9 + i, "value": rng.uniform(0.2, 0.6), "a": "",
            "b": "", "meta": {}} for i in range(200)]
    for i in range(0, 200, 10):
        sig[i] = dict(sig[i], kind="endpoint_continuation", value=1.2)
    d = {"turns": [], "signals": sig, "notes": [], "config": {"features": {}}}
    c = next(c for c in improve.endpoint_candidates(d, 3) if c["change"]["path"][-1] == "vad_floor_s")
    assert c["change"]["path"] == ["features", "always_listen", "settings", "vad_floor_s"]
    assert c["change"]["new"] == pytest.approx(1.2)
    cuts = [{"kind": "endpoint_cutoff", "source": "owner", "ts": 1e9 + i, "value": 900, "meta": {"engine": "vad"}}
            for i in range(4)]
    d = {"turns": [], "signals": cuts, "notes": [], "config": {"features": {}}}
    assert improve.endpoint_candidates(d, 3) == []


# ---- the real Silero model on recorded speech (skipped where the model is not downloaded) ----------------
real = pytest.mark.skipif(not REAL_MODEL.is_file(), reason="silero_vad.onnx not in ~/.jarvis/models")


def speech():
    return np.frombuffer(FIXTURE.read_bytes(), "<i2")


def frames(a):
    a = a[: a.size - a.size % wake.FRAME]
    return [(f, wake.FRAME_S) for f in a.reshape(-1, wake.FRAME)]


def gap(seconds):
    return [(SILENCE, wake.FRAME_S)] * round(seconds / wake.FRAME_S)


def speech_end_s(a):
    """Where the recorded speech really ends: the last 30 ms frame above 10 % of the peak level."""
    f = a[: a.size - a.size % 480].astype(np.float32).reshape(-1, 480)
    rms = np.sqrt((f ** 2).mean(1))
    return (np.flatnonzero(rms > 0.1 * rms.max())[-1] + 1) * 0.03


@real
async def test_real_silero_no_cutoff_on_700ms_pause():
    a = speech()
    e = ender(FakeStt("Hey Jarvis, take a photo and"), vad_model=vad.Silero(REAL_MODEL))
    secs = await record(e, *frames(a), *gap(0.7), *frames(a), *gap(4.0))
    assert secs > 2 * a.size / 16000 + 0.7 - 0.1


@real
async def test_real_silero_ends_within_600ms_after_complete_sentence():
    a = speech()
    e = ender(FakeStt("Hey Jarvis, run the tests."), vad_model=vad.Silero(REAL_MODEL))
    secs = await record(e, *frames(a), *gap(4.0))
    latency = secs - speech_end_s(a)
    print(f"real silero end-of-turn latency {latency * 1000:.0f} ms")
    assert e.reason == "finished" and latency <= 0.6
