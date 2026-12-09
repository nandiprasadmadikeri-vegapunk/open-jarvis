import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

import features.wake_word as wake
from tests.conftest import FakeStt, attach_queue, drain, events

FX = Path(__file__).parent / "fixtures"
SILENCE = np.zeros(wake.FRAME, np.int16)
TONE = (0.3 * np.sin(2 * np.pi * 220 * np.arange(wake.FRAME) / 16000) * 32767).astype(np.int16)


async def stream(*parts):
    """parts: (frame, seconds) pairs, yielded as 80 ms frames."""
    for frame, seconds in parts:
        for _ in range(round(seconds / wake.FRAME_S)):
            yield frame


class FakeDetector:
    def __init__(self, fire_at=()):
        self.n, self.fire_at, self.scored, self.resets = 0, set(fire_at), [], 0

    def score(self, frame):
        self.n += 1
        self.scored.append(self.n)
        return 0.99 if self.n in self.fire_at else 0.0

    def reset(self):
        self.resets += 1


async def test_command_ends_at_a_pause_after_speech():
    pcm = await wake.command(stream((TONE, 1.0), (SILENCE, 3.0)), floor=0.001, silence_s=1.8, cap_s=60)
    assert 2.7 <= len(pcm) / 32000 <= 2.9


async def test_command_is_capped_and_gives_up_on_silence():
    assert len(await wake.command(stream((TONE, 70)), 0.001, 1.8, cap_s=60)) / 32000 == pytest.approx(60, abs=0.1)
    assert len(await wake.command(stream((SILENCE, 12)), 0.001, 1.8, 60)) / 32000 == pytest.approx(8, abs=0.1)


def test_listening_defaults_wait_for_the_user_to_finish():
    s = wake.FEATURE.settings
    assert (s["silence_s"], s["start_timeout_s"], s["max_seconds"]) == (1.8, 8.0, 60)


async def test_a_thinking_pause_mid_sentence_does_not_end_the_command():
    # "So, how I want you to work is..." <1.2 s pause> "...like this": both halves are recorded.
    pcm = await wake.command(stream((TONE, 1.0), (SILENCE, 1.2), (TONE, 1.0), (SILENCE, 4.0)),
                             floor=0.001, silence_s=1.8, cap_s=60)
    assert 4.9 <= len(pcm) / 32000 <= 5.1  # 3.2 s of speech and pause, then 1.8 s of silence ends it


async def test_speech_may_start_late_within_the_start_window():
    pcm = await wake.command(stream((SILENCE, 6.0), (TONE, 1.0), (SILENCE, 4.0)), floor=0.001, silence_s=1.8,
                             cap_s=60, start_s=8.0)
    assert 8.7 <= len(pcm) / 32000 <= 8.9  # heard at 6 s (the old 4 s give-up would have dropped it)


async def test_suspended_while_speaking_then_cooldown(jv, monkeypatch):
    frames_seen = []
    busy = iter([True] * 10)
    monkeypatch.setattr(jv.speech, "busy", lambda: next(busy, False))

    async def counted():
        async for f in stream((SILENCE, 4.0)):
            frames_seen.append(1)
            yield f

    det = FakeDetector()
    await wake.listen(jv, counted(), det)
    # 10 frames while Jarvis speaks, then a 1.5 s cooldown (19 frames): the detector first hears frame 30.
    assert len(frames_seen) - len(det.scored) == 10 + round(1.5 / wake.FRAME_S)


async def test_wake_then_command_is_sent_like_talk(jv):
    q = attach_queue(jv)
    jv.stt = FakeStt("What's on my screen")
    det = FakeDetector(fire_at={12})
    chimes = []
    await wake.listen(jv, stream((SILENCE, 1.0), (TONE, 1.2), (SILENCE, 2.0)), det, chime=lambda: chimes.append(1))
    await drain(jv)
    sent = [e for e in events(q) if e["type"] == "voice.prompt"]
    assert sent and sent[0]["data"]["source"] == "wake" and sent[0]["data"]["text"] == "What's on my screen"
    assert chimes == [1] and det.resets == 1


def test_always_on_by_default_and_the_mic_is_named():
    assert wake.FEATURE.enabled_by_default is True and "Always on" in wake.FEATURE.description


REAL_MODELS = Path.home() / ".jarvis" / "models"  # tests run with a temporary JARVIS_HOME


@pytest.mark.skipif(not (REAL_MODELS / f"{wake.WAKE}.onnx").is_file(), reason="models not downloaded")
@pytest.mark.parametrize("clip,fires", [("hey_jarvis", True), ("near_miss", False)])
def test_detector_on_recorded_clips(clip, fires, monkeypatch):
    monkeypatch.setattr(wake, "MODELS", REAL_MODELS)
    det = wake.Detector()
    pad = np.zeros(16000, np.int16)
    audio = np.concatenate([pad, np.frombuffer((FX / f"{clip}.pcm").read_bytes(), "<i2"), pad])
    peak = max(det.score(audio[i:i + wake.FRAME]) for i in range(0, len(audio) - wake.FRAME, wake.FRAME))
    threshold = json.loads((Path(__file__).parent.parent / "config/features.json").read_text())[
        "features"]["wake_word"]["settings"]["threshold"]
    assert (peak >= threshold) is fires, f"{clip}: peak {peak:.3f} vs threshold {threshold}"


async def test_each_feature_runs_its_own_loop(jv):
    # Regression: a late-bound lambda started the wrong feature's loop, so the wake word never listened.
    from core.jarvisd import Feature
    ran = []

    async def wake_run(j):
        ran.append("wake")

    async def other_run(j):
        ran.append("other")

    jv.registry.features["wake_word"] = Feature(id="wake_word", description="w", run=wake_run)
    jv.registry.features["other"] = Feature(id="other", description="o", run=other_run)
    jv.registry.cfg["features"] = {"wake_word": {"enabled": True}, "other": {"enabled": True}}
    jv.sync_runners()
    await drain(jv)
    await asyncio.sleep(0)
    assert sorted(ran) == ["other", "wake"]
    for t in jv.runners.values():
        t.cancel()


async def test_silent_while_any_audio_plays_even_outside_the_speech_queue(jv):
    # Regression: the start-up doctor plays "Jarvis online" through its own player, which the queue never saw,
    # so the wake word heard Jarvis's own voice and triggered on itself.
    from core.speech import PcmPlayer
    PcmPlayer.active += 1
    try:
        det = FakeDetector(fire_at={1})
        await wake.listen(jv, stream((TONE, 1.0)), det)
        assert det.n == 0
    finally:
        PcmPlayer.active -= 1


async def test_calibration_reports_each_utterance_separately():
    det = FakeDetector(fire_at={5, 6, 60})
    hits = await wake.calibrate(stream((SILENCE, 8.0)), det, seconds=8.0)
    assert [h["score"] for h in hits] == [0.99, 0.99]


async def test_a_near_miss_is_logged_once_with_its_score(jv, caplog):
    # So a "Hey Jarvis" that did not wake can be explained from the log: scores and levels only, never audio.
    class Faint(FakeDetector):
        def score(self, frame):
            self.n += 1
            return 0.3 if 5 <= self.n <= 8 else 0.0

    caplog.set_level("INFO", logger="jarvis")
    await wake.listen(jv, stream((TONE, 3.0)), Faint())
    misses = [r.getMessage() for r in caplog.records if "near miss" in r.getMessage()]
    assert len(misses) == 1 and "score=0.300" in misses[0]


def test_a_wake_never_goes_to_a_session_that_left(jv):
    # Regression: the active session stayed set after it detached, so a wake was addressed to a dead session
    # and every open session ignored it.
    a, b = attach_queue(jv, "A"), attach_queue(jv, "B")
    assert jv.active_session == "A"
    jv.detach("A", a)
    assert jv.active_session == "B"
    jv.detach("B", b)
    assert jv.active_session is None


async def test_reported_level_is_the_speech_not_the_silence_after_it(jv, caplog):
    # Regression: the score appears once the words are over, so levels taken at the scoring frames read as silence.
    class Late(FakeDetector):
        def score(self, frame):
            self.n += 1
            return 0.3 if 16 <= self.n <= 18 else 0.0  # fires in the silence that follows 1 s of speech

    said = wake.level(TONE)
    hits = await wake.calibrate(stream((TONE, 1.0), (SILENCE, 2.0)), Late(), seconds=3.0)
    assert hits[0]["level"] == pytest.approx(said, abs=0.005)
    caplog.set_level("INFO", logger="jarvis")
    await wake.listen(jv, stream((TONE, 1.0), (SILENCE, 3.0)), Late())
    assert f"level={said:.3f}" in next(r.getMessage() for r in caplog.records if "near miss" in r.getMessage())


@pytest.mark.skipif(not (REAL_MODELS / f"{wake.WAKE}.onnx").is_file(), reason="models not downloaded")
def test_voice_filter_trains_and_the_detector_loads_it(monkeypatch, tmp_path):
    monkeypatch.setattr(wake, "MODELS", REAL_MODELS)
    fx = Path(__file__).parent / "fixtures"
    yes = np.frombuffer((fx / "hey_jarvis.pcm").read_bytes(), "<i2")
    no = np.frombuffer((fx / "near_miss.pcm").read_bytes(), "<i2")
    quiet = (yes.astype(np.float32) * 0.3).astype(np.int16)  # a fainter take, as a real mic gives
    out = tmp_path / "voice" / "verifier.pkl"
    assert wake.train_verifier([yes, quiet], [no], out) == 2
    det = wake.Detector(out)
    assert det.filtered
    assert wake.clip_peak(det.model, yes) >= 0.5
    assert not wake.Detector(tmp_path / "absent.pkl").filtered
