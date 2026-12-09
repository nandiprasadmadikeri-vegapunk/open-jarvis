"""features/wake_word.py regressions from the 2026-11-28/29 performance audit."""
import asyncio
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import features.wake_word as wake

FX = Path(__file__).parent / "fixtures"
REAL_MODELS = Path.home() / ".jarvis" / "models"  # tests run with a temporary JARVIS_HOME
SILENCE = np.zeros(wake.FRAME, np.int16)
TONE = (0.3 * np.sin(2 * np.pi * 220 * np.arange(wake.FRAME) / 16000) * 32767).astype(np.int16)


class FiresOnce:
    def __init__(self, at: int):
        self.n, self.at = 0, at

    def score(self, frame):
        self.n += 1
        return 0.99 if self.n == self.at else 0.0

    def reset(self):
        pass


def model_with(buf):
    return SimpleNamespace(preprocessor=SimpleNamespace(raw_data_buffer=buf))


def test_trim_stream_buffer_caps_only_a_longer_deque_and_keeps_the_newest_samples():
    m = model_with(deque(range(20_000), maxlen=160_000))  # openWakeWord 0.6.0: 10 s at 16 kHz
    wake.trim_stream_buffer(m)
    buf = m.preprocessor.raw_data_buffer
    assert buf.maxlen == wake.STREAM_KEEP and list(buf) == list(range(20_000 - wake.STREAM_KEEP, 20_000))
    m = model_with(deque([1, 2, 3]))  # unbounded
    wake.trim_stream_buffer(m)
    assert m.preprocessor.raw_data_buffer.maxlen == wake.STREAM_KEEP
    short = deque([1, 2, 3], maxlen=wake.STREAM_KEEP)
    m = model_with(short)
    wake.trim_stream_buffer(m)
    assert m.preprocessor.raw_data_buffer is short
    other = [1, 2, 3]  # another library layout is left alone
    m = model_with(other)
    wake.trim_stream_buffer(m)
    assert m.preprocessor.raw_data_buffer is other
    wake.trim_stream_buffer(SimpleNamespace())  # no preprocessor at all: no error


@pytest.mark.skipif(not (REAL_MODELS / f"{wake.WAKE}.onnx").is_file(), reason="models not downloaded")
def test_the_capped_detector_scores_exactly_like_the_library_over_more_than_its_10_s_buffer(monkeypatch):
    # Regression (audit 2026-11-28): openWakeWord copied its whole 160,000-sample deque into a list on every 80 ms
    # frame, 5 ms of the ~9 ms per-frame cost on jarvisd's event loop. Capped, it must score the same.
    from openwakeword.model import Model
    monkeypatch.setattr(wake, "MODELS", REAL_MODELS)
    np.random.seed(7)  # both models start from the same random feature buffer
    det = wake.Detector()
    np.random.seed(7)
    ref = Model(**wake.model_kwargs())
    assert ref.preprocessor.raw_data_buffer.maxlen == 160_000  # the library default this works around
    assert det.model.preprocessor.raw_data_buffer.maxlen == wake.STREAM_KEEP
    noise = np.random.default_rng(1).normal(0, 300, 16000 * 4).astype(np.int16)
    hey, near = (np.frombuffer((FX / f"{c}.pcm").read_bytes(), "<i2") for c in ("hey_jarvis", "near_miss"))
    pad = np.zeros(16000, np.int16)
    audio = np.concatenate([noise, pad, hey, pad, noise, near, pad, hey, pad])
    assert len(audio) > 160_000
    ours, theirs = [], []
    for i in range(0, len(audio) - wake.FRAME + 1, wake.FRAME):
        frame = audio[i:i + wake.FRAME]
        ours.append(det.score(frame))
        theirs.append(float(ref.predict(frame)[wake.WAKE]))
    assert len(det.model.preprocessor.raw_data_buffer) <= wake.STREAM_KEEP
    assert max(theirs) >= 0.7  # the stream really contains a wake word
    assert np.max(np.abs(np.array(ours) - np.array(theirs))) < 1e-6


async def test_listening_is_not_left_behind_when_cut_off_mid_command(jv):
    # Regression (audit 2026-11-28): cancelling listen() while it recorded a command (the feature switched off,
    # a CLI voice tool pausing it, jarvisd stopping) left the state at "listening", which deafened both loops.
    async def mic():
        for _ in range(12):
            yield SILENCE
            await asyncio.sleep(0)
        while True:  # the user keeps talking: the command never ends on its own
            yield TONE
            await asyncio.sleep(0.005)

    task = asyncio.ensure_future(wake.listen(jv, mic(), FiresOnce(at=12)))
    for _ in range(400):
        if jv.state == "listening":
            break
        await asyncio.sleep(0.005)
    assert jv.state == "listening"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert jv.state == "idle"
