import asyncio

import numpy as np

import features.conversation as conv
from tests.conftest import FakeStt, attach_queue, drain, events

RATE = 16000


class LiveRecorder:
    """Fills `buf` in real time from a script of (amplitude, seconds) parts, like a microphone."""

    def __init__(self, script):
        self.script, self.buf, self.recording, self.max_bytes, self.on_cap, self.task = script, bytearray(), False, 0, None, None

    async def start(self):
        self.recording, self.buf = True, bytearray()
        self.task = asyncio.ensure_future(self._feed())

    async def _feed(self):
        t = 0
        for amp, seconds in self.script:
            for _ in range(int(seconds / 0.05)):
                n = np.arange(t, t + 800)
                self.buf += (amp * np.sin(2 * np.pi * 200 * n / RATE) * 32767 + 0.002 * 32767).astype("<i2").tobytes()
                t += 800
                await asyncio.sleep(0.05)

    async def stop(self):
        self.recording = False
        if self.task:
            self.task.cancel()
        return bytes(self.buf)


def setup(jv, script, **settings):
    jv.registry.update("conversation", enabled=True,
                       settings={"window_s": 0.8, "silence_s": 0.3, "echo_gap_s": 0.0, "max_seconds": 5,
                                 "smart_end": False, **settings})  # plain timing; tests/test_endpoint.py covers smart_end
    jv.audio = LiveRecorder(script)
    return attach_queue(jv, "S1")


async def test_a_follow_up_is_heard_and_sent(jv):
    q = setup(jv, [(0.002, 0.4), (0.3, 0.6), (0.002, 2.0)])
    jv.stt = FakeStt("And tomorrow?")
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    await drain(jv)
    sent = [e["data"] for e in events(q) if e["type"] == "voice.prompt"]
    assert sent and sent[0]["source"] == "conversation" and sent[0]["text"] == "And tomorrow?"


async def test_silence_ends_the_conversation_quietly(jv):
    q = setup(jv, [(0.002, 3.0)])
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    await drain(jv)
    got = events(q)
    assert not [e for e in got if e["type"] in ("voice.prompt", "ui.toast")]
    assert jv.state == "idle" and not jv.audio.recording and jv.stt.calls == 0


async def test_stop_ends_the_window(jv):
    q = setup(jv, [(0.002, 3.0)])
    task = asyncio.ensure_future(conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}}))
    await asyncio.sleep(0.2)
    assert jv.state == "listening"
    await jv.audio.stop()  # what POST /stop does to a recording in progress
    await asyncio.wait_for(task, 1)
    assert not [e for e in events(q) if e["type"] == "voice.prompt"]


async def test_off_by_default_and_never_while_muted(jv):
    assert jv.registry.features["conversation"].enabled_by_default is False  # the default, not the user's setting
    setup(jv, [(0.3, 1.0)])
    jv.muted = True
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    assert not jv.audio.recording and jv.state != "listening"


async def test_listens_even_though_the_state_still_says_speaking(jv):
    # Regression: `timings` arrives before the state returns to idle, so the window never opened.
    q = setup(jv, [(0.002, 0.4), (0.3, 0.6), (0.002, 2.0)])
    jv.stt = FakeStt("And tomorrow?")
    jv.state = "speaking"
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    await drain(jv)
    assert [e["data"]["text"] for e in events(q) if e["type"] == "voice.prompt"] == ["And tomorrow?"]


def test_listening_defaults_wait_for_the_user_to_finish():
    s = conv.FEATURE.settings
    assert (s["window_s"], s["silence_s"], s["max_seconds"]) == (8.0, 1.8, 60)


async def test_a_late_start_and_a_thinking_pause_are_both_kept(jv):
    # Speech starts at 6 s (inside the 8 s window), pauses 1.2 s mid-sentence, then 1.8 s of silence sends it.
    q = setup(jv, [(0.002, 6.0), (0.3, 0.6), (0.002, 1.2), (0.3, 0.6), (0.002, 4.0)],
              window_s=8.0, silence_s=1.8, max_seconds=60)
    jv.stt = FakeStt("So, how I want you to work is like this")
    sent_pcm = []
    hear = jv.hear

    async def spy(pcm, *a, **kw):
        sent_pcm.append(len(pcm) / 32000)
        await hear(pcm, *a, **kw)
    jv.hear = spy
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    await drain(jv)
    assert [e["data"]["text"] for e in events(q) if e["type"] == "voice.prompt"] == [
        "So, how I want you to work is like this"]
    assert 9.9 <= sent_pcm[0] <= 10.6  # 8.4 s of audio, then ~1.8 s of silence: not cut at the 1.2 s pause


async def test_the_start_window_closes_after_8_s_of_silence(jv):
    q = setup(jv, [(0.002, 12.0)], window_s=8.0, silence_s=1.8, max_seconds=60)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    assert 7.9 <= loop.time() - t0 <= 8.6
    assert jv.state == "idle" and not [e for e in events(q) if e["type"] == "voice.prompt"]
