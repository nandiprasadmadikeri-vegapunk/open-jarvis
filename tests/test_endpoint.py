"""Word-aware end of speech (core/endpoint.py) in the wake word's command() and conversation follow_up()."""
import asyncio

import pytest

import features.conversation as conv
import features.wake_word as wake
from core.endpoint import SmartEnd, sounds_finished
from tests.conftest import FakeStt, attach_queue, drain, events
from tests.test_conversation import setup as conv_setup
from tests.test_wake import SILENCE, TONE, FakeDetector

ON = {"smart_end": True, "quick_s": 0.7, "long_s": 4.0, "max_checks": 4}


async def live(*parts):
    """Like tests/test_wake.stream, but yields to the event loop per frame, as the real mic does."""
    for frame, seconds in parts:
        for _ in range(round(seconds / wake.FRAME_S)):
            await asyncio.sleep(0)
            yield frame


class BrokenStt(FakeStt):
    async def transcribe(self, pcm):
        self.calls += 1
        raise RuntimeError("HTTP 429")


async def record(stt, *parts, **settings):
    ender = SmartEnd(stt, {**ON, **settings}, silence_s=1.8)
    pcm = await wake.command(live(*parts), floor=0.001, silence_s=1.8, cap_s=60, ender=ender)
    return len(pcm) / 32000, ender


@pytest.mark.parametrize("text,want", [
    ("so how I want you to work is", False),
    ("what's on my screen?", True),
    ("take a photo", True),
    ("um", False),
    ("Take a photo and", False),
    ("Open the file, um", False),
    ("Tell me about the", False),
    ("I was thinking that...", False),
    ("Read the logs,", False),
    ("Check the build -", False),
    ("Hello", False),
    ("Hello.", False),
    ("What time is it", False),
    ("Can you summarise this for me?", True),
    ("can you see it?", True),
    ("what is it?", True),
    ("are you there?", True),
    ("and then...", False),
    ("um?", False),
    ("Run the tests.", True),
    ("Show me the diff please!", True),
    ("Deploy to staging now", True),
    ("Open settings, like", False),
    ("It's", False),
    ("", None),
    ("   ", None),
    (None, None),
])
def test_word_rules(text, want):
    assert sounds_finished(text) is want


async def test_finished_check_stops_at_the_quick_pause_and_reuses_the_transcript(jv):
    q = attach_queue(jv)
    jv.stt = FakeStt("What's on my screen?")
    await wake.listen(jv, live((SILENCE, 1.0), (TONE, 1.2), (SILENCE, 6.0)), FakeDetector(fire_at={12}))
    await drain(jv)
    sent = [e["data"] for e in events(q) if e["type"] == "voice.prompt"]
    assert [d["text"] for d in sent] == ["What's on my screen?"] and sent[0]["source"] == "wake"
    assert jv.stt.calls == 1  # the check's transcript was sent: no second STT call


async def test_finished_check_ends_the_recording_at_about_0_7_s():
    seconds, ender = await record(FakeStt("take a photo"), (TONE, 1.0), (SILENCE, 6.0))
    assert 1.7 <= seconds <= 1.9 and ender.ready_text() == "take a photo"


@pytest.mark.parametrize("text, pending, finished", [("Yes.", True, True), ("Yes.", False, False),
                                                     ("Stop.", False, True)])
async def test_short_controls_complete_at_the_first_pause(text, pending, finished):
    ender = SmartEnd(FakeStt(text), ON, 1.8, short_replies=pending)
    assert not ender.should_stop(0.7, lambda: b"voice")
    await asyncio.sleep(0)
    assert ender.should_stop(0.8, lambda: b"voice") is finished


async def test_unfinished_words_keep_listening_through_a_2_s_pause_then_end_at_4_s():
    stt = FakeStt("so how I want you to work is")
    seconds, ender = await record(stt, (TONE, 1.0), (SILENCE, 2.0), (TONE, 1.0), (SILENCE, 6.0))
    assert 7.9 <= seconds <= 8.1  # 1 + 2 + 1 s, then 4 s of silence
    assert stt.calls == 2 and ender.ready_text() is None  # one check per pause; the full clip is transcribed


@pytest.mark.parametrize("stt", [BrokenStt(), FakeStt("")])
async def test_no_verdict_falls_back_to_1_8_s(stt):
    seconds, ender = await record(stt, (TONE, 1.0), (SILENCE, 5.0))
    assert 2.7 <= seconds <= 2.9 and stt.calls == 1 and ender.ready_text() is None


async def test_max_checks_is_respected_then_plain_silence_timing():
    stt = FakeStt("um")
    parts = [(TONE, 1.0)] + [(SILENCE, 1.0), (TONE, 0.5)] * 3 + [(SILENCE, 6.0)]
    seconds, _ = await record(stt, *parts, max_checks=2)
    assert stt.calls == 2
    # 5.28 s of speech and pauses (whole 80 ms frames), then the last pause, with no check left, ends at ~1.8 s
    # of silence (~7.1 s); with a check left it would have waited 4 s (~9.3 s)
    assert 6.9 <= seconds <= 7.3


async def test_smart_end_off_is_the_old_1_8_s_behaviour():
    stt = FakeStt("take a photo")
    seconds, ender = await record(stt, (TONE, 1.0), (SILENCE, 5.0), smart_end=False)
    assert 2.7 <= seconds <= 2.9 and stt.calls == 0 and ender.ready_text() is None


async def test_checks_are_logged_without_the_words(jv, caplog):
    caplog.set_level("INFO", logger="jarvis")
    jv.stt = FakeStt("take a secret photo")
    attach_queue(jv)
    await wake.listen(jv, live((SILENCE, 1.0), (TONE, 1.2), (SILENCE, 3.0)), FakeDetector(fire_at={12}))
    await drain(jv)
    lines = [r.getMessage() for r in caplog.records if "endpoint check" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("endpoint check words=4 finished=True ms=")
    assert not any("secret" in r.getMessage() for r in caplog.records)


def test_both_features_default_to_smart_end():
    for f in (wake.FEATURE, conv.FEATURE):
        assert {k: f.settings[k] for k in ON} == ON


async def test_conversation_follow_up_stops_on_finished_words(jv):
    q = conv_setup(jv, [(0.002, 0.4), (0.3, 0.6), (0.002, 6.0)],
                   window_s=8.0, silence_s=1.8, max_seconds=60, **ON)
    jv.stt = FakeStt("And tomorrow?")
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await conv.follow_up(jv, {"type": "timings", "session": "S1", "data": {}})
    took = loop.time() - t0
    await drain(jv)
    assert [e["data"]["text"] for e in events(q) if e["type"] == "voice.prompt"] == ["And tomorrow?"]
    assert jv.stt.calls == 1 and took <= 2.4  # ~1 s of audio + 0.7 s pause, well before the 1.8 s timer


# ---- rolling transcription (Phase 2c) --------------------------------------------------------
class PieceStt:
    """Returns the next scripted text and records how much audio each call got."""

    def __init__(self, *texts):
        self.texts, self.lens, self.calls = list(texts), [], 0

    async def transcribe(self, pcm):
        self.calls += 1
        self.lens.append(len(pcm))
        return self.texts.pop(0) if self.texts else ""


async def test_rolling_checks_transcribe_only_new_audio_and_join_in_order():
    from core.endpoint import rolling_text
    stt = PieceStt("Open the report and", "send it to Priya,", "then close the file.")
    seconds, ender = await record(stt, (TONE, 1.0), (SILENCE, 1.0), (TONE, 1.0), (SILENCE, 1.0), (TONE, 1.0),
                                  (SILENCE, 6.0))
    assert stt.texts == [] and ender.ready_text() == "Open the report and send it to Priya, then close the file."
    total = round(seconds * 32000)
    assert sum(stt.lens) <= total + 3200 and stt.lens[1] < 2.5 * 32000  # each check saw only its own stretch
    # nothing said after the last check: the final transcript is the prefix, no STT at all
    assert await rolling_text(stt, b"\0" * total, ender.prefix()) == ender.ready_text() and stt.calls == 3


async def test_rolling_final_transcribes_only_the_tail():
    from core.endpoint import rolling_text
    stt = PieceStt("the tail.")
    pcm = bytes(range(256)) * 400
    assert await rolling_text(stt, pcm, ("the head", 30000, False)) == "the head the tail."
    assert stt.lens == [len(pcm) - 30000]
    assert await rolling_text(PieceStt("all of it"), pcm, None) == "all of it"


async def test_a_failed_tail_check_has_no_verdict_and_commits_nothing():
    class FailSecond(PieceStt):
        async def transcribe(self, pcm):
            if self.calls == 1:
                self.calls += 1
                raise RuntimeError("busy")
            return await super().transcribe(pcm)
    stt = FailSecond("Open the report and", "then close the file.")
    seconds, ender = await record(stt, (TONE, 1.0), (SILENCE, 1.0), (TONE, 1.0), (SILENCE, 1.0), (TONE, 1.0),
                                  (SILENCE, 6.0))
    assert ender.ready_text() == "Open the report and then close the file."
    assert stt.lens[-1] > 3 * 32000  # the failed stretch was transcribed again with the tail, not lost
