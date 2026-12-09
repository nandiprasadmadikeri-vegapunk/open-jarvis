"""Barge-in (Phase 2b): with AEC on, only the owner's voice cuts into Jarvis's playback; without it, only the
wake model at a raised bar. Fakes for every model; core/self_echo.py marks the playback."""
import pytest

import features.always_listen as al
from core import aec, self_echo
from tests.conftest import attach_queue, drain
from tests.test_always_listen import SILENCE, SPEECH, TONE, FakeDetector, listener, prompts, stream

LINE = "Very good, sir. The report is ready and on your screen now."


@pytest.fixture(autouse=True)
def clean():
    self_echo.reset()
    aec.state.update(on=False, module=None, error=None)
    yield
    self_echo.reset()
    aec.state.update(on=False, module=None, error=None)


@pytest.fixture
def aec_on():
    aec.state["on"] = True


async def barge(lis, jv, text, score=0.9):
    lis.verifier.scores.append(score)
    lis.stt.texts.append(text)
    await lis.route(SPEECH, False, None, 1000, barge=True)
    await drain(jv)


@pytest.mark.parametrize("text", ["stop", "Wait.", "Jarvis, stop.", "stop, please", "Hey Jarvis, wait"])
async def test_stop_words_kill_playback_and_send_nothing(jv, aec_on, text):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    await barge(lis, jv, text)
    assert jv.speech.stopped == 1 and prompts(q) == []


async def test_three_words_kill_playback_and_are_sent(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    await barge(lis, jv, "Jarvis, actually open the dashboard")
    assert jv.speech.stopped == 1 and [p["text"] for p in prompts(q)] == ["actually open the dashboard"]


async def test_nameless_speech_over_playback_does_not_interrupt(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    await barge(lis, jv, "actually open the dashboard")  # no name: not addressed to Jarvis
    assert jv.speech.stopped == 0 and prompts(q) == []


async def test_two_words_do_not_interrupt(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    await barge(lis, jv, "yeah okay")
    await barge(lis, jv, "sounds good")
    assert jv.speech.stopped == 0 and prompts(q) == []


async def test_non_owner_never_interrupts_and_is_not_transcribed(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    await barge(lis, jv, "stop", score=0.1)
    await barge(lis, jv, "please open the dashboard now", score=0.1)
    assert jv.speech.stopped == 0 and prompts(q) == [] and lis.stt.calls == 0


async def test_self_echo_text_is_never_sent_or_a_stop(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    self_echo.spoke(LINE)
    await barge(lis, jv, "The report is ready and on your screen now.")
    self_echo.spoke("Stop.")  # Jarvis itself said "stop": hearing it back is not the owner's stop
    await barge(lis, jv, "stop")
    assert jv.speech.stopped == 0 and prompts(q) == []


async def test_paused_ignores_a_command_but_still_stops(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    lis.paused = True
    await barge(lis, jv, "open the dashboard please")
    assert jv.speech.stopped == 0 and prompts(q) == []
    await barge(lis, jv, "stop")
    assert jv.speech.stopped == 1


async def test_live_loop_with_aec_listens_through_playback(jv, aec_on):
    q = attach_queue(jv)
    lis, _ = listener(jv, silence_s=0.5)
    self_echo.external(LINE, 60)  # Jarvis is speaking for the whole stream
    lis.stt.texts.append("Jarvis, no wait, open the other file")
    await lis.run(stream((SILENCE, 0.8), (TONE, 1.0), (SILENCE, 1.0)))
    await drain(jv)
    assert jv.speech.stopped == 1 and [p["text"] for p in prompts(q)] == ["no wait, open the other file"]


async def test_live_loop_without_aec_keeps_suspending(jv):
    q = attach_queue(jv)
    lis, _ = listener(jv, silence_s=0.5)
    self_echo.external(LINE, 60)
    lis.stt.texts.append("no wait, open the other file")
    await lis.run(stream((SILENCE, 0.8), (TONE, 1.0), (SILENCE, 1.0)))
    await drain(jv)
    assert jv.speech.stopped == 0 and prompts(q) == [] and lis.stt.calls == 0


async def test_without_aec_only_a_strong_wake_hit_stops(jv):
    lis, _ = listener(jv, detector=FakeDetector(fire_at={5}))
    self_echo.external(LINE, 60)
    await lis.run(stream((TONE, 1.0)))
    await drain(jv)
    assert jv.speech.stopped == 1

    class Weak(FakeDetector):
        def score(self, frame):
            return 0.8  # above the wake bar (0.7), under the barge bar (0.9)
    lis2, _ = listener(jv, detector=Weak())
    await lis2.run(stream((TONE, 1.0)))
    await drain(jv)
    assert jv.speech.stopped == 1


def test_stop_word_table():
    assert al.is_barge_stop("Jarvis, stop!") and al.is_barge_stop("wait")
    assert not al.is_barge_stop("stop the build") and not al.is_barge_stop("") and not al.is_barge_stop("jarvis")
