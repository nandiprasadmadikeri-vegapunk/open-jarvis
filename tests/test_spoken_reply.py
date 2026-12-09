"""Completed answers, speech provenance, and audio latency."""
import time

import pytest

from core.jarvisd import event
from features.speakable_reply import completed_speech
from tests.conftest import attach_queue, drain, events, tone


def block(text, *, question=False):
    label = "yes/no question" if question else "answer"
    return f"**Spoken {label}**\n\n{text}"


@pytest.mark.parametrize("answer", [
    "", "I will check the logs.", block("Done, sir."), block("`command`"),
    f"```xml\n{block('The daemon stopped.')}", f"> {block('The daemon stopped.')}",
    block("x" * 601), block("The daemon stopped.") + "\nAdditional text.",
])
def test_missing_invalid_or_generic_summary_is_silent(answer):
    assert completed_speech(answer) == ("", False)


async def test_only_completed_summary_is_spoken_for_the_main_turn(jv):
    jv.publish(event("turn.start", {"voice": True}, session="S1", turn="T1"))
    await drain(jv)
    assert not jv.speech.requests
    answer = "## Deployment\n\nThe full details go here.\n\n" + block("The daemon stopped after its health check failed.")
    jv.publish(event("turn.end", {"voice": True, "answer": answer}, session="S1", turn="T1"))
    await drain(jv)
    assert [r[0] for r in jv.speech.requests] == ["The daemon stopped after its health check failed."]


@pytest.mark.parametrize("flag", ["aborted", "superseded"])
async def test_aborted_or_superseded_turn_is_silent(jv, flag):
    data = {"voice": True, "answer": block("The daemon stopped."), flag: True}
    jv.publish(event("turn.end", data, session="S1", turn="T1"))
    await drain(jv)
    assert not jv.speech.requests


async def test_incomplete_provider_turn_does_not_speak_a_partial_summary(jv):
    data = {"voice": True, "answer": block("The daemon stopped."), "reason": "error"}
    jv.publish(event("turn.end", data, session="S1", turn="T1"))
    await drain(jv)
    assert not jv.speech.requests


async def test_playback_reports_the_audio_path_and_opens_a_pending_question(jv, monkeypatch):
    q = attach_queue(jv)
    jv.registry.update("conversation", enabled=False)
    emitted = []
    emit = jv.emit

    def record(kind, *args, **kwargs):
        emitted.append(kind)
        emit(kind, *args, **kwargs)

    monkeypatch.setattr(jv, "emit", record)
    captured = time.monotonic()
    await jv.hear(tone(), "S1", "wake", 1000, text="Check my build", captured_at=captured)
    incoming = next(e for e in events(q) if e["type"] == "voice.prompt")["data"]
    jv.publish(event("turn.start", {"voice": True, "prompt": "🎙 Check my build", "voice_id": incoming["id"]},
                     session="S1", turn="T1"))
    ts = jv.turns["S1"]["timing"]
    jv.publish(event("turn.end", {"voice": True, "answer": block("Check the latest build?", question=True),
                                 "duration_ms": 315}, session="S1", turn="T1"))
    await drain(jv)
    events(q)
    text, _, meta = jv.speech.requests[-1]
    jv._spoken("Still working.", {"session": "S1"}, {"playback_at": captured})
    assert not [e for e in events(q) if e["type"] in ("timings", "reply.played")]
    assert not jv.expects_confirmation("S1")
    jv._spoken(text, meta, {"playback_at": ts["speech_end"] + 0.95, "speech_queue": 25})
    out = {e["type"]: e["data"] for e in events(q)}
    assert out["timings"]["total"] == 950 and out["timings"]["claude"] == 315
    assert out["timings"]["speech_queue"] == 25 and out["timings"]["endpoint"] > 0
    assert "speech_end" not in out["timings"] and "playback_at" not in out["timings"]
    assert "reply.played" in emitted and jv.expects_confirmation("S1")
    jv.publish(event("turn.start", {"voice": True, "prompt": "🎙 yes"}, session="S1", turn="T2"))
    assert not jv.expects_confirmation("S1")
    await drain(jv)
