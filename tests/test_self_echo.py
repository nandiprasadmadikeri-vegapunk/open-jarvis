"""Jarvis never takes its own voice as a command (bug 2026-11-27: the guard question plus "That's done, sir."
came back as a voice prompt). core/self_echo.py and its use in always_listen, the wake word and hear()."""
import asyncio

import pytest

import features.always_listen as al
import features.wake_word as wake
from core import self_echo
from core.speech import PcmPlayer, SpeechQueue
from tests.conftest import attach_queue, drain, events
from tests.test_always_listen import SILENCE, TONE, FakeDetector, listener, prompts, say, stream

GUARD = "Sir, that would run a command I could not fully read. Say confirm to go ahead."
HEARD = "Sir, that would run a command I could not fully read. Say confirm to go ahead. That's done, sir."


class Now:
    def __init__(self, t=500.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def now(monkeypatch):
    c = Now()
    monkeypatch.setattr(self_echo, "clock", c)
    return c


# ---- 1. suspension: any Jarvis audio, by any path -------------------------------------------
async def test_any_player_counts_as_playing_even_outside_the_speech_queue(jv, tmp_path):
    p = PcmPlayer(16000, argv=["sh", "-c", f"cat > {tmp_path / 'out'}"])  # as the doctor's own player
    await p.start()
    lis, _ = listener(jv, detector=FakeDetector())
    assert self_echo.playing() and lis.suspended() == "speaking"
    await p.finish()
    assert not self_echo.playing()


async def test_suspended_while_a_span_plays_with_no_counter_or_queue(jv, now):
    lis, _ = listener(jv, detector=FakeDetector())
    self_echo.started()  # PcmPlayer.active == 0 and the queue idle: only the span says it plays
    assert PcmPlayer.active == 0 and not jv.speech.busy()
    await lis.run(stream((TONE, 1.0), (SILENCE, 2.0)))
    assert lis.verifier.calls == 0 and jv.listen_stats["suspended"] == "speaking"


# ---- 2. an utterance that overlapped playback, even partly, is discarded --------------------
async def test_an_utterance_overlapping_playback_is_dropped(jv, monkeypatch, caplog):
    caplog.set_level("INFO", logger="jarvis")
    monkeypatch.setattr(al.Listener, "suspended", lambda self: "")  # only the overlap check is under test
    lis, _ = listener(jv, detector=FakeDetector())
    lis.stt.texts.append("some words that should never be sent")

    async def frames():
        async for f in stream((SILENCE, 1.0), (TONE, 0.5)):
            yield f
        self_echo.ended(self_echo.started())  # Jarvis played a line mid-utterance
        async for f in stream((TONE, 0.5), (SILENCE, 2.0)):
            yield f

    q = attach_queue(jv)
    await lis.run(frames())
    await drain(jv)
    assert lis.verifier.calls == 0 and prompts(q) == []
    assert any("action=overlap" in r.getMessage() for r in caplog.records)


async def test_an_utterance_after_playback_and_its_tail_is_routed(jv, monkeypatch, now):
    monkeypatch.setattr(al.Listener, "suspended", lambda self: "")
    span = self_echo.started()
    now.t += 2.0
    self_echo.ended(span)
    now.t += 1.0  # past the 0.6 s tail
    lis, _ = listener(jv, detector=FakeDetector())
    lis.stt.texts.append("Jarvis, show me the logs")
    q = attach_queue(jv)
    await lis.run(stream((SILENCE, 1.0), (TONE, 1.0), (SILENCE, 2.0)))
    await drain(jv)
    assert [p["text"] for p in prompts(q)] == ["show me the logs"]


async def test_hear_drops_a_recording_that_playback_overlapped(jv, now):
    q = attach_queue(jv)
    t0 = now.t
    now.t += 1.0
    self_echo.ended(self_echo.started())  # the guard question started after the wake recording did
    now.t += 1.0
    await jv.hear(b"\x10\x27" * 16000, "S1", "wake", 2000, text="run the tests", started=t0)
    assert prompts(q) == []


async def test_conversation_opening_right_after_a_reply_is_not_an_overlap(jv, now):
    span = self_echo.started()
    now.t += 1.0
    self_echo.ended(span)
    now.t += 0.4  # conversation mode reopens the mic 0.4 s after a reply, by design
    assert not self_echo.overlaps(now.t, tail=0.0) and self_echo.overlaps(now.t)


# ---- 3. a 0.6 s tail guard after playback ends ----------------------------------------------
def test_tail_guard_after_playback_ends(jv, now):
    lis, _ = listener(jv, detector=FakeDetector())
    span = self_echo.started()
    now.t += 1.0
    self_echo.ended(span)
    assert self_echo.TAIL_S == 0.6
    now.t += 0.5
    assert lis.suspended() == "echo-tail"
    now.t += 0.2
    assert lis.suspended() == ""


async def test_wake_word_is_suspended_in_the_tail_too(jv, now):
    det = FakeDetector(fire_at={1})
    self_echo.ended(self_echo.started())
    await wake.listen(jv, stream((TONE, 0.4)), det)
    assert det.n == 0 and jv.wake_stats["suspended"] == "echo-tail"


# ---- 4. a transcript of a line spoken in the last 30 s is discarded -------------------------
@pytest.mark.parametrize("heard", [HEARD, "Done, sir.", "done sir", GUARD.lower(),
                                   "that would run a command I could not fully read",
                                   "Sir that would run the command I could not fully read say confirm to go ahead"])
def test_echoes_match_recent_lines(now, heard):
    self_echo.spoke(GUARD)
    self_echo.spoke("That's done, sir.")
    assert self_echo.echoes(heard)


@pytest.mark.parametrize("heard", ["confirm", "Confirm.", "go ahead", "yes go ahead", "open the release notes",
                                   "what did you say about the command"])
def test_the_owners_own_answers_are_not_echoes(now, heard):
    self_echo.spoke(GUARD)
    self_echo.spoke("That's done, sir.")
    assert not self_echo.echoes(heard)


def test_lines_expire_after_30_s(now):
    self_echo.spoke("That's done, sir.")
    now.t += 29
    assert self_echo.echoes("Done, sir.")
    now.t += 2
    assert not self_echo.echoes("Done, sir.")


async def test_the_speech_queue_records_every_line_it_plays(now):
    class Player:
        async def start(self): ...
        async def write(self, chunk): ...
        async def finish(self): ...
        def kill(self): ...

    async def synth(text, meta):
        yield b"\0\0"

    q = SpeechQueue(synth, Player)
    task = asyncio.ensure_future(q.run())
    q.request(GUARD, "guard")
    q.request("That's done, sir.", "narration")
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    assert self_echo.echoes(HEARD)


async def test_owner_route_drops_an_echo_and_logs_no_words(jv, caplog):
    caplog.set_level("INFO", logger="jarvis")
    q = attach_queue(jv)
    lis, _ = listener(jv)
    self_echo.spoke(GUARD)
    self_echo.spoke("That's done, sir.")
    await say(lis, jv, HEARD, score=0.71)
    await say(lis, jv, "Jarvis, confirm the release")
    assert [p["text"] for p in prompts(q)] == ["confirm the release"]
    log = " ".join(r.getMessage() for r in caplog.records)
    assert "listen echo score=0.710" in log and "action=dropped-echo" in log
    assert "fully read" not in log and "done" not in log.lower().replace("dropped", "")


@pytest.mark.parametrize("source", ["wake", "talk", "conversation", "owner"])
async def test_hear_drops_an_echo_from_any_source(jv, source):
    q = attach_queue(jv)
    self_echo.spoke("Done, sir.")
    await jv.hear(b"\x10\x27" * 16000, "S1", source, 900, text="Done, sir.")
    assert prompts(q) == [] and jv.state == "idle"


# ---- 5. what the TTS voice scored against the owner profile ---------------------------------
async def test_the_echo_score_is_kept_for_status(jv):
    lis, _ = listener(jv)
    self_echo.spoke("Done, sir.")
    await say(lis, jv, "Done, sir.", score=0.64)
    assert jv.listen_stats["last_echo_score"] == 0.64 and jv.listen_stats["echoes"] == 1
    assert jv.listen_stats["last_owner_score"] is None


# ---- 6. playback by another process (bug 2026-11-27: a test script's TTS line was sent twice as a prompt) ---
LINE = "Very good, sir. The report is ready and on your screen now."


async def test_external_playback_counts_as_playing_and_its_words_are_echoes(jv, now):
    self_echo.external(LINE, 3.5)
    lis, _ = listener(jv, detector=FakeDetector())
    assert self_echo.playing() and lis.suspended() == "speaking"
    now.t += 4.0
    assert not self_echo.playing() and self_echo.quiet_for() < self_echo.TAIL_S
    assert self_echo.echoes("Very good sir, the report is ready and on your screen now")


async def test_conversation_recording_of_an_announced_playback_is_never_sent(jv, now):
    q = attach_queue(jv)
    t0 = now.t
    self_echo.external(LINE, 3.5)
    now.t += 5.0
    await jv.hear(b"\x10\x27" * 16000, "S1", "conversation", 4800, text=LINE, started=t0)
    assert prompts(q) == []


async def test_announce_reaches_jarvisd_over_its_socket(jv, now, tmp_path):
    from aiohttp import web
    from core.jarvisd import make_app
    runner = web.AppRunner(make_app(jv))
    await runner.setup()
    sock = tmp_path / "j.sock"
    await web.UnixSite(runner, str(sock)).start()
    try:
        ok = await asyncio.to_thread(self_echo.announce, LINE, 3.5, sock)
        assert ok and self_echo.playing() and self_echo.echoes(LINE)
    finally:
        await runner.cleanup()


def test_announce_without_jarvisd_is_harmless(tmp_path):
    assert self_echo.announce(LINE, 1.0, tmp_path / "missing.sock") is False


def test_cli_preview_announces_before_it_plays(monkeypatch):
    import core.cli as cli
    calls = []
    monkeypatch.setattr(self_echo, "announce", lambda text, s: calls.append(("announce", text, s)))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: calls.append(("play",)))
    cli._play(b"\0\0" * 24000, 24000, text=LINE)
    assert calls == [("announce", LINE, 1.0), ("play",)]


# ---- 7. the owner's own command is not an echo just because it contains a short line Jarvis said (2026-11-29) ----
OWNER_CMD = "done sir now show me the build for the release"  # 10 words, contains Jarvis's "Done, sir."


async def test_owner_speech_outside_playback_passes_with_an_owner_score(jv, now):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    self_echo.spoke("Done, sir.")
    await say(lis, jv, "Jarvis, " + OWNER_CMD, score=0.62)
    await say(lis, jv, "Jarvis, Sir, is the report done, and is the build green", score=0.65)
    assert [p["text"] for p in prompts(q)] == [OWNER_CMD, "Sir, is the report done, and is the build green"]
    assert jv.listen_stats.get("echoes", 0) == 0


async def test_jarvis_own_line_during_playback_is_still_dropped(jv, now):
    q = attach_queue(jv)
    t0 = now.t
    self_echo.spoke(LINE)
    span = self_echo.started()  # the line plays while the recording runs
    now.t += 2.0
    self_echo.ended(span)
    await jv.hear(b"\x10\x27" * 16000, "S1", "owner", 2000, text=LINE, started=t0)
    assert prompts(q) == []


@pytest.mark.parametrize("heard", [LINE, "very good sir the report is ready and on your screen now"])
async def test_an_echo_of_a_recent_line_is_still_dropped_with_an_owner_score(jv, now, heard):
    q = attach_queue(jv)
    lis, _ = listener(jv)
    self_echo.spoke(LINE)
    await say(lis, jv, heard, score=0.68)
    assert prompts(q) == [] and jv.listen_stats["echoes"] == 1


async def test_a_non_owner_voice_is_still_ignored(jv, now, caplog):
    caplog.set_level("INFO", logger="jarvis")
    q = attach_queue(jv)
    lis, _ = listener(jv)
    self_echo.spoke(LINE)
    await say(lis, jv, OWNER_CMD, score=0.05)
    await say(lis, jv, LINE, score=0.05)
    assert prompts(q) == []
    assert "action=ignored" in " ".join(r.getMessage() for r in caplog.records)
