import asyncio

import pytest

import features.narration as nar
from core.jarvisd import event


@pytest.fixture
def nj(jv, monkeypatch):
    monkeypatch.setattr(nar, "GROUP_S", 0.01)
    monkeypatch.setattr(nar, "TICK_S", 0.01)
    jv.registry.update("narration", enabled=True, settings={"still_working_s": 0.05, "repeat_s": 0.3})
    return jv


def said(j):
    return [(t, p) for t, p, _ in j.speech.requests]


async def settle(j, s=0.05):
    await asyncio.sleep(s)
    for _ in range(20):
        if not j.tasks:
            return
        await asyncio.sleep(0.01)


def voice_turn(j, sid="S1", voice=True):
    j.publish(event("turn.start", {"voice": voice}, session=sid, turn="T1"))


def test_lines_are_short_templates_and_numbers_are_words():
    assert nar.dispatch_line(1, "sir") == "On it, sir."
    assert nar.dispatch_line(3, "sir") == "On it, sir. Working on three things at once."
    assert nar.dispatch_line(12, "sir") == "On it, sir. Working on 12 things at once."
    assert nar.done_line(1, False, "sir") == "That's done, sir."
    assert nar.done_line(1, True, "sir") == "That one was stopped, sir."
    assert nar.done_line(2, False, "sir") == "That's done, sir."
    assert nar.still_line("sir") == "Still working on it, sir."
    assert nar.FEATURE.enabled_by_default and nar.FEATURE.settings == {"still_working_s": 12, "repeat_s": 30}


def test_no_spoken_line_ever_mentions_agents():
    lines = [nar.dispatch_line(n, "sir") for n in (0, 1, 2, 3, 12)]
    lines += [nar.done_line(n, a, "sir") for n in (1, 2, 3) for a in (False, True)]
    lines.append(nar.still_line("sir"))
    assert all("agent" not in t.lower() for t in lines), lines


async def test_one_dispatch_and_a_parallel_step(nj):
    voice_turn(nj)
    nj.publish(event("agent.dispatch", {"agent_id": "a1", "subagent_type": "Explore", "n_in_step": 1}, session="S1"))
    await settle(nj)
    for i in (1, 2, 3):
        nj.publish(event("agent.dispatch", {"agent_id": f"b{i}", "subagent_type": "x", "n_in_step": i}, session="S1"))
    await settle(nj)
    assert said(nj) == [("On it, sir.", "narration"),
                        ("On it, sir. Working on three things at once.", "narration")]


async def test_finish_is_announced_without_the_report(nj):
    voice_turn(nj)
    nj.publish(event("agent.dispatch", {"agent_id": "a1", "n_in_step": 1}, session="S1"))
    await settle(nj)
    nj.publish(event("turn.end", {"voice": True, "answer": "Sent."}, session="S1"))
    nj.publish(event("agent.done", {"agent_id": "a1", "aborted": False}, session="S1"))
    await settle(nj)
    nj.publish(event("agent.done", {"agent_id": "zz", "aborted": True}, session="S1"))
    await settle(nj)
    lines = [t for t, p in said(nj) if p == "narration"]
    assert lines[-2:] == ["That's done, sir.", "That one was stopped, sir."]


async def test_an_agent_sent_from_a_voice_turn_is_announced_after_a_typed_turn_started(nj):
    # The finish lands after another (typed, or the engine's own notice) turn began: the agent's own turn decides.
    voice_turn(nj)
    nj.publish(event("agent.dispatch", {"agent_id": "a1", "n_in_step": 1}, session="S1"))
    await settle(nj)
    voice_turn(nj, voice=False)
    nj.publish(event("agent.done", {"agent_id": "a1", "aborted": False}, session="S1"))
    await settle(nj)
    assert said(nj)[-1] == ("That's done, sir.", "narration")


async def test_typed_sessions_stay_quiet_unless_speak_typed_is_on(nj):
    voice_turn(nj, voice=False)
    nj.publish(event("agent.dispatch", {"agent_id": "a1", "n_in_step": 1}, session="S1"))
    await settle(nj)
    assert said(nj) == []
    nj.registry.update("speak_typed", enabled=True)
    nj.publish(event("agent.dispatch", {"agent_id": "a2", "n_in_step": 1}, session="S1"))
    await settle(nj)
    assert [t for t, _ in said(nj)] == ["On it, sir."]


@pytest.mark.parametrize("busy", ["recording", "listening", "transcribing", "muted", "voice_off"])
async def test_dropped_while_the_user_talks_or_voice_is_off(nj, busy):
    voice_turn(nj)
    if busy == "recording":
        nj.audio.recording = True
    elif busy == "muted":
        nj.muted = True
    elif busy == "voice_off":
        nj.registry.update("voice_out", enabled=False)
    else:
        nj.state = busy
    nj.publish(event("agent.dispatch", {"agent_id": "a1", "n_in_step": 1}, session="S1"))
    await settle(nj)
    nj.audio.recording, nj.muted, nj.state = False, False, "idle"
    await settle(nj)
    assert said(nj) == []  # dropped, never delayed until later


async def test_a_long_main_tool_call_gets_one_still_working_per_repeat(nj):
    voice_turn(nj)
    nar.state(nj).quiet_since = 0
    nj.publish(event("tool.pre", {"tool": "Bash"}, session="S1", turn="T1"))
    await asyncio.sleep(0.25)  # longer than still_working_s, shorter than repeat_s
    still = [t for t, _ in said(nj) if t.startswith("Still")]
    assert still == ["Still working on it, sir."]
    nj.publish(event("tool.post", {"tool": "Bash", "duration_ms": 250, "is_error": False}, session="S1"))
    await settle(nj)
    assert not nar.state(nj).open_tools.get("S1") and "S1" not in nar.state(nj).watchers


async def test_short_tool_calls_and_subagent_calls_are_never_narrated(nj):
    voice_turn(nj)
    nar.state(nj).quiet_since = 0
    nj.publish(event("tool.pre", {"tool": "Read"}, session="S1"))
    nj.publish(event("tool.post", {"tool": "Read", "duration_ms": 3, "is_error": False}, session="S1"))
    nj.publish(event("tool.pre", {"tool": "Bash", "agent_id": "a1"}, session="S1"))
    await asyncio.sleep(0.2)
    assert said(nj) == []


async def test_still_working_waits_for_quiet(nj):
    voice_turn(nj)
    nj.publish(event("tool.pre", {"tool": "Bash"}, session="S1"))
    for _ in range(10):  # something is said every 20 ms: never quiet for still_working_s
        nj.publish(event("speech.spoken", {"text": "x"}, session="S1"))
        await asyncio.sleep(0.02)
    assert not [t for t, _ in said(nj) if t.startswith("Still")]
    nj.publish(event("turn.end", {"voice": True, "answer": ""}, session="S1"))
    await settle(nj)
