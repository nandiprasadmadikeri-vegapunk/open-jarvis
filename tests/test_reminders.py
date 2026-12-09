import asyncio
import os
import stat
from datetime import datetime

import pytest

from core import reminders as R
from core.jarvisd import event
from core.speech import SpeechQueue
from features import reminders as F
from tests.conftest import attach_queue, drain, events
from tests.test_speech import FakePlayer

IST = R.IST
NOW = datetime(2026, 11, 27, 23, 50, tzinfo=IST)  # ten to midnight, IST


def at(text):
    w = R.parse_when(text, NOW)
    return w and (datetime.fromtimestamp(w.due, IST).strftime("%d %H:%M:%S"), w.kind, w.seconds)


@pytest.mark.parametrize("text, want", [
    ("in 20 minutes", ("28 00:10:00", "reminder", 0)),            # across midnight, IST
    ("5-minute timer", ("27 23:55:00", "timer", 300)),
    ("a ten second timer", ("27 23:50:10", "timer", 10)),
    ("timer for 2 minutes", ("27 23:52:00", "timer", 120)),
    ("at 6 pm", ("28 18:00:00", "reminder", 0)),                  # passed today: tomorrow
    ("at 11:55 pm", ("27 23:55:00", "reminder", 0)),
    ("at 12:10 am", ("28 00:10:00", "reminder", 0)),
    ("tomorrow at 9", ("28 09:00:00", "reminder", 0)),
    ("tomorrow at 930 AM", ("28 09:30:00", "reminder", 0)),
    ("at 1230pm", ("28 12:30:00", "reminder", 0)),
    ("in an hour and a half", ("28 01:20:00", "reminder", 0)),
    ("in half an hour", ("28 00:20:00", "reminder", 0)),
    ("in twenty-five minutes", ("28 00:15:00", "reminder", 0)),
    ("in 1 hour and 30 minutes", ("28 01:20:00", "reminder", 0)),
])
def test_parse_cases(text, want):
    assert at(text) == want


@pytest.mark.parametrize("text", ["", "whenever", "in a bit", "at 25", "at 6:75 pm", "later today",
                                  "next week", "today at 9 am", "in minutes", "soon timer"])
def test_parse_rejects_rather_than_guesses(text):
    assert R.parse_when(text, NOW) is None


def test_store_round_trip_mode_and_atomic(tmp_path, monkeypatch):
    s = R.Store(tmp_path / "reminders.json")
    r = s.add("call the bank", R.parse_when("in 20 minutes", NOW), now=NOW.timestamp())
    assert set(r) >= {"id", "text", "due", "created", "kind", "state"}
    assert s.pending() == [r]
    assert stat.S_IMODE(os.stat(s.path).st_mode) == 0o600
    calls = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (calls.append((a, b)), real(a, b)))
    s.mark({r["id"]}, "fired")
    assert calls and str(calls[0][1]) == str(s.path) and calls[0][0] != s.path
    assert s.pending() == [] and not list(tmp_path.glob(".*.tmp"))


async def test_late_versus_missed_on_restart(jv, tmp_path):
    s = R.Store(tmp_path / "r.json")
    now = NOW.timestamp()
    w = lambda ago: R.When(now - ago, "reminder")
    s.add("stretch", w(300))          # 5 min overdue: a little late
    s.add("water the plants", w(3600))  # an hour: missed
    s.add("feed the cat", w(7200))
    q = attach_queue(jv)
    F.startup(jv, s, now)
    toasts = [e["data"]["text"] for e in events(q) if e["type"] == "ui.toast"]
    assert toasts == ["Sir, a little late, a reminder: stretch.",
                      "While I was off, you missed two reminders: feed the cat; water the plants."]  # oldest first
    assert s.pending() == []
    assert sorted(r["state"] for r in s.load()) == ["fired", "missed", "missed"]


async def test_mute_is_toast_only_sleep_still_speaks(jv, tmp_path):
    s = R.Store(tmp_path / "r.json")
    q = attach_queue(jv)
    s.add("", R.When(NOW.timestamp() - 1, "timer", 300))
    jv.muted = True
    F.fire_due(jv, s, NOW.timestamp())
    await drain(jv)
    assert jv.speech.requests == []
    assert [e["data"]["text"] for e in events(q) if e["type"] == "ui.toast"] == ["Sir, your five-minute timer is done."]
    jv.muted = False
    jv.listen_stats["paused"] = True  # "go to sleep": listening paused, reminders still speak
    s.add("call the bank", R.When(NOW.timestamp() - 1, "reminder"))
    F.fire_due(jv, s, NOW.timestamp())
    await drain(jv)
    assert [(t, p) for t, p, _ in jv.speech.requests] == [("Sir, a reminder: call the bank.", "reminder")]


def make_queue(delay=0.02, chunks=5):
    log, spoken = [], []

    async def synth(text, meta):
        for i in range(chunks):
            await asyncio.sleep(delay)
            yield b"x"
    q = SpeechQueue(synth, lambda: FakePlayer(log), on_spoken=lambda t, m, s: spoken.append(t), stale_s=0.01)
    return q, log, spoken


async def idle(q):
    for _ in range(300):
        await asyncio.sleep(0.01)
        if not q.busy():
            return


async def test_reminder_waits_for_the_reply_line_then_beats_queued_replies():
    q, log, spoken = make_queue()
    t = asyncio.ensure_future(q.run())
    q.request("reply A", "reply")
    await asyncio.sleep(0.03)
    q.request("reply B", "reply")
    q.request("old narration", "narration")
    q.request("reminder", "reminder")
    await idle(q)
    t.cancel()
    assert ("kill",) not in log  # reply A finished
    assert spoken == ["reply A", "reminder", "reply B"]  # never stale-dropped; narration is


async def test_reminder_cuts_a_long_line_after_the_wait_and_never_cuts_guard():
    q, log, spoken = make_queue(delay=0.05, chunks=10)
    q.reminder_wait_s = 0.1
    t = asyncio.ensure_future(q.run())
    q.request("long reply", "reply")
    await asyncio.sleep(0.03)
    q.request("reminder", "reminder")
    await idle(q)
    assert spoken == ["reminder"] and ("kill",) in log
    log.clear()
    q.request("guard question", "guard")
    await asyncio.sleep(0.03)
    q.request("reminder 2", "reminder")
    await idle(q)
    t.cancel()
    assert spoken == ["reminder", "guard question", "reminder 2"] and ("kill",) not in log


def test_cancel_by_match_and_ambiguous_asks_which(tmp_path):
    s = R.Store(tmp_path / "r.json")
    w = R.parse_when("in 20 minutes", NOW)
    s.add("call the bank", w)
    s.add("call mum", w)
    res = s.cancel("call")
    assert res["ambiguous"] and res["line1"].startswith("Which one, sir:") and len(s.pending()) == 2
    res = s.cancel("Bank")
    assert res["ok"] and res["line1"] == "Cancelled the call the bank reminder, sir."
    assert [r["text"] for r in s.pending()] == ["call mum"]
    assert s.cancel("dentist")["line1"] == "I found no reminder like that, sir."


async def test_loop_fires_a_reminder_added_while_sleeping(jv, monkeypatch, tmp_path):
    monkeypatch.setattr(F, "HOME", tmp_path)
    task = asyncio.ensure_future(F.run(jv))
    await asyncio.sleep(0.05)
    R.Store(tmp_path / "reminders.json").add("tea", R.When(__import__("time").time() + 0.1, "reminder"))
    jv.reminders_changed.set()
    await asyncio.sleep(0.4)
    await drain(jv)
    task.cancel()
    assert ("Sir, a reminder: tea.", "reminder") in [(t, p) for t, p, _ in jv.speech.requests]


def templates():
    r = {"kind": "reminder", "text": "call the bank", "due": NOW.timestamp(), "seconds": 0}
    tm = {"kind": "timer", "text": "", "due": NOW.timestamp(), "seconds": 300}
    from core import memory as M
    return [R.line_set(r, now=NOW.timestamp()), R.line_set(tm), R.line_fire(r), R.line_fire(tm),
            R.line_fire(r, late=True), R.line_list([r, tm, r]), R.line_cancel(r), R.line_unclear(),
            R.line_missed([r, r, r, r]), R.line_which([r, r]), R.line_none(),
            M.line_noted("my locker code is in the blue notebook"), M.line_recall("the car is on level 3"),
            M.line_nothing(), M.line_echo("the car is on level 3"), M.line_forgotten(), M.line_refused()]


def test_templates_short_and_never_say_agent():
    assert R.line_set({"kind": "reminder", "text": "call the bank", "due":
                       NOW.replace(hour=15, minute=40).timestamp(), "seconds": 0},
                      now=NOW.replace(hour=12).timestamp()) == "Reminder set, sir: call the bank at 3:40."
    assert R.line_set({"kind": "timer", "text": "", "seconds": 300}) == "Five-minute timer running, sir."
    for line in templates():
        assert len(line.split()) < 25, line
        assert "agent" not in line.lower(), line
    assert F.SYSTEM and "agent" not in F.SYSTEM.lower()


async def test_reminders_route_add_list_cancel(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as d
    monkeypatch.setattr(d, "HOME", tmp_path)
    async with TestClient(TestServer(d.make_app(jv))) as c:
        r = await (await c.post("/reminders", json={"when": "whenever", "text": "x"})).json()
        assert r["line1"] == "I couldn't work out when, sir. Could you say a time?"
        r = await (await c.post("/reminders", json={"when": "in 20 minutes", "text": "call the bank"})).json()
        assert r["ok"] and r["line1"].startswith("Reminder set, sir: call the bank at ")
        r = await (await c.get("/reminders")).json()
        assert r["line1"].startswith("You have one reminder, sir: call the bank")
        r = await (await c.delete("/reminders", json={"query": "bank"})).json()
        assert r["line1"] == "Cancelled the call the bank reminder, sir."
    assert stat.S_IMODE(os.stat(tmp_path / "reminders.json").st_mode) == 0o600
