import json
import random
from datetime import datetime, timedelta

from core import routines as R

SALT = b"0" * 16


def ev(dt, intent, session="s"):
    return (dt.timestamp(), session, intent)


def weekdays(start, n):
    d = start
    while n:
        if d.weekday() < 5:
            yield d
            n -= 1
        d += timedelta(days=1)


START = datetime(2026, 11, 2)  # a Monday


def test_intent_key_canonical_and_hashed_no_text():
    assert R.intent_key("Hey Jarvis, give me the briefing", SALT) == "briefing"
    assert R.intent_key("what's the weather like", SALT) == "weather"
    k = R.intent_key("open the orb window please", SALT)
    assert k.startswith("h:") and "orb" not in k
    assert k == R.intent_key("please open orb window", SALT)
    assert R.intent_key("um the", SALT) is None


def test_detects_weekday_9am_briefing():
    events = [ev(d.replace(hour=9, minute=random.Random(i).randint(0, 50)), "briefing")
              for i, d in enumerate(weekdays(START, 10))]
    pats = R.analyse(events)["time"]
    assert pats and pats[0]["intent"] == "briefing" and pats[0]["slot"] == "weekdays" and pats[0]["hour"] == 9
    assert not any(p["slot"] in R.DAYS for p in pats)  # single-day duplicates folded into the group
    line = R.offer(pats[0])
    assert "briefing" in line and "around 9 on weekdays" in line and line.endswith("Want it now?")
    assert R.due_time(pats, datetime(2026, 12, 7, 9, 5), set()) == [pats[0]]
    assert R.due_time(pats, datetime(2026, 12, 7, 9, 5), {"briefing"}) == []
    assert R.due_time(pats, datetime(2026, 12, 6, 9, 5), set()) == []  # Sunday


def test_ignores_noise():
    rng = random.Random(7)
    intents = ["weather", "time", "email", "news", "h:aaaa", "h:bbbb", "tasks", "status"]
    events = [ev(START + timedelta(days=rng.randrange(30), hours=rng.randrange(24)), rng.choice(intents),
                 session=str(rng.randrange(3))) for _ in range(120)]
    pats = R.analyse(sorted(events))
    assert pats == {"time": [], "chain": []}


def test_support_thresholds():
    days = list(weekdays(START, 3))
    events = [ev(d.replace(hour=9), "briefing") for d in days]
    assert R.analyse(events)["time"] == []  # 3 days < min_days 4
    days = list(weekdays(START, 10))
    # asked on 4 of 10 weekdays (other days active with other things): support ok, confidence 0.4 < 0.6
    events = [ev(d.replace(hour=9), "briefing") for d in days[:4]] + [ev(d.replace(hour=14), "time") for d in days]
    pats = R.analyse(events)["time"]
    assert not any(p["intent"] == "briefing" for p in pats)
    assert R.analyse(events, {"min_confidence": 0.4})["time"]


def test_markov_chain():
    events = []
    for i, d in enumerate(weekdays(START, 6)):
        t = d.replace(hour=11)
        events += [ev(t, "briefing"), ev(t + timedelta(minutes=2), "calendar")]
    events += [ev(START.replace(hour=20), "briefing"), ev(START.replace(hour=20, minute=1), "news")]
    ch = R.analyse(events)["chain"]
    assert ch[0]["after"] == "briefing" and ch[0]["intent"] == "calendar" and ch[0]["support"] == 6
    assert "After the briefing you usually ask for your calendar" in R.offer(ch[0])
    # too far apart: not a sequence
    far = [ev(d.replace(hour=11), "briefing") for d in weekdays(START, 6)] + \
          [ev(d.replace(hour=12), "calendar") for d in weekdays(START, 6)]
    assert R.analyse(far)["chain"] == []
    # below min_transitions
    assert R.analyse(events[:6])["chain"] == []


def test_learner_background_no_raw_text_and_offer_once(tmp_path):
    clock = [datetime(2026, 12, 8, 9, 10).timestamp()]
    L = R.Learner(tmp_path / "r.db", clock=lambda: clock[0])
    st = L.store()
    for d in weekdays(START, 8):
        st.add(d.replace(hour=9).timestamp(), "x", "briefing")
    L.observe("open the secret orb thing", "sess", dict(R.DEFAULTS))
    L.flush()
    raw = (tmp_path / "r.db").read_bytes()
    assert b"secret" not in raw and b"orb" not in raw
    offers = []
    cfg = {**R.DEFAULTS, "suggest": True}
    L.tick(cfg, offers.append)
    L.tick(cfg, offers.append)
    assert len(offers) == 1 and offers[0]["intent"] == "briefing"


def test_cli_list_and_off(tmp_path, monkeypatch, capsys):
    cfgp = tmp_path / "features.json"
    cfgp.write_text(json.dumps({"features": {"routines": {"enabled": True, "settings": {"suggest": False}}}}))
    monkeypatch.setattr(R, "_config_path", lambda: cfgp)
    monkeypatch.setattr(R, "db_path", lambda: tmp_path / "none.db")
    assert R.cli([]) == 0 and "no strong routines yet" in capsys.readouterr().out
    assert R.cli(["off"]) == 0
    assert json.loads(cfgp.read_text())["features"]["routines"]["enabled"] is False
    assert R.cli(["suggest", "on"]) == 0
    assert json.loads(cfgp.read_text())["features"]["routines"]["settings"]["suggest"] is True
    assert R.cli(["bogus"]) == 2


def test_live_config_learning_on_suggest_off():
    from tests.conftest import ROOT
    e = json.loads((ROOT / "config" / "features.json").read_text())["features"]["routines"]
    assert e["enabled"] is True and e["settings"]["suggest"] is False
