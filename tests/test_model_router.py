"""Model router: core/model_router.py, features/model_router.py, the router table in core/usage.py."""
import asyncio
import sqlite3

import pytest

from core import model_router as MR
from core import usage


@pytest.fixture(scope="module")
def clf():
    return MR.Classifier(None).fit(*MR.load_seed())  # cheap features only: no model download in tests


def test_seed_is_balanced_and_valid():
    texts, labels = MR.load_seed()
    assert len(texts) >= 60 and set(labels) == set(MR.LABELS)


def test_cheap_classifier_fits_seed(clf):
    texts, labels = MR.load_seed()
    acc = sum(clf.predict(t) == y for t, y in zip(texts, labels)) / len(texts)
    assert acc >= 0.7


def test_obvious_cases(clf):
    assert clf.predict("what's the time") == "simple"
    assert MR.route("design and implement a migration plan across three services with tests", clf=clf)["label"] == "hard"


@pytest.mark.parametrize("text", [
    "fix the typo in the readme", "commit that", "push to main", "deploy it", "delete the old logs",
    "restart the daemon", "open a pull request", "edit the config", "send an email to Ravi",
])
def test_floor_never_below_sonnet(clf, text):
    d = MR.route(text, clf=clf)
    assert d["floor"] and d["label"] in ("normal", "hard") and "haiku" not in d["model"]


def test_floor_not_hit_by_chat():
    assert not MR.needs_floor("what's the weather like")


def test_first_paragraph_strips_mic_and_context(clf):
    assert MR.first_paragraph("\U0001F399 what's the time\n\n<context>git push now</context>") == "what's the time"
    assert not MR.route("\U0001F399 what's the time\n\nquoted: git push", clf=clf)["floor"]


def test_models_from_settings(clf):
    d = MR.route("what's the time", {"models": {"simple": "x-small"}}, clf=clf)
    assert d["model"] == "x-small"


def test_embedding_path_with_fake_embed():
    import numpy as np
    fake = lambda texts: np.stack([np.ones(4) * (len(t) % 3) for t in texts]).astype(np.float32)
    c = MR.Classifier(fake).fit(*MR.load_seed())
    assert c.predict("what's the time") in MR.LABELS


def test_write_route_ledger(tmp_path):
    db = tmp_path / "usage.db"
    usage.write_route({"ts": 1.0, "turn": "t1", "voice": 1, "mode": "shadow", "label": "normal",
                       "raw_label": "simple", "model": "claude-sonnet-5-5", "floor": 1, "confidence": 0.6}, db)
    row = sqlite3.connect(db).execute("SELECT turn, label, raw_label, model, floor FROM router").fetchone()
    assert row == ("t1", "normal", "simple", "claude-sonnet-5-5", 1)


class _Reg:
    def __init__(self, enabled, mode):
        self.e, self.mode, self.features = enabled, mode, {"model_router": None}

    def enabled(self, fid):
        return self.e

    def settings(self, fid):
        return {"mode": self.mode}


class _J:
    def __init__(self, enabled=True, mode="shadow"):
        import logging
        self.registry, self.log = _Reg(enabled, mode), logging.getLogger("t")


@pytest.mark.parametrize("mode,expect", [("shadow", None), ("enforce", "claude-sonnet-5-5")])
def test_feature_shadow_logs_enforce_keeps(monkeypatch, tmp_path, clf, mode, expect):
    from features import model_router as F
    monkeypatch.setattr(MR, "_shared", clf)
    monkeypatch.setattr(usage, "db_path", lambda: tmp_path / "usage.db")
    j = _J(mode=mode)
    ev = {"type": "turn.start", "session": "s", "turn": "t9", "data": {"voice": True, "prompt": "\U0001F399 commit that"}}
    asyncio.run(F.on_turn_start(j, ev))
    rows = sqlite3.connect(tmp_path / "usage.db").execute("SELECT mode, model FROM router").fetchall()
    assert rows == [(mode, "claude-sonnet-5-5")]
    got = F.decision(j, "t9")
    assert (got and got["model"]) == expect if expect else got is None


def test_feature_skips_typed_and_disabled(monkeypatch, tmp_path, clf):
    from features import model_router as F
    monkeypatch.setattr(MR, "_shared", clf)
    monkeypatch.setattr(usage, "db_path", lambda: tmp_path / "usage.db")
    j = _J(mode="enforce")
    asyncio.run(F.on_turn_start(j, {"turn": "t", "data": {"voice": False, "prompt": "hi"}}))
    assert not (tmp_path / "usage.db").exists()
    assert F.decision(_J(enabled=False, mode="enforce"), "t") is None


def test_config_default_disabled_shadow():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parent.parent / "config" / "features.json").read_text())
    mr = cfg["features"]["model_router"]
    assert mr["enabled"] is False and mr["settings"]["mode"] == "shadow"
