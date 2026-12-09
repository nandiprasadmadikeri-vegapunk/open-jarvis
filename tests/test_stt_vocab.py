"""Phase 3 learned vocabulary: weighted keyterms, Scribe/Whisper biasing, phonetic post-correction."""
import json
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import improve, jarvisd, stt_vocab, traces
from core.eleven import ElevenLabs, ElevenStt

KEY = "sk_" + "0" * 48


# ---- similarity and scoring -------------------------------------------------------------------------
def test_phonetic_and_edit_distance():
    assert stt_vocab.edit_ratio("cube", "kube") == 0.25
    assert stt_vocab.phonetic_sim("cube", "kube") == 1.0
    assert stt_vocab.is_close("kube", "cube")
    assert not stt_vocab.is_close("tube", "cube")  # different sound
    assert not stt_vocab.is_close("cubes", "cube")  # different code (KPS vs KP)
    assert not stt_vocab.is_close("cue", "cu")  # too short to fuzz


def test_score_weights_frequency_recency_and_closeness():
    now = time.time()
    sig = [{"kind": "correction", "ts": now, "a": "cube", "b": "kubernetes"} for _ in range(3)]
    sig += [{"kind": "correction", "ts": now - 60 * 86400, "a": "pot", "b": "postgres"} for _ in range(3)]
    sig += [{"kind": "repeat", "ts": now, "a": "whether", "b": "weather"}]
    s = stt_vocab.score_terms(sig, now)
    assert s["kubernetes"]["score"] > s["postgres"]["score"]  # same count, older loses
    assert s["kubernetes"]["pairs"] == 3 and s["weather"]["pairs"] == 1


def test_keyterm_limits():
    terms = ["ok", "x" * 51, "one two three four five six", "a<b", "Kubernetes", "kubernetes"] + [f"t{i}" for i in range(200)]
    out = stt_vocab.clean(terms)
    assert out[:2] == ["ok", "Kubernetes"] and len(out) == stt_vocab.MAX_TERMS
    assert all(len(t) <= 50 and len(t.split()) <= 5 for t in out)


# ---- post-transcription correction --------------------------------------------------------------------
def test_fuzzy_rewrite_only_close_words():
    m = {"cube": "kubernetes"}
    assert stt_vocab.apply_fuzzy("open Cube and kube", m)[:2] == ("open kubernetes and kubernetes", 2)
    text = "open the tube with cubes and a cue"
    assert stt_vocab.apply_fuzzy(text, m) == (text, 0, 0)
    assert stt_vocab.apply_fuzzy("open kubernetes", m)[1] == 0


def test_same_mishearing_fixed_after_approval(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(jarvisd, "HOME", tmp_path / "home")
    monkeypatch.setattr(jarvisd, "CONFIG", cfg)
    vp = cfg.parent / "stt_vocab.json"
    vp.write_text(json.dumps({"corrections": {}, "keyterms": []}))
    (cfg.parent / "persona_learned.md").write_text("# Learned\n")
    st = traces.store()
    t0 = time.time() - 3600
    for i in range(4):
        st.add_signal("correction", ts=t0 + i, turn_id=f"x{i}", source="wake", a="cube", b="kubernetes")

    class J:
        class registry:
            path = str(cfg)

            @staticmethod
            def enabled(fid):
                return True
    before = traces.correct(J, "show the cube pods")
    assert before == "show the cube pods"  # not approved yet
    p = improve.analyze(cfg)
    kt = next(c for c in p["suggestions"] if c["kind"] == "stt_keyterms")
    assert kt["change"]["keyterms"] == ["kubernetes"] and kt["evidence"]["kubernetes"]["pairs"] == 4
    improve.write_proposal(p, cfg)
    for c in p["suggestions"]:
        if c["kind"] in ("stt_vocab", "stt_keyterms"):
            improve.apply(c["id"], cfg)
    assert traces.correct(J, "show the cube pods") == "show the kubernetes pods"
    assert traces.correct(J, "show the kube pods") == "show the kubernetes pods"  # phonetic variant
    assert traces.correct(J, "show the tube map") == "show the tube map"
    assert stt_vocab.approved_keyterms() == ["kubernetes"]
    assert "stt_keyterms" not in {c["kind"] for c in improve.analyze(cfg)["suggestions"]}  # already approved


def test_false_rewrite_logged():
    stt_vocab._RECENT.clear()
    stt_vocab.apply_fuzzy("open kube", {"cube": "kubernetes"})
    assert stt_vocab.false_rewrite("kubernetes", "kube") is not None
    assert stt_vocab.false_rewrite("kubernetes", "kube") is None  # once
    assert "vocab_false_rewrite" in traces.KINDS


# ---- engines ------------------------------------------------------------------------------------------
@pytest.fixture
async def scribe():
    seen = {}

    async def stt(req):
        form = await req.post()
        seen["keyterms"] = form.getall("keyterms", [])
        seen["model_id"] = form["model_id"]
        return web.json_response({"text": "ok"})
    app = web.Application()
    app.router.add_post("/v1/speech-to-text", stt)
    server = TestServer(app)
    await server.start_server()
    async with aiohttp.ClientSession() as http:
        yield ElevenLabs(KEY, http, base=str(server.make_url(""))), seen
    await server.close()


async def test_scribe_request_includes_keyterms(scribe):
    el, seen = scribe
    stt = ElevenStt(el, lambda: {}, keyterms=lambda: ["Kubernetes", "bad[term]", "Acmecorp"])
    assert await stt.transcribe(b"\x00\x01" * 50) == "ok"
    assert seen["keyterms"] == ["Kubernetes", "Acmecorp"] and seen["model_id"] == "scribe_v3"


async def test_scribe_v1_gets_no_keyterms(scribe):
    el, seen = scribe
    await el.stt(b"\x00\x01" * 50, "scribe_v1", "en", keyterms=["Kubernetes"])
    assert seen["keyterms"] == []


def test_whisper_prompt_layout_carries_hotwords():
    from core.local_stt import LocalStt

    class Tok:
        sot_prev, sot_sequence, no_timestamps = 1, [2, 3], 4

        def encode(self, s):
            return [ord(c) for c in s]
    ls = LocalStt()
    ls.hotwords = lambda: "ab"
    assert ls._prompt(Tok()) == [1, ord(" "), ord("a"), ord("b"), 2, 3, 4]
    ls.hotwords = lambda: ""
    assert ls._prompt(Tok()) == [2, 3, 4]
