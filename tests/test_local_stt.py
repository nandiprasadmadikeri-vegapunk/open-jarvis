"""core/local_stt.py: the short-context path and its fallbacks to Whisper's full 30 s path (no model needed)."""
import sys
import types

import numpy as np

from core.local_stt import LocalStt


def stt(short, full="full path"):
    s = LocalStt(short_ctx=True)
    s.calls = []

    def run_short(audio):
        s.calls.append("short")
        if isinstance(short, Exception):
            raise short
        return short

    def run_full(audio):
        s.calls.append("full")
        return full
    s._run_short, s._run_full = run_short, run_full
    return s


def test_short_context_is_used_when_sane():
    s = stt("open the dashboard")
    assert s._run(np.zeros(32000, np.float32)) == "open the dashboard" and s.calls == ["short"]


def test_a_repetition_loop_falls_back_to_the_full_path():
    s = stt("hey travis good morning " * 6)  # 24 words in 2 s
    assert s._run(np.zeros(32000, np.float32)) == "full path" and s.calls == ["short", "full"]


def test_an_error_falls_back_to_the_full_path():
    s = stt(RuntimeError("ctranslate2"))
    assert s._run(np.zeros(32000, np.float32)) == "full path" and s.calls == ["short", "full"]


def test_long_audio_and_short_ctx_off_use_the_full_path():
    s = stt("x")
    assert s._run(np.zeros(29 * 16000, np.float32)) == "full path" and s.calls == ["full"]
    s = stt("x")
    s.short_ctx = False
    assert s._run(np.zeros(16000, np.float32)) == "full path" and s.calls == ["full"]


def test_load_warms_only_the_short_path_and_the_fallback_still_works(tmp_path, monkeypatch):
    # Regression (audit 2026-11-29): load() also decoded 1 s of silence the full 30 s way, 2.1 s and 13 CPU-s at
    # every jarvisd start, to spare a fallback that is rarely taken about 40 ms on its first use.
    built = []
    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = lambda *a, **kw: built.append(kw) or object()
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    (tmp_path / "model.bin").write_bytes(b"")
    s = stt("")
    s.path = tmp_path
    assert s.load() is s and built == [{"device": "cpu", "compute_type": "int8", "cpu_threads": 8}]
    assert s.calls == ["short"]
    s._run_short = lambda audio: s.calls.append("short") or "hey travis good morning " * 6  # a repetition loop
    assert s._run(np.zeros(32000, np.float32)) == "full path" and s.calls == ["short", "short", "full"]
