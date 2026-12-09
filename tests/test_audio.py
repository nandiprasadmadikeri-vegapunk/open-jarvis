import asyncio

import numpy as np

import core.doctor as doctor
from core.audio import REC_ARGV, Recorder, clean_transcript, has_speech
from tests.conftest import tone


def test_silence_and_steady_hum_are_not_speech():
    assert not has_speech(b"")
    assert not has_speech(np.zeros(16000, dtype="<i2").tobytes())
    hum = (0.05 * np.sin(2 * np.pi * 50 * np.arange(32000) / 16000) * 32767).astype("<i2").tobytes()
    assert not has_speech(hum)  # loud but steady: no rise above the clip's own floor


def test_a_burst_over_the_floor_is_speech():
    assert has_speech(tone())


def test_noise_only_transcripts_are_dropped():
    assert clean_transcript("(background noise)") == ""
    assert clean_transcript(" [music] ") == ""
    assert clean_transcript("uh") == "uh"
    assert clean_transcript("[laughs] Say hello to everyone") == "Say hello to everyone"
    assert clean_transcript(".") == ""


def test_recorder_asks_for_raw_pcm():
    # Without --raw, pw-record writes a Sun AU container to stdout (".snd", big-endian): docs/ARCHITECTURE.md.
    assert "--raw" in REC_ARGV and REC_ARGV[REC_ARGV.index("--rate") + 1] == "16000"


async def test_mic_check_catches_an_au_header(monkeypatch):
    script = "import sys,time; sys.stdout.buffer.write(b'.snd' + bytes(40000)); sys.stdout.flush(); time.sleep(5)"
    monkeypatch.setattr(doctor, "REC_ARGV", ["python3", "-c", script])
    ok, detail = await doctor.mic_check(0.3)
    assert not ok and "AU header" in detail


async def test_recorder_captures_and_caps():
    script = "import sys,time; sys.stdout.buffer.write(bytes(64000)); sys.stdout.flush(); time.sleep(5)"  # 2 s
    capped = []
    rec = Recorder(argv=["python3", "-c", script], max_seconds=1.0)
    rec.on_cap = lambda: capped.append(True)
    await rec.start()
    for _ in range(100):
        if capped:
            break
        await asyncio.sleep(0.02)
    got = await rec.stop()
    assert capped == [True] and not rec.recording
    assert 32000 <= len(got) <= 32000 + 3200


def test_speech_is_found_on_a_mic_with_dc_offset():
    # Regression: the laptop mic drifted to a +0.031 DC offset; loudness was measured with the offset in it, so
    # the quiet-room floor read 0.034 and normal speech (rms ~0.05) never cleared 2.5x that floor.
    rng = np.random.default_rng(0)
    rate = 16000
    quiet = 0.012 * rng.standard_normal(rate * 2)
    speech = 0.05 * np.sqrt(2) * np.sin(2 * np.pi * 180 * np.arange(rate) / rate)
    sig = np.concatenate([quiet[:rate], quiet[rate:] + speech]) + 0.031
    pcm = (sig * 32767).astype("<i2").tobytes()
    assert has_speech(pcm)
    assert not has_speech(((quiet + 0.031) * 32767).astype("<i2").tobytes())
