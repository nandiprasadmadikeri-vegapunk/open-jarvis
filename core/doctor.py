"""doctor: dependencies, key presence, microphone, feature self-tests, and the round trip:
synthesise "Jarvis online", play it, feed the same audio to STT and check the transcript."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import sys
import time
from pathlib import Path

from core.audio import REC_ARGV, frame_rms
from core.speech import PcmPlayer

ROUND_TRIP_TEXT = "Jarvis online."


def _ms(t0: float) -> int:
    return round((time.monotonic() - t0) * 1000)


async def mic_check(seconds: float = 0.6) -> tuple[bool, str]:
    """Open the default source briefly. The audio stays in memory and is dropped; nothing is sent."""
    try:
        proc = await asyncio.create_subprocess_exec(*REC_ARGV, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.DEVNULL)
    except FileNotFoundError:
        return False, "pw-record not found (PipeWire tools)"
    buf = bytearray()

    async def pump():
        while chunk := await proc.stdout.read(4096):
            buf.extend(chunk)

    task = asyncio.ensure_future(pump())
    await asyncio.sleep(seconds)
    proc.terminate()
    await proc.wait()
    await task
    if buf[:4] == b".snd":
        return False, "recorder wrote an AU header: --raw is missing"
    got = len(buf) / 32000
    if got < seconds / 3:
        return False, f"only {got:.2f} s captured: is a microphone connected and unmuted?"
    level = float(frame_rms(bytes(buf)).max(initial=0.0))
    if level == 0.0:
        return False, "the microphone delivers pure silence: it may be muted"
    return True, f"{got:.1f} s captured from the default source, peak level {level:.3f}"


async def round_trip(j) -> tuple[bool, str, dict]:
    s = j.registry.settings("voice_out")
    stages: dict = {}
    pcm = bytearray()
    player = PcmPlayer(16000, on_level=j._level)
    t0 = time.monotonic()
    j.set_state("speaking")
    try:
        await player.start()
        async for chunk in j.eleven.tts(ROUND_TRIP_TEXT, s.get("voice_id", ""), s.get("model_id", "eleven_flash_v2_5"),
                                        "pcm_16000"):
            stages.setdefault("tts_first_byte", _ms(t0))
            pcm.extend(chunk)
            await player.write(chunk)
            stages.setdefault("playback_start", _ms(t0))
        stages["tts_done"] = _ms(t0)
        await player.finish()
        stages["playback_done"] = _ms(t0)
    except BaseException:
        player.kill()
        raise
    finally:
        j.set_state("idle")
    seconds = len(pcm) / 32000  # s16le mono at 16 kHz is 32000 bytes a second
    t1 = time.monotonic()
    heard = await j.stt.transcribe(bytes(pcm))
    stages["stt"] = _ms(t1)
    if not 0.3 <= seconds <= 5:
        return False, f"{seconds:.2f} s of audio for two words: the PCM format is not s16le mono 16 kHz", stages
    ok = "jarvisonline" in re.sub(r"[^a-z]", "", heard.lower())
    return ok, f"heard \"{heard.strip()}\" from {seconds:.2f} s of audio", stages


def _installed() -> tuple[bool, str]:
    settings = Path.home() / ".claude" / "settings.json"
    mod = str(Path(__file__).resolve().parent.parent / "mod")
    try:
        dirs = json.loads(settings.read_text()).get("env", {}).get("CLAUDE_CODE_PLUGIN_DIRS", "")
    except (OSError, ValueError):
        dirs = ""
    ok = mod in dirs.split(":")
    return ok, "listed in CLAUDE_CODE_PLUGIN_DIRS" if ok else "not installed: run ./install.sh on"


DOCTOR_MIN_CREDITS = 1000  # in speech.prefer "auto", the cloud round trip runs only if some key has this much left


async def _spare_credits(j) -> str:
    """Why the ElevenLabs round trip (TTS + Scribe) should not spend credits now, or "" to run it."""
    prefer = j.speech_prefer() if hasattr(j, "speech_prefer") else "elevenlabs"
    if prefer == "elevenlabs":
        return ""
    if prefer == "local":
        return "speech.prefer is local"
    credits = getattr(j, "credits", None)
    if credits is None:
        return ""
    for _ in range(50):  # the start-up credit check runs in the background: wait up to 10 s for it
        view = credits.view()
        if view and all(v.get("state") != "checking" for v in view.values()):
            break
        await asyncio.sleep(0.2)
    left = credits.all_remaining()
    if left and len(left) == len([k for k in j.eleven.keys.values() if k]) and max(left.values()) < DOCTOR_MIN_CREDITS:
        return f"saving ElevenLabs credits (most left on any key: {max(left.values())} chars)"
    return ""


async def run_doctor(j, full: bool = True) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("python", sys.version_info[:2] == (3, 13), sys.version.split()[0])
    for exe in ("ffplay", "pw-record"):
        add(exe, bool(shutil.which(exe)), shutil.which(exe) or "not on PATH")
    add("mod", *_installed())
    add("ElevenLabs key", bool(j.key()), "present in .env.local" if j.key() else
        "missing: add ELEVENLABS_API_KEY to jarvis/.env.local")
    add("ElevenLabs backup key", True, "present in .env.local" if j.backup_key() else
        "not set (optional): ELEVENLABS_API_KEY_BACKUP")
    add("ElevenLabs third key", True, "present in .env.local" if j.third_key() else
        "not set (optional): ELEVENLABS_API_KEY_THIRD")
    add("ElevenLabs fourth key", True, "present in .env.local" if j.fourth_key() else
        "not set (optional): ELEVENLABS_API_KEY_FOURTH")
    add("ElevenLabs active key", bool(j.eleven and j.eleven.key), j.eleven_key())
    add("microphone", *(await mic_check()))
    for f in j.registry.active():
        if f.self_test:
            try:
                add(f"feature {f.id}", *(await f.self_test(j)))
            except Exception as exc:
                add(f"feature {f.id}", False, str(exc))
    stages: dict = {}
    spare = await _spare_credits(j) if full else ""
    if full and spare:
        add("round trip", True, f"skipped: {spare}")
    elif full and all(c["ok"] for c in checks):
        try:
            ok, detail, stages = await round_trip(j)
        except Exception as exc:
            ok, detail = False, str(exc)
        add("round trip", ok, detail)
    elif full:
        add("round trip", False, "skipped until the checks above pass")
    passed = all(c["ok"] for c in checks)
    j.log.info("doctor %s %s timings=%s", "passed" if passed else "FAILED",
               [(c["name"], c["ok"]) for c in checks], stages)
    if not passed:
        bad = next(c for c in checks if not c["ok"])
        j.set_state("error", f"doctor: {bad['name']}: {bad['detail']}")
    return {"ok": passed, "checks": checks, "timings": stages}
