"""F2 Voice in: Talk records 16 kHz mono; a second press stops, transcribes and auto-sends."""
import asyncio
import time

from core.jarvisd import Feature

_lock = asyncio.Lock()  # two quick presses must not start two recorders


async def on_talk(j, ev) -> None:
    action, session = ev["data"].get("action", "toggle"), ev.get("session")
    async with _lock:
        rec = j.audio
        if rec.recording and action in ("toggle", "stop"):
            record_ms = rec.elapsed_ms()
            captured_at = time.monotonic()
            pcm = await rec.stop()
            j.spawn(j.hear(pcm, session, "talk", record_ms, captured_at=captured_at))
        elif not rec.recording and action in ("toggle", "start"):
            await j.speech.stop_all()  # barge-in: Talk cuts speech
            rec.max_bytes = int(float(j.registry.settings("voice_in").get("max_seconds", 60)) * 32000)
            rec.on_cap = lambda: j.emit("voice.talk", {"action": "stop"}, session=session)
            await rec.start()
            j.set_state("listening")
            j.spawn(_auto_stop(j, rec, session))


async def _auto_stop(j, rec, session) -> None:
    """With endpointing.engine "vad", Talk ends itself at end of turn (core/vad.py, local only); a second press
    still stops it. The scribe engine keeps Talk fully manual, as before."""
    from core import vad
    s = vad.settings(j)
    if str(s.get("engine")).lower() != "vad" or not s.get("talk_auto_stop", True):
        return
    ender = vad.make_ender(j, source="talk", feature="voice_in", fs=j.registry.settings("voice_in"),
                           silence_s=float("inf"), log=j.log)
    if getattr(ender, "vad", None) is None:
        return  # no VAD model: never stop Talk on energy timing alone
    buf = getattr(rec, "buf", None)
    if buf is None:
        return
    try:
        while rec.recording and rec.buf is buf:
            await asyncio.sleep(0.05)
            if rec.recording and rec.buf is buf and ender.should_stop(0.0, lambda: bytes(buf)):
                j.emit("voice.talk", {"action": "stop"}, session=session)
                return
    finally:
        ender.close()


FEATURE = Feature(
    id="voice_in", label="Talk", description="Talk button: record, transcribe (ElevenLabs Scribe) and send",
    subscribes=("voice.talk",), handlers={"voice.talk": on_talk},
    settings={"auto_send": True, "max_seconds": 60, "stt_model": "scribe_v3", "language_code": "en"},
)
