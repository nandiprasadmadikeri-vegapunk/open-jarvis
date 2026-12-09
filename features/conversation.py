"""Conversation mode: after Jarvis answers a voice turn, listen briefly for a follow-up, with no button.

Triggered by `reply.played`, which jarvisd emits when a completed voice reply has finished playing. Uses the Talk
recorder, so Stop ends the window and Talk sends early. Silence ends the conversation quietly.
"""
import asyncio
import time

import numpy as np

from core.audio import frame_rms
from core.endpoint import SmartEnd
from core.jarvisd import Feature

FRAME_S = 0.03  # frame_rms works in 30 ms frames


async def follow_up(j, ev) -> None:
    s, session, rec = j.registry.settings("conversation"), ev.get("session"), j.audio
    for _ in range(100):  # let any remaining playback drain
        if not j.speech.busy():
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(float(s["echo_gap_s"]))  # let the speaker's tail die away: never hear our own voice
    if (j.muted or rec.recording or j.speech.busy() or j.busy
            or j.state not in ("idle", "speaking") or session not in j.sessions):
        return
    window, silence, cap = float(s["window_s"]), float(s["silence_s"]), float(s["max_seconds"])
    rec.max_bytes, rec.on_cap = int((cap + 1) * 32000), None
    from core.vad import make_ender
    ender = make_ender(j, source="conversation", feature="conversation", fs=s, silence_s=silence, cloud_stt=j.stt,
                       log=j.log, short_replies=j.expects_confirmation(session))
    await rec.start()
    j.set_state("listening")
    t0 = time.monotonic()
    try:
        while rec.recording:  # Stop or Talk ends this loop by stopping the recorder themselves
            await asyncio.sleep(0.1)
            r = frame_rms(bytes(rec.buf))
            if r.size < 10:
                continue
            loud = np.flatnonzero(r > max(0.01, float(np.percentile(r, 20)) * 2.5))
            loud = loud[loud >= 10]  # the first 0.3 s only sets the room's level
            elapsed = time.monotonic() - t0
            quiet_tail = (r.size - 1 - loud[-1]) * FRAME_S if loud.size else elapsed
            if not loud.size and elapsed >= window:
                await rec.stop()
                j.set_state("idle")  # nothing said: the conversation is over
                return
            if loud.size and ender.should_stop(quiet_tail, lambda: bytes(rec.buf)) or elapsed >= cap:
                ender.close()
                pcm = await rec.stop()
                j.spawn(j.hear(pcm, session, "conversation", elapsed * 1000, text=ender.ready_text(),
                                   prefix=ender.prefix(),
                                   started=t0, captured_at=t0 + elapsed))
                return
    finally:
        ender.close()


FEATURE = Feature(
    id="conversation", label="Conversation", enabled_by_default=False,
    description="After a spoken reply, listen ~8 s for a follow-up without pressing Talk",
    subscribes=("reply.played",), handlers={"reply.played": follow_up},
    settings={"window_s": 8.0, "silence_s": 1.8, "echo_gap_s": 0.3, "max_seconds": 60,
              "smart_end": True, "quick_s": 0.7, "long_s": 4.0, "max_checks": 4},
)
