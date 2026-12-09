"""F1 Voice out: every speak.request is normalised and spoken through the one speech queue
(ElevenLabs streaming TTS -> ffplay, playback from the first chunk)."""
from core.jarvisd import Feature
from core.speech import normalize_for_speech


def on_speak(j, ev) -> None:
    data = ev["data"]
    text = normalize_for_speech(data.get("text", ""))
    if j.muted or not text:
        j.settle()
        return
    meta = {k: data[k] for k in ("completed_reply", "voice", "question", "timing") if k in data}
    j.speech.request(text, data.get("priority", "reply"), {**meta, "session": ev.get("session"), "turn": ev.get("turn")})


async def self_test(j) -> tuple[bool, str]:
    s = j.registry.settings("voice_out")
    if not s.get("voice_id"):
        return False, "no voice chosen: run `jarvis voices`"
    return True, f"{s.get('model_id')} at {s.get('output_format')}"


FEATURE = Feature(
    id="voice_out", label="Voice", description="Speak with ElevenLabs streaming text-to-speech",
    subscribes=("speak.request",), handlers={"speak.request": on_speak}, self_test=self_test,
    settings={"voice_id": "", "model_id": "eleven_flash_v2_5", "output_format": "pcm_24000",
              "key": "primary"},  # primary|backup ElevenLabs key; quota errors fail over to the other
)
