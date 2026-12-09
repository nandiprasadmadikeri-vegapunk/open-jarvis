"""Local voice fallback: when every ElevenLabs key fails (quota, auth, network, timeout), speak with Piper on the CPU.
The engine is core/local_tts.py; jarvisd's synth wraps ElevenLabs with it (core.local_tts.with_fallback)."""
from core.jarvisd import Feature
from core.local_tts import DEFAULT_VOICE


async def self_test(j) -> tuple[bool, str]:
    engine = getattr(j, "local_tts", None)
    if engine is None:
        return False, "speech not started"
    if not engine.available():
        return False, f"no voice model at {engine.model_path()}"
    return True, engine.model_path().stem


FEATURE = Feature(
    id="local_tts", label="Local voice fallback",
    description="Speak with a local Piper voice when ElevenLabs is out of quota or unreachable",
    self_test=self_test,
    settings={"voice": DEFAULT_VOICE, "length_scale": 1.0},
)
