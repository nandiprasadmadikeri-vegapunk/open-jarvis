"""Optionally speak completed replies to typed prompts."""
from core.jarvisd import Feature
from features.speakable_reply import RULE, say_completed


def on_turn_end(j, ev) -> None:
    if not ev["data"].get("voice"):
        say_completed(j, ev)


FEATURE = Feature(
    id="speak_typed", label="Speak typed", description="Speak completed replies to typed prompts",
    enabled_by_default=False, subscribes=("turn.end",), handlers={"turn.end": on_turn_end},
    typed_context=RULE,
)
