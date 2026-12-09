"""Self-improvement: record local per-turn outcome signals for `jarvis improve` (core/traces.py, core/improve.py).

Claude is never tuned. Only local settings change, and only when the owner runs `jarvis improve apply <id>` and
confirms. While on, this feature also adds the owner-approved lines in config/persona_learned.md to the
instructions and applies approved STT corrections from config/stt_vocab.json. Capture never blocks a voice turn.
"""
from pathlib import Path

from core import traces
from core.jarvisd import Feature

PERSONA_FILE = "persona_learned.md"


def learned_persona(j) -> str:
    try:
        path = Path(j.registry.path).parent / PERSONA_FILE
        lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip().startswith("- ")]
    except Exception:  # noqa: BLE001  a missing or unreadable file adds nothing
        return ""
    if not lines:
        return ""
    return "Communication adjustments the user approved from their own feedback:\n" + "\n".join(lines)


async def self_test(j):
    try:
        traces.store()
    except Exception as exc:  # noqa: BLE001
        return False, f"trace store unavailable: {exc}"
    return True, "recording local outcome signals; `jarvis improve` drafts proposals, nothing auto-applies"


FEATURE = Feature(
    id="self_improvement", label="Self-improvement", enabled_by_default=False, self_test=self_test,
    description="Learns from local turn outcomes (counts and short tokens, no audio); `jarvis improve` drafts "
                "changes to local settings that you apply yourself",
    subscribes=("voice.prompt", "turn.start", "turn.end", "voice.interrupt"),
    handlers={k: traces.on_event for k in ("voice.prompt", "turn.start", "turn.end", "voice.interrupt")},
    instructions=learned_persona,
)
