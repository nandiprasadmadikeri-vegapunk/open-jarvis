"""F7 Screen eyes: when asked about the screen, Claude takes one screenshot (GNOME portal) and reads it."""
import importlib.util

from core.jarvisd import Feature

SYSTEM = (
    "Screen: when I ask about my screen (what's on it, read this error, what am I looking at), run "
    "`jarvis eyes screen` with Bash, then Read the image path it prints and answer from what you see. "
    "Look only when I ask, one screenshot per question. If it prints `error:`, tell me that reason plainly."
)


async def self_test(j):
    ok = importlib.util.find_spec("jeepney") is not None
    return ok, "portal client ready" if ok else "jeepney missing: run ./install.sh on"


FEATURE = Feature(id="screen_eyes", label="Screen", description="Look at the screen when asked (one screenshot)",
                  instructions=SYSTEM, self_test=self_test)
