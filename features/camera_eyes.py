"""F8 Camera eyes: when asked to look at something, Claude takes one webcam frame and reads it."""
import os

from core.jarvisd import Feature
from helpers.eyes import CAMERA

SYSTEM = (
    "Camera: when I ask you to look at something I'm holding or at me (what is this, what am I holding), run "
    "`jarvis eyes camera` with Bash, then Read the image path it prints and answer from what you see. "
    "Look only when I ask, one frame per question. If it prints `error:`, tell me that reason plainly."
)


async def self_test(j):
    ok = os.access(CAMERA, os.R_OK)
    return ok, CAMERA if ok else f"{CAMERA} not readable"


FEATURE = Feature(id="camera_eyes", label="Camera", description="Look through the webcam when asked (one frame)",
                  instructions=SYSTEM, self_test=self_test)
