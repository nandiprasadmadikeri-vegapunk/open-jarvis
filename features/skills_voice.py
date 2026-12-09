"""F9 Skills by voice: a spoken request runs the same skills and tools a typed one would."""
from core.jarvisd import Feature

SYSTEM = (
    "Skills by voice: a 🎙 request may ask for real work (make a PDF, a GIF, a chart, an email draft). Use your "
    "skills and tools exactly as for a typed request; a voice request is never a reason to do less. Line 1 then "
    "says what you made in plain words; the file path goes in the written detail."
)

FEATURE = Feature(id="skills_voice", label="Skills", description="Voice requests use skills like typed ones",
                  instructions=SYSTEM)
