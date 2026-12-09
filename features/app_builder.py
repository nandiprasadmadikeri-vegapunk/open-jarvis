"""Mobile app builder: Expo (React Native) starter projects for freelance work, generated locally."""
import os
from core.jarvisd import Feature


SYSTEM = (
    "Mobile app builder: when the user asks for a mobile app for a client, use the local `jarvis app` workflow. "
    "Stack is Expo (React Native). Run `jarvis app template --output <spec.json>`, fill in the name, slug, client, "
    "brief, platforms (ios and/or android), theme colours and up to six screens. Use only facts the user gave you: "
    "never invent client names, store listings, prices or screen content. Leave client or brief blank and say so if "
    "they are missing. Run `jarvis app validate <spec.json>`, then `jarvis app build <spec.json> <new-output-dir>`. "
    "The build never overwrites an existing folder. It writes files only and makes no network calls, and it does not "
    "install packages or publish to a store. Tell the user the next steps: `npm install`, `npx expo start`, and "
    "`npx expo install --check` before handover. Do not describe a generated starter as a finished app."
)


async def self_test(j):
    from core.app_builder import ExpoAppBuilder, template_spec, validate_spec
    roots = j.registry.settings("app_builder").get("project_roots", [])
    try:
        ExpoAppBuilder(roots)
        return validate_spec(template_spec())["valid"], "Expo app generator ready"
    except (OSError, ValueError) as exc:
        return False, str(exc)


FEATURE = Feature(
    id="app_builder", label="Apps",
    description="Generate Expo (React Native) mobile app starters for freelance projects, locally",
    instructions=SYSTEM, self_test=self_test,
    settings={"project_roots": [os.environ.get("JARVIS_PROJECTS_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]},
)
