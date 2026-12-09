"""Restaurant website research, generation and local preview workflow."""
import os
from core.jarvisd import Feature


SYSTEM = (
    "Website development: when the user asks Jarvis to research a business or build a restaurant website, use the "
    "local `jarvis website` workflow. First identify the exact business and location. Research with available web "
    "tools, prefer the official business website and official booking/menu pages, record every URL and access date, "
    "and distinguish owner-provided facts from sourced facts. Never invent an address, opening hours, contact detail, "
    "menu item, price, facility, review claim or reservation link. If a material fact is unavailable, leave it blank "
    "and say what is missing. Use `jarvis website template --output <spec.json>`, fill the JSON, then run "
    "`jarvis website validate <spec.json> --strict` and `jarvis website build <spec.json> <new-output-dir>`. The "
    "generator creates responsive navigation, landing, food/menu, dining, visit and reservation sections, local "
    "visual assets, typography and colour presets. Use a supplied or generated raster image only when its local path "
    "and usage rights are known; never hotlink an unknown image. Reservation mode stays `preview` until a verified "
    "HTTPS booking URL or owner-confirmed email is supplied. After building, run `jarvis website preview <site-dir>` "
    "when the user asks to see it. Report validation warnings and do not describe a draft as publish-ready. Generated "
    "output is a static local site; external hosting, domains, analytics, payments and booking providers require "
    "separate explicit configuration and approval."
)


async def self_test(j):
    from core.website_builder import RestaurantSiteBuilder, template_spec, validate_spec
    roots = j.registry.settings("website_builder").get("project_roots", [])
    try:
        RestaurantSiteBuilder(roots)
        report = validate_spec(template_spec())
        return report["valid"], "local website generator ready"
    except (OSError, ValueError) as exc:
        return False, str(exc)


FEATURE = Feature(
    id="website_builder", label="Websites",
    description="Research, generate and preview responsive restaurant websites locally",
    instructions=SYSTEM, self_test=self_test,
    settings={"project_roots": [os.environ.get("JARVIS_PROJECTS_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]},
)
