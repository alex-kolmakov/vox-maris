"""The Wan prompt for the teaser's moving background: real ROV footage of the water at the depth.

The prompt is fixed for each kind of water, from the deep-sea prompt the owner approved:

  deep (200 m and below)   black water lit only by the ROV's own white lights, marine snow
                           rising through the beams as the vehicle descends (the approved prompt,
                           word for word)
  blue (30 to 200 m)       open ocean in natural light, cobalt blue fading to black below
  shallow (above 30 m)     sunlit water with caustics and sun rays, in that place's colour
  ice (under sea ice, shallower than 100 m)   a ceiling of ice glowing faintly from above

Only the shallow water's colour depends on the place, so only there does the language model
write anything: a few words for the colour and clarity it knows that water to have (clear
turquoise over a tropical reef, green and hazy off a temperate coast). A code check refuses
anything else, and without the model the shallow prompt simply leaves the colour out. Nothing
may be in the water: no animal, plant, seabed, instrument or part of the vehicle.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry

from voxmaris.agent.writer import Writing, _guarded, _run

PROMPT_VERSION = "6"
DEEP_M = 200.0
BLUE_M = 30.0
ICE_CEILING_M = 100.0  # deeper than this, the ice above is far out of sight
COLOUR_WORDS = (2, 8)

_FRAME = {True: "Vertical 9:16", False: "Horizontal 16:9"}
_KIND = {"deep": "deep-sea", "blue": "underwater", "shallow": "underwater", "ice": "under-ice"}
_WATER = {
    "deep": (
        "Black open water of the deep ocean, lit only by the ROV's own white LED floodlights: a "
        "soft cone of light in front of the camera that fades into total darkness at the edges. "
        "Marine snow drifts slowly through the beams: the nearest flakes are large, soft and out "
        "of focus, the distant ones are tiny bright specks, all rising gently past the camera as "
        "the vehicle slowly descends. Slight sensor grain, natural colour under white light, "
        "gentle steady motion with no shake."
    ),
    "blue": (
        "Open ocean in natural light: deep cobalt blue, dimming toward black below, with faint "
        "shafts of light from far above. Fine plankton specks drift slowly past the camera as "
        "the vehicle glides forward. Slight sensor grain, natural colour, gentle steady motion "
        "with no shake."
    ),
    "shallow": (
        "Sunlit shallow water{colour} with rippling caustic light and soft sun rays from the "
        "surface. Tiny particles drift slowly past the camera as the vehicle glides forward. "
        "Slight sensor grain, natural colour, gentle steady motion with no shake."
    ),
    "ice": (
        "Dark water under a ceiling of sea ice glowing faintly blue-green from above. Tiny "
        "particles drift slowly past the camera as the vehicle glides forward. Slight sensor "
        "grain, natural colour, gentle steady motion with no shake."
    ),
}
_NOTHING = (
    "Nothing in the water except light and drifting particles: no fish, no animals, no seabed, no "
    "equipment, no parts of the vehicle in frame. No people, no text, no overlays, no logos. "
    "Audio: only a quiet low hum and faint water sounds, no music, no voices."
)
NEGATIVE = (
    "CGI, 3D render, video game, illustration, cartoon, stylized, oversaturated, neon, text, "
    "letters, numbers, overlay, logo, watermark, subtitles, people, diver, fish, animals, "
    "creatures, plants, coral, rocks, seabed, equipment, cables, robot arm, vehicle parts, camera "
    "shake, flicker, morphing, still image, frozen"
)

SYSTEM = """\
You know what the shallow water at a place looks like on underwater footage. Given a place and
a depth, say in a few words the colour and clarity of the water there, for example "clear
turquoise", "green and hazy with plankton" or "green-blue and slightly murky". Only colour and
clarity: never an animal, plant, reef, kelp, rock, seabed, object or person. If you do not know
the place, say "blue-green" and say so in "uncertain".
"""

BANNED = re.compile(
    r"\b(hydrophones?|cables?|people|person|divers?|animals?|fish(es)?|whales?|dolphins?|"
    r"sharks?|jellyfish|plants?|kelp|seagrass|coral|reefs?|rocks?|seabed|sand|weed|algae|"
    r"text|logos?)\b",
    re.IGNORECASE,
)


class WaterColour(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    colour: str = Field(description="the water's colour and clarity there, in 2 to 8 words")
    why: str = Field(description="what you know about this place's water")
    uncertain: str = Field(description="what you are unsure of, or an empty string")


def style_for(meta: dict[str, Any]) -> str:
    """Which kind of water the depth calls for."""
    depth = float(meta.get("depth_m", 0.0))
    if "ice" in str(meta.get("note", "")).lower() and depth < ICE_CEILING_M:
        return "ice"
    return "deep" if depth >= DEEP_M else "blue" if depth >= BLUE_M else "shallow"


def rov_prompt(style: str, vertical: bool = True, colour: str = "") -> str:
    """The prompt for a kind of water; for shallow water, optionally in that place's colour."""
    head = (
        f"{_FRAME[vertical]} photorealistic {_KIND[style]} footage from a remotely operated "
        "vehicle (ROV) camera, like real documentary dive video."
    )
    water = _WATER[style].format(colour=f", {colour.strip().rstrip('.')}," if colour else "")
    return f"{head} {water} {_NOTHING}"


def colour_issues(colour: str) -> list[str]:
    """Checks that need no model. Empty means the colour may go into the prompt."""
    words = len(colour.split())
    issues = [f"only colour and clarity; remove: {m.group(0)}" for m in BANNED.finditer(colour)]
    if not COLOUR_WORDS[0] <= words <= COLOUR_WORDS[1]:
        issues.append(f"{words} words; write {COLOUR_WORDS[0]} to {COLOUR_WORDS[1]}")
    if any(c in colour for c in '.:;"\n'):
        issues.append("a short phrase, no sentences or punctuation")
    return issues


def prompt_issues(prompt: str) -> list[str]:
    """What a finished prompt must say: real ROV footage, and nothing but water in it."""
    issues = [] if "ROV" in prompt else ["the prompt must ask for ROV footage"]
    return issues + ([] if _NOTHING in prompt else ["the prompt must keep the water empty"])


def template_prompt(meta: dict[str, Any], vertical: bool = True) -> str:
    """The prompt with no model: the shallow water without a place's colour."""
    return rov_prompt(style_for(meta), vertical)


def write_water_colour(meta: dict[str, Any], writing: Writing) -> WaterColour:
    """One model call, retried on failed checks. Raises AgentStoppedError if it cannot pass."""
    agent: Agent[None, WaterColour] = Agent(
        _guarded(writing),
        output_type=WaterColour,
        instructions=SYSTEM,
        retries=writing.limits.script_revisions,
    )

    @agent.output_validator
    def validate(written: WaterColour) -> WaterColour:
        issues = colour_issues(written.colour)
        if issues:
            raise ModelRetry("Fix these and answer again:\n" + "\n".join(issues))
        return written

    facts = {k: meta[k] for k in ("place", "lat", "lon", "depth_m") if k in meta}
    result: WaterColour = _run(agent, f"FACTS: {facts}", writing, "low")
    return result
