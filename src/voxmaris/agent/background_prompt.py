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

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry

from voxmaris.agent.writer import Writing, _guarded, _run

PROMPT_VERSION = "7"  # 7: no animals in any picture or clip (the owner's rule)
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
_OPEN_NOTHING = (
    "No fish or other animals. No people, no divers, no equipment or instruments, no cables, no "
    "parts of the vehicle in frame. No text, no overlays, no logos. Audio: only a quiet low hum "
    "and faint water sounds, no music, no voices."
)
NEGATIVE_BIOME = (  # for a prompt with its place's life and seabed in view: those are allowed
    "CGI, 3D render, video game, illustration, cartoon, stylized, oversaturated, neon, text, "
    "letters, numbers, overlay, logo, watermark, subtitles, people, diver, hydrophone, "
    "instrument, equipment, cables, robot arm, vehicle parts, camera shake, flicker, morphing, "
    "kelp, fish, animals, creatures, starfish, crabs, jellyfish, still image, frozen"
)
CORAL = re.compile(r"\b(corals?|reefs?|sponges?|bioherms?)\b", re.IGNORECASE)


def negative_biome(coral: bool) -> str:
    """What must stay out of a clip; coral and sponges too where the place has none."""
    return NEGATIVE_BIOME if coral else f"{NEGATIVE_BIOME}, coral, sponges"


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


def rov_prompt(style: str, vertical: bool = True, colour: str = "", biome: str = "") -> str:
    """The prompt for a kind of water; for shallow water, optionally in that place's colour.
    With a `biome`, what real footage at that place shows is in view too, and only people,
    instruments, vehicles and writing stay out."""
    head = (
        f"{_FRAME[vertical]} photorealistic {_KIND[style]} footage from a remotely operated "
        "vehicle (ROV) camera, like real documentary dive video."
    )
    water = _WATER[style].format(colour=f", {colour.strip().rstrip('.')}," if colour else "")
    if biome:
        return f"{head} {water} In view: {biome.strip().rstrip('.')}. {_OPEN_NOTHING}"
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


BIOME_SYSTEM = """\
You know what real underwater footage looks like at a given place and depth. Describe, in 8 to
30 words, what an ROV camera there would show: the water (tint, clarity, what drifts in it)
and the seabed typical of that exact place and depth, for example bare boulders on a
dark slope, algae-covered rocks in green water, rippled sand, grey mud with a few stones.
Never kelp or other tall plants: they move like plastic in the clips.
Never an animal: no fish, sea stars, urchins, anemones, jellyfish or anything else that lives
there. Coral and sponges are the one exception, and you decide first: set "coral"
to true only if coral or sponges are known to be a real feature of this named place at this
depth, and say what is known in "coral_why". If true, the description must show them: a coral
bank drawn as bare rock is wrong. If false or you do not know, leave both out. Only what
really lies there; if you are unsure, keep to what is common at that depth anywhere
and say so in "uncertain".
Below 200 m there is no daylight: describe only the seabed there and give the water no colour.
Say "tiny drifting particles", never "snow".
It must look clearly different from every description already used, which you are given.
Never a hydrophone, instrument, mooring, cable, buoy, diver, person, boat, ship, submarine,
vehicle, text or logo. One phrase, no full stops.
"""

BIOME_BANNED = re.compile(
    r"\b(hydrophones?|instruments?|microphones?|devices?|sensors?|moorings?|cables?|buoys?|"
    r"(?:[a-z]+)?fish(?:es)?|animals?|creatures?|sharks?|whales?|dolphins?|seals?|turtles?|rays|"
    r"snappers?|groupers?|wrasses?|sea stars?|brittle stars?|urchins?|anemones?|sea cucumbers?|"
    r"sea pens?|crabs?|shrimps?|lobsters?|mussels?|oysters?|clams?|octopus(?:es)?|squids?|"
    r"worms?|tube worms?|snails?|jell(?:y|ies)|"
    r"kelps?|"
    r"divers?|people|person|boats?|ships?|submarines?|vehicles?|rov|text|logos?|words?)\b",
    re.IGNORECASE,
)
BIOME_WORDS = (8, 30)
MOST_SHARED = 0.45  # two descriptions sharing more of their words than this look alike
_WORD = re.compile(r"[a-z]+")
_STOP = frozenset(
    "a an the and or of in on with over under through its it at as by to from".split()  # noqa: SIM905
)


class Biome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    coral: bool = Field(description="coral or sponges are a known feature of this place and depth")
    coral_why: str = Field(description="what is known about coral or sponges here, in one sentence")
    biome: str = Field(description="what an ROV camera there shows, in 8 to 30 words")
    why: str = Field(description="what you know about this place and depth")
    uncertain: str = Field(description="what you are unsure of, or an empty string")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower())) - _STOP


def biome_issues(biome: str, used: list[str], coral: bool = False) -> list[str]:
    """Checks that need no model: nothing banned, the right length, unlike every other one."""
    words = len(biome.split())
    issues = [f"never in the shot; remove: {m.group(0)}" for m in BIOME_BANNED.finditer(biome)]
    if not BIOME_WORDS[0] <= words <= BIOME_WORDS[1]:
        issues.append(f"{words} words; write {BIOME_WORDS[0]} to {BIOME_WORDS[1]}")
    if coral and not CORAL.search(biome):
        issues.append("you said coral is true; show the coral or sponges")
    if not coral:
        issues += [f"you said coral is false; remove: {m.group(0)}" for m in CORAL.finditer(biome)]
    if "." in biome.strip().rstrip("."):
        issues.append("one phrase, no full stops")
    mine = _words(biome)
    for other in used:
        theirs = _words(other)
        shared = len(mine & theirs) / max(len(mine | theirs), 1)
        if shared > MOST_SHARED:
            issues.append(f"too like one already used, make it clearly different: {other}")
    return issues


def write_biome(meta: dict[str, Any], used: list[str], writing: Writing) -> Biome:
    """One model call, retried on failed checks. Raises AgentStoppedError if it cannot pass."""
    agent: Agent[None, Biome] = Agent(
        _guarded(writing),
        output_type=Biome,
        instructions=BIOME_SYSTEM,
        retries=writing.limits.script_revisions,
    )

    @agent.output_validator
    def validate(written: Biome) -> Biome:
        issues = biome_issues(written.biome, used, written.coral)
        if issues:
            raise ModelRetry("Fix these and answer again:\n" + "\n".join(issues))
        return written

    facts = {k: meta[k] for k in ("place", "lat", "lon", "depth_m", "habitat", "note") if k in meta}
    prompt = f"FACTS: {facts}\nALREADY USED: {json.dumps(used)}"
    result: Biome = _run(agent, prompt, writing, "low")
    return result
