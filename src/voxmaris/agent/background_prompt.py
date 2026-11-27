"""Write the prompt for the teaser's moving background, with the run's language model.

The background should look like real footage filmed where the recording was made, in the style
real footage from that depth has:

  deep (200 m and below)   an ROV's own white lights in black water: a pool of light in front of
                           the camera falling off to black, marine snow flaring as it crosses
                           the beams (backscatter), a slow forward drift
  blue (30 to 200 m)       natural light only: red long gone, monotone blue, low contrast, dim
                           light from far above fading to dark below
  shallow (above 30 m)     a diver's camera in natural light: sun rays and moving caustics, the
                           colour and clarity of that place's water (clear turquoise on a
                           tropical reef, green and murky on a temperate coast)

What the water at a place is like comes from the model's own knowledge, so it is saved with the
run. Nothing may be in the water: no animal, plant or seabed to look at, and above all no
instrument (a generated hydrophone has never once looked right). A code check refuses any of
them, and any failure falls back to a fixed prompt for the depth, so a background is always
possible.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry

from voxmaris.agent.writer import Writing, _guarded, _run

PROMPT_VERSION = "4"
WORDS = (30, 80)
DEEP_M = 200.0
BLUE_M = 30.0
ICE_CEILING_M = 100.0  # deeper than this, the ice above is far out of sight

SYSTEM = """\
You write one prompt for a text-to-video model. It makes a five-second clip that plays, looped,
as the moving background of a short video about an underwater sound recording made at the place
and depth you are given. It must look like real documentary footage filmed there, not CGI.

Use the style real footage from that depth has:
- deep (200 m and deeper): filmed by a deep-sea ROV with its own white lights. The water is
  black; the only light is a soft pool in front of the camera from the vehicle's lamps, falling
  off to black at the edges. Marine snow, pale flakes of sinking organic matter, flares bright
  as it crosses the beams (backscatter) and streams toward the camera as it drifts slowly
  forward. Natural colour under white light, slight film grain.
- blue (30 to 200 m): natural light only. Red is long gone: monotone deep blue, low contrast,
  dim light from far above fading to near black below. Fine particles drift toward the camera
  as it moves slowly forward.
- shallow (above 30 m): a diver's camera in natural light. Soft sun rays slant down and caustic
  light ripples from the surface. Give the water the colour and clarity it really has at that
  place, from what you know: clear turquoise over a tropical reef, green and murky off a
  temperate coast with plankton, green-blue in a cold kelp coast. Particles drift toward the
  camera as it moves slowly forward.
Under sea ice the ice is visible only in shallow water; deeper than about 100 m it is far out of
sight and the deep style applies.

Only water, light and drifting particles: nothing to look at. Never an animal, fish, plant, kelp,
coral, rock, seabed, instrument, device, cable, lamp, vehicle, diver, person, boat, text or logo.
Say plainly that the camera moves forward and the particles stream toward the camera.
One flowing paragraph, 30 to 80 words, starting with "Photorealistic underwater footage".
"""

NEGATIVE = (
    "CGI, 3D render, illustration, painting, cartoon, anime, video game, stylized, oversaturated, "
    "neon, static, still image, frozen, freeze frame, slideshow, camera shake, handheld, jitter, "
    "flicker, strobe, spinning, tumbling, morphing, text, watermark, logo, subtitles, people, "
    "divers, boat, submarine, ROV, lamp, hydrophone, instrument, machine, cable, fish, animals, "
    "plants, coral, rocks, seabed"
)

BANNED = re.compile(
    r"\b(hydrophones?|instruments?|microphones?|devices?|sensors?|cables?|moorings?|buoys?|"
    r"people|person|boats?|ships?|submarines?|animals?|fish(es)?|whales?|dolphins?|sharks?|"
    r"jellyfish|siphonophores?|plants?|kelp|seagrass|coral|rocks?|seabed|sea floor|seafloor|"
    r"sand|text|logo|words?|letters?)\b",
    re.IGNORECASE,
)
TOWARD = re.compile(r"\b(toward|towards)\b.{0,20}\bcamera\b", re.IGNORECASE)
MOTION = re.compile(r"\b(forward|drift\w*|stream\w*|mov\w*|glid\w*|flow\w*)\b", re.IGNORECASE)
OPENING = "Photorealistic underwater footage"

TEMPLATES = {
    "shallow": (
        "Photorealistic underwater footage in shallow sunlit water filmed by a diver's camera. "
        "Soft sun rays slant down from the surface and caustic light ripples through the water. "
        "The camera moves slowly forward and tiny particles stream toward the camera and drift "
        "past on all sides. Natural colour, gentle continuous motion."
    ),
    "blue": (
        "Photorealistic underwater footage in deep open water, natural light only: monotone deep "
        "blue, low contrast, dim light from far above fading to near black below. The camera "
        "moves slowly forward and fine particles stream toward the camera and drift past. "
        "Continuous gentle motion, slight grain."
    ),
    "deep": (
        "Photorealistic underwater footage from a deep-sea ROV in black water, lit only by a "
        "soft pool of white light in front of the camera that falls off to black at the edges. "
        "The camera drifts slowly forward and pale flakes of marine snow stream toward the "
        "camera, flaring bright as they cross the beams. Natural colour, slight film grain."
    ),
    "ice": (
        "Photorealistic underwater footage just beneath sea ice: a dim ceiling of ice above "
        "with faint blue-green light glowing through it, dark water below. The camera moves "
        "slowly forward and tiny particles stream toward the camera and drift past. Natural "
        "colour, continuous gentle motion."
    ),
}


class BackgroundPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    style: str = Field(description="deep, blue or shallow, as the depth gives it")
    water: str = Field(description="what the water at this place is like, from what you know")
    uncertain: str = Field(description="what you are unsure of, or an empty string")
    prompt: str = Field(min_length=80, max_length=700)


def style_for(meta: dict[str, Any]) -> str:
    """Which kind of real footage the depth calls for."""
    depth = float(meta.get("depth_m", 0.0))
    if "ice" in str(meta.get("note", "")).lower() and depth < ICE_CEILING_M:
        return "ice"
    return "deep" if depth >= DEEP_M else "blue" if depth >= BLUE_M else "shallow"


def prompt_issues(prompt: str) -> list[str]:
    """Checks that need no model. Empty means the prompt may be used."""
    words = len(prompt.split())
    issues = [f"nothing may be in the water; remove: {m.group(0)}" for m in BANNED.finditer(prompt)]
    if not WORDS[0] <= words <= WORDS[1]:
        issues.append(f"{words} words; write {WORDS[0]} to {WORDS[1]}")
    if not (MOTION.search(prompt) and TOWARD.search(prompt)):
        issues.append(
            "say that the camera moves forward and the particles stream toward the camera"
        )
    if not prompt.startswith(OPENING):
        issues.append(f'start with "{OPENING}"')
    return issues


def template_prompt(meta: dict[str, Any]) -> str:
    """A fixed prompt for the depth, for when no model is available or none passes the checks."""
    return TEMPLATES[style_for(meta)]


def write_background_prompt(meta: dict[str, Any], writing: Writing) -> BackgroundPrompt:
    """One model call, retried on failed checks. Raises AgentStoppedError if it cannot pass."""
    agent: Agent[None, BackgroundPrompt] = Agent(
        _guarded(writing),
        output_type=BackgroundPrompt,
        instructions=SYSTEM,
        retries=writing.limits.script_revisions,
    )
    wanted = style_for(meta)

    @agent.output_validator
    def validate(written: BackgroundPrompt) -> BackgroundPrompt:
        issues = prompt_issues(written.prompt)
        if wanted not in ("ice", written.style):
            issues.append(f"at this depth the style is {wanted}, not {written.style}")
        if issues:
            raise ModelRetry("Fix these and write the prompt again:\n" + "\n".join(issues))
        return written

    facts = {k: meta[k] for k in ("place", "lat", "lon", "depth_m", "note") if k in meta}
    result: BackgroundPrompt = _run(agent, f"FACTS: {facts}", writing, "low")
    return result
