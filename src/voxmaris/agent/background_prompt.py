"""Write the prompt for the teaser's moving background, with the run's language model.

The background runs under the whole video, so it must hold nothing to look at: water, light and
drifting particles only, lit as the depth would light it. The model gets the depth, the place and
the uploader's note. A code check refuses any subject (instruments above all: a generated
hydrophone has never once looked right), and any failure falls back to a fixed prompt for the
depth, so a background is always possible.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry

from voxmaris.agent.writer import Writing, _guarded, _run

PROMPT_VERSION = "1"
WORDS = (25, 70)

SYSTEM = """\
You write one prompt for a text-to-video model. It makes a five-second clip that plays, looped,
as the moving background of a short video about an underwater sound recording. Nothing in it
may draw the eye: it is only water, light and tiny drifting particles.

Write it from the depth, the place and the note you are given:
- Light for the depth: 0-30 m clear turquoise with soft sun rays from above; 30-200 m blue,
  dim light from far above; 200-1000 m almost black with a faint blue glow; below 1000 m black.
  Under sea ice: a dark ceiling of ice above with faint blue-green light coming through.
- Motion is essential, or the clip looks like a still image: the camera travels steadily
  forward through the water, and countless particles stream toward the camera and past it on
  all sides, the nearest ones large and soft. Say it this plainly. Continuous, smooth, no cuts.
- Natural colour, soft focus.

Never put anything in the water: no instrument, device, cable, mooring, camera, diver, person,
boat, submarine, animal, fish, whale, plant, coral, rock, seabed, ice floe edge, text or logo.
One flowing paragraph, 25 to 70 words, subject first.
"""

NEGATIVE = (
    "static, still image, frozen, freeze frame, slideshow, camera shake, handheld, jitter, "
    "flicker, strobe, spinning, tumbling, morphing, text, watermark, logo, subtitles, people, "
    "divers, boat, submarine, hydrophone, instrument, machine, cable, fish, animals, coral, rocks, "
    "cartoon, oversaturated, neon"
)

BANNED = re.compile(
    r"\b(hydrophones?|instruments?|microphones?|devices?|sensors?|cables?|moorings?|cameras? rig|"
    r"buoys?|divers?|people|person|boats?|ships?|submarines?|rov|animals?|fish(es)?|whales?|"
    r"dolphins?|sharks?|jellyfish|plants?|kelp|coral|reefs?|rocks?|seabed|sea floor|seafloor|"
    r"sand|text|logo|words?|letters?)\b",
    re.IGNORECASE,
)
TOWARD = re.compile(r"\b(toward|towards)\b.{0,20}\bcamera\b", re.IGNORECASE)
MOTION = re.compile(r"\b(forward|drift\w*|stream\w*|mov\w*|glid\w*|flow\w*)\b", re.IGNORECASE)

TEMPLATES = {
    "shallow": (
        "Underwater in clear turquoise water. Soft beams of sunlight slant down from above and "
        "sway gently. The camera travels steadily forward and tiny specks stream toward the "
        "camera and drift past on all sides. Continuous smooth motion, soft focus, natural "
        "colour, nothing else in the water."
    ),
    "twilight": (
        "Underwater in deep blue water, dim light from far above. The camera travels steadily "
        "forward and tiny white specks stream toward the camera and drift past on all sides. "
        "Continuous smooth motion, soft focus, natural colour, nothing else in the water."
    ),
    "deep": (
        "Underwater in the dark deep sea, almost black water with a faint blue glow. The camera "
        "moves steadily forward through the water, and countless white specks of marine snow "
        "stream toward the camera and drift past on all sides, the nearest ones large and soft. "
        "Tiny blue sparks of bioluminescence flicker on and off. Continuous smooth motion "
        "throughout, natural colour, nothing else in the water."
    ),
    "ice": (
        "Underwater beneath sea ice: a dark ceiling of ice above with faint blue-green light "
        "glowing through it. The camera travels steadily forward and tiny specks stream toward "
        "the camera and drift past on all sides. Continuous smooth motion, soft focus, natural "
        "colour, nothing else in the water."
    ),
}


class BackgroundPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    light: str = Field(description="the light you chose for this depth and place, and why")
    prompt: str = Field(min_length=80, max_length=600)


def prompt_issues(prompt: str) -> list[str]:
    """Checks that need no model. Empty means the prompt may be used."""
    words = len(prompt.split())
    issues = [f"nothing may be in the water; remove: {m.group(0)}" for m in BANNED.finditer(prompt)]
    if not WORDS[0] <= words <= WORDS[1]:
        issues.append(f"{words} words; write {WORDS[0]} to {WORDS[1]}")
    if not (MOTION.search(prompt) and TOWARD.search(prompt)):
        issues.append(
            "say that the camera travels forward and the particles stream toward it and past it"
        )
    return issues


def template_prompt(meta: dict[str, Any]) -> str:
    """A fixed prompt for the depth, for when no model is available or none passes the checks."""
    if "ice" in str(meta.get("note", "")).lower():
        return TEMPLATES["ice"]
    depth = float(meta.get("depth_m", 0.0))
    return TEMPLATES["shallow" if depth < 30 else "twilight" if depth < 200 else "deep"]


def write_background_prompt(meta: dict[str, Any], writing: Writing) -> BackgroundPrompt:
    """One model call, retried on failed checks. Raises AgentStoppedError if it cannot pass."""
    agent: Agent[None, BackgroundPrompt] = Agent(
        _guarded(writing),
        output_type=BackgroundPrompt,
        instructions=SYSTEM,
        retries=writing.limits.script_revisions,
    )

    @agent.output_validator
    def validate(written: BackgroundPrompt) -> BackgroundPrompt:
        issues = prompt_issues(written.prompt)
        if issues:
            raise ModelRetry("Fix these and write the prompt again:\n" + "\n".join(issues))
        return written

    facts = {k: meta[k] for k in ("place", "depth_m", "note") if k in meta}
    result: BackgroundPrompt = _run(agent, f"FACTS: {facts}", writing, "low")
    return result
