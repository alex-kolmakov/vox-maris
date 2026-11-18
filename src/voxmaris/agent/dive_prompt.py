"""Write the one-shot dive prompt from coordinates, with the run's language model.

The model gets only the coordinates and the depth. It writes one continuous-shot prompt for the
video model: Earth in orbit, closing in on the place, through a calm surface, then looking up while
sinking, the light matching the depth. What it says about the place is its own knowledge and can be
wrong, so the prompt is saved with the run and its hash goes in the manifest. Any failure falls
back to the fixed template in tools/dive.py, so a video is always possible.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from voxmaris.agent.writer import Writing, _guarded, _run

SYSTEM = """\
You write prompts for a text-to-video model. You are given the latitude and longitude of an
underwater microphone, and sometimes its depth. From your own knowledge work out what is there,
then write ONE prompt for a single continuous camera movement with no cuts: orbit view of Earth
with the continents visible, slowly closing in on that exact place, down through the atmosphere to
the sea surface there, through the surface, turning over smoothly to look straight UP at the
underside of the surface, then sinking very slowly, always looking up.

Rules:
- Name the ocean or sea and the large-scale geography seen from space, correct for the
  coordinates. Describe the surface there as it really is (open swell, calm shallows, pack ice).
  If you are unsure, say it in "uncertain" and keep the description generic.
- The light while sinking must match the depth: 0-30 m clear tropical, bright turquoise with rays;
  30-100 m blue, rays fading; 100-200 m deep blue to dark navy; 200-1000 m twilight fading to
  pitch black, no surface visible below about 600 m; under sea ice darker at every depth.
- Show seabed or reef only if it would really be lit at that depth; otherwise say no seabed.
- The camera approaches the sea from above, slow and steady. Crossing the surface is calm and
  clean: a smooth sheet the camera slips through, with no splash, foam, droplets or breaking
  water. Never write plunge, dive, crash, burst or splash. Just under the surface the camera makes
  one smooth half-turn and settles pointing exactly vertical. Then it moves straight down at a
  constant slow speed, the surface growing smaller and dimmer and the colour darkening. No shake.
- Flowing description, subject first, no lists, no brackets, under 230 words.
"""


class DivePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    knowledge: str = Field(description="what you know about this place")
    uncertain: str = Field(description="what you are unsure of, or an empty string")
    prompt: str = Field(min_length=80, max_length=2500)


def write_dive_prompt(
    lat: float, lon: float, depth_m: float | None, place: str, writing: Writing
) -> DivePrompt:
    """One model call. Raises AgentStoppedError if the model cannot produce a prompt."""
    agent: Agent[None, DivePrompt] = Agent(
        _guarded(writing),
        output_type=DivePrompt,
        instructions=SYSTEM,
        retries=writing.limits.script_revisions,
    )
    depth = f", depth about {depth_m:g} metres" if depth_m is not None else ""
    named = f" (called '{place}')" if place else ""
    result: DivePrompt = _run(
        agent, f"Latitude {lat}, longitude {lon}{depth}{named}.", writing, "low"
    )
    return result
