"""Look at a still picture and decide whether it may become a video's first frame.

The vision model only answers a fixed list of yes/no questions about faults. The code decides:
any fault rejects the picture, so the rule is the same every time and can be read here.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, BinaryContent, NativeOutput
from pydantic_ai.exceptions import AgentRunError, UserError
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from voxmaris.agent.writer import Writing, _guarded
from voxmaris.errors import AgentStoppedError

# 4 was told the depth and rejected 16 of 27 good stills; 5 is 3 with clearer surface rules
# 6: no animals (the owner's rule); 7: no coral either, unless the recording is named for it
JUDGE_VERSION = "7"
WARNINGS = frozenset({"not_a_photo"})  # noted, but too strict to reject a picture by itself
RETRY_TEMPERATURE = 0.4  # at 0 the model can think in circles until its tokens run out

INSTRUCTIONS = """\
You check a generated still picture before it is used as the background of an underwater video.
First describe what is really in the picture, including its corners and edges. Look closely at
each animal and coral in the foreground: is it one whole, possible thing? Look for
small or distant animals too. Then answer each
question about faults with true if the picture has that fault and false if it does not.
Judge only what you can see. The expected scene is a guide to the habitat: a missing species,
a different count or a different camera angle is not a fault.
"""


class Faults(BaseModel):
    """Each is a reason to reject the picture, except those in WARNINGS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seen: str = Field(description="what is in the picture, corners and edges included")
    wrong_habitat: bool = Field(description="shows a clearly different habitat than expected")
    wrong_light: bool = Field(
        description="clearly contradicts the expected light, or shows the water surface or "
        "sunlight where the brief says they must not be; brighter or dimmer than expected is fine"
    )
    above_water: bool = Field(description="shows the water surface from above, sky, or land")
    writing: bool = Field(description="any text, letters, signature, watermark, logo or border")
    equipment_or_people: bool = Field(
        description="any hydrophone, instrument, cable, mooring, vehicle, boat, diver or person"
    )
    not_a_photo: bool = Field(
        description="unmistakably a painting, drawing or cartoon; vivid colours, smooth "
        "surfaces or dramatic light are fine"
    )
    animal: bool = Field(
        description="any animal, even tiny, distant or partly hidden: fish, sea star, brittle "
        "star, urchin, anemone, sea cucumber, worm, crab, jellyfish"
    )
    coral: bool = Field(
        description="coral or sponges are visible although the brief says they are not allowed"
    )
    malformed: bool = Field(
        description="a coral, sponge or plant is deformed, fused with something else, or has a "
        "shape, colour or texture that is an obvious artefact"
    )
    dark_edge_object: bool = Field(
        description="an unexplained dark object cuts in from an edge; plain dark water is fine"
    )

    def names(self) -> list[str]:
        """The faults that reject the picture; empty means it passes."""
        found = self.model_dump().items()
        return [name for name, value in found if value is True and name not in WARNINGS]

    def warnings(self) -> list[str]:
        return [name for name in sorted(WARNINGS) if getattr(self, name)]


def judge_still(image: bytes, media_type: str, brief: dict[str, str], writing: Writing) -> Faults:
    """One model call, and a second if the first gives no usable answer. Raises AgentStoppedError
    when neither does."""
    try:
        return _ask(image, media_type, brief, writing, writing.profile.temperature)
    except AgentStoppedError:
        return _ask(image, media_type, brief, writing, RETRY_TEMPERATURE)


def _ask(
    image: bytes, media_type: str, brief: dict[str, str], writing: Writing, temperature: float
) -> Faults:
    agent: Agent[None, Any] = Agent(
        _guarded(writing), output_type=NativeOutput(Faults), instructions=INSTRUCTIONS
    )
    prompt = (
        f"Expected scene: {brief['scene']}\n"
        f"Expected light: {brief['light']}\n"
        f"Water surface and sunlight: {brief['surface']}\n"
        f"Coral and sponges: {brief['coral']}"
    )
    profile = writing.profile
    try:
        found: Faults = agent.run_sync(
            [prompt, BinaryContent(data=image, media_type=media_type)],
            model_settings=ModelSettings(
                temperature=temperature,
                max_tokens=profile.max_tokens,
                timeout=profile.request_timeout_s,
            ),
            usage_limits=UsageLimits(request_limit=writing.limits.agent_turns),
        ).output
    except (AgentRunError, UserError) as exc:
        raise AgentStoppedError(f"judge failed: {type(exc).__name__}") from exc
    return found
