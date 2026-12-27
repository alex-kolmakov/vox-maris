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
from voxmaris.prompts import fingerprint, load

PROMPTS = load("judge")
JUDGE_VERSION = fingerprint("judge")  # a changed question makes every old verdict stale
WARNINGS = frozenset({"not_a_photo"})  # noted, but too strict to reject a picture by itself
RETRY_TEMPERATURE = 0.4  # at 0 the model can think in circles until its tokens run out


def _asked(question: str) -> Any:
    return Field(description=" ".join(PROMPTS["questions"][question].split()))


class Faults(BaseModel):
    """Each is a reason to reject the picture, except those in WARNINGS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seen: str = _asked("seen")
    wrong_habitat: bool = _asked("wrong_habitat")
    wrong_light: bool = _asked("wrong_light")
    above_water: bool = _asked("above_water")
    wrong_view: bool = _asked("wrong_view")
    writing: bool = _asked("writing")
    equipment_or_people: bool = _asked("equipment_or_people")
    not_a_photo: bool = _asked("not_a_photo")
    animal: bool = _asked("animal")
    coral: bool = _asked("coral")
    malformed: bool = _asked("malformed")
    dark_edge_object: bool = _asked("dark_edge_object")

    def names(self) -> list[str]:
        """The faults that reject the picture; empty means it passes."""
        found = self.model_dump().items()
        return [name for name, value in found if value is True and name not in WARNINGS]

    def warnings(self) -> list[str]:
        return [name for name in sorted(WARNINGS) if getattr(self, name)]


def judge_frames(images: list[bytes], brief: dict[str, str], writing: Writing) -> Faults:
    """One look at several JPEG frames of a clip, in order: a fault in any of them counts."""
    return _judge(images, "image/jpeg", brief, writing, " ".join(PROMPTS["frames"].split()))


def judge_still(image: bytes, media_type: str, brief: dict[str, str], writing: Writing) -> Faults:
    """One model call, and a second if the first gives no usable answer. Raises AgentStoppedError
    when neither does."""
    return _judge([image], media_type, brief, writing)


def _judge(
    images: list[bytes], media_type: str, brief: dict[str, str], writing: Writing, about: str = ""
) -> Faults:
    try:
        return _ask(images, media_type, brief, writing, writing.profile.temperature, about)
    except AgentStoppedError:
        return _ask(images, media_type, brief, writing, RETRY_TEMPERATURE, about)


def _ask(
    images: list[bytes], media_type: str, brief: dict[str, str], writing: Writing,
    temperature: float, about: str,
) -> Faults:  # fmt: skip
    agent: Agent[None, Any] = Agent(
        _guarded(writing), output_type=NativeOutput(Faults), instructions=PROMPTS["instructions"]
    )
    prompt = (
        f"Expected scene: {brief['scene']}\n"
        f"Expected light: {brief['light']}\n"
        f"Water surface and sunlight: {brief['surface']}\n"
        f"Coral and sponges: {brief['coral']}\n{about}"
    )
    profile = writing.profile
    try:
        found: Faults = agent.run_sync(
            [prompt, *(BinaryContent(data=image, media_type=media_type) for image in images)],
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
