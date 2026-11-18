"""The pinned video-generation model, read from models.yaml like the language-model profiles."""

from __future__ import annotations

from importlib import resources

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class VideoProfile(BaseModel):
    """One hosted video model. The key is never here: it comes from the environment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    resolution: str
    seconds: PositiveInt = Field(le=15)
    request_timeout_s: PositiveFloat
    usd_per_second: float = Field(ge=0)  # a shadow price until the provider's rate is confirmed
    watermark: str
    licence_note: str
    tag: str  # what the on-screen disclosure says about this footage


def load_video_profile(name: str) -> VideoProfile:
    """A named video profile from models.yaml; unknown names list the known ones."""
    text = resources.files("voxmaris").joinpath("models.yaml").read_text()
    raw = yaml.safe_load(text).get("video", {})
    if name not in raw:
        raise ValueError(f"unknown video profile {name!r}; known: {sorted(raw)}")
    return VideoProfile.model_validate(raw[name])
