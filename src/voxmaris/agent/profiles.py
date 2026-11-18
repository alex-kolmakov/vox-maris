"""Load pinned model profiles and build a model client."""

from __future__ import annotations

from importlib import resources
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str
    model: str
    context_length: PositiveInt
    temperature: float = Field(ge=0)
    seed: int
    max_tokens: PositiveInt
    request_timeout_s: PositiveFloat
    usd_per_1k_input: float = Field(ge=0)
    usd_per_1k_output: float = Field(ge=0)
    writer_reasoning: str = "low"
    judge_reasoning: str = "low"


class _ProfileFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    profiles: dict[str, ModelProfile]
    video: dict[str, Any] = {}  # read by voxmaris.videoprofile


def load_profile(name: str) -> ModelProfile:
    """A named model profile from models.yaml; unknown names list the known ones."""
    text = resources.files("voxmaris").joinpath("models.yaml").read_text()
    profiles = _ProfileFile.model_validate(yaml.safe_load(text)).profiles
    if name not in profiles:
        raise ValueError(f"unknown model profile {name!r}; known: {sorted(profiles)}")
    return profiles[name]


def build_model(profile: ModelProfile) -> OpenAIChatModel:
    """An OpenAI-compatible client. Retries are ours, so the client must not add its own."""
    provider = OpenAIProvider(base_url=profile.base_url, api_key="not-needed-locally")
    provider.client.max_retries = 0
    return OpenAIChatModel(profile.model, provider=provider)
