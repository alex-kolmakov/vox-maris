"""Load and validate the limits file."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    max_file_bytes: PositiveInt
    max_duration_s: PositiveFloat
    min_duration_s: PositiveFloat
    min_sample_rate: PositiveInt
    max_sample_rate: PositiveInt
    max_channels: PositiveInt
    low_sample_rate: PositiveInt
    inspect_blocks: PositiveInt
    heavy_clip_fraction: float = Field(gt=0, lt=1)
    quiet_rms_dbfs: float = Field(lt=0)
    run_wall_s: PositiveFloat
    run_retries: int = Field(ge=0)
    tool_max_attempts: PositiveInt
    timeout_attempts: PositiveInt
    backoff_base_s: float = Field(ge=0)
    backoff_cap_s: float = Field(ge=0)
    max_dead_fraction: float = Field(ge=0, le=1)
    chunk_s: PositiveFloat
    llm_usd: float = Field(ge=0)
    gpu_usd: float = Field(ge=0)
    judge_usd: float = Field(ge=0)
    judge_retries: int = Field(ge=0)
    judge_timeout_attempts: PositiveInt
    agent_turns: PositiveInt
    script_revisions: int = Field(ge=0)
    voice_regenerations: int = Field(ge=0)
    max_sounds: PositiveInt

    @classmethod
    def load(cls, path: Path | None = None) -> Self:
        """Read limits from `path`, or the packaged defaults."""
        if path is None:
            text = resources.files("voxmaris").joinpath("limits.yaml").read_text()
        else:
            text = path.read_text()
        return cls.model_validate(yaml.safe_load(text))
