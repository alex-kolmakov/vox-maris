"""The registry of sounds we may name. Every qualifying detector always runs."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Detector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spoken: str
    screen: str
    claim: Literal["probably", "possibly"]
    words: tuple[str, ...]
    min_rate: int
    how_we_know: str
    about: str | None = None
    crackle_rate: float | None = None
    crackle_kurtosis: float | None = None
    min_closeup_hz: float | None = None
    model: str | None = None
    step_s: float | None = None
    score: float | None = None
    min_run_s: float | None = None
    needs_matching_sound: bool = False
    min_runs_per_hour: float | None = None
    band_hz: tuple[float, float] | None = None
    duration_s: tuple[float, float] | None = None
    rise_db: float | None = None
    min_seconds: float | None = None
    floor_seconds: float | None = None


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    show_min_tonal_frames: float
    show_alone_min_s: float
    show_group_size: int
    contour_max_level_jump_db: float
    contour_scale: str
    whistle_min_range_octaves: float
    trill_min_range_octaves: float
    trill_min_reversals: int
    biological_closeups_per_section: int
    short_sound_s: float
    short_min_repeats: int
    repeat_pitch_octaves: float
    repeat_length_ratio: float
    repeat_min_gap_s: float
    repeat_similarity: float
    repeat_candidates_per_section: int
    repeat_pool_per_candidate: int


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    selection: Selection
    detectors: dict[str, Detector] = Field(min_length=1)


@lru_cache(maxsize=1)
def registry() -> Registry:
    text = resources.files("voxmaris").joinpath("sources.yaml").read_text()
    return Registry.model_validate(yaml.safe_load(text))


def sustained_runs(
    scores: list[float], step_s: float, threshold: float, min_run_s: float
) -> list[tuple[float, float]]:
    """Stretches of confident windows. Isolated ones fooled the models on non-whale audio."""
    runs: list[tuple[float, float]] = []
    start: int | None = None
    for index, value in enumerate([*scores, 0.0]):
        if value >= threshold and start is None:
            start = index
        elif value < threshold and start is not None:
            if (index - start) * step_s >= min_run_s:
                runs.append((start * step_s, index * step_s))
            start = None
    return runs


def model_runs(
    scores: dict[str, list[float]], duration_s: float
) -> dict[str, list[tuple[float, float]]]:
    """Apply each model detector's frozen rule to its raw scores."""
    result: dict[str, list[tuple[float, float]]] = {}
    for key, detector in registry().detectors.items():
        if detector.model is None or detector.model not in scores:
            continue
        assert detector.step_s and detector.score is not None and detector.min_run_s is not None  # noqa: S101
        runs = sustained_runs(
            scores[detector.model], detector.step_s, detector.score, detector.min_run_s
        )
        per_hour = len(runs) / max(duration_s / 3600, 1 / 60)
        if detector.min_runs_per_hour is None or per_hour >= detector.min_runs_per_hour:
            result[key] = runs
    return result
