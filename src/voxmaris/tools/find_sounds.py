"""Run the detector on one chunk, and calibrate its noise floor once per configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field
from scipy import signal

from voxmaris import detection
from voxmaris.errors import PermanentError
from voxmaris.runner import Tool, ToolContext, ToolResult
from voxmaris.store import atomic_write
from voxmaris.tools.measure_chunk import ChunkInput


class FloorInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rate: int
    seconds: float


class Floors(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    LF: float
    MAIN: float
    percussive: tuple[float, ...]


class CalibrateFloor(Tool[FloorInput, Floors]):
    name = "calibrate_floor"
    version = "1"
    input_model = FloorInput
    output_model = Floors
    timeout_s = 300.0

    def run(self, inp: FloorInput, ctx: ToolContext) -> ToolResult[Floors]:
        floors = detection.noise_floor(inp.rate, inp.seconds)
        return ToolResult(Floors(LF=floors.LF, MAIN=floors.MAIN, percussive=floors.percussive))


class FindInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk: ChunkInput
    floors: Floors
    analysis_rate: int = Field(gt=0)


class FindOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    reference: str
    funnel: dict[str, int]


def analysis_rate_for(rate: int) -> int:
    """Very high rates are reduced so a chunk fits in memory. Clicks above this are not analysed."""
    return min(rate, detection.ANALYSIS_MAX_RATE)


def chunk_name(index: int) -> str:
    """The artifact name of one chunk's detections."""
    return f"chunk-{index:06d}.json"


class FindSounds(Tool[FindInput, FindOutput]):
    name = "find_sounds"
    version = "7"
    input_model = FindInput
    output_model = FindOutput
    timeout_s = 900.0

    def run(self, inp: FindInput, ctx: ToolContext) -> ToolResult[FindOutput]:
        chunk = inp.chunk
        try:
            with sf.SoundFile(Path(chunk.source.path)) as handle:
                handle.seek(chunk.start_frame)
                data = handle.read(chunk.frames, dtype="float64", always_2d=True)[:, 0]
                source_rate = handle.samplerate
        except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
            raise PermanentError(f"chunk {chunk.index} could not be decoded") from exc
        if len(data) < chunk.frames:
            raise PermanentError(f"chunk {chunk.index} is shorter than its header promised")
        x = np.nan_to_num(data)
        if inp.analysis_rate != source_rate:
            x = signal.resample_poly(x, inp.analysis_rate, source_rate)
        x = x - x.mean()
        floors = detection.NoiseFloors(inp.floors.LF, inp.floors.MAIN, inp.floors.percussive)
        sounds, percussive, funnel, short = detection.analyse_chunk(x, inp.analysis_rate, floors)
        offset = chunk.start_frame / source_rate
        payload: dict[str, Any] = {
            "index": chunk.index,
            "start_s": offset,
            "short_times": [round(t + offset, 2) for t in short],
            "soundscape": detection.soundscape(x, inp.analysis_rate),
            "crackle": detection.crackle_stats(x, inp.analysis_rate),
            "sounds": [_shift(row, offset) for row in sounds],
            "percussive": [_shift(row, offset) for row in percussive],
        }
        reference = chunk_name(chunk.index)
        atomic_write(ctx.artifacts_dir / reference, json.dumps(payload).encode())
        return ToolResult(FindOutput(index=chunk.index, reference=reference, funnel=funnel))


def _shift(row: dict[str, Any], offset: float) -> dict[str, Any]:
    return {**row, "t0": row["t0"] + offset, "t1": row["t1"] + offset}
