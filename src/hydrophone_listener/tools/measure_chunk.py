"""Level statistics for one chunk: the first fan-out tool, streamed in bounded blocks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field

from hydrophone_listener.contracts import SourceRef
from hydrophone_listener.errors import PermanentError
from hydrophone_listener.runner import Tool, ToolContext, ToolResult

_BLOCK_FRAMES = 1 << 16
_CLIP_LEVEL = 0.999


class ChunkInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    index: int = Field(ge=0)
    start_frame: int = Field(ge=0)
    frames: int = Field(gt=0)


class ChunkStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    frames: int
    rms_dbfs: float | None
    peak: float
    clipped_fraction: float
    zero_fraction: float
    non_finite: int


class MeasureChunk(Tool[ChunkInput, ChunkStats]):
    name = "measure_chunk"
    version = "1"
    input_model = ChunkInput
    output_model = ChunkStats
    timeout_s = 300.0

    def run(self, inp: ChunkInput, ctx: ToolContext) -> ToolResult[ChunkStats]:
        total = power = peak = clipped = zeros = non_finite = 0.0
        try:
            with sf.SoundFile(Path(inp.source.path)) as handle:
                handle.seek(inp.start_frame)
                while total < inp.frames:
                    want = min(_BLOCK_FRAMES, inp.frames - int(total))
                    block = handle.read(want, dtype="float64", always_2d=True)[:, 0]
                    if block.size == 0:
                        break
                    finite = block[np.isfinite(block)]
                    non_finite += block.size - finite.size
                    power += float(np.sum(finite**2))
                    peak = max(peak, float(np.abs(finite).max()) if finite.size else 0.0)
                    clipped += float(np.sum(np.abs(finite) >= _CLIP_LEVEL))
                    zeros += float(np.sum(finite == 0))
                    total += block.size
        except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
            raise PermanentError(f"chunk {inp.index} could not be decoded") from exc
        if total < inp.frames:
            raise PermanentError(f"chunk {inp.index} is shorter than its header promised")
        mean_power = power / total
        return ToolResult(
            ChunkStats(
                index=inp.index,
                frames=int(total),
                rms_dbfs=10 * float(np.log10(mean_power)) if mean_power > 0 else None,
                peak=peak,
                clipped_fraction=clipped / total,
                zero_fraction=zeros / total,
                non_finite=int(non_finite),
            )
        )
