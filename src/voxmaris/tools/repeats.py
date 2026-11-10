"""Check that short sounds really repeat, by comparing them with a sound model."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import SourceRef
from voxmaris.errors import PermanentError, TransientError
from voxmaris.runner import Tool, ToolContext, ToolResult

_TAIL = 300


class RepeatsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    boxes: list[dict[str, float]]
    groups: list[dict[str, Any]]
    bar: float
    python: str
    worker: str


class RepeatCounts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    counts: list[int]


class CountRepeats(Tool[RepeatsInput, RepeatCounts]):
    name = "count_repeats"
    version = "1"
    input_model = RepeatsInput
    output_model = RepeatCounts
    timeout_s = 3600.0

    def run(self, inp: RepeatsInput, ctx: ToolContext) -> ToolResult[RepeatCounts]:
        if not Path(inp.python).is_file():
            raise PermanentError(
                f"model environment not found at {inp.python}; run make setup-media"
            )
        request = ctx.artifacts_dir / "repeats_request.json"
        out = ctx.artifacts_dir / "repeats_counts.json"
        request.write_text(
            json.dumps(
                {
                    "path": inp.source.path,
                    "boxes": inp.boxes,
                    "groups": inp.groups,
                    "bar": inp.bar,
                    "out": str(out),
                }
            )
        )
        try:
            subprocess.run(  # noqa: S603  (fixed argument list, no shell)
                [inp.python, "-I", inp.worker, str(request)],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_s - 60,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientError("repeat counting timed out") from exc
        except subprocess.CalledProcessError as exc:
            raise PermanentError(f"repeat counting failed: {exc.stderr[-_TAIL:]}") from exc
        return ToolResult(RepeatCounts(counts=json.loads(out.read_text())))
