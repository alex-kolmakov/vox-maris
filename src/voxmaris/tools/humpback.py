"""Find sustained humpback song. A separate process and environment, like speech."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import SourceRef
from voxmaris.errors import PermanentError, TransientError
from voxmaris.runner import Tool, ToolContext, ToolResult

SCORE = 0.9
MIN_RUN_S = 20
MIN_SAMPLE_RATE = 10000
_TAIL = 300


class HumpbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    python: str
    worker: str


class HumpbackRuns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runs: list[tuple[float, float]]


def sustained_runs(scores: list[float]) -> list[tuple[float, float]]:
    """Stretches of confident seconds. Isolated ones fooled the model on non-whale audio."""
    runs: list[tuple[float, float]] = []
    start: int | None = None
    for second, value in enumerate([*scores, 0.0]):
        if value >= SCORE and start is None:
            start = second
        elif value < SCORE and start is not None:
            if second - start >= MIN_RUN_S:
                runs.append((float(start), float(second)))
            start = None
    return runs


class FindHumpback(Tool[HumpbackInput, HumpbackRuns]):
    name = "find_humpback"
    version = "1"
    input_model = HumpbackInput
    output_model = HumpbackRuns
    timeout_s = 7200.0

    def run(self, inp: HumpbackInput, ctx: ToolContext) -> ToolResult[HumpbackRuns]:
        if not Path(inp.python).is_file():
            raise PermanentError(
                f"model environment not found at {inp.python}; run make setup-media"
            )
        request = ctx.artifacts_dir / "humpback_request.json"
        scores_path = ctx.artifacts_dir / "humpback_scores.json"
        request.write_text(json.dumps({"path": inp.source.path, "out": str(scores_path)}))
        try:
            subprocess.run(  # noqa: S603  (fixed argument list, no shell)
                [inp.python, "-I", inp.worker, str(request)],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_s - 60,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientError("humpback scoring timed out") from exc
        except subprocess.CalledProcessError as exc:
            raise PermanentError(f"humpback scoring failed: {exc.stderr[-_TAIL:]}") from exc
        scores = json.loads(scores_path.read_text())
        return ToolResult(HumpbackRuns(runs=sustained_runs(scores)))
