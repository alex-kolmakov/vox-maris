"""Run the whale models in their own process and environment."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import SourceRef
from voxmaris.errors import PermanentError, TransientError
from voxmaris.runner import Tool, ToolContext, ToolResult
from voxmaris.sources import model_runs

_TAIL = 300
KILLED = (-9, 137)  # what a process killed by the system (for memory, most often) exits with


class WhalesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceRef
    duration_s: float
    python: str
    worker: str
    rules: str


class WhaleRuns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runs: dict[str, list[tuple[float, float]]]


class FindWhales(Tool[WhalesInput, WhaleRuns]):
    name = "find_whales"
    version = "2"  # 2: short blocks, one score per second
    input_model = WhalesInput
    output_model = WhaleRuns
    timeout_s = 7200.0

    def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
        if not Path(inp.python).is_file():
            raise PermanentError(
                f"model environment not found at {inp.python}; run make setup-media"
            )
        request = ctx.artifacts_dir / "whales_request.json"
        scores_path = ctx.artifacts_dir / "whales_scores.json"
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
            raise TransientError("whale scoring timed out") from exc
        except subprocess.CalledProcessError as exc:
            if exc.returncode in KILLED:
                raise PermanentError("whale scoring was killed, most likely out of memory") from exc
            raise PermanentError(f"whale scoring failed: {exc.stderr[-_TAIL:]}") from exc
        scores = json.loads(scores_path.read_text())
        return ToolResult(WhaleRuns(runs=model_runs(scores, inp.duration_s)))
