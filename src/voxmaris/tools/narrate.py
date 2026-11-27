"""Speak the script, in a separate process and environment so the core stays model-free."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from voxmaris.errors import PermanentError, TransientError
from voxmaris.runner import Tool, ToolContext, ToolResult

NARRATION_DIR = "narration"
_TAIL = 300


class NarrateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    texts: dict[str, str]
    voice: str
    regenerations: int
    python: str
    worker: str
    ming_dir: str = ""
    speed: float = 0.0  # Kokoro's speaking speed; 0 keeps the worker's default


class SegmentAudio(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    seconds: float
    recall: float
    regenerated: int


class NarrateOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segments: dict[str, SegmentAudio]


class Narrate(Tool[NarrateInput, NarrateOutput]):
    name = "narrate"
    version = "4"
    input_model = NarrateInput
    output_model = NarrateOutput
    timeout_s = 3600.0

    def run(self, inp: NarrateInput, ctx: ToolContext) -> ToolResult[NarrateOutput]:
        if not Path(inp.python).is_file():
            raise PermanentError(
                f"speech environment not found at {inp.python}; run make setup-media"
            )
        out = ctx.artifacts_dir / NARRATION_DIR
        out.mkdir(exist_ok=True)
        request = out / "request.json"
        request.write_text(
            json.dumps(
                {
                    "texts": inp.texts,
                    "voice": inp.voice,
                    "regenerations": inp.regenerations,
                    "ming_dir": inp.ming_dir,
                    "speed": inp.speed,
                    "out_dir": str(out),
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
            raise TransientError("narration timed out") from exc
        except subprocess.CalledProcessError as exc:
            raise PermanentError(f"narration failed: {exc.stderr[-_TAIL:]}") from exc
        report = json.loads((out / "report.json").read_text())
        return ToolResult(
            NarrateOutput(
                segments={
                    key: SegmentAudio(**{**value, "file": f"{NARRATION_DIR}/{value['file']}"})
                    for key, value in report.items()
                }
            )
        )
