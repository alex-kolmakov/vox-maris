"""Fingerprint a source file so every later result is tied to its exact bytes."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from hydrophone_listener.contracts import SourceRef
from hydrophone_listener.errors import PermanentError
from hydrophone_listener.runner import Tool, ToolContext, ToolResult

_READ_BYTES = 1 << 22


class FingerprintInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    size_bytes: int
    mtime_ns: int


class FingerprintSource(Tool[FingerprintInput, SourceRef]):
    name = "fingerprint_source"
    version = "1"
    input_model = FingerprintInput
    output_model = SourceRef
    timeout_s = 1800.0

    def run(self, inp: FingerprintInput, ctx: ToolContext) -> ToolResult[SourceRef]:
        digest = hashlib.sha256()
        try:
            with Path(inp.path).open("rb") as handle:
                while chunk := handle.read(_READ_BYTES):
                    digest.update(chunk)
        except OSError as exc:
            raise PermanentError(f"cannot read source: {exc.strerror}") from exc
        return ToolResult(
            SourceRef(path=inp.path, sha256=digest.hexdigest(), size_bytes=inp.size_bytes)
        )
