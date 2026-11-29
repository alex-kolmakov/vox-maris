"""Tools with scripted behaviour. Module level, so spawned processes can import them."""

from __future__ import annotations

import os
import signal

from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import Resource
from voxmaris.runner import Isolation, Tool, ToolContext, ToolResult


class In(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: int = 0


class Out(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: int


class Echo(Tool[In, Out]):
    name = "echo"
    version = "1"
    input_model = In
    output_model = Out
    isolation = Isolation.INLINE

    def __init__(self) -> None:
        self.runs = 0

    def run(self, inp: In, ctx: ToolContext) -> ToolResult[Out]:
        self.runs += 1
        return ToolResult(Out(value=inp.value))


class Scripted(Echo):
    """Raises the scripted exceptions in order, then succeeds."""

    name = "scripted"

    def __init__(self, *script: Exception) -> None:
        super().__init__()
        self.script = list(script)

    def run(self, inp: In, ctx: ToolContext) -> ToolResult[Out]:
        self.runs += 1
        if self.script:
            raise self.script.pop(0)
        return ToolResult(Out(value=inp.value))


class Paid(Scripted):
    name = "paid"
    cost_resource = Resource.GPU_USD

    def __init__(self, *script: Exception, estimate: float = 0.5, actual: float = 0.2) -> None:
        super().__init__(*script)
        self.estimate = estimate
        self.actual = actual

    def estimate_usd(self, inp: In) -> float:
        return self.estimate

    def run(self, inp: In, ctx: ToolContext) -> ToolResult[Out]:
        result = super().run(inp, ctx)
        return ToolResult(result.output, cost_usd=self.actual, gpu_seconds=3.0)


class InProcess(Tool[In, Out]):
    version = "1"
    input_model = In
    output_model = Out
    isolation = Isolation.PROCESS
    timeout_s = 30.0


class ChildSegfaults(InProcess):
    name = "child_segfaults"

    def run(self, inp: In, ctx: ToolContext) -> ToolResult[Out]:
        os.kill(os.getpid(), signal.SIGSEGV)
        return ToolResult(Out(value=0))
