"""The agent that runs a production: it decides which GPU job to start next, waits for it, looks at
what came back, and decides again. It can only do what the floor (production.py) allows."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry

from voxmaris.agent.writer import Writing, _guarded, _run
from voxmaris.contracts import SpanKind
from voxmaris.prompts import load

TURNS = 80


class Floor(Protocol):
    def overview(self) -> dict[str, Any]: ...
    def submit(self, stage: str, recordings: list[str]) -> dict[str, Any]: ...
    def wait(self) -> dict[str, Any]: ...
    def collect(self) -> dict[str, Any]: ...
    def swap(self, recording: str, spare: str, reason: str) -> dict[str, Any]: ...
    def assemble(self, recordings: list[str]) -> dict[str, Any]: ...
    def finished(self) -> bool: ...


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(description="what was finished, what failed and why, in a few sentences")


def produce(floor: Floor, writing: Writing, refused: type[Exception]) -> Report:
    """Run the production to its end. Raises AgentStoppedError if the agent gives up or is cut
    off; everything it finished is saved, and running it again carries on."""
    words = load("producer")
    # the agent itself is asked again when it stays silent; only the judge is not
    writing = replace(
        writing,
        limits=writing.limits.model_copy(
            update={"agent_turns": TURNS, "timeout_attempts": writing.limits.tool_max_attempts}
        ),
    )
    agent: Agent[None, Report] = Agent(
        _guarded(writing), output_type=Report, instructions=words["instructions"], retries=5
    )

    async def step(name: str, act: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        with writing.tracer.span(SpanKind.STEP, name):
            try:
                # in a thread of its own: the judge is an agent too, and pydantic_ai lets no
                # agent start inside a synchronous tool
                return await asyncio.to_thread(act)
            except refused as exc:  # an answer the agent can act on, not a failure
                return {"refused": str(exc)}

    @agent.tool_plain(sequential=True)
    async def overview() -> dict[str, Any]:
        """What every recording has and needs, the open job, and the spares."""
        return await step("overview", floor.overview)

    @agent.tool_plain(sequential=True)
    async def submit_job(
        stage: Literal["still", "clip", "speech"], recordings: list[str]
    ) -> dict[str, Any]:
        """Start one GPU job for a stage and these recordings. Returns the job's id at once."""
        return await step("submit_job", lambda: floor.submit(stage, recordings))

    @agent.tool_plain(sequential=True)
    async def wait_for_job() -> dict[str, Any]:
        """Watch the open job until it ends; returns how it ended."""
        return await step("wait_for_job", floor.wait)

    @agent.tool_plain(sequential=True)
    async def collect_job() -> dict[str, Any]:
        """Fetch what the ended job made and check it."""
        return await step("collect_job", floor.collect)

    @agent.tool_plain(sequential=True)
    async def swap_recording(recording: str, spare: str, reason: str) -> dict[str, Any]:
        """Replace a recording that has no tries left with a spare."""
        return await step("swap_recording", lambda: floor.swap(recording, spare, reason))

    @agent.tool_plain(sequential=True)
    async def assemble_teasers(recordings: list[str]) -> dict[str, Any]:
        """Build, check and publish teasers for recordings that need only that."""
        return await step("assemble_teasers", lambda: floor.assemble(recordings))

    @agent.output_validator
    def done(report: Report) -> Report:
        if not floor.finished():
            raise ModelRetry("The production is not finished; look at the overview and go on.")
        return report

    result: Report = _run(agent, words["start"], writing, "low")
    return result
