"""Decide what to do with a difficult recording, from measurements only."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import AgentRunError, UserError
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from voxmaris.agent.guard import GuardedModel
from voxmaris.agent.profiles import ModelProfile
from voxmaris.budget import Budget
from voxmaris.contracts import LedgerEntry, SpanKind
from voxmaris.errors import AgentStoppedError
from voxmaris.limits import Limits
from voxmaris.runner import idempotency_key
from voxmaris.store import RunStore
from voxmaris.tools.inspect_recording import InspectReport
from voxmaris.tools.measure_chunk import ChunkStats
from voxmaris.trace import Tracer

PROMPT_VERSION = "1"
SILENT_ZERO_FRACTION = 0.99
CLIPPED_FRACTION = 0.01
_MAX_CHUNKS_PER_CALL = 60
_MAX_REASON = 300

INSTRUCTIONS = """\
You decide how to process one underwater recording whose automatic inspection found problems.
Everything you receive is a measurement produced by our own code. Choose one plan.

- analyse: use the whole recording; the problems will not mislead the analysis.
- analyse_excluding: analyse it but leave out silent chunks, clipped chunks, or both. Use this
  when only part of the recording is affected. Set skip_silent and skip_clipped accordingly.
- reject: nothing useful can be analysed.

Call chunk_levels if you need to see how the problems are spread over time.
Give a one-sentence reason in plain language, without numbers.
"""

Action = Literal["analyse", "analyse_excluding", "reject"]


class TriagePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    skip_silent: bool = False
    skip_clipped: bool = False
    reason: str = Field(min_length=1, max_length=_MAX_REASON)


class TriageFacts(BaseModel):
    """Only numbers and our own finding codes. Nothing the uploaded file can spell out."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_sha256: str
    finding_codes: tuple[str, ...]
    sample_rate: int
    channels: int
    duration_s: float
    rms_dbfs: float | None
    chunks_total: int
    chunks_silent: int
    chunks_clipped: int
    chunks_unreadable: int


def build_facts(
    source_sha256: str, report: InspectReport, levels: list[ChunkStats], chunks_total: int
) -> TriageFacts:
    """The compact, model-readable summary of what inspection and measurement found."""
    return TriageFacts(
        source_sha256=source_sha256,
        finding_codes=tuple(finding.code for finding in report.findings),
        sample_rate=report.sample_rate,
        channels=report.channels,
        duration_s=report.duration_s,
        rms_dbfs=report.rms_dbfs,
        chunks_total=chunks_total,
        chunks_silent=sum(1 for c in levels if c.zero_fraction >= SILENT_ZERO_FRACTION),
        chunks_clipped=sum(1 for c in levels if c.clipped_fraction >= CLIPPED_FRACTION),
        chunks_unreadable=chunks_total - len(levels),
    )


def excluded_chunks(plan: TriagePlan, levels: list[ChunkStats]) -> set[int]:
    """Apply a plan. This is ordinary code, so a plan cannot do anything else."""
    if plan.action != "analyse_excluding":
        return set()
    return {
        chunk.index
        for chunk in levels
        if (plan.skip_silent and chunk.zero_fraction >= SILENT_ZERO_FRACTION)
        or (plan.skip_clipped and chunk.clipped_fraction >= CLIPPED_FRACTION)
    }


_NUMBER = re.compile(r"\d")


def _check_plan(plan: TriagePlan, facts: TriageFacts) -> TriagePlan:
    if plan.action == "analyse_excluding":
        if not (plan.skip_silent or plan.skip_clipped):
            raise ModelRetry("analyse_excluding needs skip_silent or skip_clipped")
        if plan.skip_silent and facts.chunks_silent == 0:
            raise ModelRetry("there are no silent chunks to skip")
        if plan.skip_clipped and facts.chunks_clipped == 0:
            raise ModelRetry("there are no clipped chunks to skip")
    if _NUMBER.search(plan.reason):
        raise ModelRetry("write the reason without numbers")
    return plan


def _build_agent(
    model: Model, facts: TriageFacts, levels: list[ChunkStats], tracer: Tracer
) -> Agent[None, TriagePlan]:
    agent: Agent[None, TriagePlan] = Agent(
        model, output_type=TriagePlan, instructions=INSTRUCTIONS, retries=2, max_concurrency=1
    )

    @agent.tool_plain
    async def chunk_levels(start: int, count: int) -> list[dict[str, Any]]:
        """Measured level, clipping and silence for consecutive chunks of the recording."""
        with tracer.span(SpanKind.TOOL, "chunk_levels"):
            if start < 0 or start >= len(levels) or not 1 <= count <= _MAX_CHUNKS_PER_CALL:
                raise ModelRetry(
                    f"start must be 0 to {len(levels) - 1}, count 1 to {_MAX_CHUNKS_PER_CALL}"
                )
            return [chunk.model_dump(mode="json") for chunk in levels[start : start + count]]

    @agent.output_validator
    def validate(plan: TriagePlan) -> TriagePlan:
        return _check_plan(plan, facts)

    return agent


ModelFactory = Callable[[], Model]


def decide(
    facts: TriageFacts,
    levels: list[ChunkStats],
    *,
    make_model: ModelFactory,
    profile: ModelProfile,
    store: RunStore,
    tracer: Tracer,
    budget: Budget,
    limits: Limits,
) -> TriagePlan:
    """Return a plan, reusing a recorded decision so a resume never pays for it twice."""
    key = idempotency_key(f"triage:{profile.model}", PROMPT_VERSION, facts)
    recorded = store.ledger_get(key)
    with tracer.span(SpanKind.STEP, "triage", idempotency_key=key) as span:
        if recorded is not None:
            span.set(cached=True)
            return TriagePlan.model_validate(recorded.output)
        span.set(cached=False)
        guarded = GuardedModel(make_model(), profile, budget, tracer, limits)
        agent = _build_agent(guarded, facts, levels, tracer)
        settings = ModelSettings(
            temperature=profile.temperature,
            seed=profile.seed,
            max_tokens=profile.max_tokens,
            timeout=profile.request_timeout_s,
            parallel_tool_calls=False,
        )
        prompt = "Measurements:\n" + json.dumps(facts.model_dump(mode="json"), indent=1)
        try:
            result = agent.run_sync(
                prompt,
                model_settings=settings,
                usage_limits=UsageLimits(request_limit=limits.agent_turns + 2),
            )
        except (AgentRunError, UserError) as exc:
            raise AgentStoppedError(f"agent failed: {type(exc).__name__}") from exc
        store.ledger_put(
            LedgerEntry(
                key=key,
                tool="triage",
                tool_version=PROMPT_VERSION,
                status="done",
                output=result.output.model_dump(mode="json"),
            )
        )
        return result.output
