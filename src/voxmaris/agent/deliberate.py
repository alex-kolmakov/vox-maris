"""After the detectors have run, decide which claims to keep and which to lead with."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import AgentRunError, UserError
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from voxmaris.agent.guard import GuardedModel
from voxmaris.agent.profiles import ModelProfile
from voxmaris.agent.triage import ModelFactory
from voxmaris.budget import Budget
from voxmaris.contracts import LedgerEntry, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.runner import idempotency_key
from voxmaris.store import RunStore
from voxmaris.trace import Tracer

PROMPT_VERSION = "1"

INSTRUCTIONS = """\
Detectors have examined one underwater recording. You see each claim they made.
Choose the claim most worth opening the narration with: the most specific and best supported.
You may drop a claim only if another claim in the same part of the recording contradicts it,
and you must keep it otherwise. You cannot add claims or invent new ones.
Give a one-sentence reason.
"""


class Deliberation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lead: str | None = None
    drop: list[str] = Field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class Deliberating:
    make_model: ModelFactory
    profile: ModelProfile
    store: RunStore
    tracer: Tracer
    budget: Budget
    limits: Limits


def default_decision(claims: list[dict[str, Any]]) -> Deliberation:
    """Without an agent, keep every claim and lead with the firmest."""
    firm = [c for c in claims if c["wording"] == "probably"] or claims
    return Deliberation(lead=firm[0]["id"] if firm else None, reason="no agent decision")


def _ask(claims: list[dict[str, Any]], work: Deliberating) -> Deliberation:
    known = {claim["id"] for claim in claims}
    guarded = GuardedModel(work.make_model(), work.profile, work.budget, work.tracer, work.limits)
    agent: Agent[None, Deliberation] = Agent(
        guarded, output_type=Deliberation, instructions=INSTRUCTIONS, retries=2
    )

    @agent.output_validator
    def validate(decision: Deliberation) -> Deliberation:
        unknown = sorted({*decision.drop, *([decision.lead] if decision.lead else [])} - known)
        if unknown:
            raise ModelRetry(f"use only the given claim ids; unknown: {unknown}")
        if decision.lead in decision.drop:
            raise ModelRetry("the lead cannot also be dropped")
        return decision

    settings = ModelSettings(
        temperature=work.profile.temperature,
        seed=work.profile.seed,
        max_tokens=work.profile.max_tokens,
        timeout=work.profile.request_timeout_s,
        parallel_tool_calls=False,
        extra_body={"reasoning_effort": work.profile.judge_reasoning},
    )
    try:
        return agent.run_sync(
            json.dumps(claims),
            model_settings=settings,
            usage_limits=UsageLimits(request_limit=work.limits.agent_turns + 2),
        ).output
    except (AgentRunError, UserError) as exc:
        raise AgentStoppedError(f"agent failed: {type(exc).__name__}") from exc


def deliberate(claims: list[dict[str, Any]], work: Deliberating) -> Deliberation:
    """Bounded, recorded, and never able to add a claim. Failure means every claim stands."""
    if not claims:
        return Deliberation(reason="nothing was claimed")

    class _Key(BaseModel):
        claims: str

    key = idempotency_key(
        f"deliberate:{work.profile.model}", PROMPT_VERSION, _Key(claims=json.dumps(claims))
    )
    with work.tracer.span(SpanKind.STEP, "deliberate", idempotency_key=key) as span:
        recorded = work.store.ledger_get(key)
        if recorded is not None:
            span.set(cached=True)
            return Deliberation.model_validate(recorded.output)
        span.set(cached=False)
        try:
            decision = _ask(claims, work)
        except (AgentStoppedError, BudgetRefusedError):
            return default_decision(claims)
        work.store.ledger_put(
            LedgerEntry(
                key=key,
                tool="deliberate",
                tool_version=PROMPT_VERSION,
                status="done",
                output=decision.model_dump(mode="json"),
            )
        )
        return decision
