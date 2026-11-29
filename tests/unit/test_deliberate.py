from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import RequestUsage

from tests.unit.test_agent import PROFILE, Script
from voxmaris.agent.deliberate import Deliberating, deliberate
from voxmaris.budget import Budget
from voxmaris.contracts import SpanKind
from voxmaris.limits import Limits
from voxmaris.store import RunStore
from voxmaris.trace import Tracer

CLAIMS = [
    {"id": "s1:shrimp", "wording": "possibly", "source": "shrimp"},
    {"id": "s2:humpback", "wording": "probably", "source": "humpback"},
]


def decision(**fields: Any) -> ModelResponse:
    usage = RequestUsage(input_tokens=100, output_tokens=20)
    return ModelResponse(parts=[ToolCallPart("final_result", fields)], usage=usage)


@pytest.fixture
def work_for(store: RunStore, tracer: Tracer, budget: Budget, limits: Limits) -> Any:
    def make(script: Script) -> Deliberating:
        return Deliberating(script.model, PROFILE, store, tracer, budget, limits)

    return make


def run(work: Deliberating) -> Any:
    with work.tracer.span(SpanKind.RUN, "test"):
        return deliberate(CLAIMS, work)


def test_cannot_invent_a_claim(work_for: Any) -> None:
    script = Script(decision(lead="s9:dragon"), decision(lead="s2:humpback"))
    assert run(work_for(script)).lead == "s2:humpback"
    assert "unknown" in str(script.seen[1])


def test_failure_keeps_every_claim_and_leads_with_the_firmest(work_for: Any) -> None:
    stop = ModelResponse(parts=[], finish_reason="length")
    result = run(work_for(Script(stop)))
    assert (result.lead, result.drop) == ("s2:humpback", [])
