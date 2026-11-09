from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import RequestUsage

from tests.unit.test_agent import PROFILE, Script
from voxmaris.agent.deliberate import Deliberating, default_decision, deliberate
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


def test_valid_decision(work_for: Any) -> None:
    result = run(work_for(Script(decision(lead="s2:humpback", drop=["s1:shrimp"], reason="r"))))
    assert (result.lead, result.drop) == ("s2:humpback", ["s1:shrimp"])


def test_cannot_invent_a_claim(work_for: Any) -> None:
    script = Script(decision(lead="s9:dragon"), decision(lead="s2:humpback"))
    assert run(work_for(script)).lead == "s2:humpback"
    assert "unknown" in str(script.seen[1])


def test_cannot_lead_with_a_dropped_claim(work_for: Any) -> None:
    script = Script(
        decision(lead="s1:shrimp", drop=["s1:shrimp"]), decision(lead="s2:humpback", drop=[])
    )
    assert run(work_for(script)).lead == "s2:humpback"


def test_failure_keeps_every_claim_and_leads_with_the_firmest(work_for: Any) -> None:
    stop = ModelResponse(parts=[], finish_reason="length")
    result = run(work_for(Script(stop)))
    assert (result.lead, result.drop) == ("s2:humpback", [])


def test_no_claims_needs_no_model(work_for: Any) -> None:
    script = Script()
    with work_for(script).tracer.span(SpanKind.RUN, "test"):
        assert deliberate([], work_for(script)).lead is None
    assert script.seen == []


def test_not_paid_for_twice(work_for: Any) -> None:
    first = run(work_for(Script(decision(lead="s2:humpback"))))
    again = Script()
    assert run(work_for(again)) == first
    assert again.seen == []


def test_default_without_claims() -> None:
    assert default_decision([]).lead is None
