"""The script writer against a scripted model: every path to a usable script."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import RequestUsage

from tests.unit.test_agent import PROFILE, Script
from voxmaris.agent.writer import Writing, write_script
from voxmaris.budget import Budget
from voxmaris.contracts import Resource, SpanKind
from voxmaris.limits import Limits
from voxmaris.sections import Section
from voxmaris.store import RunStore
from voxmaris.teaser import build_teaser, build_teaser_facts
from voxmaris.trace import Tracer

CLEAR = [{"t0": 10.0, "t1": 11.0, "f_lo": 500.0, "f_hi": 700.0, "peak_db": 40.0, "scale": "MAIN"}]


def plan_facts() -> tuple[dict[str, Any], dict[str, Any]]:
    section = Section(1, 0.0, 600.0, 100.0)
    clear = [{**CLEAR[0], "t0": t, "t1": t + 1.0} for t in (10.0, 100.0, 200.0)]
    plan = build_teaser([section], clear, [], clear, {}, [], [[]], 600.0)
    return plan, build_teaser_facts(plan)


PLAN, FACTS = plan_facts()
PARTS = [["i_intro", "i_found"], ["r1_row"], ["e_cta"]]


WORDS = ("amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heron")


def lines(ids: list[str], text: str = "Plain") -> list[dict[str, str]]:
    out = []
    for s in ids:
        code = sum(map(ord, s))
        out.append(
            {"segment": s, "text": f"{WORDS[code % 8]} {WORDS[(code * 3) % 7]} {text} tide quiet."}
        )
    return out


def usage() -> RequestUsage:
    return RequestUsage(input_tokens=500, output_tokens=200)


def draft(content: list[dict[str, str]]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("final_result", {"lines": content})], usage=usage())


def verdict(issues: list[dict[str, str]] | None = None) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart("final_result", {"issues": issues or []})], usage=usage()
    )


def full() -> list[ModelResponse]:
    return [draft(lines(ids)) for ids in PARTS]


STOP = ModelResponse(parts=[], usage=usage(), finish_reason="length")


@pytest.fixture
def writing_for(store: RunStore, tracer: Tracer, budget: Budget, limits: Limits) -> Any:
    def make(script: Script, spend: Budget | None = None, lim: Limits | None = None) -> Writing:
        return Writing(script.model, PROFILE, store, tracer, spend or budget, lim or limits)

    return make


def run(writing: Writing) -> Any:
    with writing.tracer.span(SpanKind.RUN, "test"):
        return write_script(PLAN, FACTS, writing)


def test_code_checks_send_a_part_back(writing_for: Any) -> None:
    bad = lines(PARTS[0])
    bad[0]["text"] = "This is at 200 somewhere."
    script = Script(draft(bad), *full(), verdict())
    assert run(writing_for(script)).source == "agent"
    assert "contains digits" in str(script.seen[1])


def test_every_part_failing_is_the_template(writing_for: Any) -> None:
    result = run(writing_for(Script(*[STOP] * 6)))
    assert result.source == "template"


def test_spend_cap_falls_back_to_the_template(writing_for: Any) -> None:
    broke = Budget({Resource.LLM_USD: 0.000001, Resource.RETRIES: 5})
    assert run(writing_for(Script(), spend=broke)).source == "template"


def test_script_is_not_paid_for_twice(writing_for: Any) -> None:
    first = run(writing_for(Script(*full(), verdict())))
    again = Script()
    assert run(writing_for(again)).script == first.script
    assert again.seen == []
