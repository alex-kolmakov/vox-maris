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
from voxmaris.sections import Difference, Section
from voxmaris.store import RunStore
from voxmaris.story import Find, build_story, build_story_facts
from voxmaris.trace import Tracer, check_trace

CLEAR = [{"t0": 10.0, "t1": 11.0, "f_lo": 500.0, "f_hi": 700.0, "peak_db": 40.0, "scale": "MAIN"}]


def plan_facts() -> tuple[dict[str, Any], dict[str, Any]]:
    section = Section(1, 0.0, 600.0, 100.0, (Difference("clicks", 1.0),), 1.0)
    find = Find(
        "ambient",
        "Title",
        [{"t0": 10.0, "t1": 20.0, "f_lo": 300.0, "f_hi": 900.0}],
        30.0,
        "snapping_shrimp",
        {"source": "x", "claim": "probably"},
    )
    plan = build_story([find], [section], 600.0, 1, 0)
    return plan, build_story_facts(plan)


PLAN, FACTS = plan_facts()
PARTS = [["o_hook", "o_promise", "o_map"], ["a1_scene"], ["e_close", "e_cta"]]
LETTERS = "abcdefgh"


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
ISSUE = {"segment": "o_hook", "claim": "c", "problem": "not supported"}


@pytest.fixture
def writing_for(store: RunStore, tracer: Tracer, budget: Budget, limits: Limits) -> Any:
    def make(script: Script, spend: Budget | None = None, lim: Limits | None = None) -> Writing:
        return Writing(script.model, PROFILE, store, tracer, spend or budget, lim or limits)

    return make


def run(writing: Writing) -> Any:
    with writing.tracer.span(SpanKind.RUN, "test"):
        return write_script(PLAN, FACTS, writing)


def test_each_section_is_written_separately(writing_for: Any, store: RunStore) -> None:
    script = Script(*full(), verdict())
    result = run(writing_for(script))
    assert (result.source, result.open_issues, result.revisions) == ("agent", (), 0)
    assert len(script.seen) == 4
    assert set(result.script) == {i for ids in PARTS for i in ids}
    assert check_trace(store.events_path) == []


def test_later_parts_see_earlier_text(writing_for: Any) -> None:
    script = Script(*full(), verdict())
    run(writing_for(script))
    assert "ALREADY WRITTEN" in str(script.seen[1])
    assert "ALREADY WRITTEN" not in str(script.seen[0])


def test_code_checks_send_a_part_back(writing_for: Any) -> None:
    bad = lines(PARTS[0])
    bad[0]["text"] = "This is at 200 somewhere."
    script = Script(draft(bad), *full(), verdict())
    assert run(writing_for(script)).source == "agent"
    assert "contains digits" in str(script.seen[1])


def test_part_cannot_write_other_segments(writing_for: Any) -> None:
    script = Script(draft(lines(["o_hook", "e_cta"])), *full(), verdict())
    assert run(writing_for(script)).source == "agent"
    assert "not requested" in str(script.seen[1])


def test_fact_check_redoes_only_the_affected_part(writing_for: Any) -> None:
    fix = draft(lines(PARTS[0], "Better"))
    script = Script(*full(), verdict([ISSUE]), fix, verdict())
    result = run(writing_for(script))
    assert result.revisions == 1
    assert result.open_issues == ()
    assert "Better" in result.script["o_hook"]
    assert "not supported" in str(script.seen[4])


def test_revisions_are_capped_and_issues_stay_visible(writing_for: Any, limits: Limits) -> None:
    capped = limits.model_copy(update={"script_revisions": 1})
    script = Script(*full(), verdict([ISSUE]), draft(lines(PARTS[0], "Two")), verdict([ISSUE]))
    result = run(writing_for(script, lim=capped))
    assert result.source == "agent"
    assert len(result.open_issues) == 1
    assert script.steps == []


def test_a_cut_off_part_is_retried_before_the_template(writing_for: Any) -> None:
    script = Script(
        STOP, draft(lines(PARTS[0])), draft(lines(PARTS[1])), draft(lines(PARTS[2])), verdict()
    )
    result = run(writing_for(script))
    assert result.source == "agent"
    assert "Plain" in result.script["o_hook"]


def test_one_failed_part_uses_the_template_for_that_part(writing_for: Any) -> None:
    script = Script(STOP, STOP, draft(lines(PARTS[1])), draft(lines(PARTS[2])), verdict())
    result = run(writing_for(script))
    assert result.source == "mixed"
    assert "o_hook" in result.script and "Plain" not in result.script["o_hook"]
    assert "Plain" in result.script["e_cta"]


def test_every_part_failing_is_the_template(writing_for: Any) -> None:
    result = run(writing_for(Script(*[STOP] * 6)))
    assert result.source == "template"


def test_spend_cap_falls_back_to_the_template(writing_for: Any) -> None:
    broke = Budget({Resource.LLM_USD: 0.000001, Resource.RETRIES: 5})
    assert run(writing_for(Script(), spend=broke)).source == "template"


def test_failed_fact_check_keeps_the_draft_and_says_so(writing_for: Any) -> None:
    result = run(writing_for(Script(*full(), STOP)))
    assert result.source == "mixed"
    assert "fact check stopped" in result.open_issues[0]


def test_failed_revision_keeps_the_last_draft(writing_for: Any) -> None:
    original = lines(PARTS[0])[0]["text"]
    result = run(writing_for(Script(*full(), verdict([ISSUE]), STOP, STOP, verdict())))
    assert result.script["o_hook"] == original
    assert result.source == "mixed"


def test_script_is_not_paid_for_twice(writing_for: Any) -> None:
    first = run(writing_for(Script(*full(), verdict())))
    again = Script()
    assert run(writing_for(again)).script == first.script
    assert again.seen == []
