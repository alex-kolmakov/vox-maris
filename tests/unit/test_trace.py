from __future__ import annotations

from pathlib import Path

import pytest

from hydrophone_listener.contracts import Event, SpanKind
from hydrophone_listener.errors import PermanentError
from hydrophone_listener.trace import Tracer, check_trace, read_events


def tracer_for(path: Path, session: str = "s1") -> Tracer:
    return Tracer(path, run_id="r", record_id="r", session_id=session)


def well_formed(path: Path) -> None:
    tracer = tracer_for(path)
    with (
        tracer.span(SpanKind.RUN, "run"),
        tracer.span(SpanKind.TOOL, "t", tool_version="1"),
        tracer.span(SpanKind.ATTEMPT, "t", attempt=1) as leaf,
    ):
        leaf.set(cost_usd=0.1)


def rewrite(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def test_valid_trace(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    assert check_trace(path) == []
    events = read_events(path)
    assert len(events) == 6
    assert sum(e.cost_usd or 0 for e in events) == pytest.approx(0.1)
    assert events[1].parent_id == events[0].event_id


def test_node_cannot_carry_cost(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path / "e.jsonl")
    with pytest.raises(ValueError, match="leaf"), tracer.span(SpanKind.TOOL, "t", cost_usd=1.0):
        pass  # pragma: no cover


def test_exception_is_recorded_and_propagates(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    tracer = tracer_for(path)
    with pytest.raises(PermanentError), tracer.span(SpanKind.RUN, "run"):
        raise PermanentError("x" * 900)
    end = read_events(path)[-1]
    assert (end.status, end.error_class) == ("error", "permanent")
    assert end.error is not None
    assert len(end.error) == 500
    assert check_trace(path) == []


def test_unexpected_exception_class(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    tracer = tracer_for(path)
    with pytest.raises(KeyError), tracer.span(SpanKind.RUN, "run"):
        raise KeyError("k")
    assert read_events(path)[-1].error_class == "unexpected"


def test_missing_and_empty(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    assert "does not exist" in check_trace(path)[0]
    path.write_text("")
    assert check_trace(path) == ["trace is empty"]


def test_garbage_line(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    path.write_text("not json\n")
    assert "not a valid event" in check_trace(path)[0]


def test_dangling_span_in_final_session_is_invalid(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    rewrite(path, path.read_text().splitlines()[:-1])
    assert any("never ended" in p for p in check_trace(path))


def test_dangling_span_before_a_resume_is_valid(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    rewrite(path, path.read_text().splitlines()[:3])
    tracer = tracer_for(path, "s2")
    with tracer.span(SpanKind.RUN, "run"):
        pass
    assert check_trace(path) == []


def edit(path: Path, index: int, **changes: object) -> None:
    lines = path.read_text().splitlines()
    event = Event.model_validate_json(lines[index])
    lines[index] = event.model_copy(update=changes).model_dump_json()
    rewrite(path, lines)


@pytest.mark.parametrize(
    ("index", "changes", "expected"),
    [
        (1, {"parent_id": "nope"}, "not open"),
        (0, {"kind": SpanKind.TOOL}, "not a run span"),
        (5, {"ts": 0.0}, "ends before"),
        (3, {"event_id": "ghost"}, "end without start"),
    ],
)
def test_detects_corruption(
    tmp_path: Path, index: int, changes: dict[str, object], expected: str
) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    edit(path, index, **changes)
    assert any(expected in p for p in check_trace(path))


def test_detects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    lines = path.read_text().splitlines()
    rewrite(path, [*lines[:2], lines[1], *lines[2:], lines[-1]])
    problems = check_trace(path)
    assert any("duplicate start" in p for p in problems)
    assert any("duplicate end" in p for p in problems)


def test_detects_cost_on_a_node_and_early_parent_end(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    well_formed(path)
    edit(path, 4, cost_usd=1.0)
    lines = path.read_text().splitlines()
    rewrite(path, [*lines[:3], lines[4], lines[3], lines[5]])
    problems = check_trace(path)
    assert any("carries cost" in p for p in problems)
    assert any("before its children" in p for p in problems)


def test_two_roots_in_one_session(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    tracer = tracer_for(path)
    with tracer.span(SpanKind.RUN, "a"):
        pass
    with tracer.span(SpanKind.RUN, "b"):
        pass
    assert any("2 root spans" in p for p in check_trace(path))
