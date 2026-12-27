"""Write and validate the events.jsonl trace."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from voxmaris.contracts import LEAF_KINDS, Event, SpanKind

_COST_FIELDS = ("cost_usd", "gpu_seconds", "input_tokens", "output_tokens")
_START_FIELDS = frozenset({"attempt", "idempotency_key", "tool_version"})
_MAX_ERROR_CHARS = 500


def _append(path: Path, line: str) -> None:
    with path.open("ab") as handle:
        handle.write(line.encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


class Span:
    def __init__(self, event_id: str, kind: SpanKind) -> None:
        self.event_id = event_id
        self.kind = kind
        self.attrs: dict[str, Any] = {}

    def set(self, **attrs: Any) -> None:
        """Attach attributes to the span; only leaf spans may carry cost."""
        if self.kind not in LEAF_KINDS and any(field in attrs for field in _COST_FIELDS):
            raise ValueError(f"{self.kind} spans cannot carry cost; put it on a leaf span")
        self.attrs.update(attrs)


class Tracer:
    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        record_id: str,
        session_id: str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.record_id = record_id
        self.session_id = session_id or uuid.uuid4().hex
        self._clock = clock
        # the open spans of this thread or task, so work side by side nests under its own parent
        self._stack: ContextVar[tuple[str, ...]] = ContextVar("open_spans", default=())

    def _write(self, **fields: Any) -> None:
        event = Event(
            run_id=self.run_id,
            record_id=self.record_id,
            session_id=self.session_id,
            ts=self._clock(),
            **fields,
        )
        _append(self.path, event.model_dump_json(exclude_none=True))

    @contextmanager
    def span(self, kind: SpanKind, name: str, **attrs: Any) -> Iterator[Span]:
        """Open a span, nested under the current one, and close it with its outcome."""
        span = Span(uuid.uuid4().hex, kind)
        span.set(**attrs)
        above = self._stack.get()
        parent_id = above[-1] if above else None
        common = {"event_id": span.event_id, "parent_id": parent_id, "kind": kind, "name": name}
        self._write(phase="start", **common, **{k: attrs[k] for k in _START_FIELDS & attrs.keys()})
        self._stack.set((*above, span.event_id))
        try:
            yield span
        except Exception as exc:
            failure = getattr(exc, "failure_class", None)
            span.attrs.update(
                error_class=str(failure) if failure else "unexpected",
                error=str(exc)[:_MAX_ERROR_CHARS],
            )
            self._stack.set(above)
            self._write(phase="end", status="error", **common, **span.attrs)
            raise
        self._stack.set(above)
        self._write(phase="end", status="ok", **common, **span.attrs)


def read_events(path: Path) -> list[Event]:
    """Every event in a trace file, in the order written."""
    return [Event.model_validate_json(line) for line in path.read_text().splitlines()]


def _check_order(events: list[Event], sessions: list[str]) -> list[str]:
    problems: list[str] = []
    started: dict[str, Event] = {}
    open_spans: dict[str, Event] = {}
    ended: set[str] = set()
    roots: dict[str, int] = dict.fromkeys(sessions, 0)
    for event in events:
        if event.phase == "start":
            if event.event_id in started:
                problems.append(f"duplicate start for span {event.event_id}")
                continue
            if event.parent_id is None:
                roots[event.session_id] += 1
                if event.kind is not SpanKind.RUN:
                    problems.append(f"root span {event.event_id} is not a run span")
            elif event.parent_id not in open_spans:
                problems.append(f"span {event.event_id} has a parent that is not open")
            started[event.event_id] = event
            open_spans[event.event_id] = event
            continue
        begin = started.get(event.event_id)
        if begin is None:
            problems.append(f"end without start for span {event.event_id}")
            continue
        if event.event_id in ended:
            problems.append(f"duplicate end for span {event.event_id}")
            continue
        if event.ts < begin.ts:
            problems.append(f"span {event.event_id} ends before it starts")
        if any(parent.parent_id == event.event_id for parent in open_spans.values()):
            problems.append(f"span {event.event_id} ended before its children")
        if event.kind not in LEAF_KINDS and any(
            getattr(event, field) is not None for field in _COST_FIELDS
        ):
            problems.append(f"node span {event.event_id} carries cost")
        ended.add(event.event_id)
        open_spans.pop(event.event_id, None)
    problems += [f"session {s} has {n} root spans" for s, n in roots.items() if n != 1]
    last_session = sessions[-1] if sessions else None
    problems += [
        f"span {span.event_id} never ended in the final session"
        for span in open_spans.values()
        if span.session_id == last_session
    ]
    return problems


def check_trace(path: Path) -> list[str]:
    """Return every violation of the trace contract; an empty list means valid.

    Unfinished spans are allowed only in sessions followed by a resume: that is what a kill
    looks like.
    """
    if not path.exists():
        return [f"{path} does not exist"]
    events: list[Event] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            events.append(Event.model_validate_json(line))
        except ValidationError as exc:
            return [f"line {number} is not a valid event: {exc.error_count()} error(s)"]
    sessions = list(dict.fromkeys(event.session_id for event in events))
    if not sessions:
        return ["trace is empty"]
    return _check_order(events, sessions)
