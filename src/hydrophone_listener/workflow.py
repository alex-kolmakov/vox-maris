"""The deterministic backbone: admit, fingerprint, inspect, fan out over chunks, summarise."""

from __future__ import annotations

import json
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from hydrophone_listener.budget import Budget
from hydrophone_listener.contracts import (
    Finding,
    Record,
    Resource,
    RunStatus,
    RunSummary,
    SourceRef,
    SpanKind,
    Verdict,
)
from hydrophone_listener.errors import PermanentError, RunStopError
from hydrophone_listener.limits import Limits
from hydrophone_listener.runner import Tool, ToolRunner
from hydrophone_listener.store import RunStore
from hydrophone_listener.tools.inspect_recording import (
    InspectInput,
    InspectRecording,
    InspectReport,
)
from hydrophone_listener.tools.measure_chunk import ChunkInput, ChunkStats, MeasureChunk
from hydrophone_listener.tools.source import FingerprintInput, FingerprintSource
from hydrophone_listener.trace import Tracer, read_events

LEVELS_ARTIFACT = "levels.json"


@dataclass(frozen=True)
class ToolSet:
    """The tools a run uses. Tests substitute doubles here, never in the runner."""

    fingerprint: Tool[FingerprintInput, SourceRef] = field(default_factory=FingerprintSource)
    inspect: Tool[InspectInput, InspectReport] = field(default_factory=InspectRecording)
    measure: Tool[ChunkInput, ChunkStats] = field(default_factory=MeasureChunk)


@dataclass
class _Outcome:
    status: RunStatus
    reason: str = ""
    findings: tuple[Finding, ...] = ()
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_dead: int = 0
    artifacts: tuple[str, ...] = ()


def admit(path: Path, limits: Limits) -> tuple[Finding | None, FingerprintInput | None]:
    """Cheap checks before any byte is read. lstat, so a symlink cannot point elsewhere."""
    try:
        info = path.lstat()
    except OSError:
        return Finding(code="not_found", detail="source file not found", severity="reject"), None
    if not stat.S_ISREG(info.st_mode):
        detail = "source is not a regular file"
        return Finding(code="not_a_regular_file", detail=detail, severity="reject"), None
    if info.st_size > limits.max_file_bytes:
        detail = f"{info.st_size} bytes exceeds the limit"
        return Finding(code="too_large", detail=detail, severity="reject"), None
    return None, FingerprintInput(
        path=str(path), size_bytes=info.st_size, mtime_ns=info.st_mtime_ns
    )


def plan_chunks(source: SourceRef, report: InspectReport, chunk_s: float) -> list[ChunkInput]:
    chunk_frames = max(1, int(chunk_s * report.sample_rate))
    return [
        ChunkInput(
            source=source,
            index=index,
            start_frame=start,
            frames=min(chunk_frames, report.frames - start),
        )
        for index, start in enumerate(range(0, report.frames, chunk_frames))
    ]


def _measure_all(
    runner: ToolRunner, tools: ToolSet, chunks: list[ChunkInput], store: RunStore, limits: Limits
) -> _Outcome:
    stats: list[ChunkStats] = []
    dead = 0
    for chunk in chunks:
        try:
            stats.append(runner.call(tools.measure, chunk))
        except RunStopError:
            raise
        except PermanentError:
            dead += 1
    reference = store.write_artifact(
        LEVELS_ARTIFACT, json.dumps([item.model_dump(mode="json") for item in stats]).encode()
    )
    status, reason = RunStatus.COMPLETED, ""
    if dead / len(chunks) > limits.max_dead_fraction:
        status, reason = RunStatus.FAILED, f"{dead} of {len(chunks)} chunks could not be read"
    return _Outcome(
        status=status,
        reason=reason,
        chunks_total=len(chunks),
        chunks_done=len(stats),
        chunks_dead=dead,
        artifacts=(reference,),
    )


def _pipeline(
    record: Record,
    runner: ToolRunner,
    tracer: Tracer,
    tools: ToolSet,
    store: RunStore,
    limits: Limits,
) -> _Outcome:
    with tracer.span(SpanKind.STEP, "admit"):
        refusal, fingerprint_input = admit(Path(record.source_path), limits)
    if refusal is not None or fingerprint_input is None:
        return _Outcome(
            RunStatus.REJECTED,
            reason=refusal.code if refusal else "",
            findings=(refusal,) if refusal else (),
        )
    with tracer.span(SpanKind.STEP, "fingerprint"):
        source = runner.call(tools.fingerprint, fingerprint_input)
    with tracer.span(SpanKind.STEP, "inspect"):
        report = runner.call(tools.inspect, InspectInput(source=source))
    if report.verdict is Verdict.REJECTED:
        return _Outcome(
            RunStatus.REJECTED,
            reason=", ".join(f.code for f in report.findings if f.severity == "reject"),
            findings=report.findings,
        )
    if report.verdict is Verdict.DIFFICULT:
        return _Outcome(
            RunStatus.NEEDS_TRIAGE,
            reason=", ".join(f.code for f in report.findings if f.severity == "difficult"),
            findings=report.findings,
        )
    with tracer.span(SpanKind.STEP, "measure_chunks"):
        chunks = plan_chunks(source, report, limits.chunk_s)
        outcome = _measure_all(runner, tools, chunks, store, limits)
    outcome.findings = report.findings
    return outcome


def run_recording(
    record: Record,
    runs_root: Path,
    *,
    limits: Limits | None = None,
    tools: ToolSet | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunSummary:
    """Run or resume one record. Finished tool calls are read back from the ledger."""
    limits = limits or Limits.load()
    tools = tools or ToolSet()
    begun = time.monotonic()
    store = RunStore(runs_root, record.id)
    store.save_record(record)
    tracer = Tracer(store.events_path, run_id=record.id, record_id=record.id)
    budget = Budget(
        {
            Resource.LLM_USD: limits.llm_usd,
            Resource.GPU_USD: limits.gpu_usd,
            Resource.RETRIES: limits.run_retries,
        },
        replay=store.budget_entries(),
        sink=store.budget_append,
    )
    runner = ToolRunner(store, tracer, budget, limits, sleep=sleep)
    try:
        with tracer.span(SpanKind.RUN, "run_recording"):
            outcome = _pipeline(record, runner, tracer, tools, store, limits)
    except RunStopError as exc:
        outcome = _Outcome(RunStatus.STOPPED, reason=str(exc))
    except PermanentError as exc:
        outcome = _Outcome(RunStatus.FAILED, reason=str(exc))
    sessions = sum(
        1 for e in read_events(store.events_path) if e.kind is SpanKind.RUN and e.phase == "start"
    )
    summary = RunSummary(
        record_id=record.id,
        status=outcome.status,
        reason=outcome.reason,
        findings=outcome.findings,
        chunks_total=outcome.chunks_total,
        chunks_done=outcome.chunks_done,
        chunks_dead=outcome.chunks_dead,
        executed_calls=runner.executed_calls,
        cached_calls=runner.cached_calls,
        llm_usd=budget.spent(Resource.LLM_USD),
        gpu_usd=budget.spent(Resource.GPU_USD),
        retries=int(budget.spent(Resource.RETRIES)),
        sessions=sessions,
        session_wall_s=time.monotonic() - begun,
        artifacts=outcome.artifacts,
    )
    store.write_summary(summary)
    return summary
