from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from tests.audio import noise, write
from voxmaris.cli import main
from voxmaris.contracts import Record, RunStatus, SourceRef, SpanKind
from voxmaris.errors import (
    BudgetRefusedError,
    FixableError,
    PermanentError,
    TransientError,
)
from voxmaris.limits import Limits
from voxmaris.runner import Isolation, ToolContext, ToolResult
from voxmaris.store import RunStore, StoreConflictError
from voxmaris.tools.find_sounds import CalibrateFloor, FindSounds
from voxmaris.tools.inspect_recording import (
    InspectInput,
    InspectRecording,
    InspectReport,
)
from voxmaris.tools.measure_chunk import ChunkInput, ChunkStats, MeasureChunk
from voxmaris.tools.source import FingerprintSource
from voxmaris.trace import check_trace, read_events
from voxmaris.workflow import ToolSet, run_recording

RATE = 8000


class Fingerprint(FingerprintSource):
    isolation = Isolation.INLINE


class Inspect(InspectRecording):
    isolation = Isolation.INLINE


class Floor(CalibrateFloor):
    isolation = Isolation.INLINE


class Find(FindSounds):
    isolation = Isolation.INLINE


class Measure(MeasureChunk):
    isolation = Isolation.INLINE

    def __init__(self, die_at: int | None = None, corrupt: frozenset[int] = frozenset()) -> None:
        self.die_at = die_at
        self.corrupt = corrupt
        self.seen: list[int] = []

    def run(self, inp: ChunkInput, ctx: ToolContext) -> ToolResult[ChunkStats]:
        if inp.index == self.die_at:
            raise SimulatedKill
        self.seen.append(inp.index)
        if inp.index in self.corrupt:
            raise PermanentError("bad chunk")
        return super().run(inp, ctx)


class SimulatedKill(BaseException):
    """Not an Exception, so nothing in the pipeline can handle it, like a real kill."""


class Over(Measure):
    def run(self, inp: ChunkInput, ctx: ToolContext) -> ToolResult[ChunkStats]:
        raise BudgetRefusedError("spent")


def tools(measure: MeasureChunk | None = None) -> ToolSet:
    return ToolSet(
        fingerprint=Fingerprint(),
        inspect=Inspect(),
        measure=measure or Measure(),
        floor=Floor(),
        find=Find(),
    )


@pytest.fixture
def fast(limits: Limits) -> Limits:
    return limits.model_copy(update={"chunk_s": 5.0})


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    return write(tmp_path / "a.wav", noise(32, RATE), RATE)


def run(wav: Path, root: Path, limits: Limits, toolset: ToolSet | None = None) -> RunStatus:
    summary = run_recording(
        Record(id="r1", source_path=str(wav)), root, limits=limits, tools=toolset or tools()
    )
    return summary.status


def test_completed_run(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    summary = run_recording(Record(id="r1", source_path=str(wav)), root, limits=fast, tools=tools())
    assert summary.status is RunStatus.COMPLETED
    assert (summary.chunks_total, summary.chunks_done, summary.chunks_dead) == (6, 6, 0)
    assert summary.executed_calls == 15
    levels = json.loads((root / "r1/artifacts/levels.json").read_text())
    assert sum(item["frames"] for item in levels) == 32 * RATE
    assert check_trace(root / "r1/events.jsonl") == []
    assert json.loads((root / "r1/summary.json").read_text())["status"] == "completed"
    assert (root / "r1/artifacts/sounds.json").exists()
    assert (root / "r1/artifacts/selections.txt").read_text().startswith("Selection\t")
    assert summary.funnel["raw_patches"] >= 0


def test_rerun_executes_nothing(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    run(wav, root, fast)
    measure = Measure()
    summary = run_recording(
        Record(id="r1", source_path=str(wav)), root, limits=fast, tools=tools(measure)
    )
    assert summary.status is RunStatus.COMPLETED
    assert measure.seen == []
    assert (summary.executed_calls, summary.cached_calls, summary.sessions) == (0, 15, 2)


def test_kill_and_resume_redoes_only_unfinished_work(
    wav: Path, tmp_path: Path, fast: Limits
) -> None:
    root = tmp_path / "runs"
    first = Measure(die_at=3)
    with pytest.raises(SimulatedKill):
        run(wav, root, fast, tools(first))
    assert first.seen == [0, 1, 2]
    second = Measure()
    assert run(wav, root, fast, tools(second)) is RunStatus.COMPLETED
    assert second.seen == [3, 4, 5]
    assert check_trace(root / "r1/events.jsonl") == []


def test_changed_source_is_new_work(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    run(wav, root, fast)
    write(wav, noise(32, RATE, seed=9), RATE)
    measure = Measure()
    assert run(wav, root, fast, tools(measure)) is RunStatus.COMPLETED
    assert measure.seen == list(range(6))


def test_id_cannot_be_reused_for_another_file(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    run(wav, root, fast)
    other = write(tmp_path / "b.wav", noise(32, RATE), RATE)
    with pytest.raises(StoreConflictError):
        run(other, root, fast)


def test_few_dead_chunks_are_tolerated(wav: Path, tmp_path: Path, limits: Limits) -> None:
    configured = limits.model_copy(update={"chunk_s": 1.0, "max_dead_fraction": 0.1})
    summary = run_recording(
        Record(id="r1", source_path=str(wav)),
        tmp_path / "runs",
        limits=configured,
        tools=tools(Measure(corrupt=frozenset({2}))),
    )
    assert summary.status is RunStatus.COMPLETED
    assert (summary.chunks_done, summary.chunks_dead) == (31, 1)


def test_many_dead_chunks_fail_the_run(wav: Path, tmp_path: Path, fast: Limits) -> None:
    summary = run_recording(
        Record(id="r1", source_path=str(wav)),
        tmp_path / "runs",
        limits=fast,
        tools=tools(Measure(corrupt=frozenset({0, 1, 2}))),
    )
    assert summary.status is RunStatus.FAILED
    assert "3 of 6" in summary.reason


def test_budget_refusal_stops_the_run(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    assert run(wav, root, fast, tools(Over())) is RunStatus.STOPPED
    assert check_trace(root / "r1/events.jsonl") == []


def test_inspect_permanent_failure_fails_the_run(wav: Path, tmp_path: Path, fast: Limits) -> None:
    class Broken(Inspect):
        def run(self, inp: InspectInput, ctx: ToolContext) -> ToolResult[InspectReport]:
            raise PermanentError("nope")

    toolset = ToolSet(
        fingerprint=Fingerprint(), inspect=Broken(), measure=Measure(), floor=Floor(), find=Find()
    )
    assert run(wav, tmp_path / "runs", fast, toolset) is RunStatus.FAILED


def test_fixable_error_in_a_deterministic_step_fails_with_summary(
    wav: Path, tmp_path: Path, fast: Limits
) -> None:
    class Fixable(Inspect):
        def run(self, inp: InspectInput, ctx: ToolContext) -> ToolResult[InspectReport]:
            raise FixableError("no caller can change this")

    root = tmp_path / "runs"
    toolset = ToolSet(fingerprint=Fingerprint(), inspect=Fixable(), measure=Measure())
    summary = run_recording(Record(id="r1", source_path=str(wav)), root, limits=fast, tools=toolset)
    assert summary.status is RunStatus.FAILED
    assert "no caller" in summary.reason
    assert (root / "r1/summary.json").exists()
    assert check_trace(root / "r1/events.jsonl") == []


def test_invalid_arguments_in_a_deterministic_step_fail_with_summary(
    wav: Path, tmp_path: Path, fast: Limits
) -> None:
    class Wanted(BaseModel):
        something_else: int

    class Fussy(Inspect):
        input_model = Wanted  # type: ignore[assignment]

    toolset = ToolSet(fingerprint=Fingerprint(), inspect=Fussy(), measure=Measure())
    assert run(wav, tmp_path / "runs", fast, toolset) is RunStatus.FAILED
    assert (tmp_path / "runs/r1/summary.json").exists()


class Stubborn(Measure):
    def __init__(self, bad: frozenset[int] | None = None) -> None:
        super().__init__()
        self.bad = bad

    def run(self, inp: ChunkInput, ctx: ToolContext) -> ToolResult[ChunkStats]:
        self.seen.append(inp.index)
        if self.bad is None or inp.index in self.bad:
            raise TransientError("keeps timing out")
        return MeasureChunk.run(self, inp, ctx)


def test_stubborn_chunk_costs_only_itself_and_resume_retries_only_it(
    wav: Path, tmp_path: Path, limits: Limits
) -> None:
    configured = limits.model_copy(update={"chunk_s": 1.0, "tool_max_attempts": 2})
    root = tmp_path / "runs"
    record = Record(id="r1", source_path=str(wav))
    first = run_recording(record, root, limits=configured, tools=tools(Stubborn(frozenset({2}))))
    assert first.status is RunStatus.COMPLETED
    assert (first.chunks_done, first.chunks_dead) == (31, 1)
    second_tool = Stubborn(frozenset())
    second = run_recording(record, root, limits=configured, tools=tools(second_tool))
    assert (second.chunks_done, second.chunks_dead) == (32, 0)
    assert second_tool.seen == [2]


def test_run_wide_retry_budget_still_stops_a_broken_run(
    wav: Path, tmp_path: Path, limits: Limits
) -> None:
    configured = limits.model_copy(
        update={"chunk_s": 1.0, "tool_max_attempts": 2, "run_retries": 3}
    )
    summary = run_recording(
        Record(id="r1", source_path=str(wav)),
        tmp_path / "runs",
        limits=configured,
        tools=tools(Stubborn()),
    )
    assert summary.status is RunStatus.STOPPED
    assert "retries" in summary.reason


def reject_reason(path: Path, root: Path, limits: Limits) -> tuple[RunStatus, str]:
    summary = run_recording(
        Record(id="r1", source_path=str(path)), root, limits=limits, tools=tools()
    )
    return summary.status, summary.reason


def test_missing_file(tmp_path: Path, fast: Limits) -> None:
    assert reject_reason(tmp_path / "no.wav", tmp_path / "runs", fast) == (
        RunStatus.REJECTED,
        "not_found",
    )


def test_directory_refused(tmp_path: Path, fast: Limits) -> None:
    assert reject_reason(tmp_path, tmp_path / "runs", fast) == (
        RunStatus.REJECTED,
        "not_a_regular_file",
    )


def test_symlink_refused(wav: Path, tmp_path: Path, fast: Limits) -> None:
    link = tmp_path / "link.wav"
    link.symlink_to(wav)
    assert reject_reason(link, tmp_path / "runs", fast) == (
        RunStatus.REJECTED,
        "not_a_regular_file",
    )


def test_too_large_refused_before_hashing(wav: Path, tmp_path: Path, fast: Limits) -> None:
    configured = fast.model_copy(update={"max_file_bytes": 10})
    assert reject_reason(wav, tmp_path / "runs", configured) == (RunStatus.REJECTED, "too_large")
    events = read_events(tmp_path / "runs/r1/events.jsonl")
    assert not any(e.kind is SpanKind.TOOL for e in events)


def test_corrupt_file_rejected(tmp_path: Path, fast: Limits) -> None:
    path = tmp_path / "x.wav"
    path.write_bytes(b"garbage" * 100)
    assert reject_reason(path, tmp_path / "runs", fast) == (RunStatus.REJECTED, "unreadable")


def test_difficult_file_goes_to_triage(tmp_path: Path, fast: Limits) -> None:
    samples = noise(40, RATE)
    samples[RATE * 10 : RATE * 30] = 0
    path = write(tmp_path / "gaps.wav", samples, RATE)
    assert reject_reason(path, tmp_path / "runs", fast) == (
        RunStatus.NEEDS_TRIAGE,
        "partial_silence",
    )


def test_real_tools_in_processes(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, RATE), RATE)
    configured = limits.model_copy(update={"chunk_s": 31.0})
    summary = run_recording(
        Record(id="r1", source_path=str(path)), tmp_path / "runs", limits=configured
    )
    assert summary.status is RunStatus.COMPLETED
    assert summary.chunks_done == 1


def test_truncated_chunk_is_dead(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(10, RATE), RATE)
    source = SourceRef(path=str(path), sha256="0" * 64, size_bytes=1)
    inp = ChunkInput(source=source, index=0, start_frame=RATE * 9, frames=RATE * 5)
    context = ToolContext(limits=limits, artifacts_dir=tmp_path)
    with pytest.raises(PermanentError, match="shorter"):
        MeasureChunk().run(inp, context)


def test_chunk_stats_values(tmp_path: Path, limits: Limits) -> None:
    samples = np.zeros(RATE)
    samples[:4000] = 1.0
    path = write(tmp_path / "a.wav", samples, RATE, subtype="DOUBLE")
    source = SourceRef(path=str(path), sha256="0" * 64, size_bytes=1)
    inp = ChunkInput(source=source, index=0, start_frame=0, frames=RATE)
    stats = MeasureChunk().run(inp, ToolContext(limits=limits, artifacts_dir=tmp_path)).output
    assert stats.clipped_fraction == pytest.approx(0.5)
    assert stats.zero_fraction == pytest.approx(0.5)
    assert stats.rms_dbfs == pytest.approx(-3.01, abs=0.01)


def test_cli_exit_codes(wav: Path, tmp_path: Path) -> None:
    root = str(tmp_path / "runs")
    assert main(["run", str(tmp_path / "missing.wav"), "--id", "m", "--runs-dir", root]) == 0
    assert (tmp_path / "runs/m/summary.json").exists()


def test_run_store_created_for_record(wav: Path, tmp_path: Path, fast: Limits) -> None:
    root = tmp_path / "runs"
    run(wav, root, fast)
    assert RunStore(root, "r1").ledger_all()
