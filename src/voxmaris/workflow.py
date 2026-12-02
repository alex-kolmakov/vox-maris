"""The deterministic backbone: admit, fingerprint, inspect, fan out over chunks, summarise."""

from __future__ import annotations

import json
import stat
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voxmaris.agent.deliberate import PROMPT_VERSION as DELIBERATE_PROMPT
from voxmaris.agent.deliberate import Deliberating, Deliberation, default_decision, deliberate
from voxmaris.agent.dive_prompt import write_dive_prompt
from voxmaris.agent.profiles import ModelProfile
from voxmaris.agent.triage import PROMPT_VERSION as TRIAGE_PROMPT
from voxmaris.agent.triage import ModelFactory, decide, excluded_chunks
from voxmaris.agent.triage import build_facts as build_triage_facts
from voxmaris.agent.writer import PROMPT_VERSION as WRITER_PROMPT
from voxmaris.agent.writer import ScriptResult, Writing, write_script
from voxmaris.budget import Budget
from voxmaris.contracts import (
    Finding,
    Record,
    Resource,
    RunStatus,
    RunSummary,
    SourceRef,
    SpanKind,
    Verdict,
)
from voxmaris.errors import (
    AgentStoppedError,
    BudgetRefusedError,
    PermanentError,
    RunStopError,
    ToolError,
)
from voxmaris.limits import Limits
from voxmaris.provenance import file_sha
from voxmaris.report import rank_sounds, selection_table
from voxmaris.runner import Tool, ToolRunner
from voxmaris.sections import Minutes, build_minutes, find_sections
from voxmaris.sources import registry
from voxmaris.store import RunStore
from voxmaris.storyboard import (
    apply_decision,
    attribute,
    confirm_runs,
    find_vessel_passages,
    list_claims,
    script_issues,
)
from voxmaris.teaser import build_teaser, build_teaser_facts
from voxmaris.teaser import template_script as teaser_template
from voxmaris.tools.dive import Dive, DiveInput, DiveOutput, dive_prompt
from voxmaris.tools.find_sounds import (
    CalibrateFloor,
    FindInput,
    FindOutput,
    FindSounds,
    FloorInput,
    Floors,
    analysis_rate_for,
)
from voxmaris.tools.inspect_recording import (
    InspectInput,
    InspectRecording,
    InspectReport,
)
from voxmaris.tools.measure_chunk import ChunkInput, ChunkStats, MeasureChunk
from voxmaris.tools.narrate import Narrate, NarrateInput, NarrateOutput
from voxmaris.tools.render_video import RenderInput, RenderVideo, VideoReport
from voxmaris.tools.source import FingerprintInput, FingerprintSource
from voxmaris.tools.whales import FindWhales, WhaleRuns, WhalesInput
from voxmaris.trace import Tracer, read_events
from voxmaris.videoprofile import VideoProfile

LEVELS_ARTIFACT = "levels.json"
SOUNDS_ARTIFACT = "sounds.json"
SELECTIONS_ARTIFACT = "selections.txt"
PLAN_ARTIFACT = "plan.json"
FACTS_ARTIFACT = "facts.json"
SCRIPT_ARTIFACT = "script.json"
DIVE_PROMPT_ARTIFACT = "dive_prompt.json"
SOUNDSCAPE_ARTIFACT = "soundscape.json"
MANIFEST_ARTIFACT = "run_manifest.json"
DECISION_ARTIFACT = "decision.json"


@dataclass(frozen=True)
class ToolSet:
    """The tools a run uses. Tests substitute doubles here, never in the runner."""

    fingerprint: Tool[FingerprintInput, SourceRef] = field(default_factory=FingerprintSource)
    inspect: Tool[InspectInput, InspectReport] = field(default_factory=InspectRecording)
    measure: Tool[ChunkInput, ChunkStats] = field(default_factory=MeasureChunk)
    floor: Tool[FloorInput, Floors] = field(default_factory=CalibrateFloor)
    find: Tool[FindInput, FindOutput] = field(default_factory=FindSounds)
    narrate: Tool[NarrateInput, NarrateOutput] = field(default_factory=Narrate)
    render: Tool[RenderInput, VideoReport] = field(default_factory=RenderVideo)
    whales: Tool[WhalesInput, WhaleRuns] = field(default_factory=FindWhales)
    dive: Tool[DiveInput, DiveOutput] = field(default_factory=Dive)


@dataclass(frozen=True)
class AgentConfig:
    """Which model makes the decisions. Without one, difficult files stop at needs_triage."""

    profile: ModelProfile
    make_model: ModelFactory


@dataclass(frozen=True)
class MediaConfig:
    """Everything a video needs beyond the recording. Absent means no video."""

    python: str
    worker: str
    voice: str
    title: str
    whales_worker: str = ""
    speech_python: str = ""  # the voice model may need its own environment
    ming_dir: str = ""
    meta: dict[str, Any] = field(default_factory=dict)  # place, position, depth... as uploaded
    page_url: str = ""
    script_from: str = ""
    manifest: dict[str, Any] = field(default_factory=dict)
    dive: VideoProfile | None = None  # make AI footage for the prelude (opt-in, costs money)
    # False: name the sounds and write the plan (what a listening page and a later teaser need),
    # but no script, voice or video
    render: bool = True


@dataclass(frozen=True)
class _Deps:
    runner: ToolRunner
    tracer: Tracer
    tools: ToolSet
    store: RunStore
    budget: Budget
    limits: Limits
    agent: AgentConfig | None
    media: MediaConfig | None


@dataclass
class _Outcome:
    status: RunStatus
    reason: str = ""
    findings: tuple[Finding, ...] = ()
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_dead: int = 0
    artifacts: tuple[str, ...] = ()
    triage_action: str = ""
    triage_reason: str = ""
    chunks_excluded: int = 0
    sounds_clear: int = 0
    sounds_percussive: int = 0
    sounds_truncated: int = 0
    funnel: dict[str, int] = field(default_factory=dict)
    sections: int = 0
    video: str = ""
    video_seconds: float = 0.0
    video_error: str = ""
    script_source: str = ""
    script_open_issues: tuple[str, ...] = ()
    narration_lowest_recall: float | None = None
    claims: tuple[str, ...] = ()
    claims_dropped: tuple[str, ...] = ()
    video_warnings: tuple[str, ...] = ()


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
    """Equal chunks, with a short tail joined to the last one so nothing is analysed in scraps."""
    chunk_frames = max(1, int(chunk_s * report.sample_rate))
    starts = list(range(0, report.frames, chunk_frames))
    if len(starts) > 1 and report.frames - starts[-1] < chunk_frames / 2:
        starts.pop()
    ends = [*starts[1:], report.frames]
    return [
        ChunkInput(source=source, index=index, start_frame=start, frames=end - start)
        for index, (start, end) in enumerate(zip(starts, ends, strict=True))
    ]


def _measure_all(deps: _Deps, chunks: list[ChunkInput]) -> tuple[list[ChunkStats], str, int]:
    stats: list[ChunkStats] = []
    dead = 0
    for chunk in chunks:
        try:
            stats.append(deps.runner.call(deps.tools.measure, chunk))
        except RunStopError:
            raise
        except PermanentError:
            dead += 1
    reference = deps.store.write_artifact(
        LEVELS_ARTIFACT, json.dumps([item.model_dump(mode="json") for item in stats]).encode()
    )
    return stats, reference, dead


def _write_json(deps: _Deps, name: str, value: Any) -> str:
    return deps.store.write_artifact(name, json.dumps(value).encode())


def _soundscape_artifact(found: list[dict[str, Any]]) -> dict[str, Any]:
    times: list[float] = []
    rows: list[list[float]] = []
    edges: list[float] = []
    for chunk in found:
        scape = chunk["soundscape"]
        edges = scape["edges"]
        for i, row in enumerate(scape["db"]):
            times.append(chunk["start_s"] + 10.0 * i)
            rows.append(row)
    return {"edges": edges, "times": times, "db": rows}


def _script_for(deps: _Deps, plan: dict[str, Any], facts: dict[str, Any]) -> ScriptResult:
    media = deps.media
    if media is not None and media.script_from:
        reused: dict[str, str] = json.loads(Path(media.script_from).read_text())
        return ScriptResult(reused, "reused", (), 0)
    if deps.agent is None:
        return ScriptResult(teaser_template(plan), "template", (), 0)
    return write_script(
        plan,
        facts,
        Writing(
            deps.agent.make_model,
            deps.agent.profile,
            deps.store,
            deps.tracer,
            deps.budget,
            deps.limits,
        ),
    )


def _repair(result: ScriptResult, plan: dict[str, Any], facts: dict[str, Any]) -> ScriptResult:
    """Replace only the failing lines; use the whole template only if that is not enough."""
    allowed = frozenset(facts["allowed_source_words"])
    issues = script_issues(result.script, plan, allowed)
    if not issues:
        return result
    template = teaser_template(plan)
    failing = {issue.split(":", 1)[0] for issue in issues}
    mended = {sid: template[sid] if sid in failing else text for sid, text in result.script.items()}
    if not script_issues(mended, plan, allowed):
        return ScriptResult(mended, "agent+template", tuple(issues), result.revisions)
    return ScriptResult(template, "template", tuple(issues), 0)


def _deliberate(deps: _Deps, claims: list[dict[str, Any]]) -> Deliberation:
    if deps.media is not None and deps.media.script_from:
        saved = Path(deps.media.script_from).with_name(DECISION_ARTIFACT)
        if saved.is_file():
            return Deliberation.model_validate_json(saved.read_text())
    if deps.agent is None:
        return default_decision(claims)
    return deliberate(
        claims,
        Deliberating(
            deps.agent.make_model,
            deps.agent.profile,
            deps.store,
            deps.tracer,
            deps.budget,
            deps.limits,
        ),
    )


def _whale_runs(
    deps: _Deps, source: SourceRef, report: InspectReport, media: MediaConfig
) -> dict[str, list[tuple[float, float]]]:
    """Whale evidence. A failed model means no claim, never a false one."""
    inp = WhalesInput(
        source=source,
        duration_s=report.duration_s,
        python=media.python,
        worker=media.whales_worker,
        rules=registry().model_dump_json(),
    )
    try:
        with deps.tracer.span(SpanKind.STEP, "whales"):
            return dict(deps.runner.call(deps.tools.whales, inp).runs)
    except RunStopError:
        raise
    except PermanentError:
        return {}


def _plan_teaser(
    deps: _Deps,
    media: MediaConfig,
    minutes: Minutes,
    found: list[dict[str, Any]],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    report: InspectReport,
    source: SourceRef,
    outcome: _Outcome,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decide what may be claimed and what the video shows; write the plan and what it rests on."""
    sections = find_sections(minutes)
    every = [row for chunk in found for row in chunk["sounds"]]
    runs = confirm_runs(_whale_runs(deps, source, report, media), every)
    passages = find_vessel_passages(found)
    names = attribute(sections, found, runs, passages)
    decision = _deliberate(deps, list_claims(sections, names, report.duration_s))
    names = apply_decision(names, decision.drop)
    outcome.artifacts = (
        *outcome.artifacts,
        deps.store.write_artifact(DECISION_ARTIFACT, decision.model_dump_json().encode()),
    )
    plan = build_teaser(
        sections, clear, percussive, every, runs, passages, names, report.duration_s,
        media.meta, media.page_url, dive=_wants_dive(media),
    )  # fmt: skip
    facts = build_teaser_facts(plan)
    outcome.claims = tuple(n for here in names for n in here)
    outcome.claims_dropped = tuple(decision.drop)
    outcome.sections = len(sections)
    outcome.artifacts = (
        *outcome.artifacts,
        _write_json(deps, PLAN_ARTIFACT, plan),
        _write_json(deps, FACTS_ARTIFACT, facts),
        _write_json(deps, SOUNDSCAPE_ARTIFACT, _soundscape_artifact(found)),
    )
    return plan, facts


def _settle_script(
    deps: _Deps, plan: dict[str, Any], facts: dict[str, Any], outcome: _Outcome
) -> ScriptResult | None:
    """The script to narrate, checked against the plan; None, with the reason, if it cannot be."""
    result = _script_for(deps, plan, facts)
    spoken = {seg["id"] for seg in plan["segments"] if seg["words"]}
    if result.source == "reused" and set(result.script) != spoken:
        outcome.video_error = "the supplied script does not match this recording's plan"
        return None
    if result.source == "agent":
        result = _repair(result, plan, facts)
    outcome.script_source = result.source
    outcome.script_open_issues = result.open_issues
    outcome.artifacts = (*outcome.artifacts, _write_json(deps, SCRIPT_ARTIFACT, result.script))
    return result


def _wants_dive(media: MediaConfig) -> bool:
    return media.dive is not None and "lat" in media.meta and "lon" in media.meta


def _dive_text(deps: _Deps, media: MediaConfig) -> str:
    """The one-shot prompt: the language model writes it from the coordinates, else a template."""
    meta = media.meta
    if deps.agent is not None:
        writing = Writing(
            deps.agent.make_model, deps.agent.profile, deps.store, deps.tracer, deps.budget,
            deps.limits,
        )  # fmt: skip
        try:
            with deps.tracer.span(SpanKind.STEP, "dive_prompt"):
                depth = float(meta["depth_m"]) if "depth_m" in meta else None
                written = write_dive_prompt(
                    float(meta["lat"]),
                    float(meta["lon"]),
                    depth,
                    str(meta.get("place", "")),
                    writing,
                )
            deps.store.write_artifact(
                DIVE_PROMPT_ARTIFACT, written.model_dump_json(indent=1).encode()
            )
            return written.prompt
        except (AgentStoppedError, BudgetRefusedError):
            pass  # the template below is always available
    return dive_prompt(meta)


def _make_dive(deps: _Deps, media: MediaConfig, outcome: _Outcome) -> DiveOutput | None:
    """AI footage for the prelude. Any failure means the map prelude, never a failed video."""
    profile = media.dive
    if profile is None or not _wants_dive(media):
        return None
    inp = DiveInput(
        prompt=_dive_text(deps, media),
        model=profile.model,
        resolution=profile.resolution,
        seconds=profile.seconds,
        usd_per_second=profile.usd_per_second,
        watermark=profile.watermark,
        tag=profile.tag,
    )
    try:
        with deps.tracer.span(SpanKind.STEP, "dive"):
            return deps.runner.call(deps.tools.dive, inp)
    except RunStopError:
        raise
    except (PermanentError, BudgetRefusedError) as exc:
        outcome.video_warnings = (*outcome.video_warnings, f"dive footage skipped: {exc}")
        return None


def _narrate_and_render(
    deps: _Deps, media: MediaConfig, source: SourceRef, script: ScriptResult, outcome: _Outcome
) -> tuple[VideoReport, DiveOutput | None] | None:
    """Voice the script and render the video; a permanent failure ends the video, not the run."""
    narrate = NarrateInput(
        texts=script.script,
        voice=media.voice,
        regenerations=deps.limits.voice_regenerations,
        python=media.speech_python or media.python,
        worker=media.worker,
        ming_dir=media.ming_dir,
    )
    dive = _make_dive(deps, media, outcome)
    try:
        with deps.tracer.span(SpanKind.STEP, "narrate"):
            narration = deps.runner.call(deps.tools.narrate, narrate)
        outcome.narration_lowest_recall = min(s.recall for s in narration.segments.values())
        with deps.tracer.span(SpanKind.STEP, "render"):
            report = deps.runner.call(
                deps.tools.render,
                RenderInput(
                    source=source,
                    title=media.title,
                    plan=PLAN_ARTIFACT,
                    script=SCRIPT_ARTIFACT,
                    soundscape=SOUNDSCAPE_ARTIFACT,
                    narration=narration,
                    page_url=media.page_url,
                    dive=dive,
                ),
            )
            return report, dive
    except RunStopError:
        raise
    except PermanentError as exc:
        outcome.video_error = str(exc)
        return None


def _write_manifest(
    deps: _Deps,
    media: MediaConfig,
    source: SourceRef,
    script: ScriptResult,
    video: VideoReport,
    dive: DiveOutput | None = None,
) -> None:
    """Hashes and versions that let the video be reproduced, or shown not to be."""
    tools = (deps.tools.find, deps.tools.floor, deps.tools.whales, deps.tools.narrate)
    manifest = {
        **media.manifest,
        "source_sha256": source.sha256,
        "script_sha256": file_sha(deps.store.artifacts_dir / SCRIPT_ARTIFACT),
        "script_source": script.source,
        "video_sha256": file_sha(deps.store.artifacts_dir / video.reference),
        "prompt_versions": {
            "writer": WRITER_PROMPT,
            "triage": TRIAGE_PROMPT,
            "deliberate": DELIBERATE_PROMPT,
        },
        "tool_versions": {tool.name: tool.version for tool in (*tools, deps.tools.render)},
        **({"dive": dive.model_dump()} if dive is not None else {}),
    }
    deps.store.write_artifact(
        MANIFEST_ARTIFACT, json.dumps(manifest, indent=1, sort_keys=True).encode()
    )


def _make_video(
    deps: _Deps,
    found: list[dict[str, Any]],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    report: InspectReport,
    source: SourceRef,
    outcome: _Outcome,
) -> None:
    media = deps.media
    if media is None:
        return
    with deps.tracer.span(SpanKind.STEP, "sections"):
        minutes = build_minutes(found)
    if minutes is None:
        outcome.video_error = "the recording is too short to divide into sections"
        return
    plan, facts = _plan_teaser(
        deps, media, minutes, found, clear, percussive, report, source, outcome
    )
    if not media.render:
        return
    script = _settle_script(deps, plan, facts, outcome)
    if script is None:
        return
    rendered = _narrate_and_render(deps, media, source, script, outcome)
    if rendered is None:
        return
    video, dive = rendered
    outcome.video = f"artifacts/{video.reference}"
    _write_manifest(deps, media, source, script, video, dive)
    outcome.video_seconds = video.duration_s
    outcome.video_warnings = (*outcome.video_warnings, *video.warnings)
    outcome.artifacts = (*outcome.artifacts, outcome.video)


def _detect(
    deps: _Deps,
    chunks: list[ChunkInput],
    report: InspectReport,
    source: SourceRef,
    skip: set[int],
    outcome: _Outcome,
) -> None:
    """Find sounds in every usable chunk, write the ranked results, then make the video."""
    rate = analysis_rate_for(report.sample_rate)
    floors = deps.runner.call(deps.tools.floor, FloorInput(rate=rate, seconds=deps.limits.chunk_s))
    found: list[dict[str, Any]] = []
    funnel: Counter[str] = Counter()
    for chunk in chunks:
        if chunk.index in skip:
            continue
        try:
            result = deps.runner.call(
                deps.tools.find, FindInput(chunk=chunk, floors=floors, analysis_rate=rate)
            )
        except RunStopError:
            raise
        except PermanentError:
            funnel["chunks_failed"] += 1
            continue
        funnel.update(result.funnel)
        found.append(json.loads((deps.store.artifacts_dir / result.reference).read_text()))
    clear, percussive, truncated = rank_sounds(found, deps.limits.max_sounds)
    document = json.dumps({"clear": clear, "percussive": percussive}).encode()
    outcome.artifacts = (
        *outcome.artifacts,
        deps.store.write_artifact(SOUNDS_ARTIFACT, document),
        deps.store.write_artifact(
            SELECTIONS_ARTIFACT, selection_table(clear, percussive, rate).encode()
        ),
    )
    outcome.sounds_clear = len(clear)
    outcome.sounds_percussive = len(percussive)
    outcome.sounds_truncated = truncated
    outcome.funnel = dict(funnel)
    _make_video(deps, found, clear, percussive, report, source, outcome)


def _finish_analysable(
    deps: _Deps, chunks: list[ChunkInput], report: InspectReport, source: SourceRef
) -> _Outcome:
    stats, reference, dead = _measure_all(deps, chunks)
    status, reason = RunStatus.COMPLETED, ""
    if dead / len(chunks) > deps.limits.max_dead_fraction:
        status, reason = RunStatus.FAILED, f"{dead} of {len(chunks)} chunks could not be read"
    outcome = _Outcome(
        status=status,
        reason=reason,
        chunks_total=len(chunks),
        chunks_done=len(stats),
        chunks_dead=dead,
        artifacts=(reference,),
    )
    if status is RunStatus.COMPLETED:
        _detect(
            deps,
            chunks,
            report,
            source,
            {c.index for c in chunks} - {s.index for s in stats},
            outcome,
        )
    return outcome


def _triage(
    deps: _Deps,
    agent: AgentConfig,
    chunks: list[ChunkInput],
    report: InspectReport,
    source: SourceRef,
) -> _Outcome:
    with deps.tracer.span(SpanKind.STEP, "measure_chunks"):
        stats, reference, dead = _measure_all(deps, chunks)
    common: dict[str, Any] = {
        "chunks_total": len(chunks),
        "chunks_done": len(stats),
        "chunks_dead": dead,
        "artifacts": (reference,),
    }
    facts = build_triage_facts(source.sha256, report, stats, len(chunks))
    try:
        plan = decide(
            facts,
            stats,
            make_model=agent.make_model,
            profile=agent.profile,
            store=deps.store,
            tracer=deps.tracer,
            budget=deps.budget,
            limits=deps.limits,
        )
    except AgentStoppedError as exc:
        return _Outcome(RunStatus.NEEDS_TRIAGE, reason=f"agent stopped: {exc}", **common)
    skipped = excluded_chunks(plan, stats)
    status = RunStatus.COMPLETED
    if plan.action == "reject" or len(stats) == len(skipped):
        status = RunStatus.REJECTED
    outcome = _Outcome(
        status,
        reason=plan.reason if status is RunStatus.REJECTED else "",
        triage_action=plan.action,
        triage_reason=plan.reason,
        chunks_excluded=len(skipped),
        **common,
    )
    if status is RunStatus.COMPLETED:
        unusable = skipped | ({c.index for c in chunks} - {s.index for s in stats})
        with deps.tracer.span(SpanKind.STEP, "find_sounds"):
            _detect(deps, chunks, report, source, unusable, outcome)
    return outcome


def _pipeline(record: Record, deps: _Deps) -> _Outcome:
    with deps.tracer.span(SpanKind.STEP, "admit"):
        refusal, fingerprint_input = admit(Path(record.source_path), deps.limits)
    if refusal is not None or fingerprint_input is None:
        return _Outcome(
            RunStatus.REJECTED,
            reason=refusal.code if refusal else "",
            findings=(refusal,) if refusal else (),
        )
    with deps.tracer.span(SpanKind.STEP, "fingerprint"):
        source = deps.runner.call(deps.tools.fingerprint, fingerprint_input)
    with deps.tracer.span(SpanKind.STEP, "inspect"):
        report = deps.runner.call(deps.tools.inspect, InspectInput(source=source))
    if report.verdict is Verdict.REJECTED:
        return _Outcome(
            RunStatus.REJECTED,
            reason=", ".join(f.code for f in report.findings if f.severity == "reject"),
            findings=report.findings,
        )
    chunks = plan_chunks(source, report, deps.limits.chunk_s)
    if report.verdict is Verdict.DIFFICULT:
        if deps.agent is None:
            return _Outcome(
                RunStatus.NEEDS_TRIAGE,
                reason=", ".join(f.code for f in report.findings if f.severity == "difficult"),
                findings=report.findings,
            )
        outcome = _triage(deps, deps.agent, chunks, report, source)
    else:
        with deps.tracer.span(SpanKind.STEP, "measure_chunks"):
            outcome = _finish_analysable(deps, chunks, report, source)
    outcome.findings = report.findings
    return outcome


def _new_budget(limits: Limits, store: RunStore) -> Budget:
    """The run's spending caps, resumed from what earlier sessions of this record already spent."""
    return Budget(
        {
            Resource.LLM_USD: limits.llm_usd,
            Resource.GPU_USD: limits.gpu_usd,
            Resource.RETRIES: limits.run_retries,
        },
        replay=store.budget_entries(),
        sink=store.budget_append,
    )


def _summarise(
    record: Record, outcome: _Outcome, runner: ToolRunner, budget: Budget, store: RunStore,
    session_wall_s: float,
) -> RunSummary:  # fmt: skip
    sessions = sum(
        1 for e in read_events(store.events_path) if e.kind is SpanKind.RUN and e.phase == "start"
    )
    return RunSummary(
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
        session_wall_s=session_wall_s,
        artifacts=outcome.artifacts,
        triage_action=outcome.triage_action,
        triage_reason=outcome.triage_reason,
        chunks_excluded=outcome.chunks_excluded,
        sounds_clear=outcome.sounds_clear,
        sounds_percussive=outcome.sounds_percussive,
        sounds_truncated=outcome.sounds_truncated,
        funnel=outcome.funnel,
        sections=outcome.sections,
        video=outcome.video,
        video_seconds=outcome.video_seconds,
        video_error=outcome.video_error,
        script_source=outcome.script_source,
        script_open_issues=outcome.script_open_issues,
        narration_lowest_recall=outcome.narration_lowest_recall,
        claims=outcome.claims,
        claims_dropped=outcome.claims_dropped,
        video_warnings=outcome.video_warnings,
    )


def run_recording(
    record: Record,
    runs_root: Path,
    *,
    limits: Limits | None = None,
    tools: ToolSet | None = None,
    sleep: Callable[[float], None] = time.sleep,
    agent: AgentConfig | None = None,
    media: MediaConfig | None = None,
) -> RunSummary:
    """Run or resume one record. Finished tool calls are read back from the ledger."""
    limits = limits or Limits.load()
    tools = tools or ToolSet()
    begun = time.monotonic()
    store = RunStore(runs_root, record.id)
    store.save_record(record)
    tracer = Tracer(store.events_path, run_id=record.id, record_id=record.id)
    budget = _new_budget(limits, store)
    runner = ToolRunner(store, tracer, budget, limits, sleep=sleep)
    try:
        with tracer.span(SpanKind.RUN, "run_recording"):
            outcome = _pipeline(
                record, _Deps(runner, tracer, tools, store, budget, limits, agent, media)
            )
    except RunStopError as exc:
        outcome = _Outcome(RunStatus.STOPPED, reason=str(exc))
    except ToolError as exc:
        # Includes fixable errors: a deterministic step has no caller who could fix them.
        outcome = _Outcome(RunStatus.FAILED, reason=str(exc))
    summary = _summarise(record, outcome, runner, budget, store, time.monotonic() - begun)
    store.write_summary(summary)
    return summary
