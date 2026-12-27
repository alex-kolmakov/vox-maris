"""Make the cold-open teaser from a finished analysis run, the same way every time.

  1. plan        the analysis plan reshaped as a cold open (voxmaris.coldopen): no model
  2. script      the local language model writes each line from the facts; code checks and a fact
                 check send it back; the fixed template if it cannot pass
  3. background  the same model writes the background prompt; a code check bans any subject; a
                 fixed prompt for the depth if it cannot pass; Wan 2.2 makes the clip once per
                 prompt (cached by hash)
  4. narration   Kokoro, voice and speed pinned; Whisper listens back
  5. render      the video, then automatic checks and a manifest of everything it was made from

Every model call and tool call goes through the run's ledger, so a rerun with the same inputs
reuses what was made and gives the same video.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from voxmaris.agent.background_prompt import (
    NEGATIVE,
    prompt_issues,
    rov_prompt,
    style_for,
    template_prompt,
    write_water_colour,
)
from voxmaris.agent.background_prompt import PROMPT_VERSION as BACKGROUND_PROMPT
from voxmaris.agent.profiles import ModelProfile
from voxmaris.agent.triage import ModelFactory
from voxmaris.agent.writer import PROMPT_VERSION as WRITER_PROMPT
from voxmaris.agent.writer import ScriptResult, Writing, write_script
from voxmaris.coldopen import cold_open
from voxmaris.contracts import Record, SourceRef, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.provenance import file_sha
from voxmaris.runner import ToolContext, ToolRunner
from voxmaris.store import RunStore
from voxmaris.storyboard import script_issues
from voxmaris.teaser import build_teaser_facts, template_script
from voxmaris.tools.background_clip import (
    BackgroundClip,
    make_background,
    places,
    request_for,
    request_name,
)
from voxmaris.tools.narrate import (
    NARRATION_DIR,
    Narrate,
    NarrateInput,
    NarrateOutput,
    SegmentAudio,
)
from voxmaris.tools.render_video import RenderInput, RenderVideo, VideoReport
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

COPIED = ("sounds.json", "soundscape.json")
VOICE_SPEED = 0.82  # Kokoro; slower than its default so each line can be followed
MIN_RECALL = 0.8  # Whisper should hear at least this share of each line's words
DURATION_S = (35.0, 65.0)
MIN_MOTION = 0.005  # change of the most-changing pixels; still clips measured 0.0013-0.0034


@dataclass(frozen=True)
class TeaserSettings:
    voice: str
    speed: float
    page_url: str
    title: str
    media_python: str
    narrate_worker: str
    wan_python: str
    wan_worker: str
    backgrounds: Path
    background: Path | None = None  # an existing clip instead of a generated one
    script_from: Path | None = None  # a saved script.json, used word for word
    narration_from: Path | None = None  # lines already spoken (speech.py), with their report
    shape: str = "landscape"  # or "vertical", a phone short
    steps: int = 25


@dataclass(frozen=True)
class Model:
    profile: ModelProfile
    make: ModelFactory


def _reader(path: str) -> Any:
    def read(start: float, seconds: float) -> tuple[NDArray[np.float64], int]:
        with sf.SoundFile(path) as handle:
            handle.seek(int(max(start, 0.0) * handle.samplerate))
            data = handle.read(int(seconds * handle.samplerate), dtype="float64", always_2d=True)
            return data[:, 0], int(handle.samplerate)

    return read


def _script(plan: dict[str, Any], facts: dict[str, Any], writing: Writing | None) -> ScriptResult:
    if writing is None:
        return ScriptResult(template_script(plan), "template", ("no language model given",), 0)
    return write_script(plan, facts, writing)


@dataclass(frozen=True)
class Backdrop:
    """The background's prompt, its negative prompt, where it came from, and, for the model's,
    the footage style it chose and what it knows of the water there."""

    prompt: str
    negative: str
    source: str
    notes: dict[str, str]

    def issues(self) -> list[str]:
        return prompt_issues(self.prompt)


def background_backdrop(
    meta: dict[str, Any], writing: Writing | None, vertical: bool = True
) -> Backdrop:
    """The ROV prompt for the depth. In shallow water the model adds the colour it knows the
    water at that place to have; anywhere else, and without a model, the prompt is fixed."""
    style = style_for(meta)
    if writing is not None and style == "shallow":
        try:
            with writing.tracer.span(SpanKind.STEP, "background_prompt"):
                written = write_water_colour(meta, writing)
            return Backdrop(
                rov_prompt(style, vertical, written.colour), NEGATIVE, "agent",
                {"style": style, **written.model_dump()},
            )  # fmt: skip
        except (AgentStoppedError, BudgetRefusedError):
            pass
    return Backdrop(template_prompt(meta, vertical), NEGATIVE, "template", {"style": style})


SAME_PLACE_KM = 5.0  # a clip made this close to a recording, at its depth, is that recording's


def _km(a: dict[str, Any], b: dict[str, Any]) -> float:
    lat1, lon1, lat2, lon2 = (
        math.radians(float(v)) for v in (a["lat"], a["lon"], b["lat"], b["lon"])
    )
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def find_background(meta: dict[str, Any], folder: Path, vertical: bool = True) -> Path | None:
    """A clip already made for this recording, never a new one: the clip made for this place (by
    `voxmaris produce`), else the clip of the depth's own prompt, else None."""
    style = style_for(meta)
    if "lat" in meta and "lon" in meta:
        near = [
            (_km(meta, where), name)
            for name, where in places(folder).items()
            if "lat" in where and "lon" in where and style_for(where) == style
            and (folder / f"{name}.mp4").is_file()
        ]  # fmt: skip
        if near and min(near)[0] <= SAME_PLACE_KM:
            return folder / f"{min(near)[1]}.mp4"
    request = request_for(template_prompt(meta, vertical), NEGATIVE, vertical=vertical)
    standard = folder / f"{request_name(request)}.mp4"
    return standard if standard.is_file() else None


def render_backdrop(
    backdrop: Backdrop, meta: dict[str, Any], settings: TeaserSettings
) -> tuple[Backdrop, BackgroundClip]:
    """The clip for a backdrop, made once per request. If the model's prompt made a near-still
    clip, the fixed prompt for the depth is made instead, and the backdrop says so."""
    portrait = settings.shape == "vertical"

    def make(chosen: Backdrop) -> BackgroundClip:
        request = request_for(chosen.prompt, chosen.negative, settings.steps, vertical=portrait)
        return make_background(
            request, settings.backgrounds, settings.wan_python, settings.wan_worker
        )

    clip = make(backdrop)
    if backdrop.source == "agent" and motion(Path(clip.path)) < MIN_MOTION:
        backdrop = Backdrop(
            template_prompt(meta, portrait), NEGATIVE, "template, moved",
            {**backdrop.notes, "rejected_prompt": backdrop.prompt, "rejected_clip": clip.path},
        )  # fmt: skip
        clip = make(backdrop)
    return backdrop, clip


def motion(clip: Path) -> float:
    """How much the clip's moving parts change from frame to frame: the mean change of the 5% of
    pixels that change most. A whole-frame mean calls a lit animal on black water still."""
    raw = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", "scale=160:88,format=gray",  # noqa: S607
         "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 88, 160).astype(np.float32) / 255
    if len(frames) < 2:
        return 0.0
    change = np.abs(np.diff(frames, axis=0)).reshape(len(frames) - 1, -1)
    most = np.sort(change, axis=1)[:, -max(1, change.shape[1] // 20) :]
    return float(most.mean())


def _checks(
    plan: dict[str, Any], script: ScriptResult, facts: dict[str, Any], narration: NarrateOutput,
    video: VideoReport, backdrop: Backdrop, clip: Path,
) -> dict[str, Any]:  # fmt: skip
    """What can be checked without a person: each a value and whether it passes."""
    recall = {sid: s.recall for sid, s in narration.segments.items()}
    unknown: dict[str, Any] = next(
        (s for s in plan["segments"] if s["kind"] == "sound" and not s.get("label")), {}
    )
    moving = motion(clip)
    checks = {
        "script_issues": script_issues(
            script.script, plan, frozenset(facts["allowed_source_words"])
        ),
        "script_source": script.source,
        "narration_recall": recall,
        "narration_heard": all(r >= MIN_RECALL for r in recall.values()),
        "duration_s": video.duration_s,
        "duration_ok": DURATION_S[0] <= video.duration_s <= DURATION_S[1],
        "loudness_lufs": video.loudness_lufs,
        "render_warnings": list(video.warnings),
        "background_prompt_issues": backdrop.issues(),
        "background_style": backdrop.notes.get("style", backdrop.source),
        "background_motion": round(moving, 5),
        "background_moves": moving >= MIN_MOTION,
        "unknown_examples": len(unknown.get("examples", [])),
    }
    checks["passed"] = bool(
        not checks["script_issues"]
        and checks["narration_heard"]
        and checks["duration_ok"]
        and not checks["background_prompt_issues"]
        and checks["background_moves"]
    )
    return checks


def _given_narration(folder: Path, script: dict[str, str], art: Path) -> NarrateOutput:
    """Lines spoken elsewhere, copied in; every line of the script must be there."""
    report = json.loads((folder / "report.json").read_text())
    if set(report) != set(script):
        raise ValueError(f"the narration has {sorted(report)}, the script {sorted(script)}")
    into = art / NARRATION_DIR
    into.mkdir(exist_ok=True)
    for row in report.values():
        shutil.copyfile(folder / row["file"], into / row["file"])
    return NarrateOutput(segments={
        k: SegmentAudio(**{**row, "file": f"{NARRATION_DIR}/{row['file']}"})
        for k, row in report.items()
    })  # fmt: skip


def misfits(script: dict[str, str], finished: Path, shape: str = "vertical") -> list[str]:
    """What a saved script says that this analysis does not support. Empty means it fits."""
    art = finished / "artifacts"
    clear = json.loads((art / "sounds.json").read_text())["clear"]
    source = json.loads((finished / "record.json").read_text())["source_path"]
    plan = cold_open(json.loads((art / "plan.json").read_text()), clear, _reader(source), shape)
    wanted = {s["id"] for s in plan["segments"] if s["words"]}
    if set(script) != wanted:
        return [f"it has the lines {sorted(script)}, the analysis needs {sorted(wanted)}"]
    facts = build_teaser_facts(plan)
    return script_issues(script, plan, frozenset(facts["allowed_source_words"]))


def make_teaser(
    finished: Path, runs_root: Path, out_id: str, settings: TeaserSettings,
    model: Model | None, limits: Limits, manifest: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The teaser for a finished run, in runs_root/out_id; returns the automatic checks."""
    record = json.loads((finished / "record.json").read_text())
    source_path = record["source_path"]
    store = RunStore(runs_root, out_id)
    store.save_record(Record(id=out_id, source_path=source_path))
    art = store.artifacts_dir
    for name in COPIED:
        shutil.copyfile(finished / "artifacts" / name, art / name)
    tracer = Tracer(store.events_path, run_id=out_id, record_id=out_id)
    budget = _new_budget(limits, store)
    runner = ToolRunner(store, tracer, budget, limits)
    writing = Writing(model.make, model.profile, store, tracer, budget, limits) if model else None

    analysis = json.loads((finished / "artifacts" / "plan.json").read_text())
    clear = json.loads((art / "sounds.json").read_text())["clear"]
    plan = cold_open(analysis, clear, _reader(source_path), settings.shape)
    plan["page_url"] = settings.page_url or plan.get("page_url", "")
    facts = build_teaser_facts(plan)
    if settings.script_from is not None:
        reused = json.loads(settings.script_from.read_text())
        spoken = {s["id"] for s in plan["segments"] if s["words"]}
        if set(reused) != spoken:
            raise ValueError(
                f"the saved script has {sorted(reused)}, the plan needs {sorted(spoken)}"
            )
        script = ScriptResult(reused, "reused", (), 0)
    else:
        script = _script(plan, facts, writing)
    backdrop = background_backdrop(
        plan.get("meta", {}), writing, vertical=settings.shape == "vertical"
    )
    (art / "background_prompt.json").write_text(json.dumps(backdrop.__dict__, indent=1))
    if settings.background is not None:
        clip = BackgroundClip(
            path=str(settings.background), request={"given": str(settings.background)},
            request_sha256=file_sha(settings.background) or "", made_now=False,
        )  # fmt: skip
    else:
        with tracer.span(SpanKind.STEP, "background_clip"):
            backdrop, clip = render_backdrop(backdrop, plan.get("meta", {}), settings)
        (art / "background_prompt.json").write_text(json.dumps(backdrop.__dict__, indent=1))
    plan["background"] = clip.path
    (art / "plan.json").write_text(json.dumps(plan, indent=1))
    (art / "facts.json").write_text(json.dumps(facts, indent=1))
    (art / "script.json").write_text(json.dumps(script.script, indent=1))

    if settings.narration_from is not None:
        narration = _given_narration(settings.narration_from, script.script, art)
    else:
        narration = runner.call(
            Narrate(),
            NarrateInput(
                texts=script.script, voice=settings.voice, regenerations=limits.voice_regenerations,
                python=settings.media_python, worker=settings.narrate_worker, speed=settings.speed,
            ),
        )  # fmt: skip
    source = SourceRef(
        path=source_path, sha256=file_sha(Path(source_path)) or "",
        size_bytes=Path(source_path).stat().st_size,
    )  # fmt: skip
    # rendered every time, not through the ledger: its input names plan.json, not what is in it
    video = RenderVideo().run(
        RenderInput(
            source=source, title=settings.title, plan="plan.json", script="script.json",
            soundscape="soundscape.json", narration=narration, page_url=plan["page_url"],
        ),
        ToolContext(limits=limits, artifacts_dir=art),
    ).output  # fmt: skip
    checks = _checks(plan, script, facts, narration, video, backdrop, Path(clip.path))
    (art / "checks.json").write_text(json.dumps(checks, indent=1))
    full = {
        **manifest,
        "finished_run": str(finished),
        "source_sha256": source.sha256,
        "plan_sha256": file_sha(art / "plan.json"),
        "script_sha256": file_sha(art / "script.json"),
        "script_source": script.source,
        "script_open_issues": list(script.open_issues),
        "background": {
            "prompt_source": backdrop.source,
            "notes": backdrop.notes,
            **clip.model_dump(),
            "clip_sha256": file_sha(Path(clip.path)),
        },
        "voice": {"engine": "kokoro", "voice": settings.voice, "speed": settings.speed},
        "prompt_versions": {"writer": WRITER_PROMPT, "background": BACKGROUND_PROMPT},
        "tool_versions": {t.name: t.version for t in (Narrate(), RenderVideo())},
        "video_sha256": file_sha(art / video.reference),
    }
    (art / "manifest.json").write_text(json.dumps(full, indent=1, sort_keys=True))
    return checks
