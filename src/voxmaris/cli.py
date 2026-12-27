"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from voxmaris.agent.producer import produce
from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.contracts import Record, RunStatus, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError, PermanentError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings
from voxmaris.paths import backgrounds_dir, data_root, models_dir, runs_dir
from voxmaris.production import Floor, NotAllowedError
from voxmaris.production_report import write as write_report
from voxmaris.provenance import (
    DirtyRepositoryError,
    build_manifest,
    lm_model_fingerprint,
    require_committed,
)
from voxmaris.recordings import fetch
from voxmaris.spend import Spend
from voxmaris.stills import open_run, write_scenes
from voxmaris.teaser import read_meta
from voxmaris.teaser_run import VOICE_SPEED, Model, TeaserSettings, make_teaser, misfits
from voxmaris.tools.background_clip import STEPS, keep_for_place
from voxmaris.tools.render_video import VIDEO_NAME
from voxmaris.workflow import AgentConfig, MediaConfig, run_recording

WORKERS = Path(__file__).resolve().parents[2] / "workers"

_FAILED = {RunStatus.FAILED, RunStatus.STOPPED}


def build_parser() -> argparse.ArgumentParser:
    """The `voxmaris` command line; `run` runs or resumes one recording."""
    parser = argparse.ArgumentParser(prog="voxmaris")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run or resume one recording")
    run.add_argument("source", type=Path)
    run.add_argument("--id", required=True, help="record id; re-using it resumes the run")
    run.add_argument(
        "--runs-dir",
        type=Path,
        default=runs_dir(),
        help="where run folders go; default $VOXMARIS_DATA/runs",
    )
    run.add_argument("--limits", type=Path, default=None)
    run.add_argument(
        "--agent",
        default=None,
        help="model profile for difficult recordings, for example local; omit to stop at triage",
    )
    run.add_argument("--video", action="store_true", help="also make the narrated video")
    run.add_argument(
        "--plan-only",
        action="store_true",
        help="name the sounds and write the plan a page or teaser needs, without making a video",
    )
    run.add_argument("--title", default=None, help="title shown on screen; never sent to a model")
    run.add_argument(
        "--voice",
        default="bf_emma",
        help="a Kokoro voice (default bf_emma), or a Ming one like US_Emma (needs --speech-python)",
    )
    run.add_argument(
        "--page-url", default="", help="address of the listening page, shown on the end card"
    )
    run.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="optional JSON: place, lat, lon, depth_m, date, note; shown and said as given",
    )
    run.add_argument("--script-from", default=None, help="reuse a saved script.json exactly")
    run.add_argument(
        "--media-python",
        default=os.environ.get("VOXMARIS_MEDIA_PYTHON") or str(WORKERS / ".venv/bin/python"),
        help="environment for narration and whale models; default workers/.venv",
    )
    run.add_argument(
        "--speech-python",
        default=os.environ.get("VOXMARIS_SPEECH_PYTHON", ""),
        help="environment for the voice model; defaults to --media-python",
    )
    run.add_argument(
        "--ming-dir",
        default=os.environ.get("VOXMARIS_MING_DIR") or str(models_dir()),
        help="folder holding Ming-3.0-tts and Ming-3.0-tts-0.5b; default $VOXMARIS_DATA/models",
    )
    _media_commands(commands)
    prep = commands.add_parser(
        "prepare", help="download and analyse every recording of a records file; needs no GPU"
    )
    prep.add_argument("records", type=Path, help="JSON lines: id, place, originals, ...")
    prep.add_argument("--only", nargs="*", default=[], help="only these record ids")
    prep.add_argument("--runs-dir", type=Path, default=runs_dir())
    scenes = commands.add_parser(
        "scenes", help="the agent writes each scene, and if coral belongs, into the records"
    )
    scenes.add_argument("records", type=Path, help="JSON lines: id, place, lat, lon, depth_m, ...")
    scenes.add_argument("--id", required=True, help="the run's id")
    scenes.add_argument("--only", nargs="*", default=[], help="only these record ids")
    scenes.add_argument("--agent", default="tokenfactory-vision", help="model profile")
    scenes.add_argument("--runs-dir", type=Path, default=runs_dir())
    scenes.add_argument("--limits", type=Path, default=None)
    made = commands.add_parser("produce", help="an agent makes a teaser for every recording")
    made.add_argument("records", type=Path, help="JSON lines: id, place, depth_m, biome, ...")
    made.add_argument("--id", required=True, help="the run's id; the same id carries on")
    made.add_argument("--spares", nargs="*", default=[], help="record ids kept in reserve")
    made.add_argument("--only", nargs="*", default=[], help="only these record ids")
    made.add_argument("--reuse", default="", help="take stills and narration from this run")
    made.add_argument("--agent", default="tokenfactory-vision", help="agent and judge profile")
    made.add_argument("--runs-dir", type=Path, default=runs_dir())
    made.add_argument("--limits", type=Path, default=None)
    made.add_argument("--go", action="store_true", help="start (jobs are billed)")
    made.add_argument("--allow-dirty", action="store_true")
    report = commands.add_parser("report", help="cost, time, traces and goals of a production")
    report.add_argument("--id", required=True, help="the production's run id")
    report.add_argument("--runs-dir", type=Path, default=runs_dir())
    spend = commands.add_parser("spend", help="what Nebius has cost, against the ceilings")
    spend.add_argument("--minutes", type=float, default=0.0, help="a planned job's length")
    return parser


def _nebius_profile() -> str:
    return os.environ.get("VOXMARIS_NEBIUS_PROFILE") or "vox-maris"


def _nebius_settings(repo: Path) -> NebiusSettings:
    """Where jobs run and files go; .env.example lists the variables."""
    env, profile = os.environ, _nebius_profile()
    return NebiusSettings(
        profile=profile,
        bucket_id=env["VOXMARIS_BUCKET_ID"],
        bucket_name=env["VOXMARIS_BUCKET"],
        endpoint=env.get("VOXMARIS_S3_ENDPOINT") or "https://storage.eu-north1.nebius.cloud",
        key_file=Path(env.get("VOXMARIS_S3_KEY_FILE") or repo / "nebius-cloud.txt"),
        subnet=env["VOXMARIS_SUBNET"],
        before_submit=Spend(data_root(), profile).check,
    )  # fmt: skip


def _prepare(args: argparse.Namespace) -> int:
    """Each recording's audio and its analysis. Exits 1 if any could not be made."""
    records = [json.loads(x) for x in args.records.read_text().splitlines() if x.strip()]
    folder, done = data_root() / "recordings" / "prepared", {}
    for rec in records:
        i = rec["id"]
        if args.only and i not in args.only:
            continue
        try:
            sys.stderr.write(f"{i}: downloading and analysing\n")
            audio = fetch(rec, folder)
        except (PermanentError, OSError) as exc:
            done[i] = str(exc)
            continue
        meta = folder / f"{i}.json"
        meta.write_text(json.dumps(read_meta(rec)))
        failed = main(["run", str(audio), "--id", i, "--runs-dir", str(args.runs_dir),
                       "--plan-only", "--meta", str(meta), "--title", rec["place"]])  # fmt: skip
        if failed:
            done[i] = "the analysis failed"
            continue
        found = json.loads((args.runs_dir / i / "artifacts/plan.json").read_text())["found"]
        if abs(found - rec.get("found", found)) > 0.01 * found:  # rounding differs by machine
            done[i] = f"the analysis found {found} sounds, the record says {rec['found']}"
        elif wrong := misfits(rec["script"], args.runs_dir / i) if rec.get("script") else []:
            done[i] = f"the script does not fit (are the whale models there?): {wrong}"
        else:
            done[i] = "ready"
    sys.stdout.write(json.dumps(done, indent=2) + "\n")
    return 0 if all(said == "ready" for said in done.values()) else 1


def _scenes(args: argparse.Namespace) -> int:
    """Write the scenes into the records file, leaving the other records as they are."""
    model = _model(args)
    records = [json.loads(x) for x in args.records.read_text().splitlines() if x.strip()]
    chosen = [r for r in records if not args.only or r["id"] in args.only]
    if model is None or not chosen:
        sys.stderr.write("scenes need a model and at least one record\n")
        return 2
    rows = write_scenes(chosen, args.runs_dir, args.id, model, Limits.load(args.limits))
    done = {row["id"]: row for row in rows}
    lines = [json.dumps(done.get(r["id"], r), ensure_ascii=False) + "\n" for r in records]
    args.records.write_text("".join(lines))
    return 0


def _teaser_script(runs: Path, recording: str) -> dict[str, str]:
    """The script of the recording's own teaser, for a record that does not bring one."""
    path = runs / f"{recording}-teaser/artifacts/script.json"
    found: dict[str, str] = json.loads(path.read_text())
    return found


def _produce(args: argparse.Namespace) -> int:
    """Run the whole production with the agent; the same command again carries on."""
    commit = _committed(args)
    model = _model(args)
    if commit is None or model is None:
        return 2
    records = [json.loads(x) for x in args.records.read_text().splitlines() if x.strip()]
    if args.only:
        records = [r for r in records if r["id"] in {*args.only, *args.spares}]
    known = {r["id"] for r in records}
    if unknown := set(args.spares) - known:
        sys.stderr.write(f"no such records: {sorted(unknown)}\n")
        return 2
    needed = ("VOXMARIS_BUCKET_ID", "VOXMARIS_BUCKET", "VOXMARIS_SUBNET")
    if missing := [name for name in needed if not os.environ.get(name)]:
        sys.stderr.write(f"not set: {', '.join(missing)}; see .env.example\n")
        return 2
    limits, repo = Limits.load(args.limits), WORKERS.parent
    store, writing = open_run(args.runs_dir, args.id, model, limits)
    scripts = {r["id"]: r.get("script") or _teaser_script(args.runs_dir, r["id"]) for r in records}

    def script(i: str) -> Path:
        kept = store.root / "scripts" / f"{i}.json"
        kept.parent.mkdir(exist_ok=True)
        kept.write_text(json.dumps(scripts[i]))
        return kept

    def assemble(rec: dict[str, Any], clip: Path, spoken: Path) -> tuple[dict[str, Any], Path]:
        settings = TeaserSettings(
            voice="bf_emma", speed=VOICE_SPEED, page_url="", title=rec["place"], media_python="",
            narrate_worker="", wan_python="", wan_worker="", backgrounds=backgrounds_dir(),
            background=clip, script_from=script(rec["id"]), narration_from=spoken,
            shape="vertical",
        )  # fmt: skip
        out = f"{args.id}-{rec['id']}"
        manifest = build_manifest(
            repo, commit, {"production": args.id}, Path(__file__).resolve().parent
        )
        checks = make_teaser(
            args.runs_dir / rec["id"], args.runs_dir, out, settings, None, limits, manifest
        )
        if checks["passed"] and "lat" in rec:
            keep_for_place(backgrounds_dir(), out, clip, rec)
        return checks, args.runs_dir / out / "artifacts" / VIDEO_NAME

    floor = Floor(
        folder=store.root, run_id=args.id, repo=repo, settings=_nebius_settings(repo),
        writing=writing, scripts=scripts,
        make_teaser=assemble, regenerations=limits.voice_regenerations,
    )  # fmt: skip
    floor.open(
        [r for r in records if r["id"] not in args.spares],
        [r for r in records if r["id"] in args.spares],
    )
    if args.reuse:
        floor.reuse(args.runs_dir / args.reuse)
    if not args.go:
        sys.stdout.write(json.dumps(floor.overview(), indent=2) + "\n")
        return 0
    try:
        with writing.tracer.span(SpanKind.RUN, "production"):
            report = produce(floor, writing, NotAllowedError)
    except AgentStoppedError as exc:
        sys.stderr.write(f"stopped: {exc}. Run the same command to carry on.\n")
        return 1
    result = {"summary": report.summary, **floor.overview()}
    (store.root / "report.json").write_text(json.dumps(result, indent=1))
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0 if not result["needs"] else 1


def _report(args: argparse.Namespace) -> int:
    """Numbers, traces and the dashboard of a production. Exits 1 if it missed its goals."""
    costs = {i: job["usd"] for i, job in Spend(data_root(), _nebius_profile()).jobs().items()}
    found = write_report(args.runs_dir / args.id, costs)
    shown = {k: found[k] for k in ("metrics", "slo", "slo_met")}
    sys.stdout.write(json.dumps(shown, indent=2) + "\n")
    return 0 if all(found["slo_met"].values()) else 1


def _spend(args: argparse.Namespace) -> int:
    """What is spent and left; exits 1 if a job of --minutes could cross a ceiling."""
    try:
        found = Spend(data_root(), _nebius_profile()).check(args.minutes)
    except BudgetRefusedError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(json.dumps(found, indent=2) + "\n")
    return 0


def _media_commands(commands: Any) -> None:
    """The commands that make media from a finished run."""
    teaser = commands.add_parser(
        "teaser", help="make the cold-open teaser from a finished run, the same way every time"
    )
    teaser.add_argument("finished", type=Path, help="the finished analysis run's folder")
    teaser.add_argument("--id", required=True, help="the teaser's run id")
    teaser.add_argument("--runs-dir", type=Path, default=runs_dir())
    teaser.add_argument("--limits", type=Path, default=None)
    teaser.add_argument(
        "--agent", default="local",
        help="model profile that writes the script and background prompt; 'none' for templates",
    )  # fmt: skip
    teaser.add_argument("--page-url", default="", help="the link the video ends on")
    teaser.add_argument("--title", default=None)
    teaser.add_argument("--voice", default="bf_emma")
    teaser.add_argument("--speed", type=float, default=VOICE_SPEED)
    teaser.add_argument(
        "--background", type=Path, default=None, help="an existing clip instead of a new one"
    )
    teaser.add_argument("--steps", type=int, default=STEPS, help="Wan denoising steps")
    teaser.add_argument(
        "--format", choices=("landscape", "vertical"), default="landscape",
        help="landscape 1920x1080, or vertical 1080x1920 for a phone short",
    )  # fmt: skip
    teaser.add_argument(
        "--script-from", type=Path, default=None,
        help="reuse an approved script.json word for word; the model's wording can vary by run",
    )  # fmt: skip
    teaser.add_argument(
        "--media-python",
        default=os.environ.get("VOXMARIS_MEDIA_PYTHON") or str(WORKERS / ".venv/bin/python"),
    )
    teaser.add_argument(
        "--wan-python",
        default=os.environ.get("VOXMARIS_WAN_PYTHON") or str(WORKERS / "wan/.venv/bin/python"),
    )
    teaser.add_argument(
        "--allow-dirty", action="store_true", help="for trying changes; the manifest says so"
    )


def _committed(args: argparse.Namespace) -> str | None:
    """The commit everything is made from; None, with the reason printed, if it is not clean."""
    try:
        return require_committed(WORKERS.parent)
    except DirtyRepositoryError as exc:
        if not args.allow_dirty:
            sys.stderr.write(f"{exc}\n")
            return None
        return f"dirty: {exc}"


def _model(args: argparse.Namespace) -> Model | None:
    if args.agent == "none":
        return None
    profile = load_profile(args.agent)
    return Model(profile, lambda: build_model(profile))


def _teaser(args: argparse.Namespace) -> int:
    """Make the teaser and print its automatic checks. Exits 1 if any check failed."""
    repo = WORKERS.parent
    commit = _committed(args)
    if commit is None:
        return 2
    model = _model(args)
    title = args.title or args.id
    settings = TeaserSettings(
        voice=args.voice, speed=args.speed, page_url=args.page_url, title=title,
        media_python=args.media_python, narrate_worker=str(WORKERS / "narrate.py"),
        wan_python=args.wan_python, wan_worker=str(WORKERS / "wan/batch.py"),
        backgrounds=backgrounds_dir(), background=args.background, steps=args.steps,
        script_from=args.script_from, shape=args.format,
    )  # fmt: skip
    chosen = {
        "agent": args.agent, "voice": args.voice, "speed": args.speed, "steps": args.steps,
        "script_from": str(args.script_from or ""), "format": args.format,
    }  # fmt: skip
    manifest = build_manifest(repo, commit, chosen, Path(__file__).resolve().parent)
    if model is not None:
        manifest["language_model"] = lm_model_fingerprint(model.profile.model)
    checks = make_teaser(
        args.finished, args.runs_dir, args.id, settings, model, Limits.load(args.limits), manifest
    )
    sys.stdout.write(json.dumps(checks, indent=2) + "\n")
    return 0 if checks["passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run one recording and print its summary. Exits 1 if it failed or stopped, 2 if dirty."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    args = build_parser().parse_args(argv)
    makers = {
        "teaser": _teaser, "prepare": _prepare, "scenes": _scenes, "produce": _produce,
        "report": _report, "spend": _spend,
    }  # fmt: skip
    if args.command in makers:
        return makers[args.command](args)
    record = Record(id=args.id, source_path=str(args.source))
    agent = None
    if args.agent:
        profile = load_profile(args.agent)
        agent = AgentConfig(profile=profile, make_model=lambda: build_model(profile))
    media = None
    if args.video or args.plan_only:
        repo = WORKERS.parent
        try:
            commit = require_committed(repo)
        except DirtyRepositoryError as exc:
            if not args.plan_only:  # only a video must be remade exactly
                sys.stderr.write(f"{exc}\n")
                return 2
            commit = ""
        if not (models_dir() / "kagglehub/google").is_dir():
            sys.stderr.write("no whale models: no whale will be named (`make whale-models`)\n")
        meta = read_meta(json.loads(args.meta.read_text())) if args.meta else {}
        settings = {
            "voice": args.voice,
            "title": args.title or args.id,
            "agent": args.agent,
            "script_from": args.script_from,
            "meta": meta,
        }
        manifest = build_manifest(repo, commit, settings, Path(__file__).resolve().parent)
        if agent is not None:
            manifest["language_model"] = lm_model_fingerprint(agent.profile.model)
        media = MediaConfig(
            python=args.media_python,
            worker=str(WORKERS / "narrate.py"),
            whales_worker=str(WORKERS / "whales.py"),
            voice=args.voice,
            speech_python=args.speech_python,
            ming_dir=args.ming_dir,
            meta=meta,
            title=args.title or args.id,
            script_from=args.script_from or "",
            page_url=args.page_url,
            manifest=manifest,
            render=not args.plan_only,
        )
    summary = run_recording(
        record, args.runs_dir, limits=Limits.load(args.limits), agent=agent, media=media
    )
    sys.stdout.write(summary.model_dump_json(indent=2) + "\n")
    return 1 if summary.status in _FAILED else 0
