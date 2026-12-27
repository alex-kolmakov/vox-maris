"""Background clips for many recordings in one Nebius GPU job, with its metrics.

  plan      one Wan request per recording, from its place and depth (the same prompts as the
            teaser pipeline), each with its own seed so two recordings of the same depth still
            get different clips; named by the hash of the request, as the local cache names them
  check     `nebius ai job create --dry-run`: validated by Nebius, nothing started or billed
  submit    one job on one GPU, the course's worker image, workers/wan/batch.py injected: it loads
            Wan once and makes every clip, writing them and a timing report to the bucket
  watch     the job's state until it ends, with the time of each change
  fetch     the clips and the report from the bucket into the local cache, each written to a
            temporary name and moved into place only when complete
  report    metrics.json, a page and a summary for the homework note

Every step writes what it did into the run folder and is skipped when already done, so the
command can be run again after any stop. The bucket's access key is read from a file and never
printed or written anywhere.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voxmaris.agent.background_prompt import negative_biome, rov_prompt, style_for, write_biome
from voxmaris.agent.writer import Writing
from voxmaris.contracts import Record
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.store import RunStore
from voxmaris.teaser_run import Model, background_backdrop, motion
from voxmaris.tools.background_clip import MODEL, remember_place, request_for, request_name
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

SUCCESS = {"COMPLETED", "SUCCEEDED"}
STOPPED_BY_HAND = {"CANCELLED", "CANCELED", "STOPPED"}
MAX_JOBS = 3  # a Spot machine can be taken away; the workers skip what is already made
MAX_MISSED = 10  # unanswered questions in a row about a job's state
ENDED = {"COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED", "CANCELED", "ERROR", "STOPPED"}
POLL_S = 60.0


@dataclass(frozen=True)
class NebiusSettings:
    profile: str
    bucket_id: str  # the bucket's id, for mounting it into the job
    bucket_name: str  # its name, for reading it back over S3
    endpoint: str
    key_file: Path  # "ACCESS_KEY_ID:SECRET" for the bucket; read, never printed
    subnet: str
    platform: str = "gpu-h100-sxm"
    preset: str = "1gpu-16vcpu-200gb"
    image: str = "docker.io/mnrozhkov/santa-worker:v0.1.0"
    timeout: str = "4h"
    usd_per_hour: float = 4.50  # the course's regular H100 price; give the spot price if known
    before_submit: Callable[[float], Any] | None = None  # given the longest minutes; may refuse


def seed_for(recording_id: str) -> int:
    """A seed of the recording's own: the same every time, different from the others."""
    return int(hashlib.sha256(recording_id.encode()).hexdigest()[:8], 16) % 1_000_000


def plan(
    recordings: list[dict[str, Any]], vertical: bool, steps: int, writing: Writing | None
) -> list[dict[str, Any]]:
    """One request per recording: its prompt, its seed, and the name the clip will have. With a
    model, each clip shows its own biome, written unlike every one before it in the batch;
    without one, each gets the depth's prompt and its own seed."""
    rows = []
    used: list[str] = []
    for rec in recordings:
        backdrop = background_backdrop(rec, None, vertical)  # the fallback; the biome replaces it
        prompt, negative, source, notes = (
            backdrop.prompt, backdrop.negative, backdrop.source, backdrop.notes,
        )  # fmt: skip
        if writing is not None:
            try:
                written = write_biome(rec, used, writing)
                used.append(written.biome)
                style = style_for(rec)
                prompt = rov_prompt(style, vertical, biome=written.biome)
                negative, source = negative_biome(written.coral), "agent biome"
                notes = {"style": style, **written.model_dump()}
            except (AgentStoppedError, BudgetRefusedError):
                pass  # the depth's prompt, with its own seed
        request = request_for(prompt, negative, steps, seed=seed_for(rec["id"]), vertical=vertical)
        rows.append({
            "recording": rec["id"], "place": rec.get("place", ""), "depth_m": rec.get("depth_m"),
            "lat": rec.get("lat"), "lon": rec.get("lon"),
            "source": source, "notes": notes, "name": request_name(request), "request": request,
        })  # fmt: skip
    if len({r["request"]["prompt"] for r in rows}) < len(rows) and writing is not None:
        raise RuntimeError("two clips have the same prompt; run the plan again")
    return rows


SHARED = {"speech": ("narrate.py",)}  # files in workers/ that a worker imports


def _job_args(
    run_id: str, folder: Path, repo: Path, settings: NebiusSettings, worker: str = "wan"
) -> list[str]:
    """The job that runs workers/<worker>/batch.py on this run's requests."""
    shared = [
        arg
        for name in SHARED.get(worker, ())
        for arg in ("--inject-file", f"{repo / 'workers' / name}:/app/vox/{name}")
    ]
    return [
        "nebius", "ai", "job", "create", "--profile", settings.profile,
        "--name", f"voxmaris-{run_id}"[:60], "--image", settings.image,
        "--container-command", "bash", "--args", "/app/vox/nebius_job.sh",
        "--inject-file", f"{repo / 'workers' / worker / 'nebius_job.sh'}:/app/vox/nebius_job.sh",
        "--inject-file", f"{repo / 'workers' / worker / 'batch.py'}:/app/vox/batch.py",
        "--inject-file", f"{folder / 'requests.json'}:/app/vox/requests.json", *shared,
        "--env", f"RUN_PREFIX=runs/{run_id}",
        "--volume", f"{settings.bucket_id}:/data:rw",
        "--platform", settings.platform, "--preset", settings.preset,
        "--preemptible", "--follows-spot-price", "--timeout", settings.timeout,
        "--subnet-id", settings.subnet,
    ]  # fmt: skip


def _nebius(args: list[str], timeout_s: float = 300.0) -> str:
    done = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        args, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])} failed: {done.stderr.strip()[-800:]}")
    return done.stdout


def _find(data: Any, keys: tuple[str, ...]) -> Any:
    """The first value under any of `keys`, anywhere in a nested JSON object."""
    if isinstance(data, dict):
        for key in keys:
            if key in data and not isinstance(data[key], dict | list):
                return data[key]
        for value in data.values():
            found = _find(value, keys)
            if found is not None:
                return found
    if isinstance(data, list):
        for value in data:
            found = _find(value, keys)
            if found is not None:
                return found
    return None


def _job_id(data: Any) -> str:
    """The job's own id ("aijob-..."): the reply also carries an operation id ("opvmapp-...")."""
    found = re.search(r'"(aijob-[a-z0-9]+)"', json.dumps(data))
    if not found:
        raise RuntimeError("Nebius did not return a job id; check `nebius ai job list`")
    return found.group(1)


def check(
    run_id: str, folder: Path, repo: Path, settings: NebiusSettings, worker: str = "wan"
) -> str:
    """Nebius validates the job and starts nothing."""
    out = _nebius([*_job_args(run_id, folder, repo, settings, worker), "--dry-run"])
    (folder / "dry_run.txt").write_text(out)
    return out


def _minutes(timeout: str) -> float:
    return float(timeout[:-1]) * {"m": 1, "h": 60}[timeout[-1]]


def submit(
    run_id: str, folder: Path, repo: Path, settings: NebiusSettings, worker: str = "wan"
) -> str:
    """Start the job (billed) once; its id is kept, so a rerun does not start another."""
    job_file = folder / "job.json"
    if job_file.is_file():
        return str(json.loads(job_file.read_text())["id"])
    if settings.before_submit:
        settings.before_submit(_minutes(settings.timeout))
    out = _nebius(
        [*_job_args(run_id, folder, repo, settings, worker), "--async", "--format", "json"]
    )
    job_id = _job_id(json.loads(out))
    job_file.write_text(json.dumps({"id": job_id, "submitted_at": time.time()}, indent=1))
    return job_id


def state_of(data: dict[str, Any]) -> str:
    return str(_find(data, ("state", "phase")) or "UNKNOWN").upper()


def job_state(job_id: str, settings: NebiusSettings) -> tuple[str, dict[str, Any]]:
    """The job's state in capitals, and all Nebius says about it."""
    ask = ["nebius", "ai", "job", "get", job_id, "--profile", settings.profile, "--format", "json"]
    data = dict(json.loads(_nebius(ask)))
    return state_of(data), data


def watch(
    job_id: str, folder: Path, settings: NebiusSettings, poll_s: float = POLL_S
) -> dict[str, Any]:
    """Follow the job until it ends, keeping each change of state with its time."""
    log = folder / "states.jsonl"
    last = None
    missed = 0
    while True:
        try:
            state, data = job_state(job_id, settings)
            missed = 0
        except (RuntimeError, subprocess.TimeoutExpired):  # a lost connection, not a lost job
            missed += 1
            if missed > MAX_MISSED:
                raise
            time.sleep(poll_s)
            continue
        if state != last:
            with log.open("a") as handle:
                handle.write(json.dumps({"at": time.time(), "state": state}) + "\n")
            last = state
        if state in ENDED:
            (folder / "job_final.json").write_text(json.dumps(data, indent=1))
            return data
        time.sleep(poll_s)


def _bucket(settings: NebiusSettings) -> Any:
    import boto3  # noqa: PLC0415  (only this step talks to the bucket)
    from botocore.config import Config  # noqa: PLC0415

    key_id, _, secret = settings.key_file.read_text().strip().partition(":")
    return boto3.client(
        "s3", endpoint_url=settings.endpoint, aws_access_key_id=key_id,
        aws_secret_access_key=secret, region_name="eu-north1",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )  # fmt: skip


def _finish(
    run_id: str, folder: Path, repo: Path, settings: NebiusSettings, watch_s: float, worker: str
) -> None:
    """Follow the run's job until one succeeds. A job that failed or lost its machine is filed
    under attempts/ and sent again, at most MAX_JOBS in all: finished files in the bucket are
    skipped. One stopped by hand is sent again only when the command is."""
    attempts = folder / "attempts"
    while True:
        job_id = submit(run_id, folder, repo, settings, worker)
        final = folder / "job_final.json"
        data = (
            json.loads(final.read_text())
            if final.is_file()
            else watch(job_id, folder, settings, watch_s)
        )
        state = str(_find(data, ("state", "phase")) or "").upper()
        if state in SUCCESS:
            return
        filed = attempts / job_id
        filed.mkdir(parents=True, exist_ok=True)
        for name in ("job_final.json", "states.jsonl", "job.json"):
            if (folder / name).is_file():
                (folder / name).replace(filed / name)
        if state in STOPPED_BY_HAND or len(list(attempts.iterdir())) >= MAX_JOBS:
            raise RuntimeError(f"job {job_id} ended {state}; see {filed} and `nebius ai job logs`")


def batch(
    run_id: str, requests: list[dict[str, Any]], folder: Path, repo: Path,
    settings: NebiusSettings, watch_s: float, go: bool, *, worker: str, suffix: str,
) -> bool:  # fmt: skip
    """One job making a file per request, and those files in `folder`. False if only checked."""
    folder.mkdir(parents=True, exist_ok=True)
    asked = folder / "requests.json"
    if not asked.is_file():  # what the files were made from is never rewritten
        asked.write_text(json.dumps(requests, indent=1))
    wanted = [r["name"] for r in requests]
    if all((folder / f"{name}{suffix}").is_file() for name in wanted):
        return True
    if not (folder / "job.json").is_file():
        check(run_id, folder, repo, settings, worker)
    if not go:
        return False
    _finish(run_id, folder, repo, settings, watch_s, worker)
    fetch_files(run_id, [*(f"{n}{suffix}" for n in wanted), "report.json"], folder, settings)
    return True


def fetch_files(run_id: str, names: list[str], folder: Path, settings: NebiusSettings) -> None:
    """A run's files from the bucket; only a complete file ever has its final name."""
    s3 = _bucket(settings)
    for name in names:
        partial = folder / f"{name}.part"
        s3.download_file(settings.bucket_name, f"runs/{run_id}/{name}", str(partial))
        partial.replace(folder / name)


def upload(path: Path, key: str, settings: NebiusSettings) -> str:
    """Put a finished file in the bucket; returns its address there."""
    _bucket(settings).upload_file(str(path), settings.bucket_name, key)
    return f"s3://{settings.bucket_name}/{key}"


def fetch(run_id: str, rows: list[dict[str, Any]], folder: Path, cache: Path,
          settings: NebiusSettings) -> dict[str, Any]:  # fmt: skip
    """The job's report and every clip, into the run folder and the local cache."""
    s3 = _bucket(settings)
    prefix = f"runs/{run_id}"
    report_path = folder / "report.json"
    s3.download_file(settings.bucket_name, f"{prefix}/report.json", str(report_path))
    report: dict[str, Any] = json.loads(report_path.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    for row in rows:
        target = cache / f"{row['name']}.mp4"
        if not target.is_file():
            partial = target.with_suffix(".part")
            s3.download_file(settings.bucket_name, f"{prefix}/{row['name']}.mp4", str(partial))
            partial.replace(target)  # only a complete clip ever has the final name
            (cache / f"{row['name']}.json").write_text(
                json.dumps(
                    {
                        "request": {**row["request"], "model": MODEL},
                        "report": report,
                        "nebius_run": run_id,
                    },
                    indent=1,
                )
            )
        shutil.copyfile(target, folder / f"{row['recording']}.mp4")
        if row.get("lat") is not None:  # the app's teaser job finds a recording's clip by place
            remember_place(cache, row["name"], row)
    return report


def metrics(rows: list[dict[str, Any]], report: dict[str, Any], folder: Path,
            settings: NebiusSettings) -> dict[str, Any]:  # fmt: skip
    """What the run took and what it cost, per clip and in all."""
    states = [json.loads(line) for line in (folder / "states.jsonl").read_text().splitlines()]
    times = {s["state"]: s["at"] for s in states}
    running = next((times[s] for s in ("RUNNING", "STARTING") if s in times), None)
    ended = states[-1]["at"]
    submitted = json.loads((folder / "job.json").read_text())["submitted_at"]
    clips = report.get("clips", {})
    per_clip = [
        {**{k: row[k] for k in ("recording", "place", "depth_m", "source", "name")},
         "seed": row["request"]["seed"], **clips.get(row["name"], {}),
         "motion": round(motion(folder / f"{row['recording']}.mp4"), 4)}
        for row in rows
    ]  # fmt: skip
    generate = sum(c.get("generate_s", 0.0) for c in per_clip)
    billed_s = (ended - running) if running else None  # watched to the minute, not billing data
    rate = settings.usd_per_hour / 3600
    out = {
        "gpu": report.get("gpu"), "device": report.get("device"), "model": report.get("model"),
        "load_s": report.get("load_s"), "total_in_job_s": report.get("total_s"),
        "generate_s": round(generate, 1), "clips": len(per_clip),
        "per_clip_s": round(generate / max(len(per_clip), 1), 1),
        "queued_s": round(running - submitted, 0) if running else None,
        "running_s": round(billed_s, 0) if billed_s else None,
        "wall_s": round(ended - submitted, 0), "states": states,
        "usd_per_hour": settings.usd_per_hour,
        "usd_generation": round(generate * rate, 3),
        "usd_per_clip_generation": round(generate * rate / max(len(per_clip), 1), 4),
        "usd_running_estimate": round(billed_s * rate, 3) if billed_s else None,
        "per_clip": per_clip,
    }  # fmt: skip
    (folder / "metrics.json").write_text(json.dumps(out, indent=1))
    return out


def page(m: dict[str, Any], run_id: str) -> str:
    e = html.escape
    rows = "".join(
        f'<article><video src="{e(c["recording"])}.mp4" autoplay loop muted playsinline></video>'
        f"<div><h2>{e(str(c['place']))}</h2><p class=meta>{c['depth_m']} m · seed {c['seed']} · "
        f"{c.get('generate_s', '?')} s on the GPU · motion {c['motion']} · prompt: {e(c['source'])}"
        f"</p></div></article>"
        for c in m["per_clip"]
    )
    summary = (
        f"{m['clips']} clips on {e(str(m['gpu']))} · model load {m['load_s']} s · generation "
        f"{m['generate_s']} s ({m['per_clip_s']} s per clip) · in queue {m['queued_s']} s · "
        f"running {m['running_s']} s · ≈ ${m['usd_generation']} of generation at "
        f"${m['usd_per_hour']}/h"
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark light">
<title>Nebius run</title><style>
:root{{--bg:#06101a;--panel:#0e1c2a;--ink:#e6eff6;--ink2:#93abbf;--line:#21394f}}
@media (prefers-color-scheme:light){{:root{{--bg:#edf3f4;--panel:#fff;--ink:#0b2132;--ink2:#46606f;--line:#c4d3d9}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px 16px 64px}} h1{{font:600 26px Georgia,serif}}
h2{{font:600 18px Georgia,serif;margin:0}} .meta{{font:12px ui-monospace,monospace;color:var(--ink2)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}}
article{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px}}
video{{width:100%;border-radius:6px;background:#000;display:block;margin-bottom:8px}}
</style></head><body><main><h1>Nebius run {e(run_id)}</h1><p class=meta>{summary}</p>
<div class=grid>{rows}</div></main></body></html>
"""  # noqa: E501


def summary_markdown(m: dict[str, Any], run_id: str, job_id: str) -> str:
    """The run for the homework note: one table and the totals."""
    lines = [
        f"### Nebius run `{run_id}` (job `{job_id}`)", "",
        f"- **GPU:** {m['gpu']} · **model:** {m['model']} · **model load:** {m['load_s']} s",
        f"- **Clips:** {m['clips']} in one job · **generation:** {m['generate_s']} s "
        f"({m['per_clip_s']} s per clip) · **in job:** {m['total_in_job_s']} s",
        f"- **Queued:** {m['queued_s']} s · **running (watched):** {m['running_s']} s · "
        f"**wall clock:** {m['wall_s']} s",
        f"- **Cost estimate at ${m['usd_per_hour']}/h:** generation ${m['usd_generation']} "
        f"(${m['usd_per_clip_generation']} per clip); running time "
        f"${m['usd_running_estimate']}. **TODO(you): the billed amount from the console.**",
        "",
        "| Recording | Depth | Seed | Generate | Motion | Prompt |",
        "|---|---|---|---|---|---|",
        *[f"| {c['place']} | {c['depth_m']} m | {c['seed']} | {c.get('generate_s', '?')} s | "
          f"{c['motion']} | {c['source']} |" for c in m["per_clip"]],
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def run(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, repo: Path, cache: Path,
    settings: NebiusSettings, *, vertical: bool, steps: int, model: Model | None,
    limits: Limits, go: bool, watch_s: float = POLL_S,
) -> dict[str, Any]:  # fmt: skip
    """Plan and check always; submit, watch, fetch and report only with `go`."""
    store = RunStore(runs_root, run_id)
    store.save_record(Record(id=run_id, source_path=str(runs_root)))
    folder = store.root
    planned = folder / "plan.json"
    if planned.is_file():
        rows = json.loads(planned.read_text())
    else:
        tracer = Tracer(store.events_path, run_id=run_id, record_id=run_id)
        writing = (
            Writing(model.make, model.profile, store, tracer, _new_budget(limits, store), limits)
            if model
            else None
        )
        rows = plan(recordings, vertical, steps, writing)
        planned.write_text(json.dumps(rows, indent=1))
    jobs = [{"name": r["name"], **{k: v for k, v in r["request"].items() if k != "model"}}
            for r in rows]  # fmt: skip
    (folder / "requests.json").write_text(json.dumps(jobs, indent=1))
    check(run_id, folder, repo, settings)
    if not go:
        return {"planned": len(rows), "checked": True, "folder": str(folder)}
    job_id = submit(run_id, folder, repo, settings)
    final = folder / "job_final.json"
    data = (
        json.loads(final.read_text())
        if final.is_file()
        else watch(job_id, folder, settings, watch_s)
    )
    state = str(_find(data, ("state", "phase")) or "").upper()
    if state not in {"COMPLETED", "SUCCEEDED"}:
        raise RuntimeError(f"job {job_id} ended {state}; see {final} and `nebius ai job logs`")
    report = fetch(run_id, rows, folder, cache, settings)
    m = metrics(rows, report, folder, settings)
    (folder / "index.html").write_text(page(m, run_id))
    (folder / "summary.md").write_text(summary_markdown(m, run_id, job_id))
    return m
