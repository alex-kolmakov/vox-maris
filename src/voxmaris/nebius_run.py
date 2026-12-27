"""One Nebius GPU job: checked, submitted, followed, and its files moved to and from the bucket.

  check     `nebius ai job create --dry-run`: validated by Nebius, nothing started or billed
  submit    one job on one GPU, the course's worker image, workers/<worker>/batch.py injected
  watch     the job's state until it ends, with the time of each change
  fetch     files from the bucket, each moved into place only when complete

A job is submitted once: its id is kept in the run folder. The bucket's access key is read from a
file and never printed or written anywhere.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUCCESS = {"COMPLETED", "SUCCEEDED"}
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
    before_submit: Callable[[float], Any] | None = None  # given the longest minutes; may refuse


def seed_for(recording_id: str) -> int:
    """A seed of the recording's own: the same every time, different from the others."""
    return int(hashlib.sha256(recording_id.encode()).hexdigest()[:8], 16) % 1_000_000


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
