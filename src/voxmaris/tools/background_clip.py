"""The teaser's moving background, made by Wan 2.2 TI2V-5B from a prompt, once per request.

The clip is named by the hash of everything that makes it (model, prompt, negative, size, length,
steps, seed, guidance), so the same request always gives the same file and a rerun reuses it.
The model runs in its own environment (workers/wan), on CUDA (a Nebius job) or Apple silicon.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from voxmaris.errors import PermanentError

MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
STEPS = 25  # enough for water and particles; half the time of 50
SEED = 42
SIZE = (1280, 704)
FRAMES = 121  # five seconds at 24 frames a second
GUIDANCE = 5.0
FPS = 24


class BackgroundClip(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    request: dict[str, Any]
    request_sha256: str
    made_now: bool
    generate_s: float | None = None


def request_for(
    prompt: str, negative: str, steps: int = STEPS, seed: int = SEED, vertical: bool = False
) -> dict[str, Any]:
    """A vertical video gets a portrait clip, not a landscape one cropped and blown up."""
    width, height = (SIZE[1], SIZE[0]) if vertical else SIZE
    return {
        "model": MODEL, "prompt": prompt, "negative": negative, "width": width,
        "height": height, "frames": FRAMES, "steps": steps, "seed": seed, "guidance": GUIDANCE,
        "fps": FPS,
    }  # fmt: skip


PLACES = "places.json"  # in the clip folder: clip name -> the place and depth it was made for


def remember_place(folder: Path, name: str, place: dict[str, Any]) -> None:
    """Note that clip `name` shows the water at `place` (lat, lon, depth_m, place)."""
    index = folder / PLACES
    known: dict[str, Any] = json.loads(index.read_text()) if index.is_file() else {}
    known[name] = {k: place[k] for k in ("place", "lat", "lon", "depth_m") if k in place}
    partial = index.with_suffix(".part")
    partial.write_text(json.dumps(known, indent=1))
    partial.replace(index)


def keep_for_place(folder: Path, name: str, clip: Path, place: dict[str, Any]) -> None:
    """An accepted clip into the clip folder, for later teasers of the same place."""
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{name}.part"
    shutil.copyfile(clip, partial)
    partial.replace(folder / f"{name}.mp4")
    remember_place(folder, name, place)


def places(folder: Path) -> dict[str, dict[str, Any]]:
    index = folder / PLACES
    found: dict[str, dict[str, Any]] = json.loads(index.read_text()) if index.is_file() else {}
    return found


def request_name(request: dict[str, Any]) -> str:
    """The name a request's clip has, everywhere: the first 16 characters of its hash."""
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]


def make_background(
    request: dict[str, Any], folder: Path, python: str, worker: str, timeout_s: float = 7200.0
) -> BackgroundClip:
    """The clip for `request`: from `folder` if it was made before, otherwise made now."""
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    name = request_name(request)
    out = folder / f"{name}.mp4"
    if out.is_file():
        return BackgroundClip(path=str(out), request=request, request_sha256=digest, made_now=False)
    folder.mkdir(parents=True, exist_ok=True)
    job = {k: v for k, v in request.items() if k != "model"}
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "requests.json"
        listing.write_text(json.dumps([{"name": name, **job}]))
        try:
            subprocess.run(  # noqa: S603  (fixed argument list, no shell)
                [python, "-I", worker, str(listing), str(folder)],
                check=True, capture_output=True, text=True, timeout=timeout_s,
            )  # fmt: skip
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            tail = getattr(exc, "stderr", "") or ""
            raise PermanentError(f"background clip failed: {tail[-800:]}") from exc
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    took = report.get("clips", {}).get(name, {}).get("generate_s")
    (folder / f"{name}.json").write_text(
        json.dumps({"request": request, "report": report}, indent=1)
    )
    if not out.is_file():
        raise PermanentError("background clip failed: the worker wrote no video")
    return BackgroundClip(
        path=str(out), request=request, request_sha256=digest, made_now=True, generate_s=took
    )
