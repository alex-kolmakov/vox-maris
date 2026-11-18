"""The AI dive: ten seconds of footage that goes from space to the place, under the surface,
and down in the dark, made by a hosted video model for the opening of a teaser.

Opt-in (--dive). A failure here never fails a video: the workflow falls back to the deterministic
map zoom in prelude.py. The API key comes from the environment (VOXMARIS_VIDEO_KEY, or the file
named by VOXMARIS_VIDEO_KEY_FILE) and never appears in a tool input, so it cannot reach the ledger
or a trace. The footage is stored without its audio: the video's sound is the recording's own.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict

from voxmaris.contracts import Resource
from voxmaris.errors import PermanentError, TransientError
from voxmaris.runner import Tool, ToolContext, ToolResult

DIVE_DIR = "dive"
FOOTAGE = f"{DIVE_DIR}/dive.mp4"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
KEY_ENV = "VOXMARIS_VIDEO_KEY"
KEY_FILE_ENV = "VOXMARIS_VIDEO_KEY_FILE"
SHALLOW_M = 60.0  # at this depth and above, daylight still reaches the recorder
BREACH_WINDOW = (0.25, 0.75)  # where in the clip the surface crossing can be
_SCAN = (160, 90, 24)  # width, height and frames per second of the breach scan
_SMOOTH_S = 0.3
FLAT_CHANGE = 0.5  # mean grey-level change below which the footage is a still
STILL_BREACH_SHARE = 0.4


def _light_at_depth(depth_m: float | None) -> str:
    if depth_m is None:
        return "the water turns deep blue, then darker"
    if depth_m <= SHALLOW_M:
        return "the water stays bright turquoise and sunlit, the surface shimmering overhead"
    return (
        "as we sink the bright surface shrinks to a small circle overhead while the water turns "
        "deep blue, then darker, then almost black"
    )


def dive_prompt(meta: dict[str, Any]) -> str:
    """One continuous shot built from the recording's place and depth. Nothing here is invented
    beyond the metadata: the light follows the depth, the geography follows the coordinates."""
    place = str(meta.get("place") or "").strip()
    where = f" near {place}" if place else ""
    depth = float(meta["depth_m"]) if "depth_m" in meta else None
    coords = (
        f" at latitude {float(meta['lat']):.2f}, longitude {float(meta['lon']):.2f}"
        if "lat" in meta and "lon" in meta
        else ""
    )
    return (
        "One continuous cinematic shot, photoreal, smooth steady camera. We start in space "
        f"looking at Earth, the continent{coords} clearly visible under thin clouds. The camera "
        f"descends and pushes in toward the coast{where}, the coastline growing larger until we "
        "are skimming just above the sea. A long ocean swell rolls under us, the foamy bubbly "
        "surface rushes past, and the camera dips through the surface in a rush of bubbles. "
        "Underwater we turn to look straight up at the sun and shafts of light glittering "
        f"through the surface. {_light_at_depth(depth).capitalize()}. "
        "No text, no people, no boats."
    )


class DiveInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str
    model: str
    resolution: str
    seconds: int
    usd_per_second: float
    watermark: str
    tag: str


class DiveOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: str  # inside the run's artifacts
    seconds: float
    breach_s: float  # when the camera goes under the surface
    model: str
    prompt_sha256: str
    watermark: str
    tag: str  # what the on-screen disclosure says


class VideoBackend(Protocol):
    """Anything that turns a prompt into an mp4. Swap the hosted model for a GPU job here."""

    def generate(self, inp: DiveInput) -> bytes: ...


@dataclass(frozen=True)
class FileBackend:
    """Reuse footage that already exists (for example a clip you approved), with no model call."""

    path: str

    def generate(self, inp: DiveInput) -> bytes:
        try:
            return Path(self.path).read_bytes()
        except OSError as exc:
            raise PermanentError(f"cannot read the dive footage {self.path}: {exc}") from exc


@dataclass(frozen=True)
class StillBackend:
    """No model: one image with the prompt written on it, held as a silent clip. Costs nothing, so
    the whole pipeline (retime, overlays, narration) can be run and reviewed without credits."""

    def generate(self, inp: DiveInput) -> bytes:
        from voxmaris.tools import overlays  # noqa: PLC0415  (only this backend draws)

        with tempfile.TemporaryDirectory() as scratch:
            image = Path(scratch) / "still.png"
            overlays.prompt_still(inp.prompt).save(image)
            clip = Path(scratch) / "still.mp4"
            subprocess.run(  # noqa: S603
                [_tool("ffmpeg"), "-y", "-loglevel", "error", "-loop", "1", "-framerate", "24",
                 "-i", str(image), "-t", str(inp.seconds), "-an", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", str(clip)],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
            return clip.read_bytes()


def _key() -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    file = os.environ.get(KEY_FILE_ENV, "")
    if not key and file and Path(file).is_file():
        key = Path(file).read_text().strip()
    if not key:
        raise PermanentError(f"no video key: set {KEY_ENV} or {KEY_FILE_ENV}")
    return key


def _find_video(node: Any) -> str | None:
    """The base64 video inside a response, wherever the provider nests it."""
    if isinstance(node, dict):
        if node.get("type") == "video" and isinstance(node.get("data"), str):
            return str(node["data"])
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            found = _find_video(item)
            if found:
                return found
    return None


@dataclass(frozen=True)
class OmniBackend:
    """Gemini Omni through the Interactions API: one blocking request returns the clip."""

    timeout_s: float = 600.0

    def generate(self, inp: DiveInput) -> bytes:
        body = {
            "model": inp.model,
            "input": inp.prompt,
            "response_format": {
                "type": "video",
                "aspect_ratio": "16:9",
                "resolution": inp.resolution,
                "duration": f"{inp.seconds}s",
            },
        }
        request = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body).encode(),
            headers={"x-goog-api-key": _key(), "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise _http_error(exc.code, exc.read().decode("utf-8", "replace")) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientError(f"video request failed: {exc}") from exc
        data = _find_video(payload)
        if data is None:
            raise PermanentError("the video model returned no video (blocked or empty)")
        return base64.b64decode(data)


BACKENDS: dict[str, Callable[[float], VideoBackend]] = {
    "gemini": lambda timeout_s: OmniBackend(timeout_s=timeout_s),
    "still": lambda timeout_s: StillBackend(),
    # "wan": a Wan 2.2 job on Nebius Serverless AI goes here (capstone); nothing else changes.
}


def backend_for(provider: str, timeout_s: float = 600.0) -> VideoBackend:
    """The backend models.yaml names. Swapping the video model is a config change plus one entry."""
    if provider not in BACKENDS:
        raise PermanentError(f"unknown video provider {provider!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[provider](timeout_s)


def _http_error(code: int, text: str) -> Exception:
    detail = text[:200].replace("\n", " ")
    no_quota = "Free Tier" in text or "limit: 0" in text
    if code == 429 and not no_quota:
        return TransientError(f"video model rate limited: {detail}")
    if code >= 500:
        return TransientError(f"video model error {code}: {detail}")
    return PermanentError(f"video model refused the request ({code}): {detail}")


def find_breach(path: Path, ffmpeg: str = "ffmpeg") -> float:
    """When the camera crosses the surface: the biggest frame-to-frame change in the middle of
    the clip, where the foam and bubbles burst. The jump from the globe to the coast is earlier."""
    width, height, fps = _SCAN
    raw = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        [
            ffmpeg, "-loglevel", "error", "-i", str(path),
            "-vf", f"fps={fps},scale={width}:{height}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width).astype(float)
    if len(frames) < 4:
        raise PermanentError("the footage is too short to find the surface crossing")
    change = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    if change.max() < FLAT_CHANGE:  # a still: nothing happens, so cross at a fixed share
        return float(len(frames) / fps * STILL_BREACH_SHARE)
    window = max(1, round(_SMOOTH_S * fps))
    smooth = np.convolve(change, np.ones(window) / window, mode="same")
    low, high = (int(len(smooth) * share) for share in BREACH_WINDOW)
    return float((low + int(np.argmax(smooth[low:high])) + 1) / fps)


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise PermanentError(f"{name} is not installed")
    return found


def _seconds(path: Path) -> float:
    out = subprocess.run(  # noqa: S603
        [_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return float(out)


class Dive(Tool[DiveInput, DiveOutput]):
    name = "dive"
    version = "1"
    input_model = DiveInput
    output_model = DiveOutput
    timeout_s = 900.0
    cost_resource = Resource.GPU_USD

    def __init__(self, backend: VideoBackend | None = None) -> None:
        self.backend: VideoBackend = backend or OmniBackend()

    def estimate_usd(self, inp: DiveInput) -> float:
        return 0.0 if isinstance(self.backend, FileBackend) else inp.seconds * inp.usd_per_second

    def run(self, inp: DiveInput, ctx: ToolContext) -> ToolResult[DiveOutput]:
        if shutil.which("ffmpeg") is None:
            raise PermanentError("ffmpeg is not installed")
        out = ctx.artifacts_dir / DIVE_DIR
        out.mkdir(exist_ok=True)
        raw, silent = out / "generated.mp4", ctx.artifacts_dir / FOOTAGE
        raw.write_bytes(self.backend.generate(inp))
        try:
            subprocess.run(  # noqa: S603
                [_tool("ffmpeg"), "-y", "-loglevel", "error", "-i", str(raw), "-an",
                 "-c:v", "copy", str(silent)],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
            seconds, breach = _seconds(silent), find_breach(silent)
        except subprocess.CalledProcessError as exc:
            raise PermanentError(f"the footage could not be read: {exc.stderr[-200:]}") from exc
        finally:
            raw.unlink(missing_ok=True)  # the provider's file has the audio; ours does not
        return ToolResult(
            DiveOutput(
                reference=FOOTAGE,
                seconds=seconds,
                breach_s=breach,
                model=inp.model,
                prompt_sha256=hashlib.sha256(inp.prompt.encode()).hexdigest(),
                watermark=inp.watermark,
                tag=inp.tag,
            ),
            cost_usd=self.estimate_usd(inp),
            gpu_seconds=0.0,
        )
