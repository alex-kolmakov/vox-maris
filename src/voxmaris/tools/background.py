"""A moving background that runs under a whole video: one short generated clip, played as an
endless journey forward instead of back and forth.

The clip plays on while the picture zooms in slowly and turns a little. Near its end it dissolves
into its own beginning, zoomed out by as much as it has zoomed in since, so the zoom never jumps
back: the journey goes on forward, recursively, and the picture keeps slowly changing.

Every frame is a function of the time in the whole video, so segments rendered one by one join
without a seam.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

ZOOM_PER_LOOP = 0.18  # how much closer the picture gets over one pass of the clip
DISSOLVE_SHARE = 0.2  # the last part of each pass, where it dissolves into the next
TURN_DEG = 4.0  # a slow sway of the picture, so it never quite repeats...
TURN_PERIOD_S = 90.0  # ...too slow to read as back and forth
WATER_TOP = (16, 58, 74)  # graded "water": a faint light from above...
WATER_DEEP = (3, 12, 18)  # ...fading to near black below
SNOW = (0.78, 0.9, 0.92)  # bright specks become pale marine snow, not blue stars

Frame = NDArray[np.uint8]


class BackgroundLoop:
    def __init__(
        self, clip: Path, size: tuple[int, int], water: bool = False, still: bool = False
    ) -> None:
        """`still` keeps the picture where it is (no zoom, no turn): for footage with something
        fixed in it, such as an ROV light cone, which must not tilt or swell."""
        self.size = size
        self.zoom = 0.0 if still else ZOOM_PER_LOOP
        self.turn = 0.0 if still else TURN_DEG
        self.frames, self.fps = _read(clip, size)
        if water:
            self.frames = [grade_as_water(frame) for frame in self.frames]
        self.length_s = len(self.frames) / self.fps

    def frame_at(self, t: float) -> Frame:
        """The background at `t` seconds into the whole video.

        Each pass plays the clip from the end of its opening stretch (`DISSOLVE_SHARE`) to its
        end; over the last stretch it dissolves into the opening stretch, so where a pass ends
        the next one starts on the very frame, at the very zoom, the dissolve arrived at."""
        share = DISSOLVE_SHARE
        pass_s = self.length_s * (1.0 - share)
        v = (t % pass_s) / pass_s  # how far through this pass
        at = share + (1.0 - share) * v  # where in the clip, from 0 to 1
        within = share / (1.0 - share)  # the dissolve's share of a pass
        base = 1.0 + self.zoom * within  # the zoom a pass starts at; never below 1 anywhere
        turn = self.turn * float(np.sin(2 * np.pi * t / TURN_PERIOD_S))
        now = self._view(at, base + self.zoom * v, turn)
        if at < 1.0 - share:
            return now
        into = (at - (1.0 - share)) / share  # 0 to 1 across the dissolve
        # the opening stretch, as the next pass will show it, zoomed out by what is still to come
        upcoming = self._view(at - (1.0 - share), base + self.zoom * (v - 1.0), turn)
        weight = 0.5 - 0.5 * np.cos(np.pi * into)
        mixed = now.astype(np.float32) * (1.0 - weight) + upcoming.astype(np.float32) * weight
        out: Frame = mixed.astype(np.uint8)
        return out

    def _view(self, u: float, zoom: float, turn: float) -> Frame:
        index = min(int(u * len(self.frames)), len(self.frames) - 1)
        image = Image.fromarray(self.frames[index])
        width, height = self.size
        angle = np.radians(abs(turn))  # zoom in just enough that a turned picture fills the frame
        zoom *= float(np.cos(angle) + max(width / height, height / width) * np.sin(angle))
        big = image.resize(
            (round(width * zoom), round(height * zoom)), Image.Resampling.BILINEAR
        ).rotate(turn, resample=Image.Resampling.BILINEAR)
        left, top = (big.width - width) // 2, (big.height - height) // 2
        return np.asarray(big.crop((left, top, left + width, top + height)))


def grade_as_water(frame: Frame) -> Frame:
    """A dark clip graded to read as deep water rather than a night sky: the dark becomes a
    blue-green column lit faintly from above, the bright specks pale drifting particles."""
    height = frame.shape[0]
    light = np.linspace(1.0, 0.0, height)[:, None, None] ** 1.6
    column = np.array(WATER_DEEP, np.float32) + light * (
        np.array(WATER_TOP, np.float32) - np.array(WATER_DEEP, np.float32)
    )
    soft = np.asarray(Image.fromarray(frame).filter(ImageFilter.GaussianBlur(1.6)), np.float32)
    brightness = soft.max(axis=2, keepdims=True) / 255.0
    specks = np.clip(brightness * 1.25, 0.0, 1.0) * 255.0 * np.array(SNOW, np.float32)
    out: Frame = np.clip(column + specks * 0.85, 0, 255).astype(np.uint8)
    return out


def _read(clip: Path, size: tuple[int, int]) -> tuple[list[Frame], float]:
    """Every frame of the clip, cropped and scaled to `size`, and its frame rate."""
    width, height = size
    probe = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",  # noqa: S607
         "stream=r_frame_rate", "-of", "csv=p=0", str(clip)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    top, _, bottom = probe.stdout.strip().partition("/")
    fps = float(top) / float(bottom or 1)
    raw = subprocess.run(  # noqa: S603
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf",  # noqa: S607
         f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    return list(frames), fps


def encode(frames: Iterable[Frame], size: tuple[int, int], fps: int, out: Path) -> None:
    """Frames (RGB arrays of `size`) straight into a silent mp4, with no image files between."""
    width, height = size
    encoder = subprocess.Popen(  # noqa: S603
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",  # noqa: S607
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset",
         "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert encoder.stdin is not None  # noqa: S101
    for frame in frames:
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {out.name}")


def write(
    loop: BackgroundLoop, start_s: float, seconds: float, fps: int, out: Path,
    draw: Callable[[Image.Image, float], None] | None = None,
) -> None:  # fmt: skip
    """`seconds` of the background from `start_s` into the whole video, as a silent mp4; `draw`,
    if given, is called as draw(image, t) on each frame to add what goes on top."""

    def frames() -> Iterator[Frame]:
        for index in range(max(1, round(seconds * fps))):
            local = index / fps
            frame = loop.frame_at(start_s + local)
            if draw is not None:
                image = Image.fromarray(frame)
                draw(image, local)
                frame = np.asarray(image)
            yield frame

    encode(frames(), loop.size, fps, out)
