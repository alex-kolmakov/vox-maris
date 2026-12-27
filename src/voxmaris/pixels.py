"""Faults that can be measured, so no model has to be asked. Limits were set on labelled pictures.

  blank_bars    a flat band along the top or bottom edge that ends in a sharp step
  daylight      in deep water, a bright band above a darker one: light can only come from below
                the camera there, so brightness has to fall towards the top of the picture
  static        the seabed does not move: small patches of it are followed from frame to frame.
                Clips that look frozen measured 0.1 to 0.8 pixels a second, all others above 5.
                A person, a hand and a fish entered three clips, and all three were frozen
  too_fast      the seabed rushes past. Of 19 clips a person had marked, this limit rejects 8 of
                the 9 fails and 2 of the 10 passes. It was chosen on those same clips, so expect
                it to do worse on new ones
  light_drift   the top of the picture gets much brighter or darker during the clip

Camera shake is measured too but rejects nothing: a clip that passed and two that a person
failed for shake gave the same number.
"""

from __future__ import annotations

import subprocess
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 176, 320
DEEP_M = 200.0
BAR_ROWS, BAR_FLAT, BAR_STEP, BAR_BLACK = 3, 3.0, 10.0, 15.0
DAYLIGHT = 40.0  # a dark blue fade scored 37 and passed; the faintest surface scored 46
STATIC = 3.0  # pixels a second, in a picture 176 wide
FAST = 25.0
DRIFT = 60.0
TOP = 60  # rows
BAND = 10
PATCH = 32
FLOW_FPS = 6
MIN_TEXTURE = 0.6  # a patch flatter than this has nothing to follow
MIN_PEAK = 8.0  # how far the best match must stand out
MIN_PATCHES = 6


def _bar(gray: np.ndarray[Any, Any]) -> bool:
    """A flat band at the top. Black water is flat too, so a black band is never called a bar."""
    flat, level = gray.std(axis=1), gray.mean(axis=1)
    rows = 0
    while rows < HEIGHT // 2 and flat[rows] < BAR_FLAT and abs(level[rows] - level[0]) < 4:
        rows += 1
    if rows < BAR_ROWS:
        return False
    step = abs(level[rows + 2] - level[rows - 1])
    return bool(level[0] > BAR_BLACK and step >= BAR_STEP)


def _daylight(gray: np.ndarray[Any, Any]) -> bool:
    bands = np.convolve(gray.mean(axis=1), np.ones(BAND) / BAND, "valid")
    brightest = int(bands[:TOP].argmax())
    return bool(bands[brightest] - bands[brightest : 2 * HEIGHT // 3].min() > DAYLIGHT)


def still_faults(path: Path, depth_m: float) -> list[str]:
    with Image.open(path) as image:
        small = image.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.BOX)
    gray = np.asarray(small, dtype=np.float64)
    faults = ["blank_bars"] if _bar(gray) or _bar(gray[::-1]) else []
    return faults + (["daylight"] if depth_m >= DEEP_M and _daylight(gray) else [])


def _frames(clip: Path, fps: int = 0) -> np.ndarray[Any, Any]:
    how = (f"fps={fps}," if fps else "") + f"scale={WIDTH}:{HEIGHT},format=gray"
    raw = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", how,  # noqa: S607
         "-f", "rawvideo", "-"],
        capture_output=True, check=True, timeout=120,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float64)


def _shift(
    a: np.ndarray[Any, Any], b: np.ndarray[Any, Any], *, floor: float = 1e-3, min_peak: float = 0.0
) -> tuple[float, float] | None:
    """How far the picture moved between two frames, in pixels, by phase correlation; None if no
    match stands out by `min_peak` deviations."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    cross = np.fft.rfft2((a - a.mean()) * window) * np.conj(np.fft.rfft2((b - b.mean()) * window))
    size = np.abs(cross)
    peak = np.fft.irfft2(cross / (size + floor * size.max() + 1e-9), a.shape)
    if peak.max() < min_peak * peak.std():
        return None
    y, x = np.unravel_index(int(peak.argmax()), peak.shape)

    def fine(line: np.ndarray[Any, Any], at: int) -> float:
        n = len(line)
        low, mid, high = line[at - 1], line[at], line[(at + 1) % n]
        bend = low - 2 * mid + high
        found = at + (0.5 * (low - high) / bend if bend else 0.0)
        return float(found - n if found > n / 2 else found)

    return fine(peak[:, x], int(y)), fine(peak[y], int(x))


def seabed_speed(clip: Path) -> float:
    """Pixels a second that the lower two thirds of the picture move, over patches with texture."""
    corners = [
        (y, x)
        for y in range(HEIGHT // 3, HEIGHT - PATCH + 1, PATCH // 2)
        for x in range(0, WIDTH - PATCH + 1, PATCH // 2)
    ]
    steps = []
    for a, b in pairwise(_frames(clip, FLOW_FPS)):
        moves = []
        for y, x in corners:
            here = np.s_[y : y + PATCH, x : x + PATCH]
            if a[here].std() < MIN_TEXTURE:
                continue
            move = _shift(b[here], a[here], floor=0.05, min_peak=MIN_PEAK)
            if move is not None:
                moves.append(float(np.hypot(*move)))
        moves.sort()  # the slowest quarter is mostly far away or in the haze
        steps.append(np.mean(moves[len(moves) // 4 :]) if len(moves) >= MIN_PATCHES else 0.0)
    return float(np.mean(steps)) * FLOW_FPS if steps else 0.0


def clip_checks(clip: Path) -> dict[str, Any]:
    """What was measured, and the faults that reject the clip."""
    seen = _frames(clip)
    moved = seabed_speed(clip)
    top = seen[:, :TOP].mean(axis=(1, 2))
    drift = float(top.max() - top.min())
    steps = np.array([_shift(b, a) or (0.0, 0.0) for a, b in pairwise(seen)])
    jitter = np.diff(steps, axis=0)
    faults = (["static"] if moved < STATIC else ["too_fast"] if moved > FAST else []) + (
        ["light_drift"] if drift > DRIFT else []
    )
    return {
        "faults": faults, "moved": round(moved, 1), "light_drift": round(drift, 1),
        "shake": round(float(np.sqrt((jitter**2).sum(axis=1).mean())), 2) if len(jitter) else 0.0,
    }  # fmt: skip
