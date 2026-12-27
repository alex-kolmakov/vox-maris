"""Faults that can be measured, so no model has to be asked. Limits were set on labelled pictures.

  blank_bars    a flat band along the top or bottom edge that ends in a sharp step
  daylight      in deep water, a bright band above a darker one: light can only come from below
                the camera there, so brightness has to fall towards the top of the picture
  static        the camera has hardly moved. The three clips with an intruder (a hand, a man, a
                fish) were exactly the three that measured below this limit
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
STATIC = 10.0
DRIFT = 60.0
TOP = 60  # rows
BAND = 10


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


def _frames(clip: Path) -> np.ndarray[Any, Any]:
    raw = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"scale={WIDTH}:{HEIGHT},format=gray",  # noqa: S607
         "-f", "rawvideo", "-"],
        capture_output=True, check=True, timeout=120,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float64)


def _shift(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> tuple[float, float]:
    """How far the picture moved between two frames, in pixels, by phase correlation."""
    window = np.outer(np.hanning(HEIGHT), np.hanning(WIDTH))
    cross = np.fft.rfft2((a - a.mean()) * window) * np.conj(np.fft.rfft2((b - b.mean()) * window))
    size = np.abs(cross)
    peak = np.fft.irfft2(cross / (size + 1e-3 * size.max() + 1e-9), (HEIGHT, WIDTH))
    y, x = np.unravel_index(int(peak.argmax()), peak.shape)

    def fine(line: np.ndarray[Any, Any], at: int) -> float:
        n = len(line)
        low, mid, high = line[at - 1], line[at], line[(at + 1) % n]
        bend = low - 2 * mid + high
        found = at + (0.5 * (low - high) / bend if bend else 0.0)
        return float(found - n if found > n / 2 else found)

    return fine(peak[:, x], int(y)), fine(peak[y], int(x))


def clip_checks(clip: Path) -> dict[str, Any]:
    """What was measured, and the faults that reject the clip."""
    seen = _frames(clip)
    moved = float(np.abs(seen[len(seen) // 2] - seen[0]).mean())
    top = seen[:, :TOP].mean(axis=(1, 2))
    drift = float(top.max() - top.min())
    steps = np.array([_shift(b, a) for a, b in pairwise(seen)])
    jitter = np.diff(steps, axis=0)
    faults = (["static"] if moved < STATIC else []) + (["light_drift"] if drift > DRIFT else [])
    return {
        "faults": faults, "moved": round(moved, 1), "light_drift": round(drift, 1),
        "shake": round(float(np.sqrt((jitter**2).sum(axis=1).mean())), 2) if len(jitter) else 0.0,
    }  # fmt: skip
