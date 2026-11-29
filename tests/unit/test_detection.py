"""The detector on sounds planted at known times, at sample rates it was never tuned on."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from voxmaris import detection
from voxmaris.report import rank_sounds, selection_table

FLOORS = detection.NoiseFloors(LF=13.0, MAIN=12.0, percussive=(14.0,) * detection.BAND_COUNT)


def background(seconds: float, rate: int, seed: int = 3) -> detection.Audio:
    return np.random.default_rng(seed).normal(0, 0.01, int(seconds * rate))


def tone(rate: int, seconds: float, hz: float, level: float = 0.3) -> detection.Audio:
    t = np.arange(int(seconds * rate)) / rate
    return level * np.sin(2 * np.pi * hz * t) * np.hanning(len(t)) ** 0.25


def plant(x: detection.Audio, sound: detection.Audio, rate: int, at: float) -> None:
    start = int(at * rate)
    x[start : start + len(sound)] += sound


@pytest.mark.parametrize("rate", [4000, 16000, 22050, 48000, 96000])
def test_finds_a_planted_tone_at_any_rate(rate: int) -> None:
    x = background(60, rate)
    hz = min(1000.0, 0.3 * rate)
    plant(x, tone(rate, 2.0, hz), rate, 30.0)
    sounds, _, funnel, _ = detection.analyse_chunk(x, rate, FLOORS)
    clear = [s for s in sounds if s["clear"]]
    assert len(clear) == 1
    assert clear[0]["t0"] == pytest.approx(30.0, abs=0.3)
    assert clear[0]["f_lo"] <= hz <= clear[0]["f_hi"]
    assert funnel["clear"] == 1


def test_noise_alone_gives_no_clear_sounds() -> None:
    rate = 16000
    floors = detection.noise_floor(rate, 60.0)
    sounds, percussive, _, _ = detection.analyse_chunk(background(60, rate), rate, floors)
    assert not [s for s in sounds if s["clear"]]
    assert len(percussive) <= 2


def row(peak: float, *, clear: bool = True, lo: float = 100.0, hi: float = 200.0) -> dict[str, Any]:
    return {"clear": clear, "peak_db": peak, "t0": 1.0, "t1": 2.0, "f_lo": lo, "f_hi": hi}


def burst(score: float) -> dict[str, Any]:
    return {**row(30.0), "score": score}


def test_max_sounds_is_enforced() -> None:
    chunks = [{"sounds": [row(p) for p in range(5)], "percussive": [burst(p) for p in range(5)]}]
    clear, percussive, truncated = rank_sounds(chunks, 7)
    assert len(clear) + len(percussive) == 7
    assert truncated == 3


def test_selection_table_never_writes_invalid_frequencies() -> None:
    text = selection_table([row(30, lo=-5.0, hi=99000.0), row(20, lo=9000.0, hi=9500.0)], [], 16000)
    lines = text.splitlines()
    assert lines[1].split("\t")[5:7] == ["0.0", "8000.0"]
    assert len(lines) == 2


def sweep(rate: int, seconds: float, start: float, end: float) -> detection.Audio:
    t = np.arange(int(seconds * rate)) / rate
    return np.sin(2 * np.pi * (start * t + (end - start) * t**2 / (2 * seconds)))
