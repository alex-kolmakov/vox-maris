"""The cold-open teaser: its plan, the unknown sounds it picks, its background prompt, captions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from voxmaris.agent.background_prompt import (
    colour_issues,
)
from voxmaris.coldopen import BUSIEST, LONGEST_CALL, cold_open, distinct_unknowns
from voxmaris.storyboard import _cold_open_issues

RATE = 16000


def _tone(hz: float, seconds: float, sweep: float = 0.0) -> NDArray[np.float64]:
    t = np.arange(int(seconds * RATE)) / RATE
    return np.sin(2 * np.pi * (hz * t + sweep * t * t / 2))


class Recording:
    """Quiet noise with sounds placed in it: a reader over a made-up recording."""

    def __init__(self, seconds: float) -> None:
        rng = np.random.default_rng(1)
        self.x = 0.01 * rng.standard_normal(int(seconds * RATE))

    def put(self, at: float, sound: NDArray[np.float64]) -> None:
        i = int(at * RATE)
        self.x[i : i + len(sound)] += 0.3 * sound

    def read(self, start: float, seconds: float) -> tuple[NDArray[np.float64], int]:
        i = int(max(start, 0.0) * RATE)
        return self.x[i : i + int(seconds * RATE)], RATE


def _sound(t0: float, seconds: float, lo: float, hi: float, db: float = 40.0) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + seconds, "f_lo": lo, "f_hi": hi, "peak_db": db}


@pytest.fixture
def recording() -> tuple[Recording, list[dict[str, Any]], dict[str, Any]]:
    rec = Recording(400.0)
    named = _sound(10.0, 1.0, 2800.0, 4200.0)
    rec.put(10.0, _tone(3000.0, 1.0, sweep=1000.0))  # the "whale": a tonal upsweep near 3 kHz
    clear = [named]
    for k, at in enumerate(range(60, 360, 20)):
        if k % 3 == 0:  # tonal near the whale's pitch: looks like it
            rec.put(at, _tone(3200.0, 1.0))
            clear.append(_sound(at, 1.0, 2900.0, 3500.0))
        elif k % 3 == 1:  # a low groan
            rec.put(at, _tone(400.0 + k, 1.5))
            clear.append(_sound(at, 1.5, 300.0, 600.0))
        else:  # a stack of harmonics
            rec.put(
                at, np.sum([_tone(f, 1.2) for f in (900.0, 1800.0, 2700.0, 3600.0)], axis=0) / 4
            )
            clear.append(_sound(at, 1.2, 800.0, 4000.0))
    return rec, clear, named


def test_unknowns_are_unlike_the_named_sound_and_repeatable(
    recording: tuple[Recording, list[dict[str, Any]], dict[str, Any]],
) -> None:
    rec, clear, named = recording
    picks = distinct_unknowns(clear, [named], rec.read)
    assert picks == distinct_unknowns(clear, [named], rec.read)
    assert picks
    for pick in picks:
        assert abs(pick["t0"] - named["t0"]) >= 30.0
        assert not (pick["f_lo"] == 2900.0 and pick["f_hi"] == 3500.0)  # never the look-alike


def _plan() -> dict[str, Any]:
    clip = {"t0": 10.0, "t1": 15.0, "f_lo": 10.0, "f_hi": 8000.0}
    return {
        "total_s": 14400.0,
        "found": 7868,
        "meta": {"place": "Smooth Ridge", "lat": 36.7, "lon": -122.2, "depth_m": 900.0},
        "segments": [
            {"id": "m_prelude", "kind": "prelude", "words": 34, "facts": {}},
            {"id": "i_intro", "kind": "intro", "words": 18, "clip": clip, "facts": {}},
            {"id": "i_found", "kind": "found", "words": 16, "facts": {"separate_sounds_found": "more than seven thousand", "recognised": "x"}},
            {"id": "r1_row", "kind": "row", "words": 12, "row": 0, "label": "humpback",
             "examples": [_sound(10.0, 1.0, 2800.0, 4200.0)],
             "facts": {"this_row": "probably humpback whale song", "how_often": "often"}},
            {"id": "e_cta", "kind": "cta", "words": 16, "facts": {}},
        ],
        "chapters": [],
    }  # fmt: skip


def _call(t0: float, seconds: float, moves: float, **line: float) -> dict[str, Any]:
    contour = {"range_octaves": moves, "tonal_frames": 0.9, "ridge_share": 0.8,
               "rough_share": 0.1, "gap_s": 0.0, **line}  # fmt: skip
    measures = {"freq_5": 1000.0, "freq_50": 1200.0, "freq_95": 1500.0}
    return {**_sound(t0, seconds, 900.0, 2000.0), "contour": contour, "measures": measures}


def test_the_teaser_opens_on_the_longest_moving_call_else_the_busiest_seconds() -> None:
    rec = Recording(200.0)
    rec.put(100.0, _tone(1000.0, 3.0, sweep=300.0))
    hum = _call(20.0, 12.0, moves=0.05)  # longest, but its pitch holds still
    rough = _call(40.0, 6.0, moves=0.6, rough_share=0.6)  # moves, but in jagged jumps
    merged = _call(60.0, 5.0, moves=0.6, gap_s=1.2)  # two sounds in one box
    blip = _call(80.0, 0.5, moves=0.9)  # moves, but too short to open with
    hum = {**hum, "measures": {**hum["measures"], "freq_50": 23.0}}
    drone = {
        **_call(140.0, 14.0, moves=0.7),
        "measures": {"freq_5": 23.0, "freq_50": 23.0, "freq_95": 47.0},
    }  # too low to tell
    sweep = _call(100.0, 3.0, moves=0.5)
    hook = cold_open(_plan(), [hum, rough, merged, blip, drone, sweep], rec.read)["segments"][0]
    assert (hook["clip"]["t0"], hook["clip"]["t1"]) == (100.0, 103.0)
    assert (hook["clip"]["f_lo"], hook["clip"]["f_hi"]) == (1000.0 / 1.5, 1500.0 * 1.5)
    assert hook["playing"] == LONGEST_CALL and "playing" not in str(hook["facts"])
    hook = cold_open(_plan(), [hum, rough, merged, blip, drone], rec.read)["segments"][0]
    assert hook["clip"] == _plan()["segments"][1]["clip"] and hook["playing"] == BUSIEST


@pytest.mark.parametrize(
    "colour",
    ["turquoise", "clear turquoise over coral heads", "green. Hazy.",
     "blue-green water full of fish and kelp swaying slowly"],
)  # fmt: skip
def test_a_water_colour_with_a_subject_or_the_wrong_length_is_refused(colour: str) -> None:
    assert colour_issues(colour)


@pytest.mark.parametrize(
    ("line", "refused"),
    [("The pitch-black ocean at depth can sound like this.", False),
     ("Dim blue water can sound like this — possibly a moving-pitch call.", True),
     ("Dim blue water, sunlight fading, possibly sounds like this at its busiest.", True),
     ("Near-dark water may sound like this.", True)],
)  # fmt: skip
def test_the_opening_line_is_plain_and_ends_on_the_sound(line: str, refused: bool) -> None:
    issues = [i for i in _cold_open_issues({"h_hook": line}) if i.startswith("h_hook")]
    assert bool(issues) == refused
