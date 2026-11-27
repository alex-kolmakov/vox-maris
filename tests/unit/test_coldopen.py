"""The cold-open teaser: its plan, the unknown sounds it picks, its background prompt, captions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from voxmaris.agent.background_prompt import (
    colour_issues,
    prompt_issues,
    rov_prompt,
    template_prompt,
)
from voxmaris.coldopen import cold_open, distinct_unknowns
from voxmaris.tools.background import BackgroundLoop
from voxmaris.tools.render_video import _caption_parts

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


def test_cold_open_starts_under_water_and_ends_on_the_link(
    recording: tuple[Recording, list[dict[str, Any]], dict[str, Any]],
) -> None:
    rec, clear, _ = recording
    plan = cold_open(_plan(), clear, rec.read)
    assert [s["kind"] for s in plan["segments"]] == ["hook", "where", "count", "sound", "cta"]
    assert plan["link_only"] and not plan["show_counts"]
    assert plan["segments"][2]["facts"] == {
        "separate_sounds_found": "more than seven thousand eight hundred"
    }
    assert plan["segments"][3]["facts"] == {"this_kind": "probably humpback whale song"}
    assert plan["segments"][0]["facts"]["the_water_here"] == "the pitch-black ocean at depth"
    assert "place" not in plan["segments"][0]["facts"]  # the opening is the sound alone
    assert plan["segments"][1]["facts"]["place"] == "Smooth Ridge"
    assert plan["site_card"]


def test_cold_open_needs_a_place() -> None:
    plan = _plan()
    plan["meta"] = {}
    with pytest.raises(ValueError, match="coordinates"):
        cold_open(plan, [], Recording(1.0).read)


@pytest.mark.parametrize(
    "colour",
    ["turquoise", "clear turquoise over coral heads", "green. Hazy.",
     "blue-green water full of fish and kelp swaying slowly"],
)  # fmt: skip
def test_a_water_colour_with_a_subject_or_the_wrong_length_is_refused(colour: str) -> None:
    assert colour_issues(colour)


def test_a_plain_water_colour_passes() -> None:
    assert colour_issues("green and hazy with plankton") == []
    prompt = rov_prompt("shallow", True, "green and hazy with plankton")
    assert "Sunlit shallow water, green and hazy with plankton, with rippling" in prompt


@pytest.mark.parametrize(
    ("meta", "word"),
    [({"depth_m": 900.0}, "deep-sea footage"), ({"depth_m": 14.0}, "Sunlit shallow water"),
     ({"depth_m": 64.0}, "deep cobalt blue"),
     ({"depth_m": 500.0, "note": "under sea ice"}, "deep-sea footage"),  # ice far out of sight
     ({"depth_m": 20.0, "note": "under sea ice"}, "ceiling of sea ice")],
)  # fmt: skip
def test_rov_prompts_fit_the_depth_and_pass_the_checks(meta: dict[str, Any], word: str) -> None:
    prompt = template_prompt(meta)
    assert word in prompt and "ROV" in prompt
    assert prompt_issues(prompt) == []
    assert template_prompt(meta, vertical=False).startswith("Horizontal 16:9")


@pytest.mark.parametrize(
    "line",
    [
        "Nine hundred metres down off California, the sea is not silent.",
        "One hydrophone listened here, on Smooth Ridge in Monterey Bay, for four hours.",
        "Some are probably a humpback whale singing.",
    ],
)
def test_captions_fit_and_never_leave_a_word_alone(line: str) -> None:
    parts = _caption_parts(line)
    assert " ".join(parts) == line
    assert all(len(p) <= 60 for p in parts)
    assert all(len(p.split()) > 1 for p in parts)


def test_a_turned_background_has_no_empty_corners(tmp_path: Any) -> None:
    import subprocess  # noqa: PLC0415

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0x406080:s=160x90:d=2:r=10",
         str(clip)],
        check=True,
    )  # fmt: skip
    loop = BackgroundLoop(clip, (160, 90))
    for t in (0.0, 11.0, 22.5, 45.0, 67.5):
        frame = loop.frame_at(t)
        assert frame[[0, 0, -1, -1], [0, -1, 0, -1]].min() > 20  # every corner is picture


def test_a_plural_with_a_and_a_place_said_twice_are_sent_back() -> None:
    from voxmaris.storyboard import _cold_open_issues  # noqa: PLC0415

    issues = _cold_open_issues({
        "h_hook": "Nine hundred metres down off California, the sea is not silent.",
        "m_where": "One hydrophone listened at Smooth Ridge, California, for four hours.",
        "r2_row": "Others are possibly a fin whale pulse.",
    })  # fmt: skip
    assert any("r2_row" in i for i in issues)
    assert any("California" in i for i in issues)
    assert not _cold_open_issues({"r2_row": "Some may be the pulse of a fin whale."})


def test_a_vertical_caption_stays_clear_of_the_phone_buttons() -> None:
    from PIL import Image  # noqa: PLC0415

    from voxmaris.tools.render_video import VERTICAL, _draw_caption  # noqa: PLC0415

    image = Image.new("RGB", VERTICAL.size, (40, 40, 40))
    _draw_caption(image, "Most of the sounds found, no detector recognised at all here.", VERTICAL)
    pixels = np.asarray(image)
    buttons = pixels[:, int(0.88 * VERTICAL.size[0]) :]
    covered = pixels[int(0.8 * VERTICAL.size[1]) :]
    assert (buttons == 40).all()  # nothing drawn under the like and share buttons
    assert (covered == 40).all()  # nor under the app's title
    assert (pixels != 40).any()


def test_a_vertical_short_asks_for_a_portrait_clip() -> None:
    from voxmaris.tools.background_clip import request_for  # noqa: PLC0415

    wide, tall = request_for("p", "n"), request_for("p", "n", vertical=True)
    assert (wide["width"], wide["height"]) == (1280, 704)
    assert (tall["width"], tall["height"]) == (704, 1280)
