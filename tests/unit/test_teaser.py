"""The one-minute teaser: honest counts, one clear example per kind, parts only when they differ."""

from __future__ import annotations

import re
from typing import Any

from voxmaris import teaser
from voxmaris.detection import BAND_KEEP_PER_CHUNK
from voxmaris.sections import Difference, Section
from voxmaris.storyboard import SHRIMP, VESSEL
from voxmaris.teaser import build_teaser, build_teaser_facts, template_script

ONE = [Section(1, 0.0, 1200.0, 100.0, (Difference("clicks", 1.0),), 1.0)]
TWO = [
    Section(1, 0.0, 600.0, 100.0, (Difference("clicks", 1.0),), 1.0),
    Section(2, 600.0, 1200.0, 700.0, (Difference("clicks", 1.0),), 2.0),
]
CALL = {"rough_share": 0.0, "range_octaves": 0.8, "reversals": 1, "tonal_frames": 1.0}
STEADY = {"rough_share": 0.0, "range_octaves": 0.02, "reversals": 0, "tonal_frames": 1.0}


def row(t0: float, *, lo: float = 500, hi: float = 900, length: float = 2.0, **extra: Any) -> dict[str, Any]:  # fmt: skip
    return {"t0": t0, "t1": t0 + length, "f_lo": lo, "f_hi": hi, "peak_db": 30.0, "scale": "MAIN", "clear": True, **extra}  # fmt: skip


def burst(t0: float, score: float = 1.0) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + 0.02, "f_lo": 2000.0, "f_hi": 3000.0, "peak_db": 20.0, "score": score, "band": 3}  # fmt: skip


def calls(at: tuple[float, ...] = (100, 300, 500)) -> list[dict[str, Any]]:
    return [row(t, contour=CALL) for t in at]


def low(at: tuple[float, ...]) -> list[dict[str, Any]]:
    return [row(t, lo=15, hi=30, length=1.0, scale="LF") for t in at]


def kinds(plan: dict[str, Any]) -> list[str]:
    return [s["kind"] for s in plan["segments"]]


def test_each_sound_gets_one_plain_shape_name() -> None:
    assert teaser.sound_type(row(0, contour=CALL)) == teaser.CALLS
    assert teaser.sound_type(row(0, contour=STEADY)) == teaser.STEADY
    assert teaser.sound_type(low((0,))[0]) == teaser.LOW_PULSES
    assert teaser.sound_type(row(0)) == teaser.NOISE
    assert teaser.sound_type(burst(0), burst=True) == teaser.CLICKS
    merged = row(0, contour={**CALL, "gap_s": 0.3})
    assert teaser.sound_type(merged) != teaser.CALLS


def test_counts_are_said_in_words_and_never_rounded_up() -> None:
    assert teaser.about_words(7868) == "more than seven thousand"
    assert teaser.about_words(668) == "more than six hundred"
    assert teaser.about_words(300) == "three hundred"
    assert teaser.about_words(45) == "more than forty"
    assert teaser.about_words(12) == "twelve"
    assert teaser.about_words(25000) == "twenty-five thousand"
    assert not any(ch.isdigit() for n in (3, 99, 101, 12345) for ch in teaser.about_words(n))


def test_the_teaser_runs_intro_count_kinds_summary_and_page() -> None:
    plan = build_teaser(ONE, [*calls(), *low((150, 350, 550))], [], {}, [], [[]], 1200.0)
    assert kinds(plan) == ["intro", "count", "type", "type", "summary", "cta"]
    shown = [s["facts"]["this_is"] for s in plan["segments"] if s["kind"] == "type"]
    assert shown == ["a call that moves in pitch", "a low pulse"]


def test_a_kind_needs_a_few_sounds_and_at_most_four_kinds_are_shown() -> None:
    lonely = build_teaser(ONE, [*calls(), row(700, contour=STEADY)], [], {}, [], [[]], 1200.0)
    assert [s["facts"]["this_is"] for s in lonely["segments"] if s["kind"] == "type"] == [
        "a call that moves in pitch"
    ]
    every = [
        *calls(),
        *low((150, 350, 550)),
        *[row(t, contour=STEADY) for t in (160, 360, 560)],
        *[row(t) for t in (170, 370, 570)],
    ]
    plan = build_teaser(ONE, every, [burst(t) for t in (5, 6, 7)], {}, [], [[]], 1200.0)
    assert kinds(plan).count("type") == teaser.MAX_TYPES


def test_examples_never_come_from_inside_a_boat_passage() -> None:
    boat = [(50.0, 200.0, 120.0)]
    plan = build_teaser(ONE, calls((100, 300, 500)), [], {}, boat, [[VESSEL]], 1200.0)
    example = next(s for s in plan["segments"] if s["kind"] == "type")
    assert not 50.0 <= example["clip"]["t0"] <= 200.0
    assert not 50.0 <= plan["segments"][0]["clip"]["t0"] <= 200.0


def test_capped_clicks_are_counted_as_at_least() -> None:
    chunks = 2  # twenty minutes
    full = [burst(t * 0.1) for t in range(BAND_KEEP_PER_CHUNK * chunks)]
    plan = build_teaser(ONE, calls(), full, {}, [], [[]], 1200.0)
    assert plan["clicks_capped"]
    clicks = next(s for s in plan["segments"] if s.get("facts", {}).get("this_is") == "a click")
    assert clicks["facts"]["how_many_in_the_recording"].startswith("at least")
    few = build_teaser(ONE, calls(), full[:10], {}, [], [[]], 1200.0)
    assert not few["clicks_capped"]


def test_parts_appear_only_where_a_kind_of_sound_is_clearly_commoner() -> None:
    even = [*calls((100, 300, 700, 900)), *low((150, 350, 750, 950))]
    assert "parts" not in kinds(build_teaser(TWO, even, [], {}, [], [[]], 1200.0))
    lumped = [*calls((100, 200, 300, 400)), *low((700, 750, 800, 850))]
    plan = build_teaser(TWO, lumped, [], {}, [], [[]], 1200.0)
    parts = next(s for s in plan["segments"] if s["kind"] == "parts")
    assert len(parts["examples"]) == 2
    assert "more low pulses" in parts["facts"]["parts_that_differ"]


def test_the_summary_names_only_what_survived_and_counts_boats() -> None:
    runs = {"humpback": [(100.0, 150.0)]}
    quiet = build_teaser(ONE, calls(), [], runs, [], [[]], 1200.0)
    summary = next(s for s in quiet["segments"] if s["kind"] == "summary")
    assert "humpback" not in str(summary["facts"])
    named = build_teaser(ONE, calls(), [], runs, [(600.0, 900.0, 700.0)], [["humpback whale song", SHRIMP, VESSEL]], 1200.0)  # fmt: skip
    summary = next(s for s in named["segments"] if s["kind"] == "summary")
    assert "probably humpback whale song" in summary["facts"]["pointing_to_animals"]
    assert "snapping shrimp" in summary["facts"]["pointing_to_animals"]
    assert "possibly passing vessels" in summary["facts"]["pointing_to_boats"]
    allowed = build_teaser_facts(named)["allowed_source_words"]
    assert {"humpback", "shrimp", "vessel"} <= set(allowed)


def test_the_uploader_note_is_said_as_given_and_its_words_are_allowed() -> None:
    plan = build_teaser(ONE, calls(), [], {}, [], [[]], 1200.0, note="A wooden pier in Greenland")
    assert plan["segments"][0]["facts"]["about_this_recording"] == "A wooden pier in Greenland"
    assert {"pier", "greenland"} <= set(build_teaser_facts(plan)["allowed_source_words"])


def test_the_template_covers_every_spoken_beat_without_digits() -> None:
    plan = build_teaser(TWO, [*calls((100, 200, 300, 400)), *low((700, 750, 800, 850))], [], {}, [(1000.0, 1100.0, 1050.0)], [[VESSEL]], 1200.0)  # fmt: skip
    script = template_script(plan)
    assert set(script) == {s["id"] for s in plan["segments"] if s["words"]}
    assert all(line.strip() and not re.search(r"\d", line) for line in script.values())
