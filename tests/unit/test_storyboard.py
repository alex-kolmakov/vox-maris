"""Sections, the video plan, facts and the script checks. Nothing here needs a model."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from voxmaris import sections, storyboard
from voxmaris.sections import Section


def plan_keys(*keys: str) -> tuple[str, ...]:
    return keys


def chunk(minutes: int, start: float = 0.0, level: float = 0.0) -> dict[str, Any]:
    edges = list(np.geomspace(10, 7600, 97))
    return {
        "start_s": start,
        "sounds": [],
        "percussive": [],
        "short_times": [],
        "soundscape": {"edges": edges, "db": [[level] * 96 for _ in range(minutes * 6)]},
    }


def stepped(levels: list[float], minutes_each: int = 30) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    out = []
    for i, level in enumerate(levels):
        piece = chunk(minutes_each, start=i * minutes_each * 60.0)
        piece["soundscape"]["db"] = (level + rng.normal(0, 0.3, (minutes_each * 6, 96))).tolist()
        out.append(piece)
    return out


def test_finds_real_changes_in_the_soundscape() -> None:
    minutes = sections.build_minutes(stepped([0, 12, 0, 12]))
    assert minutes is not None
    found = sections.find_sections(minutes)
    assert [s.start_s for s in found] == pytest.approx([0, 1800, 3600, 5400], abs=120)
    assert found[-1].end_s == pytest.approx(7200)


def test_sections_cover_the_recording_without_gaps() -> None:
    minutes = sections.build_minutes(stepped([0, 8, 3, 15, 1]))
    assert minutes is not None
    found = sections.find_sections(minutes)
    assert found[0].start_s == 0
    assert all(a.end_s == b.start_s for a, b in pairwise(found))


def test_a_short_recording_is_one_section() -> None:
    minutes = sections.build_minutes([chunk(3)])
    assert minutes is not None
    assert len(sections.find_sections(minutes)) == 1


def test_too_short_for_a_minute_gives_nothing() -> None:
    piece = chunk(0)
    piece["soundscape"]["db"] = []
    assert sections.build_minutes([piece]) is None


def test_very_long_recordings_stay_tractable() -> None:
    z = np.random.default_rng(0).normal(0, 1, (4320, 15))
    binned, size = sections._binned(z)
    assert len(binned) <= sections.MAX_BINS
    assert size == 6


def test_gaps_in_analysed_time_are_respected() -> None:
    minutes = sections.build_minutes([chunk(10), chunk(10, start=7200.0)])
    assert minutes is not None
    assert minutes.starts[10] == 7200.0


def test_counts_land_in_their_minute() -> None:
    starts = np.array([0.0, 60.0, 180.0])
    times = np.array([5.0, 70.0, 130.0, 200.0])
    assert sections._count(times, starts).tolist() == [1, 1, 1]


SECTION = Section(
    number=1,
    start_s=0.0,
    end_s=600.0,
    ambience_s=120.0,
)


def sound(
    t0: float, *, peak: float = 30, lo: float = 500, hi: float = 700, length: float = 1.0
) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + length, "f_lo": lo, "f_hi": hi, "peak_db": peak, "scale": "MAIN"}


def burst(t0: float, score: float, band: int = 3) -> dict[str, Any]:
    return {**sound(t0, length=0.05), "score": score, "band": band}


def simple_plan() -> dict[str, Any]:
    """Five spoken segments, each with a budget of 30 words."""
    return {
        "segments": [{"id": sid, "words": 30} for sid in ("intro", "s1", "s1_1", "s1_2", "outro")]
    }


def test_time_words() -> None:
    assert storyboard.when_words(0, 21600) == "in the first hour"
    assert storyboard.when_words(5000, 21600) == "in the second hour"
    assert storyboard.when_words(30, 600) == "at the start"
    assert storyboard.when_words(590, 600) == "near the end"
    assert storyboard.when_words(100000, 200000) == "much later on"
    assert storyboard.span_words(3600) == "about an hour"


def clean(plan: dict[str, Any]) -> dict[str, str]:
    words = ("amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heron")
    return {
        s["id"]: f"{words[i]} {words[i - 1]} tide {words[(i + 2) % 8]} now."
        for i, s in enumerate(plan["segments"])
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It sits near 200 at most.", "digits"),
        ("It peaks at some hertz level.", "technical term"),
        ("Imagine a quiet place.", "story device"),
        ("Probably a whale calling.", "unsupported sound source"),
        ("word " * 60, "budget"),
        ("A hydrophone is an underwater microphone here.", "filler"),
    ],
)
def test_script_checks_catch_each_failure(text: str, expected: str) -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1_1"] = text
    assert any(expected in issue for issue in storyboard.script_issues(script, plan))


def test_uncertainty_is_allowed_in_the_outro_once() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["outro"] = "Whatever made these sounds is not known."
    assert storyboard.script_issues(script, plan) == []


def test_sped_up_may_be_said_only_once() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1_1"] = "This one was sped up for you."
    script["s1_2"] = "That was also sped up today."
    assert any("only once" in i for i in storyboard.script_issues(script, plan))


def test_overused_wording_is_reported_across_segments() -> None:
    keys = plan_keys("a", "b", "c", "d", "e")
    plan = {"segments": [{"id": k, "words": 30} for k in keys]}
    script = {k: f"the low rumble continues {k}x" for k in keys}
    assert any("overused" in i for i in storyboard.script_issues(script, plan))


def test_clean_script_passes() -> None:
    plan = simple_plan()
    assert storyboard.script_issues(clean(plan), plan) == []


def test_missing_and_extra_segments_are_reported() -> None:
    plan = simple_plan()
    script = clean(plan)
    del script["intro"]
    script["bonus"] = "Extra words."
    issues = storyboard.script_issues(script, plan)
    assert any("intro: missing" in i for i in issues)
    assert any("bonus: not a segment" in i for i in issues)


def test_repeated_sentences_are_reported() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1_1"] = script["s1"] = "This exact sentence appears twice in the script."
    assert any("repeats" in i for i in storyboard.script_issues(script, plan))


def crackly(start: float, rate: float, kurtosis: float) -> dict[str, Any]:
    return {"start_s": start, "crackle": {"rate": rate, "kurtosis": kurtosis}}


def test_only_dense_sharp_crackle_is_named() -> None:
    names = storyboard.attribute([SECTION], [crackly(0, 60, 500), crackly(300, 40, 400)], {})
    assert names == [[storyboard.SHRIMP]]


@pytest.mark.parametrize(("rate", "kurtosis"), [(10.0, 500.0), (60.0, 5.0)])
def test_weak_or_unsharp_crackle_is_not_named(rate: float, kurtosis: float) -> None:
    assert storyboard.attribute([SECTION], [crackly(0, rate, kurtosis)], {}) == [[]]


def test_recordings_without_crackle_data_get_no_name() -> None:
    assert storyboard.attribute([SECTION], [{"start_s": 0, "crackle": None}], {}) == [[]]


def test_humpback_is_named_only_where_a_run_overlaps() -> None:
    assert storyboard.attribute([SECTION], [], {"humpback": [(100.0, 150.0)]}) == [
        [storyboard.HUMPBACK]
    ]
    assert storyboard.attribute([SECTION], [], {"humpback": [(1000.0, 1050.0)]}) == [[]]


def test_names_unlock_only_their_own_words() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1"] = "Probably shrimp across this stretch of water."
    allowed = frozenset({"shrimp"})
    assert storyboard.script_issues(script, plan, allowed) == []
    script["s1"] = "Probably a whale across this stretch of water."
    assert any("whale" in i for i in storyboard.script_issues(script, plan, allowed))


def soundscape_chunk(levels: list[float]) -> dict[str, Any]:
    edges = list(np.geomspace(10, 7600, 97))
    return {"start_s": 0.0, "soundscape": {"edges": edges, "db": [[v] * 96 for v in levels]}}


def test_a_long_low_rise_is_a_possible_vessel() -> None:
    levels = [0.0] * 400
    levels[100:160] = [15.0] * 60
    passages = storyboard.find_vessel_passages([soundscape_chunk(levels)])
    assert len(passages) == 1
    assert passages[0][0] == pytest.approx(1000, abs=60)
    assert storyboard.attribute([SECTION], [], {}, [(800.0, 1100.0, 900.0)]) == [[]]
    assert storyboard.attribute([SECTION], [], {}, [(100.0, 500.0, 300.0)]) == [[storyboard.VESSEL]]


def test_a_brief_rise_is_not_a_vessel() -> None:
    levels = [0.0] * 400
    levels[100:115] = [15.0] * 15
    assert storyboard.find_vessel_passages([soundscape_chunk(levels)]) == []


def test_short_recordings_never_claim_a_vessel() -> None:
    assert storyboard.find_vessel_passages([soundscape_chunk([0.0] * 50)]) == []


def test_vessel_must_be_hedged_in_the_script() -> None:
    plan = simple_plan()
    allowed = frozenset({"vessel", "boat"})
    script = clean(plan)
    script["s1"] = "A boat passes through this whole stretch."
    assert any("say possibly" in i for i in storyboard.script_issues(script, plan, allowed))
    script["s1"] = "This is possibly a boat passing through here."
    assert storyboard.script_issues(script, plan, allowed) == []


def test_detectors_needing_a_shape_require_a_matching_sound() -> None:
    call = sound(100, lo=36, hi=50, length=6.0)
    other = sound(100, lo=300, hi=500, length=6.0)
    runs = {"blue_whale": [(90.0, 120.0)]}
    assert storyboard.confirm_runs(runs, [call]) == runs
    assert storyboard.confirm_runs(runs, [other]) == {}


def test_possible_whales_must_be_hedged() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1"] = "A fin pulse right here in this stretch."
    issues = storyboard.script_issues(script, plan, frozenset({"fin", "whale"}))
    assert any("say possibly" in i for i in issues)


def test_claims_are_listed_and_only_named_ones_can_be_dropped() -> None:
    names = [[storyboard.SHRIMP, storyboard.VESSEL]]
    claims = storyboard.list_claims([SECTION], names, 600.0)
    assert claims[0]["id"] == f"s1:{storyboard.SHRIMP}"
    assert claims[1]["wording"] == "possibly"
    assert storyboard.apply_decision(names, [claims[1]["id"]]) == [[storyboard.SHRIMP]]
    assert storyboard.apply_decision(names, ["s1:not a real claim"]) == names


def contoured(
    t0: float, rough: float, spread: float, turns: float = 0, tonal: float = 25.0, **kw: Any
) -> dict[str, Any]:
    return {
        **sound(t0, **kw),
        "clear": True,
        "contour": {
            "rough_share": rough,
            "range_octaves": spread,
            "reversals": turns,
            "tonal_db": tonal,
            "tonal_frames": 1.0,
        },
    }


def test_smooth_moving_sounds_are_calls() -> None:
    assert storyboard.contour_kind(contoured(0, 0.01, 0.8)) == "call"
    # Rises and falls are not counted: the tracker hopping between harmonics made most "trills".
    assert storyboard.contour_kind(contoured(0, 0.01, 0.3, 50)) == "call"
    assert storyboard.contour_kind(contoured(0, 0.4, 0.8)) == "call"  # roughness no longer gates
    assert storyboard.contour_kind(contoured(0, 0.01, 0.02)) is None
    assert storyboard.contour_kind(sound(0)) is None
    low = {**contoured(0, 0.01, 0.8), "scale": "LF"}
    assert storyboard.contour_kind(low) is None


def test_two_sounds_merged_into_one_box_are_not_a_call() -> None:
    merged = contoured(0, 0.01, 0.8)
    merged["contour"]["gap_s"] = 0.28  # a click train, a quiet stretch, then a buzz
    assert storyboard.contour_kind(merged) is None
    merged["contour"]["gap_s"] = 0.05
    assert storyboard.contour_kind(merged) == "call"


def test_a_sound_is_graded_by_how_much_of_it_is_clear_tone_and_how_long_it_lasts() -> None:
    def graded(share: float, length: float) -> str | None:
        base = contoured(0, 0.4, 0.8, length=length)
        return storyboard.show_grade(
            {**base, "contour": {**base["contour"], "tonal_frames": share}}
        )

    assert graded(0.5, 0.8) == "alone"
    assert graded(0.5, 0.7) == "group"
    assert graded(0.45, 5.0) is None
    assert storyboard.show_grade({**contoured(0, 0.01, 0.8), "scale": "LF"}) is None
    assert storyboard.show_grade(sound(0)) is None
    broken = contoured(0, 0.01, 0.8)
    broken["contour"]["tonal_frames"] = 0.3
    assert storyboard.contour_kind(broken) is None


def test_biological_sounds_are_claimed_for_their_section() -> None:
    found = [{"start_s": 0.0, "crackle": None, "sounds": [contoured(100, 0.01, 0.8)]}]
    assert storyboard.BIOLOGICAL in storyboard.attribute([SECTION], found, {})[0]


def short(t0: float, lo: float = 500, hi: float = 700) -> dict[str, Any]:
    return sound(t0, lo=lo, hi=hi, length=0.3)


def test_uncertainty_may_only_be_mentioned_twice() -> None:
    plan = simple_plan()
    script = clean(plan)
    for sid in list(script)[:3]:
        script[sid] = f"Whatever made this one {sid[-1]}x is not known at all."
    assert any("too many mentions" in i for i in storyboard.script_issues(script, plan))


def test_pulsing_bursts_are_not_whistles() -> None:
    steady = contoured(0, 0.01, 0.8)
    pulsing = {**steady, "contour": {**steady["contour"], "level_jump_db": 1.6}}
    assert storyboard.contour_kind(steady) == "call"
    assert storyboard.contour_kind(pulsing) is None


def test_bait_is_rejected() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1"] = "What comes next will surprise you completely here."
    assert any("bait" in i for i in storyboard.script_issues(script, plan))


def test_a_filler_phrase_in_three_segments_is_reported() -> None:
    plan = simple_plan()
    script = clean(plan)
    spoken = [sid for sid in script if script[sid]]
    assert len(spoken) >= 3
    for sid in spoken[:2]:
        script[sid] += " Listen for how each one sits."
    assert not any("overused" in i for i in storyboard.script_issues(script, plan))
    script[spoken[2]] += " Listen for how each one sits."
    assert any("overused" in i for i in storyboard.script_issues(script, plan))


def test_lines_may_not_claim_what_nobody_knows() -> None:
    plan = {"segments": [{"id": "x_line", "words": 20}]}
    issues = storyboard.script_issues({"x_line": "Nobody knows what made this sound."}, plan)
    assert any("you cannot know what other people know" in issue for issue in issues)
    assert not storyboard.script_issues({"x_line": "This tool could not name it."}, plan)
