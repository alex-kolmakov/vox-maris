"""Sections, the video plan, facts and the script checks. Nothing here needs a model."""

from __future__ import annotations

import json
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from voxmaris import sections, storyboard
from voxmaris.sections import Difference, Section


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
    differences=(Difference("level:80.0", 2.0), Difference("clicks", -1.5)),
    unusualness=1.0,
)


def sound(
    t0: float, *, peak: float = 30, lo: float = 500, hi: float = 700, length: float = 1.0
) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + length, "f_lo": lo, "f_hi": hi, "peak_db": peak, "scale": "MAIN"}


def burst(t0: float, score: float, band: int = 3) -> dict[str, Any]:
    return {**sound(t0, length=0.05), "score": score, "band": band}


def test_closeups_are_distinct_and_limited() -> None:
    clear = [sound(10, peak=40), sound(70, peak=39), sound(130, peak=30, lo=3000, hi=4000)]
    picks = storyboard.pick_closeups(SECTION, clear, [], clear)
    assert [p["examples"][0]["t0"] for p in picks] == [10, 130]


def test_short_sounds_get_similar_examples() -> None:
    clear = [sound(10, peak=40), sound(70, peak=35), sound(200, peak=33)]
    picks = storyboard.pick_closeups(SECTION, clear, [], clear)
    assert len(picks[0]["examples"]) == 3


def test_examples_must_be_far_apart() -> None:
    clear = [sound(10, peak=40), sound(20, peak=35)]
    picks = storyboard.pick_closeups(SECTION, clear, [], clear)
    assert len(picks[0]["examples"]) == 1


def test_long_sounds_stand_alone() -> None:
    clear = [sound(10, length=8.0), sound(200, length=8.0)]
    assert len(storyboard.pick_closeups(SECTION, clear, [], clear)[0]["examples"]) == 1


def test_bursts_get_their_own_closeup_of_similar_examples() -> None:
    bursts = [burst(10.0 + 90 * i, 50 - i) for i in range(6)] + [
        burst(560, 30, band=9),
        burst(590, 29),
    ]
    picks = storyboard.pick_closeups(SECTION, [], bursts, [])
    assert picks[-1]["label"] == "click"
    assert [e["t0"] for e in picks[-1]["examples"]][:2] == [10, 100]


def test_fallback_uses_the_loudest_sound_and_says_so() -> None:
    every = [sound(10, peak=15, length=2.0), sound(50, peak=18, length=2.0)]
    picks = storyboard.pick_closeups(SECTION, [], [], every)
    assert picks[0]["examples"][0]["t0"] == 50
    assert "did not pass" in picks[0]["why"]


def test_sounds_outside_the_section_are_ignored() -> None:
    assert storyboard.pick_closeups(SECTION, [sound(900)], [], [sound(900)]) == []


def plan_and_facts(total: float = 600.0) -> tuple[dict[str, Any], dict[str, Any]]:
    clear = [sound(10, peak=40), sound(300, peak=30, lo=60, hi=120, length=4.0)]
    plan = storyboard.build_plan([SECTION], clear, [burst(50, 9)], clear, total)
    return plan, storyboard.build_facts(plan, 2, 1)


def test_plan_order_and_budgets() -> None:
    plan, _ = plan_and_facts()
    ids = [s["id"] for s in plan["segments"]]
    assert ids[0] == "intro"
    assert ids[1] == "s1"
    assert ids[-1] == "outro"
    assert all(s["words"] > 0 for s in plan["segments"])


def test_ambience_stays_inside_its_section() -> None:
    plan, _ = plan_and_facts()
    item = next(s for s in plan["segments"] if s["kind"] == "ambience")
    assert item["t0"] >= 0 and item["t1"] <= 600


def test_facts_contain_no_digits_or_paths() -> None:
    _, facts = plan_and_facts()
    text = json.dumps(facts)
    for section in facts["sections"]:
        assert not any(c.isdigit() for c in json.dumps(section["differs_from_the_rest"]))
    assert ".wav" not in text
    for value in (facts["recording"]["length"], facts["recording"]["parts"]):
        assert not any(c.isdigit() for c in value)


def test_differences_are_never_repeated_in_words() -> None:
    twins = (
        Difference("level:60.0", 2.0),
        Difference("level:80.0", 1.5),
        Difference("clicks", 1.0),
    )
    section = Section(1, 0.0, 600.0, 100.0, twins, 1.0)
    plan = storyboard.build_plan([section], [], [], [], 600.0)
    listed = storyboard.build_facts(plan, 0, 0)["sections"][0]["differs_from_the_rest"]
    assert len(listed) == len(set(listed)) == 2


def test_facts_say_when_a_clip_is_sped_up() -> None:
    _, facts = plan_and_facts()
    flags = [
        c.get("say_once_that_low_sounds_are_sped_up", False)
        for c in facts["sections"][0]["closeups"]
    ]
    assert flags.count(True) == 1


@pytest.mark.parametrize(
    ("value", "word"),
    [(50, "very low"), (300, "low"), (1000, "middle"), (4000, "high"), (20000, "very high")],
)
def test_pitch_words(value: float, word: str) -> None:
    assert storyboard.pitch_word(value) == word


def test_time_words() -> None:
    assert storyboard.when_words(0, 21600) == "in the first hour"
    assert storyboard.when_words(5000, 21600) == "in the second hour"
    assert storyboard.when_words(30, 600) == "at the start"
    assert storyboard.when_words(590, 600) == "near the end"
    assert storyboard.when_words(100000, 200000) == "much later on"
    assert storyboard.span_words(3600) == "about an hour"
    assert storyboard.count_words(0) == "none"


def test_template_script_always_passes_its_own_checks() -> None:
    plan, facts = plan_and_facts()
    script = storyboard.template_script(plan, facts)
    assert storyboard.script_issues(script, plan) == []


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
    plan, _ = plan_and_facts()
    script = clean(plan)
    script["s1_1"] = text
    assert any(expected in issue for issue in storyboard.script_issues(script, plan))


def test_template_only_repeats_sentences_on_long_plans() -> None:
    two = Section(2, 600.0, 900.0, 700.0, SECTION.differences, 1.0)
    clear = [sound(10, peak=40), sound(610, peak=41)]
    plan = storyboard.build_plan([SECTION, two], clear, [], clear, 900.0)
    script = storyboard.template_script(plan, storyboard.build_facts(plan, 2, 0))
    assert all("repeats" in issue for issue in storyboard.script_issues(script, plan))


def test_uncertainty_is_allowed_in_the_outro_once() -> None:
    plan, _ = plan_and_facts()
    script = clean(plan)
    script["outro"] = "Whatever made these sounds is not known."
    assert storyboard.script_issues(script, plan) == []


def test_sped_up_may_be_said_only_once() -> None:
    plan, _ = plan_and_facts()
    script = clean(plan)
    script["s1_1"] = "This one was sped up for you."
    script["s1_2"] = "That was also sped up today."
    assert any("only once" in i for i in storyboard.script_issues(script, plan))


def test_overused_wording_is_reported_across_segments() -> None:
    keys = plan_keys("a", "b", "c", "d", "e")
    plan = {"segments": [{"id": k, "words": 30} for k in keys]}
    script = {k: f"the low rumble continues {k}x" for k in keys}
    assert any("overused" in i for i in storyboard.script_issues(script, plan))


def test_section_measures_become_words() -> None:
    edges = (60.0, 800.0, 4000.0)
    calm = sections.SectionStats(edges, (0.0, 0.0, 0.0), 1.0, 1.0, 2.0, 0.0, 0.0)
    loud = sections.SectionStats(edges, (10.0, 0.0, 0.0), 1.0, 1.0, 9.0, 6.0, 0.0)
    assert storyboard._change_from(calm, loud) == [
        "much louder at very low pitches",
        "many more clicks",
    ]
    assert storyboard._over_time(loud) == "gets steadily louder towards its end"
    assert storyboard._over_time(calm) == "holds a steady level"


def test_only_a_clear_winner_is_a_superlative() -> None:
    edges = (60.0,)

    def make(db: float) -> sections.SectionStats:
        return sections.SectionStats(edges, (db,), 0, 0, 0, 0, 0)

    assert storyboard._superlatives((make(0), make(10), make(1)), 1) == [
        "the loudest part of the recording at very low pitches"
    ]
    assert storyboard._superlatives((make(0), make(1), make(1.5)), 2) == []


def test_clean_script_passes() -> None:
    plan, _ = plan_and_facts()
    assert storyboard.script_issues(clean(plan), plan) == []


def test_missing_and_extra_segments_are_reported() -> None:
    plan, _ = plan_and_facts()
    script = clean(plan)
    del script["intro"]
    script["bonus"] = "Extra words."
    issues = storyboard.script_issues(script, plan)
    assert any("intro: missing" in i for i in issues)
    assert any("bonus: not a segment" in i for i in issues)


def test_repeated_sentences_are_reported() -> None:
    plan, _ = plan_and_facts()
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


def test_humpback_closeup_comes_from_inside_a_run() -> None:
    inside = sound(110, peak=20)
    outside = sound(300, peak=60)
    pick = storyboard.whale_closeup(SECTION, [inside, outside], "humpback", [(100.0, 150.0)])
    assert pick is not None
    assert pick["examples"][0]["t0"] == 110
    assert storyboard.whale_closeup(SECTION, [outside], "humpback", [(100.0, 150.0)]) is None


def test_names_unlock_only_their_own_words() -> None:
    plan = storyboard.build_plan([SECTION], [], [], [], 600.0)
    facts = storyboard.build_facts(plan, 0, 0, None, [[storyboard.SHRIMP]])
    assert facts["allowed_source_words"] == ["shrimp"]
    assert "Apart from what is named" in facts["limits"]
    script = clean(plan)
    script["s1"] = "Probably shrimp across this stretch of water."
    allowed = frozenset(facts["allowed_source_words"])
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
    plan = storyboard.build_plan([SECTION], [], [], [], 600.0)
    allowed = frozenset({"vessel", "boat"})
    script = clean(plan)
    script["s1"] = "A boat passes through this whole stretch."
    assert any("say possibly" in i for i in storyboard.script_issues(script, plan, allowed))
    script["s1"] = "This is possibly a boat passing through here."
    assert storyboard.script_issues(script, plan, allowed) == []


def test_shrimp_sections_show_high_snaps_labelled() -> None:
    low = {**burst(10, 50, band=1), "f_lo": 300.0}
    high = [
        {**burst(90.0 + 70 * i, 20 - i, band=9), "f_lo": 3000.0, "f_hi": 3600.0} for i in range(7)
    ]
    picks = storyboard.pick_closeups(SECTION, [], [low, *high], [], shrimp=True)
    assert picks[-1]["label"] == "snapping_shrimp"
    assert picks[-1]["examples"][0]["t0"] == 90


def test_named_closeups_come_first() -> None:
    names = [[storyboard.VESSEL]]
    plan = storyboard.build_plan(
        [SECTION], [sound(50, peak=40)], [], [sound(50)], 600.0, {}, ((100.0, 500.0, 300.0),), names
    )
    labels = [s["label"] for s in plan["segments"] if s["kind"] == "closeup"]
    assert labels[0] == "vessel"
    facts = storyboard.build_facts(plan, 1, 0, None, names)
    assert facts["sections"][0]["possible_sources_here"] == [storyboard.VESSEL]
    assert facts["sections"][0]["closeups"][0]["must_say_possibly"] is True


def test_humpback_closeup_reaches_the_plan() -> None:
    row = sound(110, peak=30)
    plan = storyboard.build_plan([SECTION], [], [], [row], 600.0, {"humpback": [(100.0, 150.0)]})
    assert next(s["label"] for s in plan["segments"] if s["kind"] == "closeup") == "humpback"


def test_detectors_needing_a_shape_require_a_matching_sound() -> None:
    call = sound(100, lo=36, hi=50, length=6.0)
    other = sound(100, lo=300, hi=500, length=6.0)
    runs = {"blue_whale": [(90.0, 120.0)]}
    assert storyboard.confirm_runs(runs, [call]) == runs
    assert storyboard.confirm_runs(runs, [other]) == {}


def test_possible_whales_must_be_hedged() -> None:
    plan = storyboard.build_plan([SECTION], [], [], [], 600.0)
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


def test_dropped_claims_leave_the_plan() -> None:
    plan = storyboard.build_plan([SECTION], [], [], [], 600.0, {}, ((100.0, 500.0, 300.0),), [[]])
    assert [s for s in plan["segments"] if s["kind"] == "closeup"] == []


def test_lead_reaches_the_overview() -> None:
    plan = storyboard.build_plan([SECTION], [], [], [], 600.0)
    facts = storyboard.build_facts(plan, 0, 0, None, [[storyboard.SHRIMP]], storyboard.SHRIMP)
    assert facts["overview"]["lead_with"] == storyboard.SHRIMP


def test_a_source_in_most_sections_is_said_once_overall() -> None:
    two = Section(2, 600.0, 900.0, 700.0, SECTION.differences, 1.0)
    plan = storyboard.build_plan([SECTION, two], [], [], [], 900.0)
    names = [[storyboard.SHRIMP], [storyboard.SHRIMP]]
    facts = storyboard.build_facts(plan, 0, 0, None, names)
    assert facts["overview"]["heard_throughout"] == [storyboard.SHRIMP]
    assert all("likely_sources_here" not in section for section in facts["sections"])


def test_common_sounds_do_not_get_a_rarity_note() -> None:
    plan, _ = plan_and_facts()
    item = next(s for s in plan["segments"] if s["kind"] == "closeup")
    common = {
        **item,
        "others_like_it": "hundreds",
        "where_they_are": "most of them elsewhere in the recording",
        "prominence": "far above the background",
    }
    fact = storyboard._closeup_fact(common, False)
    assert "others_like_it" not in fact
    assert "how_loud_against_its_surroundings" not in fact
    rare = {
        **common,
        "others_like_it": "none",
        "where_they_are": "nothing else like it in the recording",
    }
    assert storyboard._closeup_fact(rare, False)["others_like_it"] == "none"


def test_template_hedges_named_sounds() -> None:
    plan = storyboard.build_plan(
        [SECTION], [], [], [], 600.0, {}, ((100.0, 500.0, 300.0),), [[storyboard.VESSEL]]
    )
    facts = storyboard.build_facts(plan, 0, 0, None, [[storyboard.VESSEL]])
    script = storyboard.template_script(plan, facts)
    assert script["s1_1"].startswith("Possibly a passing vessel")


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


def test_biological_sounds_are_picked_before_louder_ones() -> None:
    loud = sound(10, peak=60, length=2.0)
    quiet = contoured(200, 0.01, 0.8, peak=25, lo=2000, hi=3000, length=2.0)
    picks = storyboard.pick_closeups(SECTION, [loud, quiet], [], [loud, quiet])
    assert picks[0]["label"] == storyboard.BIOLOGICAL_ID
    assert picks[0]["contour"] == "call"


def test_biological_comes_before_named_sources_in_the_plan() -> None:
    quiet = contoured(200, 0.01, 0.8, peak=25, lo=2000, hi=3000, length=2.0)
    names = [[storyboard.VESSEL, storyboard.BIOLOGICAL]]
    plan = storyboard.build_plan(
        [SECTION], [quiet], [], [quiet], 600.0, {}, ((100.0, 500.0, 300.0),), names
    )
    labels = [s["label"] for s in plan["segments"] if s["kind"] == "closeup"]
    assert labels[:2] == [storyboard.BIOLOGICAL_ID, "vessel"]


def test_biological_sounds_are_claimed_for_their_section() -> None:
    found = [{"start_s": 0.0, "crackle": None, "sounds": [contoured(100, 0.01, 0.8)]}]
    assert storyboard.BIOLOGICAL in storyboard.attribute([SECTION], found, {})[0]


def short(t0: float, lo: float = 500, hi: float = 700) -> dict[str, Any]:
    return sound(t0, lo=lo, hi=hi, length=0.3)


def test_a_one_off_short_sound_is_not_showable() -> None:
    row = short(10)
    assert not storyboard.showable(row, [row])


def test_long_sounds_need_no_repeats() -> None:
    row = sound(10, length=1.5)
    assert storyboard.showable(row, [row])


def test_short_sounds_show_once_confidently_repeated() -> None:
    row = short(10)
    pool = [row, *[short(10 + 20 * i) for i in range(1, 7)]]
    assert storyboard.confident_repeats(row, pool) == 6
    assert storyboard.showable(row, pool)


def test_five_repeats_is_not_enough() -> None:
    row = short(10)
    pool = [row, *[short(10 + 20 * i) for i in range(1, 6)]]
    assert not storyboard.showable(row, pool)


def test_repeats_must_match_in_pitch_and_be_separate_in_time() -> None:
    row = short(10)
    wrong_pitch = [short(10 + 20 * i, lo=2000, hi=2600) for i in range(1, 9)]
    burst_of_echoes = [short(11 + 0.5 * i) for i in range(1, 9)]
    assert storyboard.confident_repeats(row, [row, *wrong_pitch]) == 0
    assert storyboard.confident_repeats(row, [row, *burst_of_echoes]) <= 1


def test_repeated_bursts_are_shown_and_one_offs_are_not() -> None:
    bursts = [{**burst(10.0 + 20 * i, 50 - i), "t1": 10.3 + 20 * i, "band": 3} for i in range(8)]
    assert storyboard.pick_closeups(SECTION, [], bursts, [])[-1]["label"] == "click"
    assert storyboard.pick_closeups(SECTION, [], bursts[:2], []) == []


def test_a_model_count_overrides_the_looser_match() -> None:
    row = {**short(10), "confirmed_repeats": 2}
    pool = [row, *[short(10 + 20 * i) for i in range(1, 9)]]
    assert not storyboard.showable(row, pool)
    assert storyboard.showable({**row, "confirmed_repeats": 7}, pool)


def test_candidates_compare_only_like_with_like() -> None:
    anchor, twin, other = short(10), short(40), short(70, lo=3000, hi=3500)
    anchors, boxes, groups = storyboard.repeat_candidates(
        [SECTION], [anchor], [], [anchor, twin, other]
    )
    assert anchors == [anchor]
    assert len(groups) == 1
    assert len(groups[0]["others"]) == 1
    assert boxes[groups[0]["others"][0]]["t0"] == 40


def test_named_and_biological_never_show_the_same_moment_twice() -> None:
    song = contoured(110, 0.01, 0.8, peak=30, length=2.0, lo=500, hi=900)
    plan = storyboard.build_plan(
        [SECTION], [song], [], [song], 600.0, {"humpback": [(100.0, 150.0)]}
    )
    labels = [s["label"] for s in plan["segments"] if s["kind"] == "closeup"]
    assert labels.count("humpback") == 1
    assert storyboard.BIOLOGICAL_ID not in labels


def test_short_clear_sounds_are_checked_even_when_bursts_are_plentiful() -> None:
    clear_short = short(10)
    bursts = [{**burst(20.0 + i, 90 - i), "t1": 20.05 + i} for i in range(40)]
    anchors, _, _ = storyboard.repeat_candidates([SECTION], [clear_short], bursts, [clear_short])
    assert clear_short in anchors


def test_uncertainty_may_only_be_mentioned_twice() -> None:
    plan, _ = plan_and_facts()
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
    plan, _ = plan_and_facts()
    script = clean(plan)
    script["s1"] = "What comes next will surprise you completely here."
    assert any("bait" in i for i in storyboard.script_issues(script, plan))


def test_a_filler_phrase_in_three_segments_is_reported() -> None:
    plan, _ = plan_and_facts()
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
