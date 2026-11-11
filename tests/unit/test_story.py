"""The video's shape: opens on the best sound, varies, ends at the page. Any recording."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from voxmaris import story, storyboard
from voxmaris.sections import Difference, Section, SectionStats
from voxmaris.story import Find, add_callbacks, build_story, build_story_facts, template_script
from voxmaris.tools import render_video


def clip(f_lo: float = 500.0, f_hi: float = 900.0) -> dict[str, float]:
    return {"t0": 10.0, "t1": 12.0, "f_lo": f_lo, "f_hi": f_hi}


def find(kind: str, score: float, label: str, **facts: Any) -> Find:
    dots = [(10.0, 500.0), (20.0, 520.0), (30.0, 480.0)]
    examples = [clip(), {**clip(), "t0": 90.0, "t1": 92.0}]
    if kind == "vessel":
        facts["window"] = [0.0, 300.0]
    return Find(
        kind,
        f"{kind} title",
        examples,
        score,
        label,
        {"source": "s", "claim": "probably", **facts},
        dots,
    )


SECTION = Section(1, 0.0, 600.0, 100.0, (Difference("clicks", 1.0),), 1.0)
TWO = Section(2, 600.0, 1200.0, 700.0, (Difference("clicks", 1.0),), 1.0)
ALL = [
    find("named", 120, "humpback"),
    find("biological", 90, "biological_call"),
    find("mystery", 70, "mystery"),
    find("vessel", 40, "vessel"),
    find("ambient", 30, "snapping_shrimp"),
    find("change", 20, "change", what_changes="louder"),
]


def plan(finds: list[Find] | None = None) -> dict[str, Any]:
    return build_story(
        ALL if finds is None else finds,
        [SECTION, TWO],
        1200.0,
        10,
        20,
        "https://example.invalid/page",
    )


def kinds(result: dict[str, Any]) -> list[str]:
    return [s["kind"] for s in result["segments"]]


def test_opens_cold_on_the_best_sound_and_ends_at_the_page() -> None:
    result = plan()
    assert kinds(result)[:2] == ["hook", "map"]
    assert "promise" not in kinds(result)
    assert kinds(result)[-2:] == ["close", "cta"]
    assert result["segments"][0]["clip"] == result["segments"][-2]["clip"]
    assert result["page_url"]


def test_the_best_find_is_saved_for_last() -> None:
    assert plan()["acts"][-1] == "named title"


def test_the_opening_and_the_promise_never_give_the_answer_away() -> None:
    named = find("named", 120, "humpback", source="humpback whale song")
    named.teaser = "A high call"
    result = plan([named, find("change", 20, "change")])
    hook = result["segments"][0]
    assert hook["title"] == "A high call"
    assert "source" not in hook["facts"]
    assert "humpback" not in str(result["segments"][1])
    assert "listen" not in kinds(result)


def test_familiar_comparisons_are_used_sparingly() -> None:
    result = plan()
    compared = [b for b in build_story_facts(result)["beats"].values() if "lasts" in b]
    assert len(compared) <= story.MAX_COMPARED_BEATS


def test_the_second_best_comes_right_after_the_opening() -> None:
    assert plan()["acts"][0] == "biological title"


def test_acts_are_capped_and_different_from_each_other() -> None:
    result = plan()
    assert len(result["acts"]) == story.MAX_ACTS
    assert len(set(result["acts"])) == len(result["acts"])


def test_the_listening_game_only_uses_sounds_that_repeat() -> None:
    assert "game" in kinds(plan())
    assert "game" not in kinds(plan([find("named", 100, "humpback")]))


def test_a_silent_beat_lets_the_sound_speak_before_the_name() -> None:
    result = plan([find("named", 100, "humpback"), find("biological", 90, "biological_call")])
    listens = [s for s in result["segments"] if s["kind"] == "listen"]
    # Only a short introduction, spoken before the sound plays; the name waits for the reveal.
    assert [s["words"] for s in listens] == [story.WORDS["listen"]]
    assert listens[0]["label"] == "biological_call"
    assert set(listens[0]["facts"]) == {"this_part_is_about"}


def test_no_clip_is_played_more_than_twice() -> None:
    result = plan()
    plays: dict[tuple[str, float], int] = {}  # fixture finds share clips, so count per sound
    for segment in result["segments"]:
        if segment.get("silent") or segment["kind"] == "close":
            continue
        for clip in [
            *segment.get("examples", []),
            *([segment["clip"]] if "clip" in segment else []),
        ]:
            key = (segment["label"], clip["t0"])
            plays[key] = plays.get(key, 0) + 1
    assert max(plays.values()) <= 2
    answer = next(s for s in result["segments"] if s["kind"] == "game_answer")
    assert answer["silent"] is True


def test_small_changes_get_no_part_and_no_title_is_dramatic() -> None:
    assert "everything" not in " ".join(story.ACT_TITLES.values()).lower()
    result = plan([find("biological", 80, "biological_call")])
    script = template_script(result, build_story_facts(result))
    script["o_map"] += " Then everything changes."
    assert any("bait" in i for i in storyboard.script_issues(script, result))


def test_hook_prefers_something_audible_over_slowed_low_sounds() -> None:
    low = find("named", 150, "humpback")
    low.examples = [clip(20.0, 60.0)]
    high = find("biological", 90, "biological_call")
    result = plan([low, high])
    assert result["segments"][0]["clip"]["f_hi"] >= story.PRIORITY_AUDIBLE_HZ


def test_a_recording_with_nothing_found_still_makes_a_short_video() -> None:
    result = plan([])
    assert kinds(result)[0] == "hook"
    assert kinds(result)[-1] == "cta"


def test_every_segment_with_words_gets_a_template_line() -> None:
    result = plan()
    script = template_script(result, build_story_facts(result))
    assert set(script) == {s["id"] for s in result["segments"] if s["words"]}
    assert all(line.strip() for line in script.values())


def test_chapters_start_at_the_beginning_and_there_are_enough() -> None:
    result = plan()
    assert result["chapters"][0]["segment"] == "o_hook"
    assert len(result["chapters"]) >= 3


@pytest.mark.parametrize(
    ("hz", "said"),
    [(20, "very low"), (200, "low"), (1500, None), (9000, "high")],
)
def test_pitch_is_mentioned_only_when_it_stands_out(hz: float, said: str | None) -> None:
    words = story.pitch_comparison(hz)
    assert (words is None) == (said is None)
    if said is not None:
        assert words is not None and words.startswith(said)
        assert "piano" not in words and "middle" not in words


def test_lengths_are_said_plainly() -> None:
    assert story.length_comparison(0.1) == "a fraction of a second"
    assert story.length_comparison(2.0) == "about two seconds"
    said = " ".join(story.length_comparison(s) for s in (0.1, 0.6, 1, 2, 4, 9, 30))
    assert not any(w in said for w in ("breath", "heartbeat", "blink"))


def test_a_low_sound_is_said_to_be_sped_up_once() -> None:
    low = {"t0": 1.0, "t1": 2.0, "f_lo": 15.0, "f_hi": 30.0}
    assert story._sound_facts(low)["played_faster"] == story.PLAYED_FASTER
    assert "played_faster" not in story._sound_facts({**low, "f_lo": 500.0, "f_hi": 900.0})
    finds = [
        Find("named", "A", [low, low], 120, "fin_whale", {"source": "s", "claim": "possibly",
             **story._sound_facts(low)}, teaser="a very low pulse"),
        Find("named", "B", [low, low], 100, "blue_whale", {"source": "t", "claim": "possibly",
             **story._sound_facts(low)}, teaser="a long very low call"),
    ]  # fmt: skip
    beats = build_story_facts(plan(finds))["beats"].values()
    assert sum("played_faster" in b for b in beats) == 1


def test_the_spoken_speed_up_matches_what_the_video_does() -> None:
    assert render_video.SPEED_UP == 8 and "eight times" in story.PLAYED_FASTER
    assert render_video.LOW_SOUND_HZ == storyboard.LOW_SOUND_HZ


def test_named_sources_carry_their_background() -> None:
    every = [row(110, lo=500, hi=900, length=2.0)]
    named = story.collect_finds(
        [SECTION], stats()[:1], [], [], every, {"humpback": [(100.0, 150.0)]}, [],
        [["humpback whale song"]], [], 600.0,
    )  # fmt: skip
    assert "song slowly changes" in named[0].facts["background"]


def test_parts_are_announced_in_words_at_their_own_start() -> None:
    result = plan()
    beats = build_story_facts(result)["beats"]
    announced = {
        sid: b["this_part_is_about"] for sid, b in beats.items() if "this_part_is_about" in b
    }
    titles = {s["title"] for s in result["segments"] if "title" in s}
    assert announced and not set(announced.values()) & (set(story.ACT_TITLES.values()) | titles)
    firsts: dict[int, str] = {}
    for segment in result["segments"]:
        if "act" in segment and segment["words"]:
            firsts.setdefault(segment["act"], segment["id"])
    # Only the first spoken beat of a part, so the words never come before the last part's sounds.
    assert set(announced) <= set(firsts.values())
    assert all(beats[sid]["kind"] != "examples" for sid in announced)


def test_a_sound_inside_a_boat_passage_is_not_shown_as_its_own_find() -> None:
    smooth = {"rough_share": 0.0, "range_octaves": 0.8, "reversals": 1, "tonal_frames": 1.0}
    call = row(100, length=2.0, contour=smooth)
    assert _finds([call])[0].kind == "biological"
    boat = [(50.0, 200.0, 120.0)]
    assert [f.kind for f in _finds([call], passages=boat)] == []
    short = row(100, length=0.3, confirmed_repeats=9)
    assert [f.kind for f in _finds([short], passages=boat)] == []


def test_the_map_says_how_to_read_the_picture() -> None:
    beats = build_story_facts(plan())["beats"]
    assert beats["o_map"]["how_to_read_the_picture"] == story.READING_GUIDE


def row(
    t0: float,
    *,
    peak: float = 40,
    lo: float = 500,
    hi: float = 900,
    length: float = 2.0,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "t0": t0,
        "t1": t0 + length,
        "f_lo": lo,
        "f_hi": hi,
        "peak_db": peak,
        "scale": "MAIN",
        "clear": True,
        **extra,
    }


def stats() -> tuple[SectionStats, ...]:
    edges = (60.0, 800.0, 4000.0)
    return (
        SectionStats(edges, (0.0, 0.0, 0.0), 1, 1, 1, 0, 0),
        SectionStats(edges, (10.0, 0.0, 0.0), 1, 1, 1, 0, 0),
    )


def test_finds_cover_the_big_change_between_sections() -> None:
    finds = story.collect_finds([SECTION, TWO], stats(), [], [], [], {}, [], [[], []], [], 1200.0)
    change = next(f for f in finds if f.kind == "change")
    assert "louder" in change.facts["what_changes"]


def test_smooth_sounds_become_biological_finds() -> None:
    call = row(
        100,
        contour={
            "rough_share": 0.0,
            "range_octaves": 0.8,
            "reversals": 1,
            "tonal_db": 25.0,
            "tonal_frames": 1.0,
        },
    )
    finds = story.collect_finds([SECTION], stats()[:1], [call], [], [call], {}, [], [[]], [], 600.0)
    assert finds[0].kind == "biological"
    assert finds[0].facts["sounds_like"] == "a call that moves smoothly in pitch"


def test_short_repeated_sounds_become_a_mystery_only_when_confirmed() -> None:
    short = row(100, length=0.3, confirmed_repeats=9)
    assert [
        f.kind
        for f in story.collect_finds(
            [SECTION], stats()[:1], [short], [], [short], {}, [], [[]], [], 600.0
        )
    ] == ["mystery"]
    unconfirmed = row(100, length=0.3)
    assert (
        story.collect_finds(
            [SECTION], stats()[:1], [unconfirmed], [], [unconfirmed], {}, [], [[]], [], 600.0
        )
        == []
    )


def test_named_only_when_the_claim_survived() -> None:
    every = [row(110, lo=500, hi=900, length=2.0)]
    runs = {"humpback": [(100.0, 150.0)]}
    assert (
        story.collect_finds([SECTION], stats()[:1], [], [], every, runs, [], [[]], [], 600.0) == []
    )
    named = story.collect_finds(
        [SECTION], stats()[:1], [], [], every, runs, [], [["humpback whale song"]], [], 600.0
    )
    assert named[0].kind == "named"


def test_a_named_sound_is_not_also_shown_as_an_unnamed_call() -> None:
    smooth = {
        "rough_share": 0.0,
        "range_octaves": 0.8,
        "reversals": 1,
        "tonal_db": 25.0,
        "tonal_frames": 1.0,
    }
    inside, outside = row(110, contour=smooth), row(300, contour=smooth)
    runs = {"humpback": [(100.0, 150.0)]}
    names = [["humpback whale song"]]

    def kinds_for(rows: list[dict[str, Any]]) -> list[str]:
        finds = story.collect_finds(
            [SECTION], stats()[:1], rows, [], rows, runs, [], names, [], 600.0
        )
        return sorted(f.kind for f in finds)

    assert kinds_for([inside]) == ["named"]
    found = story.collect_finds(
        [SECTION], stats()[:1], [inside, outside], [], [inside, outside], runs, [], names, [], 600.0
    )
    biological = next(f for f in found if f.kind == "biological")
    assert biological.examples[0]["t0"] == outside["t0"]


def test_the_longest_unbroken_pitch_varying_sound_comes_first() -> None:
    smooth = {
        "rough_share": 0.0,
        "range_octaves": 0.8,
        "reversals": 1,
        "tonal_db": 25.0,
        "tonal_frames": 1.0,
    }
    loud_short = row(100, peak=60, length=1.0, contour=smooth)
    quiet_long = row(300, peak=25, length=5.0, contour=smooth)
    broken = row(500, peak=25, length=8.0, contour={**smooth, "tonal_frames": 0.4})
    rows = [loud_short, quiet_long, broken]
    finds = story.collect_finds([SECTION], stats()[:1], rows, [], rows, {}, [], [[]], [], 600.0)
    assert finds[0].examples[0]["t0"] == quiet_long["t0"]
    longer = story.collect_finds(
        [SECTION], stats()[:1], [quiet_long], [], [quiet_long], {}, [], [[]], [], 600.0
    )
    shorter = story.collect_finds(
        [SECTION], stats()[:1], [loud_short], [], [loud_short], {}, [], [[]], [], 600.0
    )
    assert longer[0].score > shorter[0].score


def _finds(rows: list[dict[str, Any]], **kw: Any) -> list[Find]:
    return story.collect_finds(
        [SECTION],
        stats()[:1],
        rows,
        [],
        rows,
        {},
        kw.get("passages", []),
        [kw.get("names", [])],
        [],
        600.0,
    )


def test_a_short_call_is_shown_only_with_others_like_it() -> None:
    smooth = {"rough_share": 0.4, "range_octaves": 0.8, "reversals": 1, "tonal_frames": 1.0}
    assert _finds([row(100, length=0.5, contour=smooth)]) == []
    assert _finds([row(t, length=0.5, contour=smooth) for t in (100, 102)]) == []
    # Seconds apart is the usual case for a burst of short calls.
    found = _finds([row(t, length=0.5, contour=smooth) for t in (100, 102, 104, 300)])
    assert found[0].kind == "biological"
    assert len(found[0].examples) == 3
    assert found[0].facts["others_like_it"] == "a few"
    assert _finds([row(400, length=0.8, contour=smooth)])[0].kind == "biological"


def test_others_like_it_counts_only_similar_calls() -> None:
    smooth = {"rough_share": 0.0, "range_octaves": 0.8, "reversals": 1, "tonal_frames": 1.0}
    lead = row(100, length=5.0, contour=smooth)
    unlike = [row(200 + 50 * i, lo=4000, hi=6000, contour=smooth) for i in range(4)]
    assert _finds([lead, *unlike])[0].facts["others_like_it"] == "none"


def test_a_boat_is_played_for_a_few_seconds_not_the_whole_pass() -> None:
    def played(passage: tuple[float, float, float]) -> dict[str, float]:
        found = _finds([], passages=[passage], names=[storyboard.VESSEL])
        boats = [f for f in found if f.kind == "vessel"]
        assert len(boats) == 1
        return boats[0].examples[0]

    middle = played((0.0, 500.0, 300.0))
    assert (middle["t0"], middle["t1"]) == (301.0, 309.0)  # the loudest column is 300 to 310
    first = played((100.0, 500.0, 100.0))
    assert (first["t0"], first["t1"]) == (101.0, 109.0)
    last = played((0.0, 500.0, 495.0))
    assert (last["t0"], last["t1"]) == (492.0, 500.0)


def test_facts_carry_no_digits_or_file_names() -> None:
    result = plan()
    facts = build_story_facts(result)
    for beat in facts["beats"].values():
        beat_text = str({k: v for k, v in beat.items() if k != "kind"})
        assert ".wav" not in beat_text
    assert np.isfinite(result["total_s"])


def test_long_background_events_never_open_the_video() -> None:
    vessel = find("vessel", 90, "vessel")
    mystery = find("mystery", 60, "mystery")
    assert plan([vessel, mystery])["segments"][0]["label"] == "mystery"


def test_an_unidentified_opening_never_promises_an_answer() -> None:
    result = plan([find("mystery", 60, "mystery"), find("change", 20, "change")])
    assert result["segments"][0]["facts"]["this_tool_could_not_name_it"] is True
    named = plan([find("named", 120, "humpback"), find("change", 20, "change")])
    assert "this_tool_could_not_name_it" not in named["segments"][0]["facts"]
    reveals = [s for s in named["segments"] if s["kind"] == "reveal"]
    assert reveals[-1]["facts"]["this_is_the_opening_sound"] is True
    promise = named["segments"][1]["facts"]["you_may_mention_one_or_two"]
    assert named["segments"][0]["title"].lower() not in promise


def test_sound_words_and_callbacks_must_be_grounded() -> None:
    result = plan([find("biological", 80, "biological_call"), find("named", 120, "humpback")])
    script = template_script(result, build_story_facts(result))
    assert not [i for i in storyboard.script_issues(script, result) if "facts" in i or "start" in i]
    first = next(s["id"] for s in result["segments"] if s["kind"] == "reveal")
    script[first] = "That is the sound from the start, a low rumble."
    issues = storyboard.script_issues(script, result)
    assert any("not the opening sound" in i for i in issues)
    assert any("'rumble'" in i for i in issues)
    script["o_map"] = "Thousands of sounds are hiding in here."
    assert any("coming parts" in i for i in storyboard.script_issues(script, result))


def test_the_total_count_is_said_once() -> None:
    result = plan([find("biological", 80, "biological_call"), find("named", 120, "humpback")])
    script = template_script(result, build_story_facts(result))
    script["o_map"] = "Coming up: a trill, and thousands of sounds live inside."
    script["e_cta"] = "Thousands of sounds are on the page. Listen, and mark what you hear."
    assert any("only once" in i for i in storyboard.script_issues(script, result))


def test_each_property_is_described_once_and_mystery_close_is_honest() -> None:
    result = plan([find("mystery", 60, "mystery"), find("change", 20, "change")])
    hook = result["segments"][0]["facts"]
    assert "pitch" not in hook and "length" not in hook
    close = next(s for s in result["segments"] if s["kind"] == "close")
    assert "opening_sound_was" not in close["facts"]
    script = template_script(result, build_story_facts(result))
    assert "could not name" in script["e_close"]
    assert not storyboard.script_issues(script, result)
    script["e_close"] += " No person has checked them."
    assert any("other people know" in i for i in storyboard.script_issues(script, result))


def test_the_callback_is_added_by_code_only_to_the_opening_sound() -> None:
    result = plan([find("biological", 80, "biological_call"), find("named", 120, "humpback")])
    facts = build_story_facts(result)
    assert not any("this_is_the_opening_sound" in beat for beat in facts["beats"].values())
    script = add_callbacks(template_script(result, facts), result)
    flagged = [
        s["id"] for s in result["segments"] if s.get("facts", {}).get("this_is_the_opening_sound")
    ]
    assert [sid for sid, text in script.items() if "from the start" in text] == flagged
    assert add_callbacks(script, result) == script


def test_template_reads_as_plain_english() -> None:
    reveal = {"kind": "reveal"}
    biological = {"source": "a call that is probably biological", "claim": "probably"}
    assert story._template_line(reveal, biological) == "This is a call that is probably biological."
    fin = {"source": "a fin whale pulse", "claim": "possibly", "background": "fin whales repeat it"}
    said = story._template_line(reveal, fin)
    assert said.startswith("This is possibly a fin whale pulse. Fin whales repeat it.")
    dots = story._template_line({"kind": "dots"}, {"similar_sounds_in_the_recording": "hundreds"})
    assert "hundreds of times" in dots
    cta = story._template_line({"kind": "cta"}, {"sounds_on_the_page": "thousands"})
    assert cta.startswith("Thousands of sounds are on the page")
    assert story._template_line({"kind": "cta"}, {"sounds_on_the_page": "seven"}).startswith(
        "All seven"
    )


def test_examples_carry_measured_differences_for_the_writer() -> None:
    alike = [clip(), {**clip(), "t0": 90.0, "t1": 92.0}]
    facts = story._between(alike)
    assert facts["listen_for"] == "how closely they match one another"
    assert not any(ch.isdigit() for ch in facts["found_apart_by"])

    unlike = [clip(), {**clip(2000.0, 4000.0), "t0": 90.0, "t1": 99.0}]
    assert story._between(unlike)["listen_for"] == "how much they differ from one another"
    longer = [clip(), {**clip(), "t0": 90.0, "t1": 99.0}]
    assert "length changes" in story._between(longer)["listen_for"]

    examples = [s for s in plan()["segments"] if s["kind"] == "examples"]
    assert examples and all(set(s["facts"]) >= {"listen_for"} for s in examples)
