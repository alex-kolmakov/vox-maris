"""Sections, the video plan, facts and the script checks. Nothing here needs a model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from voxmaris import storyboard
from voxmaris.sections import Section


def chunk(minutes: int, start: float = 0.0, level: float = 0.0) -> dict[str, Any]:
    edges = list(np.geomspace(10, 7600, 97))
    return {
        "start_s": start,
        "sounds": [],
        "percussive": [],
        "short_times": [],
        "soundscape": {"edges": edges, "db": [[level] * 96 for _ in range(minutes * 6)]},
    }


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


def test_vessel_must_be_hedged_in_the_script() -> None:
    plan = simple_plan()
    allowed = frozenset({"vessel", "boat"})
    script = clean(plan)
    script["s1"] = "A boat passes through this whole stretch."
    assert any("say possibly" in i for i in storyboard.script_issues(script, plan, allowed))
    script["s1"] = "This is possibly a boat passing through here."
    assert storyboard.script_issues(script, plan, allowed) == []


def test_possible_whales_must_be_hedged() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1"] = "A fin pulse right here in this stretch."
    issues = storyboard.script_issues(script, plan, frozenset({"fin", "whale"}))
    assert any("say possibly" in i for i in issues)


def short(t0: float, lo: float = 500, hi: float = 700) -> dict[str, Any]:
    return sound(t0, lo=lo, hi=hi, length=0.3)


def test_bait_is_rejected() -> None:
    plan = simple_plan()
    script = clean(plan)
    script["s1"] = "What comes next will surprise you completely here."
    assert any("bait" in i for i in storyboard.script_issues(script, plan))


def test_lines_may_not_claim_what_nobody_knows() -> None:
    plan = {"segments": [{"id": "x_line", "words": 20}]}
    issues = storyboard.script_issues({"x_line": "Nobody knows what made this sound."}, plan)
    assert any("you cannot know what other people know" in issue for issue in issues)
    assert not storyboard.script_issues({"x_line": "This tool could not name it."}, plan)


def test_blue_water_is_not_a_blue_whale() -> None:
    from voxmaris.storyboard import _hedge_issues  # noqa: PLC0415

    def issues(text: str) -> list[str]:
        return _hedge_issues("h", text.lower().split(), text)

    assert not issues("Dim blue water where sunlight fades")
    assert issues("A blue whale is calling") and not issues("Possibly a blue whale")
