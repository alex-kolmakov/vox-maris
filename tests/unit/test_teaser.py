"""The one-minute teaser: honest counts, recognised rows only, metadata said as given."""

from __future__ import annotations

import re
from typing import Any

from voxmaris import teaser
from voxmaris.sections import Section
from voxmaris.storyboard import VESSEL
from voxmaris.teaser import build_teaser, template_script

ONE = [Section(1, 0.0, 1200.0, 100.0)]
CALL = {"rough_share": 0.0, "range_octaves": 0.8, "reversals": 1, "tonal_frames": 1.0}
MONTEREY = {"place": "Smooth Ridge, Monterey Bay", "lat": 36.71, "lon": -122.19, "depth_m": 900}


def row(t0: float, *, lo: float = 500, hi: float = 900, length: float = 2.0, **extra: Any) -> dict[str, Any]:  # fmt: skip
    return {"t0": t0, "t1": t0 + length, "f_lo": lo, "f_hi": hi, "peak_db": 30.0, "scale": "MAIN", "clear": True, **extra}  # fmt: skip


def burst(t0: float) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + 0.02, "f_lo": 2000.0, "f_hi": 3000.0, "peak_db": 20.0, "score": 1.0, "band": 3}  # fmt: skip


def calls(at: tuple[float, ...] = (100, 300, 500)) -> list[dict[str, Any]]:
    return [row(t, contour=CALL) for t in at]


def plan(clear: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return build_teaser(
        kw.get("sections", ONE), clear, kw.get("bursts", []), kw.get("every", clear),
        kw.get("runs", {}), kw.get("passages", []), kw.get("names", [[]] * len(kw.get("sections", ONE))),
        1200.0, kw.get("meta"),
    )  # fmt: skip


def rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in result["segments"] if s["kind"] == "row"]


def test_counts_are_said_in_words_and_never_rounded_up() -> None:
    assert teaser.about_words(7868) == "more than seven thousand"
    assert teaser.about_words(668) == "more than six hundred"
    assert teaser.about_words(300) == "three hundred"
    assert teaser.about_words(45) == "more than forty"
    assert teaser.about_words(12) == "twelve"
    assert teaser.at_least(7868, capped=True) == "more than seven thousand"
    assert teaser.at_least(600, capped=True) == "at least six hundred"
    assert teaser.at_least(600, capped=False) == "six hundred"
    assert not any(ch.isdigit() for n in (3, 99, 101, 12345) for ch in teaser.about_words(n))


def test_unrecognised_sounds_get_no_category_name() -> None:
    only = rows(plan(calls()))
    assert len(only) == 1
    assert only[0]["label"] == ""
    assert only[0]["facts"]["this_row"] == "sounds no detector recognised"
    screen = plan(calls())["rows"][0]["screen"]
    assert screen == "Not recognised"


def test_each_recognised_source_gets_a_row_only_when_its_claim_survived() -> None:
    song = [row(t, lo=300, hi=900, length=2.0) for t in (110, 130)]
    runs = {"humpback": [(100.0, 150.0)]}
    dropped = plan([*song, *calls((400, 600, 800))], runs=runs)
    assert all(r["label"] != "humpback" for r in rows(dropped))
    kept = plan([*song, *calls((400, 600, 800))], runs=runs, names=[["humpback whale song"]])
    named = next(r for r in rows(kept) if r["label"] == "humpback")
    assert named["facts"]["this_row"] == "probably humpback whale song"
    assert named["facts"]["how_often"] == "once"  # counted in times, not "stretches"
    assert kept["rows"][0]["detail"] == "1 time"
    assert 100.0 <= named["examples"][0]["t0"] <= 150.0
    unnamed = next(r for r in rows(kept) if r["label"] == "")
    assert all(not 100.0 <= c["t0"] <= 150.0 for c in unnamed["examples"])


def test_the_template_covers_every_spoken_beat_without_digits() -> None:
    result = plan(calls(), meta=MONTEREY, passages=[(600.0, 900.0, 700.0)], names=[[VESSEL]])
    script = template_script(result)
    assert set(script) == {s["id"] for s in result["segments"] if s["words"]}
    assert all(line.strip() and not re.search(r"\d", line) for line in script.values())
    assert "twilight zone" in script["m_prelude"]
