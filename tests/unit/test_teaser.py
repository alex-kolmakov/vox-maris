"""The one-minute teaser: honest counts, recognised rows only, metadata said as given."""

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


def kinds(result: dict[str, Any]) -> list[str]:
    return [s["kind"] for s in result["segments"]]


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


def test_depth_is_said_in_words_with_its_zone() -> None:
    assert teaser.depth_words(900) == {
        "depth": "about nine hundred metres down",
        "zone": "the twilight zone, where almost no sunlight reaches",
    }
    assert teaser.depth_words(14)["zone"].startswith("the sunlit zone")
    assert teaser.depth_words(1500)["zone"].startswith("the midnight zone")
    assert teaser.depth_words(1500)["depth"] == "about one thousand five hundred metres down"


def test_only_known_metadata_fields_are_kept() -> None:
    meta = teaser.read_meta(
        {"place": "Pier", "lat": "77.5", "depth_m": 6, "secret": "x", "note": ""}
    )
    assert meta == {"place": "Pier", "lat": 77.5, "depth_m": 6.0}


def test_without_metadata_there_is_no_prelude() -> None:
    assert kinds(plan(calls())) == ["intro", "found", "row", "cta"]


def test_metadata_opens_with_where_and_how_deep() -> None:
    result = plan(calls(), meta=MONTEREY)
    assert kinds(result)[0] == "prelude"
    facts = result["segments"][0]["facts"]
    assert facts["place"] == "Smooth Ridge, Monterey Bay"
    assert facts["zone"] == "the twilight zone, where almost no sunlight reaches"
    depth_only = plan(calls(), meta={"depth_m": 14})
    assert kinds(depth_only)[0] == "prelude"
    assert "place" not in depth_only["segments"][0]["facts"]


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


def test_shrimp_and_vessels_get_rows_with_their_own_clips() -> None:
    result = plan(calls(), passages=[(600.0, 900.0, 700.0)], names=[[SHRIMP, VESSEL]])
    labels = [r["label"] for r in rows(result)]
    assert labels[:2] == ["snapping_shrimp", "vessel"]
    boat = rows(result)[1]["examples"][0]
    assert boat["t0"] >= 600.0 and boat["t1"] <= 900.0
    assert {"shrimp", "vessel"} <= set(build_teaser_facts(result)["allowed_source_words"])


def test_examples_never_come_from_inside_a_boat_passage() -> None:
    result = plan(calls((100, 300, 700)), passages=[(50.0, 400.0, 120.0)], names=[[VESSEL]])
    unnamed = next(r for r in rows(result) if r["label"] == "")
    assert all(not 50.0 <= c["t0"] <= 400.0 for c in unnamed["examples"])
    assert not 50.0 <= result["segments"][0]["clip"]["t0"] <= 400.0


def test_capped_clicks_are_counted_as_at_least() -> None:
    full = [burst(t * 0.1) for t in range(BAND_KEEP_PER_CHUNK * 2)]
    result = plan([], bursts=full)
    assert result["capped"]
    found = next(s for s in result["segments"] if s["kind"] == "found")
    assert found["facts"]["separate_sounds_found"].startswith("at least")
    assert not plan(calls(), bursts=full[:10])["capped"]


def test_busy_stretches_appear_only_when_sounds_crowd_together() -> None:
    three = [
        Section(n, a, a + 400.0, a + 50.0, (Difference("clicks", 1.0),), 1.0)
        for n, a in ((1, 0.0), (2, 400.0), (3, 800.0))
    ]
    even = calls((100, 200, 500, 600, 900, 1000))
    assert "parts" not in kinds(plan(even, sections=three))
    crowded = calls((100, 500, *range(810, 1190, 20)))
    parts = next(s for s in plan(crowded, sections=three)["segments"] if s["kind"] == "parts")
    assert "times as many sounds a minute" in parts["facts"]["busy_stretches"]
    assert len(parts["examples"]) == 1
    assert 800.0 <= parts["examples"][0]["t0"] < 1200.0


def test_the_template_covers_every_spoken_beat_without_digits() -> None:
    result = plan(calls(), meta=MONTEREY, passages=[(600.0, 900.0, 700.0)], names=[[VESSEL]])
    script = template_script(result)
    assert set(script) == {s["id"] for s in result["segments"] if s["words"]}
    assert all(line.strip() and not re.search(r"\d", line) for line in script.values())
    assert "twilight zone" in script["m_prelude"]
