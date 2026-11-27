"""A one-minute teaser for any recording.

Where it was made (when the uploader's metadata says), its busiest seconds, what the detectors
and models recognised with the clearest example of each, what nothing recognised, and the busy
stretches when sounds clearly cluster in time. Every choice is a rule over measured sounds.

Sounds no detector recognised get no category name: shape labels put a whale's low moan under
"clicks" and a live call under "noise", so they are shown only as "not recognised".
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from voxmaris.detection import BAND_KEEP_PER_CHUNK
from voxmaris.sections import Section
from voxmaris.storyboard import (
    LOW_SOUND_HZ,
    REG,
    SHRIMP,
    SHRIMP_ID,
    VESSEL,
    VESSEL_ID,
    _box,
    _centre,
    _matches_shape,
    contour_kind,
    show_grade,
    span_words,
    when_words,
)

INTRO_S = 5.0
SHRIMP_CLIP_S = 4.0
VESSEL_CLIP_S = 6.0
COLUMN_S = 10.0  # the vessel finder's column; its "loudest" is a column start
CHUNK_MINUTES = 10  # the finder keeps BAND_KEEP_PER_CHUNK bursts from every chunk this long
UNNAMED_EXAMPLES = 2
EXAMPLE_GAP_S = 30.0
EXAMPLE_S = (0.4, 8.0)
BUSY = 2.0  # a stretch is busy when it has this many times the median sounds per minute
MAX_BUSY_PARTS = 2
WORDS = {
    "prelude": 34,
    "prelude_dive": 16,
    "intro": 18,
    "found": 16,
    "row": 12,
    "parts": 20,
    "cta": 16,
}

# Ocean depth zones as NOAA names them. Only what is said here may be said about the depth.
DEPTH_ZONES = (
    (200.0, "the sunlit zone", "where sunlight still reaches"),
    (1000.0, "the twilight zone", "where almost no sunlight reaches"),
    (4000.0, "the midnight zone", "where no sunlight reaches at all"),
    (6000.0, "the abyss", "in permanent darkness"),
    (11000.0, "the deep trenches", "in permanent darkness"),
)
META_FIELDS = ("place", "lat", "lon", "depth_m", "date", "note", "position")

_SMALL = [
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _number(n: int) -> str:
    if n < len(_SMALL):
        return _SMALL[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_SMALL[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_SMALL[hundreds]} hundred" + (f" and {_number(rest)}" if rest else "")
    thousands, rest = divmod(n, 1000)
    return f"{_number(thousands)} thousand" + (f" {_number(rest)}" if rest else "")


def about_words(n: int) -> str:
    """A count said aloud without digits, never more than the truth."""
    if n < 20:
        return _SMALL[n]
    for unit, word in ((1000, "thousand"), (100, "hundred")):
        if n >= unit:
            lead = n // unit
            return f"{'more than ' if n % unit else ''}{_number(lead)} {word}"
    return f"{'more than ' if n % 10 else ''}{_number(n - n % 10)}"


def at_least(n: int, capped: bool) -> str:
    """A capped count is a floor: say so once, not "at least more than"."""
    words = about_words(n)
    return f"at least {words}" if capped and not words.startswith("more than") else words


def depth_words(depth_m: float) -> dict[str, str]:
    """The depth in words, and the zone it falls in with what that zone means for light."""
    rounded = int(round(depth_m, -2 if depth_m >= 300 else -1 if depth_m >= 30 else 0))
    zone = DEPTH_ZONES[-1]
    for bottom, name, light in DEPTH_ZONES:
        if depth_m < bottom:
            zone = (bottom, name, light)
            break
    return {"depth": f"about {_number(rounded)} metres down", "zone": f"{zone[1]}, {zone[2]}"}


def read_meta(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only the known fields, with numbers as numbers; anything else is ignored."""
    meta: dict[str, Any] = {}
    for key in META_FIELDS:
        value = raw.get(key)
        if value in (None, ""):
            continue
        meta[key] = float(value) if key in ("lat", "lon", "depth_m") else str(value)
    return meta


def _in_passage(row: dict[str, Any], passages: list[tuple[float, float, float]]) -> bool:
    return any(start <= row["t0"] <= end for start, end, _ in passages)


def _inside(row: dict[str, Any], spans: list[tuple[float, float]]) -> bool:
    return any(a <= row["t0"] and row["t1"] <= b for a, b in spans)


def _busiest(rows: list[dict[str, Any]], total_s: float) -> dict[str, float]:
    """The stretch with the most sounds starting in it, for the opening seconds."""
    starts = np.array([r["t0"] for r in rows]) if rows else np.array([0.0])
    bins = np.arange(0.0, max(total_s, INTRO_S) + INTRO_S, INTRO_S)
    counts, edges = np.histogram(starts, bins=bins)
    t0 = float(min(edges[int(np.argmax(counts))], max(0.0, total_s - INTRO_S)))
    return {"t0": t0, "t1": t0 + INTRO_S, "f_lo": 10.0, "f_hi": 1e9}


def _loudest_audible(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Heard as-is beats louder but sped up: below the low range loudness misled the marks."""
    shortest, longest = EXAMPLE_S
    fits = [r for r in rows if shortest <= r["t1"] - r["t0"] <= longest]
    return max(fits, key=lambda r: (r["f_hi"] >= LOW_SOUND_HZ, r["peak_db"]), default=None)


def _unnamed_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The clearest sounds nothing recognised: a clean call first, then a clearly different one."""
    calls = [r for r in rows if contour_kind(r) and show_grade(r) == "alone"]
    first = max(calls, key=lambda r: r["peak_db"], default=None) or _loudest_audible(rows)
    if first is None:
        return []
    others = [
        r
        for r in rows
        if abs(r["t0"] - first["t0"]) >= EXAMPLE_GAP_S
        and abs(np.log2(_centre(r) / _centre(first))) >= 1.0
    ]
    second = _loudest_audible(others)
    return [first, *([second] if second is not None else [])][:UNNAMED_EXAMPLES]


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


Row = dict[str, Any]


def _detector_rows(
    said: set[str],
    every: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
) -> tuple[list[Row], list[tuple[float, float]]]:
    """A row for each model detector that ran, and the stretches they claim."""
    rows: list[Row] = []
    claimed: list[tuple[float, float]] = []
    for key, items in runs.items():
        detector = REG[key]
        if detector.spoken not in said:
            continue
        inside = [r for r in every if _matches_shape(r, detector) and _inside(r, items)]
        best = _loudest_audible(inside) or max(inside, key=lambda r: r["peak_db"], default=None)
        if best is None:
            continue
        claimed += items
        rows.append(
            {
                "label": key,
                "spoken": f"{detector.claim} {detector.spoken}",
                "screen": detector.screen,
                "detail": _plural(len(items), "time", "times"),
                "said_detail": f"{about_words(len(items))} times" if len(items) != 1 else "once",
                "clips": [_box(best)],
            }
        )
    return rows, claimed


def _shrimp_row(sections: list[Section], names: list[list[str]]) -> Row:
    """The crackle, played from the longest part where it was named."""
    here = [s for s, n in zip(sections, names, strict=False) if SHRIMP in n]
    section = max(here, key=lambda s: s.end_s - s.start_s)
    t0 = max(section.start_s, min(section.ambience_s, section.end_s - SHRIMP_CLIP_S))
    floor = REG[SHRIMP_ID].min_closeup_hz or 2000.0
    return {
        "label": SHRIMP_ID,
        "spoken": f"probably {REG[SHRIMP_ID].spoken}",
        "screen": REG[SHRIMP_ID].screen,
        "detail": f"in {len(here)} of {len(sections)} parts",
        "said_detail": f"in {about_words(len(here))} of the "
        f"{about_words(len(sections))} parts of the recording",
        "clips": [{"t0": t0, "t1": t0 + SHRIMP_CLIP_S, "f_lo": floor, "f_hi": 1e9}],
    }


def _vessel_row(passages: list[tuple[float, float, float]]) -> Row:
    """The longest passage, centred on its loudest column."""
    start, end, loudest = max(passages, key=lambda p: p[1] - p[0])
    middle = loudest + COLUMN_S / 2
    t0 = max(start, min(middle - VESSEL_CLIP_S / 2, end - VESSEL_CLIP_S))
    low, high = REG[VESSEL_ID].band_hz or (20.0, 1000.0)
    several = len(passages) > 1
    return {
        "label": VESSEL_ID,
        "spoken": "possibly passing vessels" if several else "possibly a passing vessel",
        "screen": REG[VESSEL_ID].screen,
        "detail": _plural(len(passages), "pass", "passes"),
        "said_detail": f"{about_words(len(passages))} times" if several else "once",
        "clips": [{"t0": t0, "t1": t0 + VESSEL_CLIP_S, "f_lo": low, "f_hi": high}],
    }


def _unrecognised_row(
    clear: list[dict[str, Any]],
    claimed: list[tuple[float, float]],
    passages: list[tuple[float, float, float]],
    found: int,
    capped: bool,
) -> Row | None:
    unnamed = [r for r in clear if not _inside(r, claimed) and not _in_passage(r, passages)]
    examples = _unnamed_examples(unnamed)
    if not examples:
        return None
    rest = found - sum(1 for r in clear if _inside(r, claimed))
    return {
        "label": "",
        "spoken": "sounds no detector recognised",
        "screen": "Not recognised",
        "detail": f"{'at least ' if capped else ''}{rest:,} sounds",
        "said_detail": at_least(rest, capped),
        "clips": [_box(r) for r in examples],
    }


def _rows(
    sections: list[Section],
    clear: list[dict[str, Any]],
    every: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]],
    names: list[list[str]],
    found: int,
    capped: bool,
) -> list[Row]:
    """One row per thing a detector recognised, then one for everything nothing recognised."""
    said = {n for here in names for n in here}
    rows, claimed = _detector_rows(said, every, runs)
    if SHRIMP in said:
        rows.append(_shrimp_row(sections, names))
    if VESSEL in said and passages:
        rows.append(_vessel_row(passages))
    unrecognised = _unrecognised_row(clear, claimed, passages, found, capped)
    return [*rows, unrecognised] if unrecognised else rows


def _busy_parts(
    sections: list[Section], clear: list[dict[str, Any]], total_s: float
) -> list[dict[str, Any]]:
    """Stretches where clear sounds crowd together, named by when they are, not by what."""
    rates = []
    for section in sections:
        inside = [r for r in clear if section.start_s <= r["t0"] < section.end_s]
        minutes = max((section.end_s - section.start_s) / 60, 1.0)
        rates.append((section, inside, len(inside) / minutes))
    if len(rates) < 2:
        return []
    middle = float(np.median([rate for _, _, rate in rates]))
    busy = [r for r in rates if middle > 0 and r[2] >= BUSY * middle and r[1]]
    busy = sorted(busy, key=lambda r: -r[2])[:MAX_BUSY_PARTS]
    parts = []
    for section, inside, rate in sorted(busy, key=lambda r: r[0].start_s):
        sample = _loudest_audible(inside)
        if sample is not None:
            parts.append(
                {
                    "when": when_words(section.start_s, total_s),
                    "lasts": span_words(section.end_s - section.start_s),
                    "times_busier": about_words(int(rate / middle)),
                    "sample": _box(sample),
                }
            )
    return parts


def _prelude_segment(meta: dict[str, Any], dive: bool = False) -> dict[str, Any]:
    """With the AI dive the voice only says where: it ends before the camera goes under, and the
    depth is on screen, so the narrator neither describes the dive nor reads the depth."""
    depth = depth_words(meta["depth_m"]) if "depth_m" in meta and not dive else {}
    return {
        "id": "m_prelude",
        "kind": "prelude",
        "words": WORDS["prelude_dive" if dive else "prelude"],
        "facts": {**{k: meta[k] for k in ("place", "date", "note") if k in meta}, **depth},
    }


def _intro_segment(
    meta: dict[str, Any], opens_video: bool, busiest: dict[str, float], total_s: float
) -> dict[str, Any]:
    note = {"about_this_recording": meta["note"]} if "note" in meta and opens_video else {}
    return {
        "id": "i_intro",
        "kind": "intro",
        "words": WORDS["intro"],
        "clip": busiest,
        "facts": {
            **note,
            "recording_length": span_words(total_s),
            "playing_now": "the busiest few seconds of the recording",
        },
    }


def _found_segment(rows: list[Row], found: int, capped: bool) -> dict[str, Any]:
    return {
        "id": "i_found",
        "kind": "found",
        "words": WORDS["found"],
        "facts": {
            "separate_sounds_found": at_least(found, capped),
            "recognised": "; ".join(r["spoken"] for r in rows if r["label"])
            or "nothing that the detectors could name",
        },
    }


def _row_segment(number: int, row: Row) -> dict[str, Any]:
    return {
        "id": f"r{number}_row",
        "kind": "row",
        "words": WORDS["row"],
        "row": number - 1,
        "label": row["label"],
        "examples": row["clips"],
        "facts": {"this_row": row["spoken"], "how_often": row["said_detail"]},
    }


def _parts_segment(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "p_parts",
        "kind": "parts",
        "words": WORDS["parts"],
        "examples": [p["sample"] for p in parts],
        "labels": [f"{p['when']}: {p['times_busier']} times busier" for p in parts],
        "facts": {
            "busy_stretches": "; ".join(
                f"{p['when']}, for {p['lasts']}, about {p['times_busier']} times as many "
                "sounds a minute as usual"
                for p in parts
            ),
            "playing": "a sound from each busy stretch",
        },
    }


def _cta_segment(found: int, capped: bool) -> dict[str, Any]:
    return {
        "id": "e_cta",
        "kind": "cta",
        "words": WORDS["cta"],
        "facts": {
            "sounds_on_the_page": at_least(found, capped),
            "what_viewers_can_do": "listen to every sound, and mark what they think it is",
        },
    }


def build_teaser(
    sections: list[Section],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    every: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]],
    names: list[list[str]],
    total_s: float,
    meta: dict[str, Any] | None = None,
    page_url: str = "",
    dive: bool = False,
) -> dict[str, Any]:
    """The ordered list of what the viewer sees and hears."""
    meta = read_meta(meta or {})
    found = len(clear) + len(percussive)
    capped = len(percussive) >= BAND_KEEP_PER_CHUNK * max(1, round(total_s / 60 / CHUNK_MINUTES))
    rows = _rows(sections, clear, every, runs, passages, names, found, capped)
    placed = ("lat" in meta and "lon" in meta) or "depth_m" in meta
    away = [r for r in [*clear, *percussive] if not _in_passage(r, passages)]
    parts = _busy_parts(sections, clear, total_s)
    segments = [
        *([_prelude_segment(meta, dive)] if placed else []),
        _intro_segment(meta, not placed, _busiest(away, total_s), total_s),
        _found_segment(rows, found, capped),
        *(_row_segment(number, row) for number, row in enumerate(rows, start=1)),
        *([_parts_segment(parts)] if parts else []),
        _cta_segment(found, capped),
    ]
    chapters = [{"title": "Where", "segment": "m_prelude"}] if placed else []
    chapters.append({"title": "What was found", "segment": "i_found"})
    if parts:
        chapters.append({"title": "Busy stretches", "segment": "p_parts"})
    return {
        "total_s": total_s,
        "meta": meta,
        "note": " ".join(str(meta.get(k, "")) for k in ("place", "note")).strip(),
        "zones": [{"bottom_m": b, "name": z} for b, z, _ in DEPTH_ZONES],
        "sections": [
            {"number": s.number, "start_s": s.start_s, "end_s": s.end_s, "ambience_s": s.ambience_s}
            for s in sections
        ],
        "segments": segments,
        "chapters": chapters,
        "rows": [{k: r[k] for k in ("screen", "detail", "label")} for r in rows],
        "labels": [r["label"] for r in rows if r["label"]],
        "found": found,
        "capped": capped,
        "page_url": page_url,
        "counts": {"clear": len(clear), "short_bursts": len(percussive)},
    }


_NOTE_WORD = re.compile(r"[a-z]+")


def build_teaser_facts(plan: dict[str, Any]) -> dict[str, Any]:
    """What the writer may say, beat by beat, in words only."""
    beats = {
        s["id"]: {"kind": s["kind"], **s.get("facts", {})} for s in plan["segments"] if s["words"]
    }
    allowed = {w for label in plan.get("labels", []) if label in REG for w in REG[label].words}
    # Places and things the uploader named may be said back, exactly as given.
    allowed |= set(_NOTE_WORD.findall(plan.get("note", "").lower()))
    return {"beats": beats, "allowed_source_words": sorted(allowed)}


def template_script(plan: dict[str, Any]) -> dict[str, str]:
    """Plain narration with no model, so a video can always be produced."""
    return {
        s["id"]: _template_line(s["kind"], s.get("facts", {}))
        for s in plan["segments"]
        if s["words"]
    }


def _template_line(kind: str, beat: dict[str, Any]) -> str:
    place, row = beat.get("place"), beat.get("this_row", "another sound")
    prelude = " ".join(
        s
        for s in (
            f"This was recorded in {place}." if place else "",
            f"The hydrophone sat {beat['depth']}, in {beat['zone']}." if beat.get("zone") else "",
        )
        if s
    )
    lines = {
        "prelude": prelude or "This is where the recording was made.",
        "intro": f"This is {beat.get('recording_length', 'hours')} of listening underwater.",
        "found": f"The detectors picked out {beat.get('separate_sounds_found', 'many')} "
        "separate sounds.",
        "row": f"{row[:1].upper()}{row[1:]}, {beat.get('how_often', '')}.",
        "parts": f"Some stretches are much busier: {beat.get('busy_stretches', '').split(';')[0]}.",
        "cta": "Every sound is on the page. Listen, and mark what you think it is.",
        "count": f"Software picked out {beat.get('separate_sounds_found', 'many')} sounds.",
        "sound": (
            f"But most, {beat['this_kind']}."
            if beat.get("how_many")
            else f"Some are {beat.get('this_kind', 'another kind')}."
        ),
        "hook": f"{beat.get('depth', 'Down here').capitalize()}, the sea is not silent.",
        "where": f"One hydrophone listened here, at {beat.get('place', 'this place')}, for "
        f"{beat.get('listened_for', 'hours')}.",
    }
    return lines[kind].replace(", .", ".")
