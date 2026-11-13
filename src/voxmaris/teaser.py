"""A one-minute teaser for any recording.

What the recording is, how many sounds were found, one clear example of each kind of sound,
the parts of the recording that differ (only when they clearly do), and what probably made
the sounds. Every choice here is a rule over measured sounds: nothing per recording.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

from voxmaris.detection import BAND_KEEP_PER_CHUNK
from voxmaris.sections import Section
from voxmaris.storyboard import (
    REG,
    RULES,
    SHRIMP,
    SHRIMP_ID,
    VESSEL_ID,
    _box,
    _centre,
    contour_kind,
    span_words,
    when_words,
)

# Plain shape names: what is measured, not what made it.
CALLS = "calls that move in pitch"
LOW_PULSES = "low pulses"
STEADY = "steady tones"
CLICKS = "clicks"
NOISE = "noise"
TYPE_ORDER = (CALLS, LOW_PULSES, STEADY, CLICKS, NOISE)
ONE_OF = {
    CALLS: "a call that moves in pitch",
    LOW_PULSES: "a low pulse",
    STEADY: "a steady tone",
    CLICKS: "a click",
    NOISE: "noise",
}
MAX_TYPES = 4
MIN_OF_A_TYPE = 3
LOW_PULSE_HZ = 200.0
LOW_PULSE_MAX_S = 4.0
# How long an example may last to be played whole in a one-minute video.
EXAMPLE_S = {
    CALLS: (0.5, 10.0),
    LOW_PULSES: (0.3, 4.0),
    STEADY: (0.8, 10.0),
    NOISE: (0.5, 8.0),
    CLICKS: (0.0, 1.0),
}
BUSY_WINDOW_S = 8.0
CHUNK_MINUTES = 10  # the finder keeps BAND_KEEP_PER_CHUNK clicks from every chunk this long
MAX_PARTS = 3
CHARACTERISTIC = 2.0  # a part counts as different when a kind of sound is this much commoner
STEADY_LOW_HZ = 1000.0  # constant-pitch tones this low are the kind engines make
WORDS = {"intro": 22, "count": 16, "type": 10, "parts": 22, "summary": 36, "cta": 16}


def sound_type(row: dict[str, Any], burst: bool = False) -> str:
    """One plain shape name per sound, from its measures alone."""
    if burst:
        return CLICKS
    if contour_kind(row):
        return CALLS
    length = row["t1"] - row["t0"]
    if row["f_hi"] < LOW_PULSE_HZ and length <= LOW_PULSE_MAX_S:
        return LOW_PULSES
    contour = row.get("contour") or {}
    if (
        contour.get("tonal_frames", 0.0) >= RULES.show_min_tonal_frames
        and contour.get("gap_s", 0.0) < RULES.contour_max_gap_s
        and contour.get("range_octaves", 1.0) < RULES.call_min_range_octaves
    ):
        return STEADY
    return NOISE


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
    hundreds, rest = divmod(n, 100)
    return f"{_SMALL[hundreds]} hundred" + (f" and {_number(rest)}" if rest else "")


def about_words(n: int) -> str:
    """A count said aloud without digits, never more than the truth."""
    if n < 20:
        return _SMALL[n]
    for unit, word in ((1000, "thousand"), (100, "hundred")):
        if n >= unit:
            lead = n // unit
            return f"{'more than ' if n % unit else ''}{_number(lead)} {word}"
    return f"{'more than ' if n % 10 else ''}{_number(n - n % 10)}"


def _in_passage(row: dict[str, Any], passages: list[tuple[float, float, float]]) -> bool:
    return any(start <= row["t0"] <= end for start, end, _ in passages)


def _call_seconds(row: dict[str, Any]) -> float:
    return float((row["t1"] - row["t0"]) * (row.get("contour") or {}).get("tonal_frames", 0.0))


def _clearest(rows: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    """The example a listener can hear best: the longest clean call, else the most prominent."""
    shortest, longest = EXAMPLE_S[kind]
    fits = [r for r in rows if shortest <= r["t1"] - r["t0"] <= longest]
    if kind == CALLS:
        return max(fits, key=lambda r: (_call_seconds(r), r["peak_db"]), default=None)
    rank = "score" if kind == CLICKS else "peak_db"
    return max(fits, key=lambda r: r[rank], default=None)


def _typical(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The sound closest to the middle of its group in pitch and length, among the clearer half."""
    if not rows:
        return None
    floor = float(np.median([r["peak_db"] for r in rows]))
    clear = [r for r in rows if r["peak_db"] >= floor]
    points = np.array([[np.log2(_centre(r)), np.log2(max(r["t1"] - r["t0"], 0.02))] for r in clear])
    middle = np.median(points, axis=0)
    return clear[int(np.argmin(np.abs(points - middle).sum(axis=1)))]


def _busiest(rows: list[dict[str, Any]], total_s: float) -> dict[str, float]:
    """The stretch with the most sounds starting in it, for the opening seconds."""
    starts = np.array([r["t0"] for r in rows]) if rows else np.array([0.0])
    bins = np.arange(0.0, max(total_s, BUSY_WINDOW_S) + BUSY_WINDOW_S, BUSY_WINDOW_S)
    counts, edges = np.histogram(starts, bins=bins)
    t0 = float(min(edges[int(np.argmax(counts))], max(0.0, total_s - BUSY_WINDOW_S)))
    return {"t0": t0, "t1": t0 + BUSY_WINDOW_S, "f_lo": 10.0, "f_hi": 1e9}


def _parts(
    sections: list[Section],
    typed: list[tuple[dict[str, Any], str]],
    total_s: float,
) -> list[dict[str, Any]]:
    """Parts of the recording where one kind of sound is clearly commoner than elsewhere."""
    overall = Counter(kind for _, kind in typed)
    parts: list[dict[str, Any]] = []
    for section in sections:
        inside = [(r, k) for r, k in typed if section.start_s <= r["t0"] < section.end_s]
        if not inside:
            continue
        here = Counter(k for _, k in inside)
        lift = {
            k: (n / len(inside)) / (overall[k] / len(typed))
            for k, n in here.items()
            if n >= MIN_OF_A_TYPE
        }
        if not lift:
            continue
        kind = max(lift, key=lambda k: lift[k])
        if lift[kind] < CHARACTERISTIC:
            continue
        sample = _typical([r for r, k in inside if k == kind])
        if sample is not None:
            parts.append({"section": section, "kind": kind, "lift": lift[kind], "sample": sample})
    parts = sorted(parts, key=lambda p: -p["lift"])[:MAX_PARTS]
    return [
        {
            "when": when_words(p["section"].start_s, total_s),
            "lasts": span_words(p["section"].end_s - p["section"].start_s),
            "kind": p["kind"],
            "start_s": p["section"].start_s,
            "sample": _box(p["sample"]),
        }
        for p in sorted(parts, key=lambda p: p["section"].start_s)
    ]


def _evidence(
    counts: Counter[str],
    typed: list[tuple[dict[str, Any], str]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]],
    names: list[list[str]],
) -> tuple[list[str], list[str], list[str]]:
    """What points to animals, what points to boats, and the sources named in either."""
    said = {n for here in names for n in here}
    animals: list[str] = []
    labels: list[str] = []
    for key, items in runs.items():
        detector = REG[key]
        if detector.spoken in said:
            animals.append(
                f"{detector.claim} {detector.spoken}, in {about_words(len(items))} stretches"
            )
            labels.append(key)
    if SHRIMP in said:
        animals.append(f"probably {REG[SHRIMP_ID].spoken}")
        labels.append(SHRIMP_ID)
    if counts[CALLS]:
        animals.append(
            f"{about_words(counts[CALLS])} calls that move in pitch, the way many animal calls do"
        )
        labels.append("biological_call")
    boats: list[str] = []
    if passages:
        lasted = sum(end - start for start, end, _ in passages)
        boats.append(
            f"possibly passing vessels, {about_words(len(passages))} times, "
            f"{span_words(lasted)} in all"
        )
        labels.append(VESSEL_ID)
    steady_low = sum(1 for r, k in typed if k == STEADY and _centre(r) < STEADY_LOW_HZ)
    if steady_low:
        boats.append(f"{about_words(steady_low)} steady low tones, the kind engines make")
    return animals, boats, labels


def build_teaser(
    sections: list[Section],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]],
    names: list[list[str]],
    total_s: float,
    note: str = "",
    page_url: str = "",
) -> dict[str, Any]:
    """The ordered list of what the viewer sees and hears."""
    typed = [(r, sound_type(r)) for r in clear] + [(r, CLICKS) for r in percussive]
    counts = Counter(kind for _, kind in typed)
    found = len(typed)

    def away(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Inside a boat passage a sound is most likely part of the boat; it is not an example.
        return [r for r in rows if not _in_passage(r, passages)]

    present = [k for k in TYPE_ORDER if counts[k] >= MIN_OF_A_TYPE]
    present = sorted(present, key=lambda k: -counts[k])[:MAX_TYPES]
    examples: list[tuple[str, dict[str, Any]]] = []
    for kind in TYPE_ORDER:
        rows = [r for r, k in typed if k == kind]
        best = _clearest(rows if kind == NOISE else away(rows), kind) if kind in present else None
        if best is not None:
            examples.append((kind, best))
    capped = len(percussive) >= BAND_KEEP_PER_CHUNK * max(1, round(total_s / 60 / CHUNK_MINUTES))
    intro_clip = _busiest(away([r for r, _ in typed]), total_s)
    segments: list[dict[str, Any]] = [
        {
            "id": "i_intro",
            "kind": "intro",
            "words": WORDS["intro"],
            "clip": intro_clip,
            "facts": {
                **({"about_this_recording": note} if note else {}),
                "recording_length": span_words(total_s),
                "playing_now": "the busiest few seconds of the recording",
            },
        },
        {
            "id": "i_count",
            "kind": "count",
            "words": WORDS["count"],
            "facts": {
                "separate_sounds_found": f"at least {about_words(found)}",
                "kinds_of_sound": about_words(len([k for k in TYPE_ORDER if counts[k]])),
            },
        },
    ]
    for number, (kind, row) in enumerate(examples, start=1):
        segments.append(
            {
                "id": f"t{number}_type",
                "kind": "type",
                "words": WORDS["type"],
                "title": kind[:1].upper() + kind[1:],
                "clip": _box(row),
                "count": counts[kind],
                "capped": kind == CLICKS and capped,
                "facts": {
                    "this_is": ONE_OF[kind],
                    "how_many_in_the_recording": (
                        f"at least {about_words(counts[kind])}"
                        if kind == CLICKS and capped
                        else about_words(counts[kind])
                    ),
                },
            }
        )
    parts = _parts(sections, typed, total_s)
    if parts:
        segments.append(
            {
                "id": "p_parts",
                "kind": "parts",
                "words": WORDS["parts"],
                "examples": [p["sample"] for p in parts],
                "labels": [f"{p['when']}: more {p['kind']}" for p in parts],
                "facts": {
                    "parts_that_differ": "; ".join(
                        f"{p['when']}, for {p['lasts']}: more {p['kind']} than elsewhere"
                        for p in parts
                    ),
                    "playing": "a typical sound from each of these parts",
                },
            }
        )
    animals, boats, labels = _evidence(counts, typed, runs, passages, names)
    segments += [
        {
            "id": "e_summary",
            "kind": "summary",
            "words": WORDS["summary"],
            "animals": animals,
            "boats": boats,
            "facts": {
                "kinds_of_sound": about_words(len([k for k in TYPE_ORDER if counts[k]])),
                **({"pointing_to_animals": "; ".join(animals)} if animals else {}),
                **({"pointing_to_boats": "; ".join(boats)} if boats else {}),
                **(
                    {}
                    if animals or boats
                    else {"neither": "nothing pointed clearly to animals or boats"}
                ),
            },
        },
        {
            "id": "e_cta",
            "kind": "cta",
            "words": WORDS["cta"],
            "facts": {
                "sounds_on_the_page": f"at least {about_words(found)}",
                "what_viewers_can_do": "listen to every sound, and mark what they think it is",
            },
        },
    ]
    chapters = [{"title": "The recording", "segment": "i_intro"}]
    if examples:
        chapters.append({"title": "Kinds of sound", "segment": "t1_type"})
    if parts:
        chapters.append({"title": "Parts that differ", "segment": "p_parts"})
    chapters.append({"title": "What made them", "segment": "e_summary"})
    return {
        "total_s": total_s,
        "note": note,
        "sections": [
            {"number": s.number, "start_s": s.start_s, "end_s": s.end_s, "ambience_s": s.ambience_s}
            for s in sections
        ],
        "segments": segments,
        "chapters": chapters,
        "labels": labels,
        "type_counts": {k: counts[k] for k in TYPE_ORDER if counts[k]},
        "clicks_capped": capped,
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
    script: dict[str, str] = {}
    for segment in plan["segments"]:
        if segment["words"]:
            script[segment["id"]] = _template_line(segment["kind"], segment.get("facts", {}))
    return script


def _template_line(kind: str, beat: dict[str, Any]) -> str:
    note = beat.get("about_this_recording")
    lines = {
        "intro": (f"{note}. " if note else "")
        + f"This is {beat.get('recording_length', 'hours')} of listening underwater.",
        "count": f"The detector picked out {beat.get('separate_sounds_found', 'many')} "
        "separate sounds.",
        "type": f"This is {beat.get('this_is', 'one kind of sound')}; there are "
        f"{beat.get('how_many_in_the_recording', 'many')} like it.",
        "parts": f"Some parts of the recording sound different: "
        f"{beat.get('parts_that_differ', '').split(';')[0]}.",
        "summary": " ".join(
            s
            for s in (
                f"In all, {beat.get('kinds_of_sound', 'several')} kinds of sound.",
                f"Pointing to animals: {beat['pointing_to_animals']}."
                if beat.get("pointing_to_animals")
                else "",
                f"Pointing to boats: {beat['pointing_to_boats']}."
                if beat.get("pointing_to_boats")
                else "",
            )
            if s
        ),
        "cta": "Every sound is on the page. Listen, and mark what you think it is.",
    }
    return lines[kind]
