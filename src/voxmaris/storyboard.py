"""Turn sections and sounds into a video plan, plain-word facts, and checks on the script."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from voxmaris.sections import Section, SectionStats
from voxmaris.sources import Detector, registry

AMBIENCE_S = 20.0
MAX_CLOSEUPS = 3
SHORT_SOUND_S = 2.7
MAX_EXAMPLES = 4
EXAMPLE_GAP_S = 30.0
LOW_SOUND_HZ = 250.0
WORDS = {"intro": 100, "section": 48, "closeup": 24, "outro": 70}
MAX_OVER_BUDGET = 1.6

BANNED_TECHNICAL = {
    "hertz", "kilohertz", "hz", "khz", "utc", "percent", "decibel", "decibels", "db",
    "spectrogram", "embedding", "threshold", "algorithm", "logit",
}  # fmt: skip
BANNED_STORY = {"imagine", "mystery", "mysterious", "mysteries", "journey", "secret", "secrets"}
BANNED_SOURCES = {
    "whale", "whales", "dolphin", "dolphins", "fish", "shrimp", "seal", "seals", "crab", "crabs",
    "grouper", "groupers", "orca", "orcas", "animal", "animals", "boat", "boats", "ship", "ships",
    "vessel", "vessels", "engine", "engines", "propeller", "rain", "earthquake", "volcano", "ice",
    "reef", "coral", "creature", "creatures", "species",
}  # fmt: skip
BANNED_HYPE = {
    "shocking", "terrifying", "unbelievable", "incredible", "insane", "mindblowing", "strangest",
    "weirdest", "creepy", "secret", "secrets", "haunting", "eerie",
}  # fmt: skip
MAX_UNCERTAINTY_MENTIONS = 2
MAX_OPENER_REPEATS = 2
BANNED_BAIT = (
    "everything changes", "changes everything", "will surprise", "surprise you", "will make you",
    "won't believe", "you will not believe",
    "lean in", "stay until", "wait until", "the answer comes",
)  # fmt: skip
# Someone at the recording site may well know; the tool only knows what it could not name.
BANNED_CLAIMS = (
    "no person", "no human", "nobody knows", "no one knows", "nobody has", "no one has",
    "has ever", "never been",
)  # fmt: skip
BANNED_FILLER = (
    "underwater microphone", "most typical", "typical stretch", "one of the clearest",
    "most distinct", "you will hear", "you'll hear", "here is its", "stands out because",
    "this section begins", "this section falls",
)  # fmt: skip
BANNED_OUTSIDE_OUTRO = (
    "not known", "unknown", "no one knows", "nobody has", "no one has", "unidentified",
    "not identified", "has not been identified",
)  # fmt: skip
SPED_UP = "sped up"
REPEAT_WORDS = 4
REPEAT_SEGMENTS = 3
REG = registry().detectors
RULES = registry().selection
BIOLOGICAL_ID = "biological_call"
BIOLOGICAL = REG[BIOLOGICAL_ID].spoken
SHRIMP_ID, HUMPBACK_ID, VESSEL_ID = "snapping_shrimp", "humpback", "vessel"
SHRIMP, HUMPBACK, VESSEL = REG[SHRIMP_ID].spoken, REG[HUMPBACK_ID].spoken, REG[VESSEL_ID].spoken
SOURCE_WORDS = {d.spoken: set(d.words) for d in REG.values()}
POSSIBLE_ONLY = {d.spoken for d in REG.values() if d.claim == "possibly"}
HEDGED_WORDS = {w for d in REG.values() if d.claim == "possibly" for w in d.words} - {
    "whale",
    "whales",
}
HEDGES = ("possibly", "perhaps", "might", "may ", "could")
COLUMN_S = 10.0
MUCH_DB = 8.0
CHANGE_DB = 3.0
TREND_DB = 4.0
SWING_DB = 4.0
RATE_RATIO = 1.5
_DIGIT = re.compile(r"\d")
_WORD = re.compile(r"[a-zA-Z']+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def pitch_word(hz: float) -> str:
    bands = ((100, "very low"), (500, "low"), (2000, "middle"), (8000, "high"))
    return next((word for limit, word in bands if hz < limit), "very high")


def length_word(seconds: float) -> str:
    bands = ((0.5, "a split second"), (2, "about a second"), (8, "a few seconds"))
    return next((word for limit, word in bands if seconds < limit), "many seconds")


def span_words(seconds: float) -> str:
    minutes = seconds / 60
    bands = (
        (3, "a couple of minutes"), (20, "several minutes"), (40, "about half an hour"),
        (75, "about an hour"), (100, "around an hour and a half"), (150, "about two hours"),
    )  # fmt: skip
    return next((word for limit, word in bands if minutes < limit), "several hours")


_ORDINAL = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]


def when_words(start_s: float, total_s: float) -> str:
    if total_s >= 3600:
        hour = int(start_s // 3600)
        return f"in the {_ORDINAL[hour]} hour" if hour < len(_ORDINAL) else "much later on"
    share = start_s / max(total_s, 1.0)
    return (
        "at the start" if share < 0.25 else "around the middle" if share < 0.6 else "near the end"
    )


def count_words(n: int) -> str:
    bands = ((1, "none"), (2, "one"), (10, "a few"), (50, "dozens"), (1000, "hundreds"))
    return next((word for limit, word in bands if n < limit), "thousands")


def _of(amount: str) -> str:
    return f"{amount} of" if amount in {"dozens", "hundreds", "thousands"} else amount


def _describe(difference: dict[str, Any]) -> str:
    feature, amount = str(difference["feature"]), float(difference["amount"])
    if feature.startswith("level:"):
        pitch = pitch_word(float(feature.split(":")[1]))
        return f"{'louder' if amount > 0 else 'quieter'} than usual at {pitch} pitches"
    more = "more" if amount > 0 else "fewer"
    names = {"low_sounds": "low sounds", "higher_sounds": "higher sounds", "clicks": "clicks"}
    return f"{more} {names[feature]} than usual"


def _centre(row: dict[str, Any]) -> float:
    return float(np.sqrt(max(row["f_lo"], 5.0) * row["f_hi"]))


def _is_distinct(row: dict[str, Any], picked: list[dict[str, Any]]) -> bool:
    length = max(row["t1"] - row["t0"], 0.02)
    return all(
        abs(np.log2(_centre(row) / _centre(other))) >= 0.5
        or abs(np.log2(length / max(other["t1"] - other["t0"], 0.02))) >= 1
        for other in picked
    )


def _similar_examples(row: dict[str, Any], pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Others close in pitch and length. A hint of similarity, never a claim of sameness."""
    length = row["t1"] - row["t0"]
    examples = [row]
    if length > SHORT_SOUND_S:
        return examples
    for other in sorted(pool, key=lambda s: s["peak_db"], reverse=True):
        other_length = max(other["t1"] - other["t0"], 0.02)
        if (
            abs(np.log2(_centre(other) / _centre(row))) <= 0.25
            and abs(np.log2(other_length / max(length, 0.02))) <= np.log2(1.5)
            and all(abs(other["t0"] - e["t0"]) >= EXAMPLE_GAP_S for e in examples)
        ):
            examples.append(other)
        if len(examples) == MAX_EXAMPLES:
            break
    return examples


def _similar_in(row: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    length = max(row["t1"] - row["t0"], 0.02)
    return [
        other
        for other in rows
        if other is not row
        and abs(np.log2(_centre(other) / _centre(row))) <= 0.25
        and abs(np.log2(max(other["t1"] - other["t0"], 0.02) / length)) <= np.log2(1.5)
    ]


def _commonness(
    row: dict[str, Any], rows: list[dict[str, Any]], section: Section
) -> dict[str, str]:
    alike = _similar_in(row, rows)
    here = sum(section.start_s <= other["t0"] < section.end_s for other in alike)
    if not alike:
        where = "nothing else like it in the recording"
    elif here / len(alike) >= 0.8:
        where = "almost all of them in this part of the recording"
    elif here / len(alike) < 0.3:
        where = "most of them elsewhere in the recording"
    else:
        where = "spread through the recording"
    return {"others_like_it": count_words(len(alike)), "where_they_are": where}


def _prominence(peak_db: float) -> str:
    if peak_db >= 40:
        return "far above the background"
    return "clearly above the background" if peak_db >= 25 else "only just above the background"


def _character(row: dict[str, Any]) -> str | None:
    measures = row.get("measures")
    if not measures:
        return None
    entropy = float(measures["entropy"])
    if entropy < 0.45:
        return "narrow and tone-like"
    return "spread over a wide range of pitches" if entropy > 0.8 else "fairly focused in pitch"


def _box(row: dict[str, Any]) -> dict[str, float]:
    return {k: float(row[k]) for k in ("t0", "t1", "f_lo", "f_hi")}


def show_grade(row: dict[str, Any]) -> str | None:
    """Worth showing "alone", only in a "group" of similar sounds, or not at all (None)."""
    contour = row.get("contour")
    if (
        not contour
        or row.get("scale") != RULES.contour_scale
        or contour.get("tonal_frames", 0.0) < RULES.show_min_tonal_frames
    ):
        return None
    return "alone" if row["t1"] - row["t0"] >= RULES.show_alone_min_s else "group"


def contour_kind(row: dict[str, Any]) -> str | None:
    """ "call" for one sound worth showing that moves in pitch; None otherwise.

    No trill or whistle: on hand-marked sounds the pitch tracker hops between harmonics, so a
    count of rises and falls mostly measured the tracker, not the call."""
    contour = row.get("contour")
    if (
        not contour
        or show_grade(row) is None
        or contour.get("level_jump_db", 0.0) > RULES.contour_max_level_jump_db
        or contour.get("gap_s", 0.0) >= RULES.contour_max_gap_s
    ):
        return None
    return "call" if contour["range_octaves"] >= RULES.call_min_range_octaves else None


def confident_repeats(row: dict[str, Any], pool: list[dict[str, Any]]) -> int:
    """How many other sounds tightly match in pitch and length, spaced apart in time."""
    length = max(row["t1"] - row["t0"], 0.02)
    matches = sorted(
        other["t0"]
        for other in pool
        if other is not row
        and abs(np.log2(_centre(other) / _centre(row))) <= RULES.repeat_pitch_octaves
        and abs(np.log2(max(other["t1"] - other["t0"], 0.02) / length))
        <= np.log2(RULES.repeat_length_ratio)
        and abs(other["t0"] - row["t0"]) >= RULES.repeat_min_gap_s
    )
    count, last = 0, float("-inf")
    for when in matches:
        if when - last >= RULES.repeat_min_gap_s:
            count += 1
            last = when
    return count


def showable(row: dict[str, Any], pool: list[dict[str, Any]]) -> bool:
    """Short one-off sounds are not shown unless they clearly recur."""
    if row["t1"] - row["t0"] >= RULES.short_sound_s:
        return True
    return repeat_count(row, pool) >= RULES.short_min_repeats


def repeat_count(row: dict[str, Any], pool: list[dict[str, Any]]) -> int:
    """The model's count when it has checked this sound, otherwise the looser pitch-length count."""
    confirmed = row.get("confirmed_repeats")
    return int(confirmed) if confirmed is not None else confident_repeats(row, pool)


def repeat_candidates(
    sections: list[Section],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    every: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """The short sounds worth checking, and the rows to compare each one against."""
    pool = [*every, *percussive]
    anchors: list[dict[str, Any]] = []
    for section in sections:
        for route, rank in ((clear, "peak_db"), (percussive, "score")):
            short = [
                r
                for r in route
                if section.start_s <= r["t0"] < section.end_s
                and r["t1"] - r["t0"] < RULES.short_sound_s
            ]
            short.sort(key=lambda r: r[rank], reverse=True)
            anchors += short[: RULES.repeat_candidates_per_section]
    boxes: list[dict[str, Any]] = []
    index: dict[tuple[float, float, float], int] = {}

    def position(row: dict[str, Any]) -> int:
        key = (round(row["t0"], 3), round(row["f_lo"], 1), round(row["f_hi"], 1))
        if key not in index:
            index[key] = len(boxes)
            boxes.append(_box(row))
        return index[key]

    groups: list[dict[str, Any]] = []
    for anchor in anchors:
        length = max(anchor["t1"] - anchor["t0"], 0.02)
        alike = sorted(
            (
                other
                for other in pool
                if other is not anchor
                and abs(np.log2(_centre(other) / _centre(anchor))) <= RULES.repeat_pitch_octaves
                and abs(np.log2(max(other["t1"] - other["t0"], 0.02) / length))
                <= np.log2(RULES.repeat_length_ratio)
                and abs(other["t0"] - anchor["t0"]) >= RULES.repeat_min_gap_s
            ),
            key=lambda r: r["peak_db"],
            reverse=True,
        )[: RULES.repeat_pool_per_candidate]
        groups.append({"anchor": position(anchor), "others": [position(o) for o in alike]})
    return anchors, boxes, groups


def _same_moment(first: dict[str, Any], second: dict[str, Any]) -> bool:
    a, b = first["examples"][0], second["examples"][0]
    return bool(a["t0"] < b["t1"] and b["t0"] < a["t1"])


def _burst_closeup(
    section: Section, percussive: list[dict[str, Any]], pool: list[dict[str, Any]], shrimp: bool
) -> dict[str, Any] | None:
    bursts_all = percussive
    inside = lambda row: section.start_s <= row["t0"] < section.end_s  # noqa: E731
    bursts = sorted(filter(inside, percussive), key=lambda s: s["score"], reverse=True)
    if shrimp:
        floor = REG[SHRIMP_ID].min_closeup_hz or 0.0
        bursts = [b for b in bursts if b["f_lo"] >= floor]
    bursts = [b for b in bursts if showable(b, pool)]
    if bursts:
        same_band = [b for b in bursts if abs(b["band"] - bursts[0]["band"]) <= 1]
        chosen: list[dict[str, Any]] = []
        for burst in same_band:
            if all(abs(burst["t0"] - c["t0"]) >= EXAMPLE_GAP_S for c in chosen):
                chosen.append(burst)
            if len(chosen) == MAX_EXAMPLES:
                break
        return {
            "label": SHRIMP_ID if shrimp else "click",
            "repeats": repeat_count(bursts[0], pool),
            "examples": [_box(c) for c in chosen],
            "why": "a clear snap from a section full of them"
            if shrimp
            else "the most prominent short burst in this section",
            "prominence": _prominence(bursts[0]["peak_db"]),
            "character": None,
            **_commonness(bursts[0], bursts_all, section),
        }
    return None


def pick_closeups(
    section: Section, clear: list[dict[str, Any]], percussive: list[dict[str, Any]],
    every: list[dict[str, Any]], shrimp: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    """Up to three per section: the clearest distinct sounds, then a group of short bursts."""
    inside = lambda row: section.start_s <= row["t0"] < section.end_s  # noqa: E731
    pool = [*every, *percussive]
    candidates = [
        row
        for row in sorted(filter(inside, clear), key=lambda s: s["peak_db"], reverse=True)
        if showable(row, pool)
    ]
    picked: list[dict[str, Any]] = []
    reasons: list[str] = []
    for row in candidates:
        if len(picked) == RULES.biological_closeups_per_section:
            break
        if contour_kind(row) and _is_distinct(row, picked):
            picked.append(row)
            reasons.append("a smooth call, moving in pitch")
    for row in candidates:
        if len(picked) == MAX_CLOSEUPS - 1:
            break
        if row not in picked and _is_distinct(row, picked):
            picked.append(row)
            reasons.append("one of the clearest, most distinct sounds in this section")
    if not picked:
        loud = [
            s for s in filter(inside, every) if 0.4 <= s["t1"] - s["t0"] <= 30 and showable(s, pool)
        ]
        for row in sorted(loud, key=lambda s: s["peak_db"], reverse=True)[:1]:
            picked.append(row)
            reasons.append("the loudest sound here, though it did not pass the clear-sound test")
    plans: list[dict[str, Any]] = [
        {
            "label": BIOLOGICAL_ID if contour_kind(row) else "sound",
            "contour": contour_kind(row),
            "examples": [_box(e) for e in _similar_examples(row, list(filter(inside, clear)))],
            "why": why,
            "prominence": _prominence(row["peak_db"]),
            "character": _character(row),
            **_commonness(row, every, section),
        }
        for row, why in zip(picked, reasons, strict=True)
    ]
    burst_plan = _burst_closeup(section, percussive, pool, shrimp)
    if burst_plan:
        plans.append(burst_plan)
    return plans[:MAX_CLOSEUPS]


def build_plan(
    sections: list[Section], clear: list[dict[str, Any]], percussive: list[dict[str, Any]],
    every: list[dict[str, Any]], total_s: float,
    runs: dict[str, list[tuple[float, float]]] | None = None,
    passages: tuple[tuple[float, float, float], ...] = (),
    names: list[list[str]] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The ordered list of video segments. Timing comes only from the detected sounds."""
    segments: list[dict[str, Any]] = [{"id": "intro", "kind": "map", "words": WORDS["intro"]}]
    for section in sections:
        start = max(section.start_s, min(section.ambience_s + 20.0, section.end_s - AMBIENCE_S))
        segments.append(
            {
                "id": f"s{section.number}",
                "kind": "ambience",
                "section": section.number,
                "t0": start,
                "t1": start + AMBIENCE_S,
                "words": WORDS["section"],
            }
        )
        allowed = names[section.number - 1] if names is not None else None
        shrimp = allowed is not None and SHRIMP in allowed
        picks = pick_closeups(section, clear, percussive, every, shrimp)
        known = [
            item
            for item in (
                vessel_closeup(section, list(passages)),
                *[whale_closeup(section, every, key, items) for key, items in (runs or {}).items()],
                *[p for p in picks if p["label"] == SHRIMP_ID],
            )
            if item and (allowed is None or REG[item["label"]].spoken in allowed)
        ]
        biological = [
            p
            for p in picks
            if p["label"] == BIOLOGICAL_ID and not any(_same_moment(p, item) for item in known)
        ]
        rest = [p for p in picks if p["label"] not in {SHRIMP_ID, BIOLOGICAL_ID}]
        chosen = [*biological, *known, *rest][:MAX_CLOSEUPS]
        for k, closeup in enumerate(chosen, start=1):
            segments.append(
                {
                    "id": f"s{section.number}_{k}",
                    "kind": "closeup",
                    "section": section.number,
                    "words": WORDS["closeup"],
                    **closeup,
                }
            )
    segments.append({"id": "outro", "kind": "summary", "words": WORDS["outro"]})
    return {
        "total_s": total_s,
        "sections": [asdict(section) for section in sections],
        "segments": segments,
    }


@dataclass(frozen=True)
class StoryContext:
    """Measurements behind the words. Optional so a plan can be described without them."""

    stats: tuple[SectionStats, ...]


_PITCH_ORDER = ("very low", "low", "middle", "high", "very high")


def _by_pitch(stats: SectionStats) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for centre, level in zip(stats.centres_hz, stats.band_db, strict=True):
        groups.setdefault(pitch_word(centre), []).append(level)
    return {word: float(np.mean(values)) for word, values in groups.items()}


def _change_from(previous: SectionStats, current: SectionStats) -> list[str]:
    before, after = _by_pitch(previous), _by_pitch(current)
    moves = sorted(
        ((after[w] - before[w], w) for w in after if w in before),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    changes = [
        f"{'much ' if abs(delta) >= MUCH_DB else ''}{'louder' if delta > 0 else 'quieter'} "
        f"at {word} pitches"
        for delta, word in moves[:2]
        if abs(delta) >= CHANGE_DB
    ]
    ratio = (current.clicks_per_min + 1) / (previous.clicks_per_min + 1)
    if ratio >= RATE_RATIO:
        changes.append("many more clicks")
    elif ratio <= 1 / RATE_RATIO:
        changes.append("far fewer clicks")
    return changes


def _over_time(stats: SectionStats) -> str:
    if stats.trend_db >= TREND_DB:
        return "gets steadily louder towards its end"
    if stats.trend_db <= -TREND_DB:
        return "fades towards its end"
    return "swings up and down in level" if stats.swing_db >= SWING_DB else "holds a steady level"


def _superlatives(all_stats: tuple[SectionStats, ...], index: int) -> list[str]:
    """Only a clear winner counts: a tie says nothing about this section."""
    if len(all_stats) < 3:
        return []
    found: list[str] = []
    levels = [_by_pitch(item) for item in all_stats]
    for word in _PITCH_ORDER:
        if word not in levels[0]:
            continue
        values = [level[word] for level in levels]
        ordered = sorted(values)
        if values[index] == ordered[-1] and ordered[-1] - ordered[-2] >= CHANGE_DB:
            found.append(f"the loudest part of the recording at {word} pitches")
        if values[index] == ordered[0] and ordered[1] - ordered[0] >= CHANGE_DB:
            found.append(f"the quietest part of the recording at {word} pitches")
    rates = [item.clicks_per_min for item in all_stats]
    ranked = sorted(rates)
    if rates[index] == ranked[-1] and ranked[-1] >= RATE_RATIO * (ranked[-2] + 1):
        found.append("the busiest part of the recording for clicks")
    return found[:2]


def _measured_section(context: StoryContext | None, index: int) -> dict[str, Any]:
    if context is None:
        return {}
    stats = context.stats[index]
    facts: dict[str, Any] = {
        "how_it_develops": _over_time(stats),
        "what_makes_it_stand_out": _superlatives(context.stats, index),
    }
    if index:
        facts["what_changed_when_it_began"] = _change_from(context.stats[index - 1], stats)
    return facts


def _overview(plan: dict[str, Any], context: StoryContext | None) -> dict[str, Any]:
    sections = plan["sections"]
    if context is None or len(sections) < 2:
        return {}
    jumps = [
        sum(
            abs(a - b)
            for a, b in zip(context.stats[i].band_db, context.stats[i + 1].band_db, strict=True)
        )
        for i in range(len(sections) - 1)
    ]
    biggest = int(np.argmax(jumps))
    unusual = int(np.argmax([s["unusualness"] for s in sections]))
    overview = {
        "biggest_change_comes": when_words(
            sections[biggest + 1]["start_s"], float(plan["total_s"])
        ),
        "most_unlike_the_rest": when_words(sections[unusual]["start_s"], float(plan["total_s"])),
    }
    halves = len(context.stats) // 2
    first = np.mean([np.mean(s.band_db) for s in context.stats[:halves]])
    second = np.mean([np.mean(s.band_db) for s in context.stats[halves:]])
    if abs(second - first) >= CHANGE_DB:
        overview["overall_shape"] = (
            "the second half is louder than the first"
            if second > first
            else "the first half is louder than the second"
        )
    return overview


def find_vessel_passages(found: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """Low sound rising well above its own floor for minutes."""
    detector = REG[VESSEL_ID]
    assert detector.band_hz and detector.floor_seconds and detector.rise_db and detector.min_seconds  # noqa: S101
    rows = [
        (chunk["start_s"] + COLUMN_S * i, row, chunk["soundscape"]["edges"])
        for chunk in found
        for i, row in enumerate(chunk["soundscape"]["db"])
    ]
    window = int(detector.floor_seconds / COLUMN_S)
    if len(rows) < window:
        return []
    times = np.array([r[0] for r in rows])
    edges = np.asarray(rows[0][2], float)
    centres = np.sqrt(edges[:-1] * edges[1:])
    low_hz, high_hz = detector.band_hz
    band = np.array([r[1] for r in rows], float)[:, (centres >= low_hz) & (centres < high_hz)]
    low = 10 * np.log10(np.mean(10 ** (band / 10), axis=1))
    excess = ndimage.median_filter(
        low - ndimage.percentile_filter(low, 20, size=window, mode="nearest"), 7, mode="nearest"
    )
    joined = ndimage.binary_closing(excess >= detector.rise_db, structure=np.ones(13, dtype=bool))
    labels, _ = ndimage.label(joined)
    passages: list[tuple[float, float, float]] = []
    for slices in ndimage.find_objects(labels):
        if slices is None:
            continue
        a, b = slices[0].start, slices[0].stop
        if (b - a) * COLUMN_S >= detector.min_seconds:
            loudest = float(times[a + int(np.argmax(low[a:b]))])
            passages.append((float(times[a]), float(times[b - 1]) + COLUMN_S, loudest))
    return passages


def _matches_shape(row: dict[str, Any], detector: Detector) -> bool:
    if detector.band_hz is None or detector.duration_s is None:
        return False
    length = row["t1"] - row["t0"]
    low, high = detector.band_hz
    shortest, longest = detector.duration_s
    return low <= _centre(row) <= high and shortest <= length <= longest


def confirm_runs(
    runs: dict[str, list[tuple[float, float]]], every: list[dict[str, Any]]
) -> dict[str, list[tuple[float, float]]]:
    """Some detectors also need a detected sound of the right pitch and length in the run."""
    confirmed: dict[str, list[tuple[float, float]]] = {}
    for key, items in runs.items():
        detector = REG[key]
        kept = items
        if detector.needs_matching_sound:
            kept = [
                (a, b)
                for a, b in items
                if any(_matches_shape(r, detector) and r["t0"] < b and r["t1"] > a for r in every)
            ]
        if kept:
            confirmed[key] = kept
    return confirmed


def attribute(
    sections: list[Section],
    found: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]] | None = None,
) -> list[list[str]]:
    """Names we can stand behind, per section, from the frozen rules in the registry."""
    shrimp = REG[SHRIMP_ID]
    names: list[list[str]] = []
    for section in sections:
        inside = [
            c["crackle"]
            for c in found
            if c.get("crackle") and section.start_s <= c["start_s"] < section.end_s
        ]
        here: list[str] = []
        if inside and (
            float(np.median([c["rate"] for c in inside])) >= (shrimp.crackle_rate or 0.0)
            and float(np.median([c["kurtosis"] for c in inside]))
            >= (shrimp.crackle_kurtosis or 0.0)
        ):
            here.append(SHRIMP)
        here += [
            REG[key].spoken
            for key, items in runs.items()
            if any(a < section.end_s and b > section.start_s for a, b in items)
        ]
        if any(a < section.end_s and b > section.start_s for a, b, _ in passages or []):
            here.append(VESSEL)
        if any(
            section.start_s <= row["t0"] < section.end_s and row.get("clear") and contour_kind(row)
            for chunk in found
            for row in chunk.get("sounds", [])
        ):
            here.append(BIOLOGICAL)
        names.append(here)
    return names


def vessel_closeup(
    section: Section, passages: list[tuple[float, float, float]]
) -> dict[str, Any] | None:
    inside = [p for p in passages if section.start_s <= p[2] < section.end_s]
    band = REG[VESSEL_ID].band_hz
    if not inside or band is None:
        return None
    start, end, loudest = max(inside, key=lambda p: p[1] - p[0])
    t0 = max(section.start_s, loudest - 10.0)
    return {
        "label": VESSEL_ID,
        "examples": [{"t0": t0, "t1": t0 + 20.0, "f_lo": band[0], "f_hi": band[1]}],
        "why": "the loudest moment of a long rise in low sound",
        "prominence": "far above the background",
        "character": None,
        "others_like_it": count_words(len(passages) - 1),
        "where_they_are": "spread through the recording",
        "lasts": span_words(end - start),
    }


def whale_closeup(
    section: Section,
    every: list[dict[str, Any]],
    key: str,
    runs: list[tuple[float, float]],
) -> dict[str, Any] | None:
    """The loudest sound of the right shape inside a confident stretch, if there is one."""
    detector = REG[key]
    held = [
        row
        for row in every
        if section.start_s <= row["t0"] < section.end_s
        and any(a <= row["t0"] and row["t1"] <= b for a, b in runs)
        and _matches_shape(row, detector)
    ]
    if not held:
        return None
    row = max(held, key=lambda s: s["peak_db"])
    return {
        "label": key,
        "examples": [_box(row)],
        "why": detector.how_we_know,
        "prominence": _prominence(row["peak_db"]),
        "character": _character(row),
        **_commonness(row, every, section),
    }


QUIET_PROMINENCE = "only just above the background"
RARE_COUNTS = {"none", "one", "a few"}
NOTABLE_PLACES = {
    "almost all of them in this part of the recording",
    "nothing else like it in the recording",
}
LABEL_WORDS = {"sound": "a sound", "click": "a short burst"}


def _closeup_fact(item: dict[str, Any], say_sped_up: bool) -> dict[str, Any]:
    first = item["examples"][0]
    centre = float(np.sqrt(max(first["f_lo"], 5.0) * first["f_hi"]))
    fact = {
        "segment": item["id"],
        "kind": LABEL_WORDS.get(item["label"]) or REG[item["label"]].spoken,
        "pitch": pitch_word(centre),
        "length": length_word(first["t1"] - first["t0"]),
    }
    if item["prominence"] == QUIET_PROMINENCE:
        fact["how_loud_against_its_surroundings"] = item["prominence"]
    if item["others_like_it"] in RARE_COUNTS or item["where_they_are"] in NOTABLE_PLACES:
        fact["others_like_it"] = item["others_like_it"]
        fact["where_they_are"] = item["where_they_are"]
    if item.get("character"):
        fact["shape"] = item["character"]
    if item.get("contour"):
        fact["sounds_like"] = f"a {item['contour']}: smooth, and moving in pitch"
    if item.get("repeats"):
        fact["repeats_through_the_recording"] = count_words(int(item["repeats"]))
    if item["label"] in REG:
        fact["how_we_know"] = REG[item["label"]].how_we_know
        fact["claim"] = REG[item["label"]].claim
        if REG[item["label"]].claim == "possibly":
            fact["must_say_possibly"] = True
    if "lasts" in item:
        fact["lasts_about"] = item["lasts"]
    if say_sped_up:
        fact["say_once_that_low_sounds_are_sped_up"] = True
    return fact


def list_claims(
    sections: list[Section], names: list[list[str]], total_s: float
) -> list[dict[str, Any]]:
    """Every claim the detectors made, for the agent to weigh."""
    words = {d.spoken: d for d in REG.values()}
    return [
        {
            "id": f"s{section.number}:{name}",
            "section": section.number,
            "source": name,
            "wording": words[name].claim,
            "when": when_words(section.start_s, total_s),
            "evidence": words[name].how_we_know,
            "other_claims_here": [other for other in here if other != name],
        }
        for section, here in zip(sections, names, strict=True)
        for name in here
    ]


def apply_decision(names: list[list[str]], drop: list[str]) -> list[list[str]]:
    gone = set(drop)
    return [
        [name for name in here if f"s{number}:{name}" not in gone]
        for number, here in enumerate(names, start=1)
    ]


def _widespread(names: list[list[str]]) -> set[str]:
    """A source in most sections is said once for the whole recording, not section by section."""
    if len(names) < 2:
        return set()
    counts: dict[str, int] = {}
    for here in names:
        for name in here:
            counts[name] = counts.get(name, 0) + 1
    return {name for name, count in counts.items() if count * 2 >= len(names) and count >= 2}


def _named_here(names: list[str]) -> dict[str, list[str]]:
    likely = [n for n in names if n not in POSSIBLE_ONLY]
    possible = [n for n in names if n in POSSIBLE_ONLY]
    return {
        **({"likely_sources_here": likely} if likely else {}),
        **({"possible_sources_here": possible} if possible else {}),
    }


def build_facts(
    plan: dict[str, Any],
    clear_count: int,
    percussive_count: int,
    context: StoryContext | None = None,
    names: list[list[str]] | None = None,
    lead: str | None = None,
) -> dict[str, Any]:
    """Everything the writer may say, in words. No digits, no file names, no metadata."""
    total = float(plan["total_s"])
    by_section: dict[int, list[dict[str, Any]]] = {}
    for segment in plan["segments"]:
        if segment["kind"] == "closeup":
            by_section.setdefault(segment["section"], []).append(segment)
    widespread = _widespread(names or [])
    sections = []
    told_about_speed = False
    for index, section in enumerate(plan["sections"]):
        closeups = []
        for item in by_section.get(section["number"], []):
            low = item["examples"][0]["f_hi"] < LOW_SOUND_HZ
            closeups.append(_closeup_fact(item, low and not told_about_speed))
            told_about_speed = told_about_speed or low
        sections.append(
            {
                "segment": f"s{section['number']}",
                "when": when_words(section["start_s"], total),
                "lasts": span_words(section["end_s"] - section["start_s"]),
                "differs_from_the_rest": list(
                    dict.fromkeys(_describe(d) for d in section["differences"])
                )[:3],
                **_measured_section(context, index),
                **_named_here([n for n in (names[index] if names else []) if n not in widespread]),
                "closeups": closeups,
            }
        )
    return {
        "recording": {
            "length": span_words(total),
            "parts": count_words(len(sections)),
            "clear_sounds_found": count_words(clear_count),
            "short_bursts_listed": count_words(percussive_count),
        },
        "overview": {
            **_overview(plan, context),
            **({"lead_with": lead} if lead else {}),
            **({"heard_throughout": sorted(widespread)} if widespread else {}),
        },
        "limits": (
            ("Apart from what is named, none" if any(names or []) else "None")
            + " of these sounds was named by this tool. Sounds "
            "played together are alike in pitch and length, which does not prove a shared source."
        ),
        "sections": sections,
        "allowed_source_words": sorted(
            {w for group in (names or []) for name in group for w in SOURCE_WORDS[name]}
        ),
    }


def _wording_issues(sid: str, text: str, words: list[str], allowed: frozenset[str]) -> list[str]:
    issues: list[str] = []
    lowered = text.lower()
    if _DIGIT.search(text):
        issues.append(f"{sid}: contains digits; use plain words or omit them")
    for label, banned in (
        ("technical term", BANNED_TECHNICAL),
        ("story device", BANNED_STORY),
        ("unsupported sound source", BANNED_SOURCES - allowed),
    ):
        found = sorted(banned.intersection(words))
        if found:
            issues.append(f"{sid}: {label} not allowed: {', '.join(found)}")
    issues += [f"{sid}: filler, remove: {p}" for p in BANNED_FILLER if p in lowered]
    issues += [f"{sid}: do not promise or bait: {p}" for p in BANNED_BAIT if p in lowered]
    issues += [
        f"{sid}: you cannot know what other people know; say what this tool could not name: {p}"
        for p in BANNED_CLAIMS
        if p in lowered
    ]
    hype = sorted(BANNED_HYPE.intersection(words))
    if hype:
        issues.append(f"{sid}: hype, remove: {', '.join(hype)}")
    return issues


def _hedge_issues(sid: str, words: list[str], text: str) -> list[str]:
    if not HEDGED_WORDS.intersection(words):
        return []
    lowered = f"{text.lower()} "
    return (
        []
        if any(h in lowered for h in HEDGES)
        else [f"{sid}: say possibly when naming this source"]
    )


def _phrase_issues(
    sid: str, words: list[str], phrases: dict[tuple[str, ...], set[str]]
) -> list[str]:
    issues: list[str] = []
    for start in range(len(words) - REPEAT_WORDS + 1):
        key = tuple(words[start : start + REPEAT_WORDS])
        seen_in = phrases.setdefault(key, set())
        before = len(seen_in)
        seen_in.add(sid)
        if len(seen_in) == REPEAT_SEGMENTS and before < REPEAT_SEGMENTS:
            issues.append(f"{sid}: this wording is overused, say it differently: {' '.join(key)}")
    return issues


def _sentence_issues(sid: str, text: str, sentences: dict[str, str]) -> list[str]:
    issues: list[str] = []
    for sentence in _SENTENCE.split(text.strip()):
        key = sentence.strip().lower()
        if len(key.split()) >= 5:
            if key in sentences and sentences[key] != sid:
                issues.append(f"{sid}: repeats a sentence already used in {sentences[key]}")
            sentences.setdefault(key, sid)
    return issues


SOUND_WORDS = frozenset((
    "trill", "whistle", "pulse", "click", "moan", "boom", "knock", "grunt", "chirp", "snap",
    "crackle", "rumble", "hum", "song", "sweep", "croak", "buzz", "thump", "rattle",
))  # fmt: skip
CALLBACK_PHRASES = (
    "from the start", "the opening sound", "from the beginning", "heard first", "at the start",
    "we started", "back to the first",
)  # fmt: skip
_WORD_MIN_SHARED = 5
_TOTAL_COUNT = re.compile(r"\b(?:dozens|hundreds|thousands|millions) of sounds\b")


def _grounding_issues(sid: str, text: str, plan: dict[str, Any]) -> list[str]:
    """Story scripts only: describe a sound only with words from its own act's facts."""
    segments = {seg["id"]: seg for seg in plan["segments"]}
    segment = segments[sid]
    act = segment.get("act")
    related = [s for s in plan["segments"] if s is segment or (act and s.get("act") == act)]
    evidence = " ".join(str({k: v for k, v in s.items() if k != "clip"}) for s in related).lower()
    lowered = text.lower()
    words = {w.lower().rstrip("s") for w in _WORD.findall(text)}
    issues = [
        f"{sid}: '{w}' is not in the facts for this part; describe it only with the facts"
        for w in sorted(words & SOUND_WORDS)
        if w not in evidence
    ]
    callback_allowed = segment["kind"] == "close" or segment.get("facts", {}).get(
        "this_is_the_opening_sound"
    )
    if not callback_allowed and any(p in lowered for p in CALLBACK_PHRASES):
        issues.append(
            f"{sid}: this is not the opening sound; do not call it the sound from the start"
        )
    teasers = segment.get("facts", {}).get("you_may_mention_one_or_two", "")
    if segment["kind"] == "map" and teasers:
        wanted = {w for w in _WORD.findall(teasers.lower()) if len(w) >= _WORD_MIN_SHARED}
        if wanted and not wanted & {w.lower() for w in _WORD.findall(text)}:
            issues.append(f"{sid}: describe one or two of the coming parts: {teasers}")
    return issues


def script_issues(
    script: dict[str, str], plan: dict[str, Any], allowed_words: frozenset[str] = frozenset()
) -> list[str]:
    """Checks that need no model. Empty means the script may be used."""
    budgets = {seg["id"]: seg["words"] for seg in plan["segments"] if seg["words"]}
    issues = [f"{sid}: missing" for sid in budgets if not script.get(sid, "").strip()]
    issues += [f"{sid}: not a segment in the plan" for sid in script if sid not in budgets]
    sentences: dict[str, str] = {}
    phrases: dict[tuple[str, ...], set[str]] = {}
    sped_up_seen = False
    total_said = 0
    uncertainty = 0
    openers: dict[str, int] = {}
    for sid, text in script.items():
        if sid not in budgets:
            continue
        words = [w.lower() for w in _WORD.findall(text)]
        issues += _wording_issues(sid, text, words, allowed_words)
        issues += _hedge_issues(sid, words, text)
        issues += _phrase_issues(sid, words, phrases)
        issues += _sentence_issues(sid, text, sentences)
        if "hook" in plan:
            issues += _grounding_issues(sid, text, plan)
        uncertainty += any(p in text.lower() for p in BANNED_OUTSIDE_OUTRO)
        if uncertainty > MAX_UNCERTAINTY_MENTIONS:
            issues.append(f"{sid}: too many mentions that sounds are unidentified; say it less")
        opener = " ".join(words[:2])
        openers[opener] = openers.get(opener, 0) + 1
        if len(words) > 3 and openers[opener] > MAX_OPENER_REPEATS:
            issues.append(f"{sid}: starts the same way as other lines: {opener}")
        total_said += len(_TOTAL_COUNT.findall(text.lower()))
        if total_said > 1 and _TOTAL_COUNT.search(text.lower()):
            issues.append(f"{sid}: the total number of sounds is already said; say it only once")
        if SPED_UP in text.lower():
            if sped_up_seen:
                issues.append(f"{sid}: say only once in the whole script that sounds are sped up")
            sped_up_seen = True
        if len(words) > budgets[sid] * MAX_OVER_BUDGET:
            issues.append(f"{sid}: {len(words)} words, budget is about {budgets[sid]}; shorten it")
    return issues


def template_script(plan: dict[str, Any], facts: dict[str, Any]) -> dict[str, str]:
    """Plain narration with no model, so a video can always be produced."""
    record = facts["recording"]
    script = {
        "intro": f"This lasts {record['length']} and divides into {record['parts']} parts.",
        "outro": (
            f"In all there were {_of(record['clear_sounds_found'])} clear sounds and "
            f"{_of(record['short_bursts_listed'])} short bursts. {facts['limits']}"
        ),
    }
    for section in facts["sections"]:
        differs = " and ".join(section["differs_from_the_rest"][:2])
        script[section["segment"]] = (
            f"{section['when'].capitalize()}, for {section['lasts']}: {differs}."
        )
        for item in section["closeups"]:
            claim = f"{item['claim'].capitalize()} " if item.get("claim") else ""
            script[item["segment"]] = (
                f"{claim}{item['kind']}, at a {item['pitch']} pitch, {item['length']} long."
            )
    return script
