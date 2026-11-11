"""Turn what was found into a video people want to keep watching.

The shape is fixed, the content is not: open cold on the best sound, promise what is coming,
then move through different kinds of act, best find last, and end by sending people to the page.
Everything is chosen from measurements, so any recording gets the same treatment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from voxmaris.sections import Section, SectionStats
from voxmaris.storyboard import (
    BIOLOGICAL,
    COLUMN_S,
    LOW_SOUND_HZ,
    REG,
    RULES,
    SHRIMP,
    SHRIMP_ID,
    VESSEL,
    VESSEL_ID,
    _box,
    _by_pitch,
    _centre,
    _matches_shape,
    _similar_in,
    contour_kind,
    count_words,
    repeat_count,
    show_grade,
    span_words,
    when_words,
)

MAX_ACTS = 5
HOOK_KINDS = ("named", "biological", "mystery")
HOOK_FACTS = {"sounds_like", "played_faster"}
COMPARISONS = ("pitch", "lasts")
MAX_COMPARED_BEATS = 2
LISTEN_LEAD_S = 1.0
AUDIBLE_BONUS = 30.0
LONG_CALL_BONUS_PER_S = 2.0
LONG_CALL_CAP_S = 10.0
POSSIBLY_PENALTY = 10.0
SCORE = {
    "named": 100.0,
    "biological": 80.0,
    "mystery": 60.0,
    "vessel": 40.0,
    "ambient": 30.0,
    "change": 20.0,
}
PRIORITY_AUDIBLE_HZ = 250.0
MAX_DOTS = 400
MIN_MYSTERY_REPEATS = 6
VERY_LOW_HZ = 100.0
LOW_HZ = 400.0
HIGH_HZ = 2500.0
# The renderer speeds up anything below LOW_SOUND_HZ by its SPEED_UP; a test keeps them in step.
PLAYED_FASTER = "played eight times faster here, so that it can be heard"
VESSEL_CLIP_S = 8.0  # a boat is recognised in seconds; the whole pass is not worth the time
MIN_CHANGE_DB = 8.0  # smaller shifts are not visible or audible enough to carry a part
# Calm narration runs at about a hundred and fifty words a minute, with pauses between sentences.
WORDS = {
    "hook": 22, "map": 45, "listen": 12, "reveal": 45, "more": 28, "scene": 40, "compare": 34,
    "dots": 34, "game": 12, "game_answer": 24, "rise": 40, "close": 30, "cta": 24,
}  # fmt: skip
READING_GUIDE = (
    "time runs from left to right across the whole recording, higher up is higher in pitch, "
    "and brighter means louder"
)
# How each kind of part is announced aloud before it plays. Titles are for the screen.
TEASERS = {
    "named": "another sound this tool could put a name to",
    "biological": "a smooth call that moves in pitch",
    "ambient": "the sound underneath everything else",
    "change": "how the sound changes from one part of the recording to the next",
    "mystery": "a short sound that keeps coming back",
    "vessel": "something that passes by",
}
ACT_TITLES = {
    "ambient": "The sound that never stops",
    "change": "Before and after",
    "mystery": "Again and again",
    "vessel": "Something passing",
    "biological": "Is something calling?",
}


def pitch_comparison(hz: float) -> str | None:
    """Plain words, and only when pitch is worth a mention: "middle in pitch" tells a listener
    nothing, and comparisons to instruments confused more than they helped."""
    if hz < VERY_LOW_HZ:
        return "very low, near the bottom of what people can hear"
    if hz < LOW_HZ:
        return "low and deep"
    return "high" if hz >= HIGH_HZ else None


def length_comparison(seconds: float) -> str:
    """How long it lasts, said the way a person would: no breaths or heartbeats."""
    bands = (
        (0.4, "a fraction of a second"),
        (0.8, "about half a second"),
        (1.5, "about a second"),
        (2.5, "about two seconds"),
        (6.0, "a few seconds"),
        (15.0, "several seconds"),
    )
    return next((text for limit, text in bands if seconds < limit), "more than ten seconds")


@dataclass
class Find:
    kind: str
    title: str
    examples: list[dict[str, float]]
    score: float
    label: str
    facts: dict[str, Any] = field(default_factory=dict)
    dots: list[tuple[float, float]] = field(default_factory=list)
    teaser: str = ""
    dot_count: int = 0

    @property
    def tease(self) -> str:
        """What the viewer is promised before the answer: never the name itself."""
        return self.teaser or TEASERS.get(self.kind) or self.title


def _background(key: str) -> dict[str, str]:
    """What is known about a source in general, vetted in sources.yaml; never about this recording."""
    about = REG[key].about
    return {"background": about} if about else {}


def _sound_facts(row: dict[str, Any]) -> dict[str, Any]:
    pitch = pitch_comparison(_centre(row))
    return {
        **({"pitch": pitch} if pitch else {}),
        "lasts": length_comparison(row["t1"] - row["t0"]),
        **({"played_faster": PLAYED_FASTER} if row["f_hi"] < LOW_SOUND_HZ else {}),
    }


SAME_PITCH_RATIO = 2 ** (1 / 4)  # within a quarter octave
SAME_LENGTH_RATIO = 1.5


def _between(examples: list[dict[str, Any]]) -> dict[str, str]:
    """One thing a listener can check while the examples play: measured, not imagined."""
    centres = [_centre(e) for e in examples]
    lengths = [max(e["t1"] - e["t0"], 1e-3) for e in examples]
    starts = [e["t0"] for e in examples]
    pitch_same = max(centres) / max(min(centres), 1e-3) <= SAME_PITCH_RATIO
    length_same = max(lengths) / min(lengths) <= SAME_LENGTH_RATIO
    if pitch_same and length_same:
        cue = "how closely they match one another"
    elif pitch_same:
        cue = "the pitch stays put while the length changes"
    elif length_same:
        cue = "the length stays put while the pitch moves"
    else:
        cue = "how much they differ from one another"
    return {"listen_for": cue, "found_apart_by": span_words(max(starts) - min(starts))}


def _call_seconds(row: dict[str, Any]) -> float:
    """How long a smooth, pitch-varying sound holds without a break. Zero for anything else."""
    if not contour_kind(row):
        return 0.0
    return float((row["t1"] - row["t0"]) * row["contour"].get("tonal_frames", 1.0))


def _call_first(row: dict[str, Any]) -> tuple[float, float]:
    """The longest unbroken pitch-varying sound comes first; loudness only breaks ties."""
    return (_call_seconds(row), row["peak_db"])


def _call_bonus(row: dict[str, Any]) -> float:
    return min(_call_seconds(row), LONG_CALL_CAP_S) * LONG_CALL_BONUS_PER_S


def _audible_bonus(row: dict[str, float]) -> float:
    """Low sounds have to be sped up to be heard, which makes them weaker on screen."""
    return AUDIBLE_BONUS if row["f_hi"] >= PRIORITY_AUDIBLE_HZ else 0.0


def _similar_points(
    row: dict[str, Any], pool: list[dict[str, Any]]
) -> tuple[list[tuple[float, float]], int]:
    alike = sorted(_similar_in(row, pool), key=lambda r: r["t0"])
    step = max(1, len(alike) // MAX_DOTS)
    return [(r["t0"], _centre(r)) for r in alike[::step]], len(alike)


def _teaser(row: dict[str, Any], noun: str) -> str:
    """How the next part is announced: a description a listener can hold on to, never a name."""
    centre, length = _centre(row), row["t1"] - row["t0"]
    size = "short" if length < 1.0 else "long" if length > 4.0 else ""
    height = "very low" if centre < VERY_LOW_HZ else "low" if centre < LOW_HZ else ""
    height = "high" if centre >= HIGH_HZ else height
    words = " ".join(w for w in (size, height) if w)
    return f"a {words} {noun}".replace("  ", " ")


def _examples(
    row: dict[str, Any], clear: list[dict[str, Any]], apart_s: float = 30.0
) -> list[dict[str, float]]:
    near = [o for o in _similar_in(row, clear) if abs(o["t0"] - row["t0"]) >= apart_s]
    near.sort(key=lambda o: o["peak_db"], reverse=True)
    return [_box(row), *[_box(o) for o in near[:2]]]


def _named_finds(
    every: list[dict[str, Any]],
    clear: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
) -> list[Find]:
    finds: list[Find] = []
    for key, items in runs.items():
        detector = REG[key]
        inside = [
            r
            for r in every
            if _matches_shape(r, detector) and any(a <= r["t0"] and r["t1"] <= b for a, b in items)
        ]
        if not inside:
            continue
        row = max(inside, key=_call_first)
        finds.append(
            Find(
                "named",
                detector.spoken.capitalize(),
                _examples(row, inside),
                SCORE["named"]
                - (detector.claim == "possibly") * POSSIBLY_PENALTY
                + _audible_bonus(row)
                + _call_bonus(row),
                key,
                {
                    **_sound_facts(row),
                    "source": detector.spoken,
                    "claim": detector.claim,
                    "how_we_know": detector.how_we_know,
                    **_background(key),
                    "stretches_found": count_words(len(items)),
                },
                teaser=_teaser(row, "call" if detector.claim == "probably" else "pulse"),
            )
        )
    return finds


def _biological_finds(clear: list[dict[str, Any]], named: list[tuple[float, float]]) -> list[Find]:
    # A call inside a stretch that already has a name is that named sound, not a second find.
    graded = [
        r
        for r in clear
        if contour_kind(r) and not any(a <= r["t0"] and r["t1"] <= b for a, b in named)
    ]
    # A sound too short to carry a moment alone may still lead when enough like it play with it.
    calls = [
        r
        for r in graded
        if show_grade(r) == "alone" or len(_similar_in(r, graded)) + 1 >= RULES.show_group_size
    ]
    calls.sort(key=_call_first, reverse=True)
    if not calls:
        return []
    row = calls[0]
    return [
        Find(
            "biological",
            "A call that moves in pitch",
            # A group is heard as a group: its members may sit seconds apart.
            _examples(row, graded, 30.0 if show_grade(row) == "alone" else 0.0),
            SCORE["biological"] + _call_bonus(row) + _audible_bonus(row),
            "biological_call",
            {
                **_sound_facts(row),
                "sounds_like": "a call that moves smoothly in pitch",
                **_background("biological_call"),
                "source": BIOLOGICAL,
                "claim": "probably",
                "others_like_it": count_words(len(_similar_in(row, graded))),
            },
            [(r["t0"], _centre(r)) for r in calls[:MAX_DOTS]],
            teaser=_teaser(row, "call that moves in pitch"),
            dot_count=len(calls),
        )
    ]


def _mystery_finds(
    clear: list[dict[str, Any]], percussive: list[dict[str, Any]], pool: list[dict[str, Any]],
    shrimp_everywhere: bool,
) -> list[Find]:  # fmt: skip
    short = [
        r for r in [*clear, *percussive] if r.get("confirmed_repeats", 0) >= MIN_MYSTERY_REPEATS
    ]
    if shrimp_everywhere:
        short = [r for r in short if r["f_lo"] < (REG[SHRIMP_ID].min_closeup_hz or 0.0)]
    if not short:
        return []
    row = max(short, key=lambda r: (repeat_count(r, pool), r["peak_db"]))
    points, total = _similar_points(row, pool)
    return [
        Find(
            "mystery",
            ACT_TITLES["mystery"],
            [
                _box(row),
                *[
                    _box(r)
                    for r in sorted(_similar_in(row, short), key=lambda s: -s["peak_db"])[:1]
                ],
            ],
            SCORE["mystery"] + min(repeat_count(row, pool), 40) / 4 + _audible_bonus(row),
            "mystery",
            {
                **_sound_facts(row),
                "similar_sounds_in_the_recording": count_words(total),
                "where": "scattered through the whole recording",
            },
            points,
            dot_count=total,
        )
    ]


def _in_passage(row: dict[str, Any], passages: list[tuple[float, float, float]]) -> bool:
    return any(start <= row["t0"] <= end for start, end, _ in passages)


def collect_finds(
    sections: list[Section],
    stats: tuple[SectionStats, ...],
    clear: list[dict[str, Any]],
    percussive: list[dict[str, Any]],
    every: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]],
    names: list[list[str]],
    found: list[dict[str, Any]],
    total_s: float,
) -> list[Find]:
    """Everything worth a place in the video, scored. No per-recording decisions."""
    pool = [*every, *percussive]
    flat = [n for here in names for n in here]
    shrimp_everywhere = flat.count(SHRIMP) * 2 >= len(sections)
    spoken_runs = {k: v for k, v in runs.items() if REG[k].spoken in flat}
    named = _named_finds(every, clear, spoken_runs)
    claimed = [span for find in named for span in spoken_runs[find.label]]

    # Inside a boat passage, a short sound is most likely part of the boat: once the video has
    # said "boat", playing a piece of it again as a new find would mislead.
    def away(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if not _in_passage(r, passages)]

    finds = [
        *named,
        *_biological_finds(away(clear), claimed),
        *_mystery_finds(away(clear), away(percussive), pool, shrimp_everywhere),
    ]
    crackle = [c["crackle"] for c in found if c.get("crackle")]
    if SHRIMP in flat and crackle:
        best = max(
            sections, key=lambda s: names[s.number - 1].count(SHRIMP) * (s.end_s - s.start_s)
        )
        t0 = min(best.ambience_s + 20.0, best.end_s - 12.0)
        rate = float(np.median([c["rate"] for c in crackle]))
        finds.append(
            Find(
                "ambient",
                ACT_TITLES["ambient"],
                [{"t0": t0, "t1": t0 + 10.0, "f_lo": 2000.0, "f_hi": min(16000.0, 1e9)}],
                SCORE["ambient"],
                SHRIMP_ID,
                {
                    "source": REG[SHRIMP_ID].spoken,
                    "claim": "probably",
                    "clicks_each_second": round(rate),
                    "how_we_know": REG[SHRIMP_ID].how_we_know,
                    **_background(SHRIMP_ID),
                },
            )
        )
    if VESSEL in flat and passages:
        start, end, loudest = max(passages, key=lambda p: p[1] - p[0])
        # `loudest` is where the loudest column starts; play around its middle, inside the pass.
        middle = loudest + COLUMN_S / 2
        t0 = max(start, min(middle - VESSEL_CLIP_S / 2, end - VESSEL_CLIP_S))
        band = REG[VESSEL_ID].band_hz or (20.0, 1000.0)
        finds.append(
            Find(
                "vessel",
                ACT_TITLES["vessel"],
                [
                    {
                        "t0": t0,
                        "t1": t0 + VESSEL_CLIP_S,
                        "f_lo": band[0],
                        "f_hi": band[1],
                    }
                ],
                SCORE["vessel"],
                VESSEL_ID,
                {
                    "source": VESSEL,
                    "claim": "possibly",
                    "lasts": span_words(end - start),
                    "others_like_it": count_words(len(passages) - 1),
                    "how_we_know": REG[VESSEL_ID].how_we_know,
                    **_background(VESSEL_ID),
                    "window": [start, end],
                },
            )
        )
    if len(sections) >= 2 and len(stats) == len(sections):
        jumps = [
            sum(abs(a - b) for a, b in zip(stats[i].band_db, stats[i + 1].band_db, strict=True))
            for i in range(len(sections) - 1)
        ]
        i = int(np.argmax(jumps))
        before, after = _by_pitch(stats[i]), _by_pitch(stats[i + 1])
        loudest_change = max(after, key=lambda w: abs(after[w] - before[w]))
        delta = after[loudest_change] - before[loudest_change]
    else:
        delta = 0.0
    if abs(delta) >= MIN_CHANGE_DB:
        finds.append(
            Find(
                "change",
                ACT_TITLES["change"],
                [
                    {
                        "t0": max(sections[i].start_s, sections[i + 1].start_s - 70.0),
                        "t1": sections[i + 1].start_s - 60.0,
                        "f_lo": 10.0,
                        "f_hi": 1e9,
                    },
                    {
                        "t0": sections[i + 1].start_s + 60.0,
                        "t1": sections[i + 1].start_s + 70.0,
                        "f_lo": 10.0,
                        "f_hi": 1e9,
                    },
                ],
                SCORE["change"],
                "change",
                {
                    "when": when_words(sections[i + 1].start_s, total_s),
                    "what_changes": f"{'louder' if delta > 0 else 'quieter'} at {loudest_change} pitches",
                },
            )
        )
    return finds


def _ordered_acts(finds: list[Find], hook: Find) -> list[Find]:
    """Second-best first to hold on after the opening, weakest in the middle, the best one last."""
    others = sorted([f for f in finds if f is not hook], key=lambda f: f.score, reverse=True)
    chosen = others[: MAX_ACTS - 1]
    if not chosen:
        return [hook]
    return [chosen[0], *chosen[:0:-1], hook]


def _act_segments(number: int, find: Find, opening: bool = False) -> list[dict[str, Any]]:
    prefix = f"a{number}"
    base = {"act": number}
    # Announced at the start of its own part, before its sound plays; announcing it at the end
    # of the part before put the words ahead of that part's own examples.
    intro = {} if opening else {"this_part_is_about": find.tease}
    if find.kind in ("named", "biological"):
        # The opening already played this clip cold, so its own part skips the silent beat.
        silent: list[dict[str, Any]] = [
            {
                "id": f"{prefix}_listen",
                "kind": "listen",
                "words": WORDS["listen"],
                "clip": find.examples[0],
                "tease": find.tease,
                "facts": intro,
            }
        ]
        others = find.examples[1:]
        beats: list[dict[str, Any]] = [
            *([] if opening else silent),
            {
                "id": f"{prefix}_reveal",
                "kind": "reveal",
                "words": WORDS["reveal"],
                "clip": find.examples[0],
                "facts": {**find.facts, **({"this_is_the_opening_sound": True} if opening else {})},
            },
        ]
        if others:
            beats.append(
                {
                    "id": f"{prefix}_more",
                    "kind": "examples",
                    "words": WORDS["more"],
                    "examples": others,
                    "facts": {
                        "count_played": count_words(len(others)),
                        **_between(find.examples),
                    },
                }
            )
    elif find.kind == "ambient":
        beats = [
            {
                "id": f"{prefix}_scene",
                "kind": "scene",
                "words": WORDS["scene"],
                "clip": find.examples[0],
                "facts": {**intro, **find.facts},
            }
        ]
    elif find.kind == "change":
        beats = [
            {
                "id": f"{prefix}_compare",
                "kind": "compare",
                "words": WORDS["compare"],
                "clips": find.examples,
                "facts": {**intro, **find.facts},
            }
        ]
    elif find.kind == "vessel":
        beats = [
            {
                "id": f"{prefix}_rise",
                "kind": "rise",
                "words": WORDS["rise"],
                "clip": find.examples[0],
                "window": find.facts["window"],
                "facts": {k: v for k, v in {**intro, **find.facts}.items() if k != "window"},
            }
        ]
    else:
        pair = find.examples[1:] if len(find.examples) > 2 else find.examples
        beats = [
            {
                "id": f"{prefix}_dots",
                "kind": "dots",
                "words": WORDS["dots"],
                "clip": find.examples[0],
                "dots": find.dots,
                "dot_count": find.dot_count,
                "facts": {**intro, **find.facts},
            },
            {
                "id": f"{prefix}_game",
                "kind": "game",
                "words": WORDS["game"],
                "examples": pair,
                "facts": {"question": "are these the same sound?"},
            },
            {
                "id": f"{prefix}_answer",
                "kind": "game_answer",
                "words": WORDS["game_answer"],
                "examples": pair,
                "silent": True,
                "facts": {
                    "answer": "they match closely in pitch, length and character, which does not prove one source",
                },
            },
        ]
    return [{**base, "title": find.title, "label": find.label, **beat} for beat in beats]


def build_story(
    finds: list[Find], sections: list[Section], total_s: float, clear_count: int,
    percussive_count: int, page_url: str = "",
) -> dict[str, Any]:  # fmt: skip
    """The ordered list of what the viewer sees and hears."""
    if not finds:
        finds = [_quiet_find(sections, total_s)]
    audible = [
        f for f in finds if f.kind in HOOK_KINDS and f.examples[0]["f_hi"] >= PRIORITY_AUDIBLE_HZ
    ]
    short = [f for f in finds if f.kind in HOOK_KINDS]
    hook = max(audible or short or finds, key=lambda f: f.score)
    acts = _ordered_acts(finds, hook)
    hook_clip = hook.examples[0]
    teasers = [act.tease for act in acts]
    segments: list[dict[str, Any]] = [
        {
            "id": "o_hook",
            "kind": "hook",
            "words": WORDS["hook"],
            "clip": hook_clip,
            "title": hook.tease[:1].upper() + hook.tease[1:],  # spoken mid-sentence, shown alone
            "label": hook.label,
            "facts": {
                **{k: v for k, v in hook.facts.items() if k in HOOK_FACTS},
                **({"this_tool_could_not_name_it": True} if hook.kind == "mystery" else {}),
                "recording_length": span_words(total_s),
            },
        },
        {
            "id": "o_map",
            "kind": "map",
            "words": WORDS["map"],
            "facts": {
                "recording_length": span_words(total_s),
                "how_to_read_the_picture": READING_GUIDE,
                "you_may_mention_one_or_two": "; ".join(t.lower() for t in teasers[:-1]),
            },
        },
    ]
    chapters = [{"title": "Listen", "segment": "o_hook"}]
    for number, act in enumerate(acts, start=1):
        beats = _act_segments(number, act, opening=act is hook)
        chapters.append({"title": act.title, "segment": beats[0]["id"]})
        segments += beats
    limits = "This tool could not name most of these sounds."
    segments += [
        {
            "id": "e_close",
            "kind": "close",
            "words": WORDS["close"],
            "clip": hook_clip,
            "facts": {
                **(
                    {
                        "opening_sound_was": hook.facts["source"],
                        "claim": hook.facts.get("claim", ""),
                    }
                    if hook.kind != "mystery" and "source" in hook.facts
                    else {"this_tool_could_not_name_the_opening_sound": True}
                ),
                **{k: v for k, v in hook.facts.items() if k == "sounds_like"},
                "limits": limits,
            },
        },
        {
            "id": "e_cta",
            "kind": "cta",
            "words": WORDS["cta"],
            "facts": {
                "sounds_on_the_page": count_words(clear_count + percussive_count),
                "what_viewers_can_do": "listen to every sound, and mark what they think it is",
            },
        },
    ]
    chapters.append({"title": "Listen to all of them", "segment": "e_close"})
    return {
        "total_s": total_s,
        "sections": [
            {"number": s.number, "start_s": s.start_s, "end_s": s.end_s, "ambience_s": s.ambience_s}
            for s in sections
        ],
        "segments": segments,
        "chapters": chapters,
        "hook": hook.title,
        "acts": [act.title for act in acts],
        "page_url": page_url,
        "counts": {"clear": clear_count, "short_bursts": percussive_count},
    }


def _quiet_find(sections: list[Section], total_s: float) -> Find:
    section = max(sections, key=lambda s: s.unusualness)
    t0 = min(section.ambience_s, max(0.0, total_s - 12.0))
    return Find(
        "ambient", "A quiet recording", [{"t0": t0, "t1": t0 + 10.0, "f_lo": 10.0, "f_hi": 1e9}], 1.0,
        "quiet", {"what": "nothing stood out strongly in this recording"},
    )  # fmt: skip


def build_story_facts(plan: dict[str, Any]) -> dict[str, Any]:
    """What the writer may say, beat by beat, in words only."""
    words_of: dict[str, dict[str, Any]] = {}
    compared = 0
    sped_up = False
    for segment in plan["segments"]:
        if not segment["words"]:
            continue
        beat = {
            k: v
            for k, v in segment.get("facts", {}).items()
            if not isinstance(v, list) and k != "this_is_the_opening_sound"
        }
        # Said once: the first time a sound is sped up is when the viewer needs to hear why.
        if "played_faster" in beat:
            if sped_up:
                beat = {k: v for k, v in beat.items() if k != "played_faster"}
            sped_up = True
        if any(k in beat for k in COMPARISONS):
            compared += 1
            if compared > MAX_COMPARED_BEATS:
                beat = {k: v for k, v in beat.items() if k not in COMPARISONS}
        words_of[segment["id"]] = {"kind": segment["kind"], **beat}
    allowed = sorted(
        {w for s in plan["segments"] if s.get("label") in REG for w in REG[s["label"]].words}
    )
    return {"beats": words_of, "allowed_source_words": allowed}


def template_script(plan: dict[str, Any], facts: dict[str, Any]) -> dict[str, str]:
    """Plain narration with no model, so a video can always be produced."""
    script: dict[str, str] = {}
    for segment in plan["segments"]:
        if not segment["words"]:
            continue
        beat = segment.get("facts", {})
        script[segment["id"]] = _template_line(segment, beat)
    return script


_VAGUE_COUNTS = ("dozens", "hundreds", "thousands", "millions")


def _times(count: str) -> str:
    return f"{count} of times" if count in _VAGUE_COUNTS else f"{count} times"


def _how_many_sounds(count: str) -> str:
    if count in _VAGUE_COUNTS:
        return f"{count.capitalize()} of sounds are"
    return f"All {count} sounds are" if count else "All the sounds are"


OPENING_CALLBACK = "The sound from the start."


def add_callbacks(script: dict[str, str], plan: dict[str, Any]) -> dict[str, str]:
    """The opening sound's own reveal says so. Done in code: a writer cannot tell alike sounds apart."""
    out = dict(script)
    for segment in plan["segments"]:
        sid = segment["id"]
        opening = segment.get("facts", {}).get("this_is_the_opening_sound")
        if opening and sid in out and "from the start" not in out[sid].lower():
            out[sid] = f"{OPENING_CALLBACK} {out[sid]}"
    return out


def _template_line(segment: dict[str, Any], beat: dict[str, Any]) -> str:
    kind = segment["kind"]
    source = beat.get("source", "a sound")
    named = source if beat.get("claim", "") in source else f"{beat['claim']} {source}"
    background = beat.get("background", "")
    explained = f" {background[0].upper()}{background[1:]}." if background else ""
    faster = (
        " It is played faster here, so that it can be heard." if beat.get("played_faster") else ""
    )
    about = beat.get("this_part_is_about")
    intro = f"Next, {about}. " if about and kind != "listen" else ""
    lines = {
        "hook": "What could have made a sound like that?",
        "map": (
            f"This picture is the whole recording, {beat.get('recording_length', 'hours')} of it: "
            f"{beat.get('how_to_read_the_picture', READING_GUIDE)}. Coming up first, "
            f"{(beat.get('you_may_mention_one_or_two') or 'a few sounds').split(';')[0]}."
        ),
        "reveal": f"This is {named}.{faster}{explained}",
        "examples": f"Here are more like it, found {beat.get('found_apart_by', 'far')} apart. "
        f"Listen for {beat.get('listen_for', 'how they compare')}.",
        "listen": f"Next, {about or 'another sound'}.",
        "scene": f"{intro}Under everything else is {source}.{explained}",
        "compare": f"{intro}Listen to before and after: {beat.get('what_changes', 'the sound changes')}.",
        "dots": f"{intro}Each dot is a sound like this one. It turns up "
        f"{_times(beat.get('similar_sounds_in_the_recording', 'many'))}, "
        f"{beat.get('where', 'across the recording')}.",
        "game": "Are these two the same sound? Listen to both.",
        "game_answer": "They match closely, though that alone does not prove one source.",
        "rise": f"{intro}Over {beat.get('lasts', 'several minutes')}, the low sound climbs and falls "
        f"again. This is {named}.{explained}",
        "close": (
            f"Back to where we started: {beat.get('claim', '')} {beat['opening_sound_was']}. "
            f"{beat.get('limits', '')}"
            if "opening_sound_was" in beat
            else f"Back to where we started. This tool could not name that sound. "
            f"{beat.get('limits', '')}"
        ),
        "cta": f"{_how_many_sounds(beat.get('sounds_on_the_page', ''))} on the page. "
        "Listen, and mark what you hear.",
    }
    return lines[kind]
