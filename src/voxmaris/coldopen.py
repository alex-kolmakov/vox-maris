"""The cold-open teaser: the analysis plan reshaped, with no model and no randomness.

  hook    the recording's main sound, drawn as it plays: the longest call whose pitch moves (a
          clean, tonal line that rises or falls), else the busiest seconds; one line: how dark
          the water is
  where   the water gives way to the globe, which closes in on the place; then the water opens
          out at the site again
  found   the total, said once
  rows    one sentence each, each followed by its sound; a row appears when it is talked about
  cta     the link, and nothing else

Counts per kind of sound are neither said nor shown: the sounds themselves stand in for them.
The unrecognised row plays sounds chosen to look and sound unlike the named ones and unlike each
other, so "whale" and "unknown" are never confused on screen.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from voxmaris.teaser import _number, about_words

HOOK_WORDS = 12
WHERE_WORDS = 9
DARKNESS = (
    (30.0, "bright, sunlit shallow water"),
    (200.0, "dim blue water, where sunlight fades"),
    (600.0, "near-dark water, far below the sunlight"),
    (11000.0, "the pitch-black ocean at depth"),
)
CTA_WORDS = 12
UNKNOWN_EXAMPLES = 3
UNKNOWN_S = (0.6, 3.0)  # long enough to hear, short enough to keep the row brief
LOUDEST_SHARE = 0.3  # candidates come from the loudest share of the clear sounds
AWAY_FROM_NAMED_S = 30.0  # never a stretch already shown as a named sound
MIN_LOW_HZ = 150.0  # low enough to need speeding up blurs into a blob on screen
BANDS = 16
SHAPE_WEIGHT = 2.0  # where the energy sits counts for more than tonality, movement or length
SHOWN_DB = 12.0  # a pitch row is drawn when it stands this far above the noise somewhere
STANDS_OUT_DB = 6.0  # energy counts only this far above the noise around the sound
TONAL_DB = 6.0  # a frame is tonal when one pitch stands this much further out still
TONAL_SHARE = 0.5  # a sound is tonal when at least this share of its frames are
SAME_PITCH_OCTAVES = 0.5
NOISE_PAD_S = 2.0  # the seconds either side that tell what the noise is
# The main sound: a call, not a hum or a crackle. Its pitch line moves at least a quarter octave,
# holds clean and tonal for most of it, is not jagged, has no gap (two sounds in one box), and
# lasts long enough to be the opening. The opening plays at most MAIN_MAX_S of it.
MAIN_MIN_S = 1.0
MAIN_MAX_S = 8.0
MAIN_MOVES_OCTAVES = 0.25
MAIN_TONAL_SHARE = 0.5
MAIN_RIDGE_SHARE = 0.5
MAIN_ROUGH_SHARE = 0.3
MAIN_GAP_S = 0.5
# Below this the pitch line is too coarse to tell a moving call from a wobbling hum.
MAIN_LOWEST_HZ = MIN_LOW_HZ
MAIN_BAND_MARGIN = 1.5  # the opening is drawn from its low pitch / this to its high pitch * this
BUSIEST = "the busiest few seconds of the recording"
LONGEST_CALL = "the longest call with a moving pitch found in the recording"
STYLE = {
    "show_counts": False,
    "reveal_rows": True,
    "plain_axes": True,
    "ribbon": False,
    "theme": "magma",  # the brand colours, from the magma spectrogram
    "water_grade": False,  # the background is photorealistic footage: no colour grade
    "clip_pad_s": 0.3,
    "between_clips_s": 0.8,
    "map_min_s": 6.5,  # long enough to read the site card while the globe closes in
    "cta_after_s": 1.5,
    "link_only": True,
    "site_card": True,
    "still_camera": True,  # ROV footage: the loop neither zooms nor turns it
}


Reader = Callable[[float, float], tuple[NDArray[np.float64], int]]  # (start, seconds) -> audio


def _stands_out(
    read: Reader, clip: dict[str, Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """The sound's spectrogram in dB above the noise around it (only what stands out), with the
    frequencies of its rows and the sample rate."""
    start = max(0.0, clip["t0"] - NOISE_PAD_S)
    x, rate = read(start, clip["t1"] - start + NOISE_PAD_S)
    window = 512 if rate >= 8000 else 256
    f, t, power = signal.spectrogram(x, rate, nperseg=window, noverlap=window * 3 // 4)
    db = 10 * np.log10(power + 1e-20)
    noise = np.median(db, axis=1, keepdims=True)  # mostly the seconds around the sound
    inside = (t >= clip["t0"] - start) & (t <= clip["t1"] - start)
    return np.clip(db[:, inside] - noise - STANDS_OUT_DB, 0, None), f, int(rate)


def shown_band(read: Reader, clip: dict[str, Any]) -> tuple[float, float]:
    """The pitch range to draw the sound in: from its lowest to its highest row that stands out
    clearly, so every harmonic of a stack is on screen, not only the one the detector boxed."""
    above, f, _ = _stands_out(read, clip)
    level = above.max(axis=1)
    rows = np.flatnonzero((level >= SHOWN_DB) & (f >= MIN_LOW_HZ))
    if rows.size == 0:
        return float(clip["f_lo"]), float(clip["f_hi"])
    lo, hi = float(f[rows[0]]), float(f[rows[-1]])
    return min(lo, float(clip["f_lo"])), max(hi, float(clip["f_hi"]))


def _looks(read: Reader, clip: dict[str, Any]) -> NDArray[np.float64]:
    """What a sound's spectrogram looks like, as numbers: where its energy stands out from the
    noise around it over pitch bands (a unit vector), how tonal it is, how its pitch moves, and
    how long it lasts. Two sounds that draw alike are close; a whistle, a groan and a stack of
    harmonics are far apart."""
    above, f, rate = _stands_out(read, clip)
    edges = np.geomspace(50.0, min(rate / 2, 8000.0), BANDS + 1)
    rows = [(f >= lo) & (f < hi) for lo, hi in pairwise(edges)]
    bands = np.array([above[r].mean() if r.any() else 0.0 for r in rows])
    shape = bands / (np.linalg.norm(bands) + 1e-9)
    strongest = above.max(axis=0)
    lit = strongest > 0
    peaks = f[np.argmax(above, axis=0)][lit]
    tonal = float(np.mean(strongest > TONAL_DB)) if strongest.size else 0.0
    moves = float(np.std(np.log2(np.maximum(peaks, 50.0)))) if peaks.size > 1 else 0.0
    length = math.log(max(clip["t1"] - clip["t0"], 0.05))
    main = float(np.log2(np.median(peaks))) if peaks.size else 0.0
    # how far its ridge stands out where it sounds: a smudge is low, a clear call high
    sharp = float(strongest[lit].mean()) if lit.any() else 0.0
    # the last three are not distances: main pitch in octaves, share of tonal frames, sharpness
    return np.concatenate([shape * SHAPE_WEIGHT, [tonal, moves, 0.5 * length, main, tonal, sharp]])


def _alike(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    """Both tonal, with their main pitch within half an octave: they draw as the same kind of
    line, whatever else differs."""
    tonal = a[-2] >= TONAL_SHARE and b[-2] >= TONAL_SHARE
    return bool(tonal and abs(a[-3] - b[-3]) < SAME_PITCH_OCTAVES)


def _near(sound: dict[str, Any], times: list[float]) -> bool:
    return any(abs(sound["t0"] - t) < AWAY_FROM_NAMED_S for t in times)


def distinct_unknowns(
    clear: list[dict[str, Any]], named: list[dict[str, Any]], read: Reader,
    count: int = UNKNOWN_EXAMPLES,
) -> list[dict[str, float]]:  # fmt: skip
    """`count` loud, clear sounds, each as unlike the named examples and the ones already chosen
    as possible (farthest-point choice on how their spectrograms look). Same input, same choice."""
    named_times = [clip["t0"] for clip in named]
    pool = [
        s
        for s in clear
        if UNKNOWN_S[0] <= s["t1"] - s["t0"] <= UNKNOWN_S[1]
        and s["f_lo"] >= MIN_LOW_HZ
        and not _near(s, named_times)
    ]
    if not pool:
        return []
    loudness = np.array([s["peak_db"] for s in pool])
    floor = np.quantile(loudness, 1 - LOUDEST_SHARE)
    pool = sorted((s for s in pool if s["peak_db"] >= floor), key=lambda s: s["t0"])

    def look(clip: dict[str, Any]) -> NDArray[np.float64]:
        return _looks(read, clip)

    looks = np.array([look(s) for s in pool])
    named_looks = [look(clip) for clip in named]
    sharpness = looks[:, -1]
    blurred = np.flatnonzero(sharpness < np.median(sharpness))  # smudges read as noise on screen
    banned = [i for i, a in enumerate(looks) if any(_alike(a, b) for b in named_looks)]
    banned += blurred.tolist()
    points = looks[:, :-3]
    reference = [b[:-3] for b in named_looks]
    chosen: list[int] = []
    for _ in range(min(count, len(pool))):
        if reference:
            distance = np.min([np.linalg.norm(points - r, axis=1) for r in reference], axis=0)
        else:  # nothing to differ from yet: start from the loudest
            distance = np.array([s["peak_db"] for s in pool], float)
        distance[chosen + banned] = -np.inf
        if np.isneginf(distance).all():
            break
        best = int(np.argmax(distance))
        chosen.append(best)
        reference.append(points[best])
        banned += [i for i, a in enumerate(looks) if _alike(a, looks[best])]
    # the most striking last, just before the link
    picks = [pool[i] for i in sorted(chosen, key=lambda i: sharpness[i])]
    out = []
    for s in picks:
        lo, hi = shown_band(read, s)
        out.append({"t0": float(s["t0"]), "t1": float(s["t1"]), "f_lo": lo, "f_hi": hi})
    return out


def to_the_hundred(n: int) -> str:
    """A count said as words, rounded down to the hundred, so it matches the number on screen:
    7,868 is "more than seven thousand eight hundred"."""
    if n < 1000:
        return about_words(n)
    thousands, hundreds = divmod(n // 100, 10)
    said = f"{_number(thousands)} thousand" + (f" {_number(hundreds)} hundred" if hundreds else "")
    return f"more than {said}" if n % 100 else said


def darkness(depth_m: float) -> str:
    """How dark the water is at a depth, in the words the opening line may use."""
    for deepest, words in DARKNESS:
        if depth_m < deepest:
            return words
    return DARKNESS[-1][1]


def _moving_pitch(sound: dict[str, Any]) -> bool:
    """A call whose pitch rises or falls in one clean line, long enough to open with."""
    line = sound.get("contour") or {}
    pitch = (sound.get("measures") or {}).get("freq_50") or 0.0
    return bool(
        line
        and pitch >= MAIN_LOWEST_HZ
        and sound["t1"] - sound["t0"] >= MAIN_MIN_S
        and line["range_octaves"] >= MAIN_MOVES_OCTAVES
        and line["tonal_frames"] >= MAIN_TONAL_SHARE
        and line["ridge_share"] >= MAIN_RIDGE_SHARE
        and line["rough_share"] <= MAIN_ROUGH_SHARE
        and line["gap_s"] <= MAIN_GAP_S
    )


def main_sound(clear: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The recording's main sound: the longest clear call whose pitch moves (the louder of two
    as long), or None when no sound is one."""
    calls = [s for s in clear if _moving_pitch(s)]
    if not calls:
        return None
    return max(calls, key=lambda s: (round(s["t1"] - s["t0"], 2), s["peak_db"], -s["t0"]))


def _call_band(call: dict[str, Any]) -> tuple[float, float]:
    """The pitch range to draw the main call in: around where most of its energy is, so its line
    fills the picture instead of a sliver of the detector's box."""
    m = call["measures"]
    return float(m["freq_5"]) / MAIN_BAND_MARGIN, float(m["freq_95"]) * MAIN_BAND_MARGIN


def _hook(
    intro: dict[str, Any], meta: dict[str, Any], clear: list[dict[str, Any]]
) -> dict[str, Any]:
    """The opening: the main sound itself, then one line about how dark the water is. No place
    and no numbers: the next slide shows them. Without a moving-pitch call, the busiest seconds."""
    light = {"the_water_here": darkness(float(meta["depth_m"]))} if "depth_m" in meta else {}
    clip, playing = intro["clip"], BUSIEST
    call = main_sound(clear)
    if call is not None:
        lo, hi = _call_band(call)
        end = min(float(call["t1"]), float(call["t0"]) + MAIN_MAX_S)
        clip, playing = {"t0": float(call["t0"]), "t1": end, "f_lo": lo, "f_hi": hi}, LONGEST_CALL
    return {
        "id": "h_hook",
        "kind": "hook",
        "words": HOOK_WORDS,
        "clip": clip,
        "playing": playing,  # for the record only: the line itself never says what plays
        "facts": light,
    }


def _where(meta: dict[str, Any], total_s: float) -> dict[str, Any]:
    """The place, said briefly; coordinates, depth and date are on the screen instead."""
    return {
        "id": "m_where",
        "kind": "where",
        "words": WHERE_WORDS,
        "facts": {
            **({"place": meta["place"]} if "place" in meta else {}),
            "on_screen_already": "coordinates, depth and date",
        },
    }


def cold_open(
    plan: dict[str, Any], clear: list[dict[str, Any]], read: Reader, shape: str = "landscape"
) -> dict[str, Any]:
    """The analysis plan as a cold-open teaser. Needs the busiest-seconds clip (the intro) and
    the place on the map; anything else the plan has is kept as it is."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for segment in plan["segments"]:
        by_kind.setdefault(segment["kind"], []).append(segment)
    meta = plan.get("meta", {})
    if "intro" not in by_kind or not ("lat" in meta and "lon" in meta):
        raise ValueError("a cold open needs the busiest seconds and the place's coordinates")
    named = [c for row in by_kind.get("row", []) if row.get("label") for c in row["examples"]]
    rows = []
    for row in by_kind.get("row", []):
        facts = {"this_kind": row["facts"]["this_row"]}
        if row.get("label"):
            examples = row["examples"]
        else:
            examples = distinct_unknowns(clear, named, read) or row["examples"]
            facts["how_many"] = "most of the sounds found"
        rows.append({**row, "kind": "sound", "facts": facts, "examples": examples})
    counts = [
        {
            **found,
            "kind": "count",
            "facts": {"separate_sounds_found": to_the_hundred(int(plan["found"]))},
        }
        for found in by_kind.get("found", [])
    ]
    cta = {
        **by_kind["cta"][0],
        "words": CTA_WORDS,
        "facts": {"what_viewers_can_do": "listen to every sound on the page, and say what it is"},
    }
    segments = [
        _hook(by_kind["intro"][0], meta, clear),
        _where(meta, plan["total_s"]),
        *counts,
        *rows,
        cta,
    ]
    return {
        **plan,
        **STYLE,
        "style": "cold_open",
        "format": shape,  # "landscape" (1920x1080) or "vertical" (1080x1920, a phone short)
        "segments": segments,
        "chapters": [  # three or more, each at least ten seconds, as YouTube needs
            {"title": "Under water", "segment": "h_hook"},
            {"title": "What was found", "segment": "i_found"},
            *([{"title": "Not recognised", "segment": rows[-1]["id"]}] if len(rows) > 1 else []),
        ],
    }
