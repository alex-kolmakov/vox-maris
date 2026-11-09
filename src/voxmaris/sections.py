"""Split a recording into stretches with a consistent soundscape. Pure numerics, no settings."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]

BAND_COUNT = 12
COLUMNS_PER_MINUTE = 6
MAX_BINS = 720
SMOOTH_MINUTES = 5
LONGEST_MIN_SECTION = 15
SHORTEST_MIN_SECTION = 2
MIN_K = 4
MAX_K = 7
MAX_SEARCH_K = 8
TOP_DIFFERENCES = 4
_EPS = 1e-9


@dataclass(frozen=True)
class Difference:
    feature: str
    amount: float


@dataclass(frozen=True)
class Section:
    number: int
    start_s: float
    end_s: float
    ambience_s: float
    differences: tuple[Difference, ...]
    unusualness: float


@dataclass(frozen=True)
class Minutes:
    starts: Matrix
    features: Matrix
    names: tuple[str, ...]


def _per_minute_bands(chunk: dict[str, Any]) -> tuple[Matrix, Matrix]:
    scape = chunk["soundscape"]
    db = np.asarray(scape["db"], float)
    if db.size == 0:
        return np.zeros((0, BAND_COUNT)), np.zeros(0)
    edges = np.asarray(scape["edges"], float)
    centres = np.sqrt(edges[:-1] * edges[1:])
    coarse = np.geomspace(edges[0], edges[-1], BAND_COUNT + 1)
    bands = np.column_stack(
        [db[:, (centres >= a) & (centres < b)].mean(axis=1) for a, b in pairwise(coarse)]
    )
    whole = bands.shape[0] // COLUMNS_PER_MINUTE
    rows = (
        np.stack(
            [
                bands[i * COLUMNS_PER_MINUTE : (i + 1) * COLUMNS_PER_MINUTE].mean(0)
                for i in range(whole)
            ]
        )
        if whole
        else np.zeros((0, BAND_COUNT))
    )
    return rows, chunk["start_s"] + np.arange(whole) * 60.0


def _band_names(chunk: dict[str, Any]) -> list[str]:
    edges = chunk["soundscape"]["edges"]
    coarse = np.geomspace(edges[0], edges[-1], BAND_COUNT + 1)
    return [f"level:{np.sqrt(a * b):.1f}" for a, b in pairwise(coarse)]


def _count(times: Matrix, starts: Matrix) -> Matrix:
    index = np.searchsorted(starts, times, side="right") - 1
    valid = (index >= 0) & (times < starts[index.clip(0)] + 60.0)
    return np.bincount(index[valid], minlength=len(starts)).astype(float)


def build_minutes(chunks: list[dict[str, Any]]) -> Minutes | None:
    """One row per analysed minute: level in each band, and how many sounds began."""
    parts = [_per_minute_bands(chunk) for chunk in chunks]
    if not parts or not sum(len(p[1]) for p in parts):
        return None
    bands = np.concatenate([p[0] for p in parts])
    starts = np.concatenate([p[1] for p in parts])
    every = [row for chunk in chunks for row in chunk["sounds"]]
    low = np.array([s["t0"] for s in every if s["scale"] == "LF"], float)
    main = np.array([s["t0"] for s in every if s["scale"] == "MAIN"], float)
    clicks = np.array([t for chunk in chunks for t in chunk["short_times"]], float)
    counts = np.column_stack([np.log1p(_count(values, starts)) for values in (low, main, clicks)])
    anomalies = bands - np.median(bands, axis=0, keepdims=True)
    named = next(c for c in chunks if np.asarray(c["soundscape"]["db"]).size)
    names = (*_band_names(named), "low_sounds", "higher_sounds", "clicks")
    return Minutes(starts, np.column_stack([anomalies, counts]), names)


def robust_z(features: Matrix) -> Matrix:
    """Scale each column robustly, then take a short rolling median to ignore brief events."""
    median = np.median(features, axis=0)
    spread = np.subtract(*np.percentile(features, [75, 25], axis=0))
    z = (features - median) / np.where(spread > _EPS, spread, 1.0)
    half = SMOOTH_MINUTES // 2
    return np.stack([np.median(z[max(0, i - half) : i + half + 1], axis=0) for i in range(len(z))])


def _binned(z: Matrix) -> tuple[Matrix, int]:
    size = max(1, int(np.ceil(len(z) / MAX_BINS)))
    if size == 1:
        return z, 1
    count = len(z) // size
    return np.stack([z[i * size : (i + 1) * size].mean(0) for i in range(count)]), size


def partition(z: Matrix, min_length: int) -> list[tuple[int, int]]:
    """Best split by least squares (dynamic programming); section count from the elbow."""
    n = len(z)
    k_limit = min(MAX_SEARCH_K, n // min_length)
    if k_limit <= 1:
        return [(0, n)]
    first = np.vstack([np.zeros(z.shape[1]), np.cumsum(z, axis=0)])
    second = np.vstack([np.zeros(z.shape[1]), np.cumsum(z**2, axis=0)])
    table = np.full((k_limit + 1, n + 1), np.inf)
    previous = np.zeros((k_limit + 1, n + 1), dtype=int)
    table[0, 0] = 0.0
    for k in range(1, k_limit + 1):
        for b in range(k * min_length, n + 1):
            options = np.arange((k - 1) * min_length, b - min_length + 1)
            lengths = (b - options)[:, None]
            sums = first[b] - first[options]
            costs = (second[b] - second[options] - sums**2 / lengths).sum(axis=1)
            totals = table[k - 1, options] + costs
            best = int(np.argmin(totals))
            table[k, b] = totals[best]
            previous[k, b] = options[best]
    chosen = _elbow(table[1:, n], k_limit)
    cuts: list[tuple[int, int]] = []
    b = n
    for k in range(chosen, 0, -1):
        a = int(previous[k, b])
        cuts.append((a, b))
        b = a
    return cuts[::-1]


def _elbow(costs: Matrix, k_limit: int) -> int:
    reduction = costs[0] - costs
    gain = np.diff(np.r_[0.0, reduction])
    low = min(MIN_K, k_limit)
    options = range(low, min(MAX_K, k_limit) + 1)
    return max(options, key=lambda k: gain[k - 1] - (gain[k] if k < k_limit else 0.0))


def find_sections(minutes: Minutes) -> list[Section]:
    z = robust_z(minutes.features)
    binned, size = _binned(z)
    min_minutes = int(np.clip(len(z) // 10, SHORTEST_MIN_SECTION, LONGEST_MIN_SECTION))
    cuts = partition(binned, max(1, min_minutes // size))
    overall = z.mean(axis=0)
    sections: list[Section] = []
    for number, (a_bin, b_bin) in enumerate(cuts, start=1):
        a, b = a_bin * size, min(b_bin * size, len(z)) if b_bin < len(binned) else len(z)
        part = z[a:b]
        mean = part.mean(axis=0)
        difference = mean - overall
        order = np.argsort(-np.abs(difference))[:TOP_DIFFERENCES]
        typical = a + int(np.argmin(((part - mean) ** 2).sum(axis=1)))
        sections.append(
            Section(
                number=number,
                start_s=float(minutes.starts[a]),
                end_s=float(minutes.starts[b - 1] + 60.0),
                ambience_s=float(minutes.starts[typical]),
                differences=tuple(
                    Difference(minutes.names[j], round(float(difference[j]), 2)) for j in order
                ),
                unusualness=float(np.sqrt((difference**2).mean())),
            )
        )
    return sections


@dataclass(frozen=True)
class SectionStats:
    """What a section measures like, for describing it. Levels are dB against the recording."""

    centres_hz: tuple[float, ...]
    band_db: tuple[float, ...]
    low_per_min: float
    higher_per_min: float
    clicks_per_min: float
    trend_db: float
    swing_db: float


def section_stats(minutes: Minutes, found: list[Section]) -> list[SectionStats]:
    centres = tuple(float(n.split(":")[1]) for n in minutes.names[:BAND_COUNT])
    results: list[SectionStats] = []
    for section in found:
        keep = (minutes.starts >= section.start_s) & (minutes.starts < section.end_s)
        part = minutes.features[keep]
        overall = part[:, :BAND_COUNT].mean(axis=1)
        third = max(1, len(overall) // 3)
        low, higher, clicks = np.expm1(part[:, BAND_COUNT:].mean(axis=0))
        results.append(
            SectionStats(
                centres_hz=centres,
                band_db=tuple(float(v) for v in part[:, :BAND_COUNT].mean(axis=0)),
                low_per_min=float(low),
                higher_per_min=float(higher),
                clicks_per_min=float(clicks),
                trend_db=float(overall[-third:].mean() - overall[:third].mean()),
                swing_db=float(overall.std()),
            )
        )
    return results
