"""Find sounds in audio. Pure signal processing: no files, no framework, no per-recording settings.

Every setting is a constant or derived from the sample rate, so a recording needs no tuning.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray
from scipy import ndimage, signal

Audio = NDArray[np.float64]
ScaleName = Literal["LF", "MAIN"]

PERCENTILE = 20.0
PATCH_THRESHOLD_DB = 9.0
BLOCK_S = 180.0
BLOCK_HOP_S = 30.0
ANALYSIS_MAX_RATE = 96000
MERGE_GAP_S = 0.3
MERGE_MARGIN = 0.15
CLEAR_PEAK_DB = 20.0
CLEAR_FRAME_DB = 10.0
CLEAR_MIN_OCCUPANCY = 0.85
CLEAR_MEDIAN_DB = 15.0
CLEAR_DISTINCT_DB = 8.0
CLEAR_CONTEXT_S = 3.0
CLEAR_FLANK_S = 2.0
CLEAR_MAX_OVERLAPS = 1
FLOOR_MARGIN_DB = 0.6
FLOOR_MIN_DB = 12.0
FLOOR_SECONDS = 180.0
FLOOR_SEEDS = (0, 1)
BAND_COUNT = 12
BAND_LOW_HZ = 200.0
BAND_BLOCK_S = 10.0
BAND_HOP_S = 2.0
BAND_SNR_DB = 10.0
BAND_MIN_S = 0.02
BAND_MAX_S = 3.0
BAND_GAP_S = 0.05
BAND_KEEP_PER_CHUNK = 300
BAND_CONSIDER_PER_CHUNK = 2000
CONTOUR_RESOLUTION = 0.03
CONTOUR_MAX_WINDOW_S = 0.05
CONTOUR_RIDGE_BINS = 2
CONTOUR_TONAL_FRAME_DB = 10.0
CONTOUR_MIN_FRAMES = 12
CONTOUR_JUMP_OCTAVES = 1 / 6
CONTOUR_SMOOTH_S = 0.03
CONTOUR_TURN_OCTAVES = 0.05
CONTOUR_GAP_DB = 15.0  # this far below the loudest frame counts as quiet
CRACKLE_MIN_RATE = 8000
CRACKLE_WINDOW_S = 10.0
CRACKLE_WINDOWS = 10
LTSA_COLUMN_S = 10.0
LTSA_BINS = 96
LTSA_LOW_HZ = 10.0
_EPS = 1e-20
_MAX_MAIN_HZ = 0.95


@dataclass(frozen=True)
class Scale:
    name: ScaleName
    decimate: int
    nfft: int
    hop: int
    low_hz: float
    high_hz: float
    min_dur: float
    min_pixels: int
    clear_min_s: float
    clear_max_s: float


def _power_of_two(value: float) -> int:
    return int(2 ** round(np.log2(max(value, 64.0))))


def scales_for(rate: int) -> list[Scale]:
    """Keep each scale's time resolution constant across sample rates."""
    nyquist = rate / 2
    nfft = _power_of_two(512 * rate / 16000)
    result = [Scale("MAIN", 1, nfft, nfft // 2, 200.0, _MAX_MAIN_HZ * nyquist, 0.15, 10, 0.4, 30.0)]
    factor = max(1, round(rate / 1000))
    low_rate = rate / factor
    result.append(
        Scale(
            "LF",
            factor,
            _power_of_two(512 * low_rate / 1000),
            _power_of_two(128 * low_rate / 1000),
            10.0,
            min(200.0, _MAX_MAIN_HZ * low_rate / 2),
            1.0,
            12,
            1.5,
            60.0,
        )
    )
    return result


def _spectrogram_db(
    x: Audio, rate: float, nfft: int, hop: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    f, t, power = signal.spectrogram(x, rate, nperseg=nfft, noverlap=nfft - hop)
    return f, t, 10 * np.log10(power + _EPS)


def rolling_background(
    db: NDArray[np.float64], dt: float, block_s: float, hop_s: float
) -> NDArray[np.float64]:
    """A percentile over a sliding block (time on the last axis), interpolated between blocks.

    A recording shorter than one block falls back to one estimate for the whole recording.
    """
    frames = db.shape[-1]
    block = max(8, round(block_s / dt))
    step = max(1, round(hop_s / dt))
    if frames <= block + step:
        return np.percentile(db, PERCENTILE, axis=-1, keepdims=True)
    centres = np.arange(block // 2, frames - block // 2, step)
    values = np.stack(
        [
            np.percentile(db[..., c - block // 2 : c + block // 2], PERCENTILE, axis=-1)
            for c in centres
        ],
        axis=-1,
    )
    positions = np.arange(frames)
    result = np.empty(db.shape)
    for index in np.ndindex(db.shape[:-1]):
        result[index] = np.interp(positions, centres, values[index])
    return result


@dataclass(frozen=True)
class NoiseFloors:
    """What pure noise can reach: one level per scale, and one per percussive band."""

    LF: float
    MAIN: float
    percussive: tuple[float, ...]


@dataclass
class Patch:
    scale: ScaleName
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    peak_db: float

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


def _decimated(x: Audio, factor: int) -> Audio:
    return x if factor == 1 else signal.resample_poly(x, 1, factor)


def find_patches(x: Audio, rate: float, scale: Scale) -> tuple[list[Patch], list[float]]:
    """Connected regions that stand out from the background. Also counts ones too short to list."""
    audio = _decimated(x, scale.decimate)
    audio_rate = rate / scale.decimate
    if len(audio) < 2 * scale.nfft:
        return [], []
    f, t, db = _spectrogram_db(audio, audio_rate, scale.nfft, scale.hop)
    keep = (f >= scale.low_hz) & (f <= scale.high_hz)
    if keep.sum() < 3:
        return [], []
    f, db = f[keep], db[keep]
    dt = float(t[1] - t[0])
    df = float(f[1] - f[0])
    excess = ndimage.uniform_filter(
        db - rolling_background(db, dt, BLOCK_S, BLOCK_HOP_S), size=(3, 3)
    )
    mask = ndimage.binary_closing(
        excess > PATCH_THRESHOLD_DB, structure=np.ones((3, 5), dtype=bool)
    )
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    patches: list[Patch] = []
    short: list[float] = []
    for number, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        region = labels[slices] == number
        pixels = int(region.sum())
        if pixels < 3:
            continue
        freq, time = slices
        if (time.stop - time.start) * dt < scale.min_dur:
            short.append(float(t[time.start]))
            continue
        if pixels >= scale.min_pixels:
            patches.append(
                Patch(
                    scale.name,
                    float(t[time.start] - dt / 2),
                    float(t[time.stop - 1] + dt / 2),
                    float(f[freq.start] - df / 2),
                    float(f[freq.stop - 1] + df / 2),
                    float(excess[slices][region].max()),
                )
            )
    return patches, short


def noise_floor(rate: int, seconds: float) -> NoiseFloors:
    """The loudest thing pure coloured noise produces under these settings, plus a margin."""
    n = int(min(seconds, FLOOR_SECONDS) * rate)
    highest: dict[ScaleName, float] = {"LF": 0.0, "MAIN": 0.0}
    bands = [BAND_SNR_DB] * BAND_COUNT
    for seed in FLOOR_SEEDS:
        generator = np.random.default_rng(seed)
        coloured = signal.lfilter([1.0], [1.0, -0.95], generator.normal(0, 1, n))
        for scale in scales_for(rate):
            for patch in find_patches(coloured, rate, scale)[0]:
                highest[scale.name] = max(highest[scale.name], patch.peak_db)
        for row in _percussive_candidates(coloured, rate):
            bands[row["band"]] = max(bands[row["band"]], row["peak_db"] + FLOOR_MARGIN_DB)
    return NoiseFloors(
        LF=max(FLOOR_MIN_DB, highest["LF"] + FLOOR_MARGIN_DB),
        MAIN=max(FLOOR_MIN_DB, highest["MAIN"] + FLOOR_MARGIN_DB),
        percussive=tuple(bands),
    )


def _root(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def merge_patches(patches: list[Patch]) -> list[Patch]:
    """Join fragments of one sound: same scale, close in time, overlapping in pitch."""
    merged: list[Patch] = []
    for name in ("LF", "MAIN"):
        group = sorted((p for p in patches if p.scale == name), key=lambda p: p.t0)
        parent = list(range(len(group)))
        for i, a in enumerate(group):
            for j in range(i + 1, len(group)):
                b = group[j]
                if b.t0 > a.t1 + MERGE_GAP_S:
                    break
                if a.f_lo * (1 - MERGE_MARGIN) <= b.f_hi * (1 + MERGE_MARGIN) and (
                    b.f_lo * (1 - MERGE_MARGIN) <= a.f_hi * (1 + MERGE_MARGIN)
                ):
                    parent[_root(parent, j)] = _root(parent, i)
        clusters: dict[int, list[Patch]] = {}
        for i, patch in enumerate(group):
            clusters.setdefault(_root(parent, i), []).append(patch)
        merged += [
            Patch(
                name,
                min(p.t0 for p in members),
                max(p.t1 for p in members),
                min(p.f_lo for p in members),
                max(p.f_hi for p in members),
                max(p.peak_db for p in members),
            )
            for members in clusters.values()
        ]
    return merged


def measures(
    x: Audio, rate: float, t0: float, t1: float, lo: float, hi: float
) -> dict[str, float] | None:
    """Where the energy sits (after Cortopassi 2006). Steadier than the edges of a box."""
    nfft = _power_of_two(512 * rate / 16000)
    start = max(0, int((t0 - 0.5) * rate))
    piece = x[start : int((t1 + 0.5) * rate)]
    if len(piece) < nfft:
        return None
    f, t, power = signal.spectrogram(piece, rate, nperseg=nfft, noverlap=nfft - nfft // 8)
    t = t + start / rate
    above = np.clip(power - np.percentile(power, PERCENTILE, axis=1, keepdims=True), 0, None)
    inside = (t >= t0) & (t <= t1)
    band = (f >= lo) & (f <= hi)
    if inside.sum() < 2 or band.sum() < 2:
        return None
    box = above[band][:, inside]
    total = float(box.sum())
    if total <= 0:
        return None
    spectrum = box.sum(1) / total
    envelope = box.sum(0) / total
    freq, time = f[band], t[inside] - t0

    def cut(cdf: NDArray[np.float64], axis: NDArray[np.float64], p: float) -> float:
        return float(axis[min(int(np.searchsorted(cdf, p)), len(axis) - 1)])

    freq_cdf, time_cdf = np.cumsum(spectrum), np.cumsum(envelope)
    f05, f50, f95 = (cut(freq_cdf, freq, p) for p in (0.05, 0.5, 0.95))
    t05, t95 = cut(time_cdf, time, 0.05), cut(time_cdf, time, 0.95)
    positive = spectrum[spectrum > 0]
    entropy = float(-(positive * np.log2(positive)).sum() / np.log2(max(len(spectrum), 2)))
    return {
        "freq_5": f05,
        "freq_50": f50,
        "freq_95": f95,
        "bandwidth_90": f95 - f05,
        "duration_90": t95 - t05,
        "entropy": entropy,
    }


def _interpolated_ridge(
    power: NDArray[np.float64], freqs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Peak pitch per frame in octaves, refined between bins so slow glides read as smooth."""
    peaks = power.argmax(axis=0)
    inner = np.clip(peaks, 1, power.shape[0] - 2)
    frames = np.arange(power.shape[1])
    left = np.log(power[inner - 1, frames] + _EPS)
    centre = np.log(power[inner, frames] + _EPS)
    right = np.log(power[inner + 1, frames] + _EPS)
    denominator = left - 2 * centre + right
    offset = np.where(denominator != 0, 0.5 * (left - right) / denominator, 0.0)
    position = inner + np.clip(offset, -0.5, 0.5)
    return np.log2(np.interp(position, np.arange(len(freqs)), freqs))


def pitch_contour(
    x: Audio, rate: float, t0: float, t1: float, lo: float, hi: float
) -> dict[str, float] | None:
    """Follow the strongest pitch: does it hold a clean line, and how does it move?"""
    wanted = rate / (CONTOUR_RESOLUTION * max(np.sqrt(lo * hi), 50.0))
    nfft = int(np.clip(_power_of_two(wanted), 256, _power_of_two(rate * CONTOUR_MAX_WINDOW_S)))
    piece = x[max(0, int(t0 * rate)) : int(t1 * rate)]
    if len(piece) < 2 * nfft:
        return None
    hop = max(1, nfft // 8)
    f, _, power = signal.spectrogram(piece, rate, nperseg=nfft, noverlap=nfft - hop)
    band = (f >= lo) & (f <= hi)
    if band.sum() < 3 or power.shape[1] < CONTOUR_MIN_FRAMES:
        return None
    inside = power[band]
    ridge = _interpolated_ridge(inside, f[band])
    peak_bin = inside.argmax(axis=0)
    rows = np.arange(inside.shape[0])[:, None]
    near = np.abs(rows - peak_bin[None, :]) <= CONTOUR_RIDGE_BINS
    ridge_share = (inside * near).sum(axis=0) / (inside.sum(axis=0) + _EPS)
    prominence = 10 * np.log10(inside.max(axis=0) / (np.median(inside, axis=0) + _EPS) + _EPS)
    steps = np.abs(np.diff(ridge))
    seconds_per_frame = hop / rate
    smoothed = ndimage.uniform_filter1d(
        ndimage.median_filter(ridge, size=5, mode="nearest"),
        size=max(3, round(CONTOUR_SMOOTH_S / seconds_per_frame)),
        mode="nearest",
    )
    highs = signal.find_peaks(smoothed, prominence=CONTOUR_TURN_OCTAVES)[0]
    lows = signal.find_peaks(-smoothed, prominence=CONTOUR_TURN_OCTAVES)[0]
    return {
        "range_octaves": float(np.percentile(smoothed, 95) - np.percentile(smoothed, 5)),
        "rough_share": float(np.mean(steps > CONTOUR_JUMP_OCTAVES)),
        "tonal_db": float(np.median(prominence)),
        "ridge_share": float(np.median(ridge_share)),
        "level_jump_db": float(
            np.median(np.abs(np.diff(10 * np.log10(inside.max(axis=0) + _EPS))))
        ),
        "tonal_frames": float(np.mean(prominence >= CONTOUR_TONAL_FRAME_DB)),
        "gap_s": _longest_gap_s(10 * np.log10(inside.sum(axis=0) + _EPS), seconds_per_frame),
        "reversals": float(len(highs) + len(lows)),
    }


def _longest_gap_s(level_db: npt.NDArray[np.float64], seconds_per_frame: float) -> float:
    """Longest quiet stretch with sound on both sides: two sounds merged into one box show one."""
    loud = level_db >= level_db.max() - CONTOUR_GAP_DB
    where = np.flatnonzero(loud)
    longest = run = 0
    for frame_is_loud in loud[where[0] : where[-1] + 1]:
        run = 0 if frame_is_loud else run + 1
        longest = max(longest, run)
    return float(longest * seconds_per_frame)


def clear_verdict(  # noqa: PLR0911  (one exit per named reason)
    x: Audio, rate: float, sound: Patch, overlaps: int, scale: Scale
) -> str | None:
    """Return None if clear and distinct, otherwise the reason it was not."""
    if not scale.clear_min_s <= sound.duration <= scale.clear_max_s:
        return "wrong_length"
    if sound.peak_db < CLEAR_PEAK_DB:
        return "weak"
    if overlaps > CLEAR_MAX_OVERLAPS:
        return "overlapped"
    audio = _decimated(x, scale.decimate)
    audio_rate = rate / scale.decimate
    start = max(0.0, sound.t0 - CLEAR_CONTEXT_S)
    piece = audio[int(start * audio_rate) : int((sound.t1 + CLEAR_CONTEXT_S) * audio_rate)]
    nfft = 2 * scale.nfft
    hop = max(1, scale.hop // 3)
    if len(piece) < 2 * nfft:
        return "too_few_frames"
    f, t, db = _spectrogram_db(piece, audio_rate, nfft, hop)
    t = t + start
    excess = db - np.percentile(db, PERCENTILE, axis=1, keepdims=True)
    band = (f >= sound.f_lo) & (f <= sound.f_hi)
    inside = (t >= sound.t0) & (t <= sound.t1)
    flanks = ((t >= sound.t0 - CLEAR_FLANK_S) & (t < sound.t0)) | (
        (t > sound.t1) & (t <= sound.t1 + CLEAR_FLANK_S)
    )
    if band.sum() < 2 or inside.sum() < 4 or flanks.sum() < 4:
        return "too_few_frames"
    in_box = excess[band][:, inside].max(0)
    around = excess[band][:, flanks].max(0)
    if float((in_box >= CLEAR_FRAME_DB).mean()) < CLEAR_MIN_OCCUPANCY:
        return "sparse"
    if float(np.median(in_box)) < CLEAR_MEDIAN_DB:
        return "faint"
    if float(np.median(in_box) - np.median(around)) < CLEAR_DISTINCT_DB:
        return "not_distinct"
    return None


def _percussive_candidates(x: Audio, rate: float) -> list[dict[str, Any]]:
    nfft = _power_of_two(256 * rate / 16000)
    hop = max(1, nfft // 4)
    if len(x) < 4 * nfft or rate / 2 * _MAX_MAIN_HZ <= 2 * BAND_LOW_HZ:
        return []
    f, t, power = signal.spectrogram(x, rate, nperseg=nfft, noverlap=nfft - hop)
    dt = float(t[1] - t[0])
    edges = np.geomspace(BAND_LOW_HZ, _MAX_MAIN_HZ * rate / 2, BAND_COUNT + 1)
    masks = [(f >= a) & (f < b) for a, b in pairwise(edges)]
    used = [i for i, mask in enumerate(masks) if mask.any()]
    energy = np.stack([10 * np.log10(power[masks[i]].sum(0) + _EPS) for i in used])
    excess = energy - rolling_background(energy, dt, BAND_BLOCK_S, BAND_HOP_S)
    gap = max(1, round(BAND_GAP_S / dt))
    rows: list[dict[str, Any]] = []
    for position, band in enumerate(used):
        above = excess[position] >= BAND_SNR_DB
        joined = ndimage.binary_closing(above, structure=np.ones(2 * gap + 1, dtype=bool)) | above
        labels, _ = ndimage.label(joined)
        for slices in ndimage.find_objects(labels):
            if slices is None:
                continue
            start, stop = slices[0].start, slices[0].stop
            if not BAND_MIN_S <= (stop - start) * dt <= BAND_MAX_S:
                continue
            segment = excess[position, start:stop]
            others = np.delete(excess[:, start:stop], position, axis=0)
            concentration = float(segment.mean() - others.mean()) if others.size else 0.0
            rows.append(
                {
                    "band": band,
                    "t0": float(t[start]),
                    "t1": float(t[stop - 1]),
                    "f_lo": float(edges[band]),
                    "f_hi": float(edges[band + 1]),
                    "peak_db": float(segment.max()),
                    "occupancy": float((segment >= BAND_SNR_DB).mean()),
                    "score": float(segment.max()) + max(concentration, 0.0),
                }
            )
    return rows


def find_percussive(x: Audio, rate: float, floors: NoiseFloors) -> list[dict[str, Any]]:
    """Short bursts, found per narrow band. Reported as their own list, never merged in rank."""
    rows = [
        row
        for row in _percussive_candidates(x, rate)
        if row["peak_db"] >= floors.percussive[row["band"]]
    ]
    rows.sort(key=lambda row: row["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for row in rows[:BAND_CONSIDER_PER_CHUNK]:
        repeats = any(
            abs(other["band"] - row["band"]) <= 1
            and other["t0"] < row["t1"]
            and other["t1"] > row["t0"]
            for other in kept
        )
        if not repeats:
            kept.append(row)
        if len(kept) == BAND_KEEP_PER_CHUNK:
            break
    return kept


def _overlap_counts(sounds: list[Patch]) -> list[int]:
    t0 = np.array([s.t0 for s in sounds])
    t1 = np.array([s.t1 for s in sounds])
    lo = np.array([s.f_lo for s in sounds])
    hi = np.array([s.f_hi for s in sounds])
    return [
        int(((t0 < s.t1) & (t1 > s.t0) & (lo < s.f_hi) & (hi > s.f_lo)).sum() - 1) for s in sounds
    ]


def soundscape(x: Audio, rate: float) -> dict[str, Any]:
    """Level per pitch band in columns of ten seconds: the map, and the input for sections."""
    column = int(LTSA_COLUMN_S * rate)
    columns = len(x) // column if column else 0
    edges = np.geomspace(LTSA_LOW_HZ, max(_MAX_MAIN_HZ * rate / 2, LTSA_LOW_HZ * 2), LTSA_BINS + 1)
    rows: list[list[float]] = []
    segment = min(_power_of_two(rate), column) if column else 0
    for i in range(columns):
        f, power = signal.welch(x[i * column : (i + 1) * column], rate, nperseg=segment)
        index = np.digitize(f, edges) - 1
        valid = (index >= 0) & (index < LTSA_BINS)
        counts = np.bincount(index[valid], minlength=LTSA_BINS)
        totals = np.bincount(index[valid], weights=power[valid], minlength=LTSA_BINS)
        present = counts > 0
        centres = np.sqrt(edges[:-1] * edges[1:])
        db = np.interp(
            centres, centres[present], 10 * np.log10(totals[present] / counts[present] + _EPS)
        )
        rows.append([round(float(v), 1) for v in db])
    return {"edges": [round(float(v), 2) for v in edges], "db": rows}


def crackle_stats(x: Audio, rate: float) -> dict[str, float] | None:
    """How densely sharp clicks fill the audio above two kilohertz."""
    if rate < CRACKLE_MIN_RATE or len(x) < CRACKLE_WINDOW_S * rate:
        return None
    window = int(CRACKLE_WINDOW_S * rate)
    high_pass = signal.butter(4, 2000, "hp", fs=rate, output="sos")
    rates: list[float] = []
    kurtoses: list[float] = []
    for start in np.linspace(0, len(x) - window, CRACKLE_WINDOWS, dtype=np.int64):
        h = signal.sosfilt(high_pass, x[int(start) : int(start) + window])
        rms = float(np.sqrt(np.mean(h**2))) + _EPS
        peaks, _ = signal.find_peaks(np.abs(h), height=4 * rms, distance=max(1, int(0.001 * rate)))
        rates.append(len(peaks) / CRACKLE_WINDOW_S)
        kurtoses.append(float(np.mean((h / rms) ** 4)))
    return {"rate": float(np.median(rates)), "kurtosis": float(np.median(kurtoses))}


def analyse_chunk(
    x: Audio, rate: float, floors: NoiseFloors
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], list[float]]:
    """Return (sounds, percussive, funnel, short sound times)."""
    funnel: Counter[str] = Counter()
    scales = {scale.name: scale for scale in scales_for(int(rate))}
    raw: list[Patch] = []
    short_times: list[float] = []
    for scale in scales.values():
        patches, short = find_patches(x, rate, scale)
        funnel["too_short_to_list"] += len(short)
        short_times += short
        funnel["raw_patches"] += len(patches)
        for patch in patches:
            if patch.peak_db >= getattr(floors, scale.name):
                raw.append(patch)
            else:
                funnel["below_noise_floor"] += 1
    merged = merge_patches(raw)
    funnel["sounds"] = len(merged)
    results: list[dict[str, Any]] = []
    overlaps = _overlap_counts(merged) if merged else []
    for sound, count in zip(merged, overlaps, strict=True):
        reason = clear_verdict(x, rate, sound, count, scales[sound.scale])
        funnel[f"dropped_{reason}" if reason else "clear"] += 1
        row: dict[str, Any] = {**asdict(sound), "clear": reason is None, "drop_reason": reason}
        if reason is None:
            row["measures"] = measures(x, rate, sound.t0, sound.t1, sound.f_lo, sound.f_hi)
            row["contour"] = pitch_contour(x, rate, sound.t0, sound.t1, sound.f_lo, sound.f_hi)
        results.append(row)
    percussive = find_percussive(x, rate, floors)
    funnel["percussive"] = len(percussive)
    return results, percussive, dict(funnel), short_times
