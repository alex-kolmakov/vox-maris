"""The detector on sounds planted at known times, at sample rates it was never tuned on."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from voxmaris import detection
from voxmaris.report import COLUMNS, rank_sounds, selection_table

FLOORS = detection.NoiseFloors(LF=13.0, MAIN=12.0, percussive=(14.0,) * detection.BAND_COUNT)


def background(seconds: float, rate: int, seed: int = 3) -> detection.Audio:
    return np.random.default_rng(seed).normal(0, 0.01, int(seconds * rate))


def tone(rate: int, seconds: float, hz: float, level: float = 0.3) -> detection.Audio:
    t = np.arange(int(seconds * rate)) / rate
    return level * np.sin(2 * np.pi * hz * t) * np.hanning(len(t)) ** 0.25


def plant(x: detection.Audio, sound: detection.Audio, rate: int, at: float) -> None:
    start = int(at * rate)
    x[start : start + len(sound)] += sound


@pytest.mark.parametrize("rate", [4000, 16000, 22050, 48000, 96000])
def test_finds_a_planted_tone_at_any_rate(rate: int) -> None:
    x = background(60, rate)
    hz = min(1000.0, 0.3 * rate)
    plant(x, tone(rate, 2.0, hz), rate, 30.0)
    sounds, _, funnel, _ = detection.analyse_chunk(x, rate, FLOORS)
    clear = [s for s in sounds if s["clear"]]
    assert len(clear) == 1
    assert clear[0]["t0"] == pytest.approx(30.0, abs=0.3)
    assert clear[0]["f_lo"] <= hz <= clear[0]["f_hi"]
    assert funnel["clear"] == 1


def test_finds_low_frequency_sounds() -> None:
    rate = 8000
    x = background(60, rate)
    plant(x, tone(rate, 5.0, 60.0), rate, 20.0)
    sounds, _, _, _ = detection.analyse_chunk(x, rate, FLOORS)
    assert any(s["scale"] == "LF" and s["clear"] for s in sounds)


def test_clear_sound_has_measures_centred_on_it() -> None:
    rate = 16000
    x = background(60, rate)
    plant(x, tone(rate, 2.0, 1000.0), rate, 30.0)
    sound = next(s for s in detection.analyse_chunk(x, rate, FLOORS)[0] if s["clear"])
    assert sound["measures"]["freq_50"] == pytest.approx(1000.0, rel=0.05)
    assert sound["measures"]["duration_90"] == pytest.approx(1.8, abs=0.4)


def test_noise_alone_gives_no_clear_sounds() -> None:
    rate = 16000
    floors = detection.noise_floor(rate, 60.0)
    sounds, percussive, _, _ = detection.analyse_chunk(background(60, rate), rate, floors)
    assert not [s for s in sounds if s["clear"]]
    assert len(percussive) <= 2


def test_every_sound_has_a_verdict_and_the_funnel_adds_up() -> None:
    rate = 16000
    x = background(60, rate)
    for at in (10.0, 20.0, 30.0, 40.0):
        plant(x, tone(rate, 1.5, 700.0 + 300 * at), rate, at)
    sounds, _, funnel, _ = detection.analyse_chunk(x, rate, FLOORS)
    dropped = sum(v for k, v in funnel.items() if k.startswith("dropped_"))
    assert funnel["sounds"] == len(sounds) == funnel.get("clear", 0) + dropped
    assert all(s["clear"] or s["drop_reason"] for s in sounds)


def test_short_bursts_reach_the_percussive_list_not_the_clear_list() -> None:
    rate = 16000
    x = background(60, rate)
    burst = tone(rate, 0.04, 1200.0, level=0.6)
    for at in (10.0, 20.0, 30.0):
        plant(x, burst, rate, at)
    sounds, percussive, _, _ = detection.analyse_chunk(x, rate, FLOORS)
    assert not [s for s in sounds if s["clear"]]
    times = sorted(round(row["t0"]) for row in percussive)
    assert {10, 20, 30} <= set(times)


def test_percussive_list_is_capped() -> None:
    rate = 16000
    x = background(120, rate)
    burst = tone(rate, 0.03, 1500.0, level=0.5)
    for at in np.arange(1.0, 119.0, 0.2):
        plant(x, burst, rate, float(at))
    assert len(detection.find_percussive(x, rate, FLOORS)) <= detection.BAND_KEEP_PER_CHUNK


def test_rolling_background_ignores_a_slow_rise_that_a_fixed_one_flags() -> None:
    db = np.tile(np.linspace(0, 30, 6000), (2, 1))
    rolled = db - detection.rolling_background(db, 0.1, 60.0, 5.0)
    fixed = db - np.percentile(db, detection.PERCENTILE, axis=-1, keepdims=True)
    assert rolled.max() < 5.0
    assert fixed.max() > 20.0


def test_short_recording_falls_back_to_one_background() -> None:
    db = np.tile(np.arange(100.0), (2, 1))
    assert detection.rolling_background(db, 0.1, 60.0, 5.0).shape == (2, 1)


@pytest.mark.parametrize("rate", [2000, 8000, 16000])
def test_noise_floor_is_derived_and_clears_its_own_noise(rate: int) -> None:
    floors = detection.noise_floor(rate, 20.0)
    assert min(floors.LF, floors.MAIN) >= detection.FLOOR_MIN_DB
    assert len(floors.percussive) == detection.BAND_COUNT
    coloured = np.random.default_rng(99).normal(0, 1, 20 * rate)
    sounds, _, _, _ = detection.analyse_chunk(coloured, rate, floors)
    assert not [s for s in sounds if s["clear"]]


def test_merging_joins_fragments_only_when_close_in_time_and_pitch() -> None:
    a = detection.Patch("MAIN", 1.0, 2.0, 500, 700, 15)
    near = detection.Patch("MAIN", 2.2, 3.0, 520, 690, 25)
    other_pitch = detection.Patch("MAIN", 2.2, 3.0, 3000, 3500, 15)
    late = detection.Patch("MAIN", 9.0, 10.0, 500, 700, 15)
    merged = sorted(detection.merge_patches([a, near, other_pitch, late]), key=lambda p: p.f_lo)
    assert len(merged) == 3
    joined = next(p for p in merged if p.duration == pytest.approx(2.0))
    assert joined.peak_db == 25


def test_scales_cover_rates_sensibly() -> None:
    for rate in (1000, 2000, 5000, 44100, 96000):
        names = {scale.name: scale for scale in detection.scales_for(rate)}
        assert set(names) == {"LF", "MAIN"}
        assert names["MAIN"].high_hz <= rate / 2


def row(peak: float, *, clear: bool = True, lo: float = 100.0, hi: float = 200.0) -> dict[str, Any]:
    return {"clear": clear, "peak_db": peak, "t0": 1.0, "t1": 2.0, "f_lo": lo, "f_hi": hi}


def burst(score: float) -> dict[str, Any]:
    return {**row(30.0), "score": score}


def test_lists_are_ranked_and_kept_apart() -> None:
    chunks = [
        {"sounds": [row(20), row(40), row(30, clear=False)], "percussive": [burst(5), burst(9)]}
    ]
    clear, percussive, truncated = rank_sounds(chunks, 100)
    assert [s["peak_db"] for s in clear] == [40, 20]
    assert [p["score"] for p in percussive] == [9, 5]
    assert truncated == 0


def test_max_sounds_is_enforced() -> None:
    chunks = [{"sounds": [row(p) for p in range(5)], "percussive": [burst(p) for p in range(5)]}]
    clear, percussive, truncated = rank_sounds(chunks, 7)
    assert len(clear) + len(percussive) == 7
    assert truncated == 3


def test_selection_table_shape() -> None:
    text = selection_table([row(30)], [burst(9)], 16000)
    lines = text.splitlines()
    assert lines[0].split("\t") == COLUMNS
    assert lines[1].split("\t")[:7] == [
        "1",
        "Spectrogram 1",
        "1",
        "1.000",
        "2.000",
        "100.0",
        "200.0",
    ]
    assert lines[2].split("\t")[7:9] == ["percussive", "1"]


def test_selection_table_never_writes_invalid_frequencies() -> None:
    text = selection_table([row(30, lo=-5.0, hi=99000.0), row(20, lo=9000.0, hi=9500.0)], [], 16000)
    lines = text.splitlines()
    assert lines[1].split("\t")[5:7] == ["0.0", "8000.0"]
    assert len(lines) == 2


def test_sounds_under_the_noise_floor_are_counted_and_dropped() -> None:
    rate = 16000
    x = background(60, rate)
    plant(x, tone(rate, 2.0, 1000.0), rate, 30.0)
    high = detection.NoiseFloors(LF=500.0, MAIN=500.0, percussive=(500.0,) * detection.BAND_COUNT)
    sounds, percussive, funnel, _ = detection.analyse_chunk(x, rate, high)
    assert sounds == []
    assert percussive == []
    assert funnel["below_noise_floor"] == funnel["raw_patches"] > 0


def test_crackle_stats_tell_clicks_from_noise() -> None:
    rate = 16000
    plain = background(30, rate)
    assert detection.crackle_stats(plain, rate)["kurtosis"] < 10  # type: ignore[index]
    clicky = plain.copy()
    clicky[:: rate // 60] += 1.0
    stats = detection.crackle_stats(clicky, rate)
    assert stats is not None
    assert stats["rate"] > 30
    assert stats["kurtosis"] > 20


def test_crackle_needs_enough_bandwidth() -> None:
    assert detection.crackle_stats(background(30, 4000), 4000) is None


def _contour(samples: detection.Audio, rate: int) -> dict[str, float]:
    result = detection.pitch_contour(samples, rate, 0.0, len(samples) / rate, 300.0, 4000.0)
    assert result is not None
    return result


def sweep(rate: int, seconds: float, start: float, end: float) -> detection.Audio:
    t = np.arange(int(seconds * rate)) / rate
    return np.sin(2 * np.pi * (start * t + (end - start) * t**2 / (2 * seconds)))


def trill(
    rate: int, seconds: float, centre: float, depth: float, per_second: float
) -> detection.Audio:
    t = np.arange(int(seconds * rate)) / rate
    phase = (
        2
        * np.pi
        * (centre * t - depth / (2 * np.pi * per_second) * np.cos(2 * np.pi * per_second * t))
    )
    return np.sin(phase)


def test_a_whistle_is_smooth_and_moves_far() -> None:
    result = _contour(sweep(16000, 1.5, 800, 2400), 16000)
    assert result["range_octaves"] > 1.0
    assert result["rough_share"] < 0.1


def test_a_trill_turns_back_and_forth() -> None:
    result = _contour(trill(16000, 1.5, 1500, 300, 6), 16000)
    assert result["reversals"] >= 3
    assert result["rough_share"] < 0.1


def test_a_whistle_holds_a_steady_level() -> None:
    assert _contour(sweep(16000, 1.5, 800, 2400), 16000)["level_jump_db"] < 1.0


def test_a_steady_tone_does_not_move() -> None:
    result = _contour(tone(16000, 1.5, 1500.0, level=1.0), 16000)
    assert result["range_octaves"] < 0.05


def test_noise_has_a_jumpy_contour() -> None:
    assert _contour(background(1.5, 16000), 16000)["rough_share"] > 0.3


def test_too_short_a_sound_has_no_contour() -> None:
    assert (
        detection.pitch_contour(tone(16000, 0.02, 1000.0), 16000, 0.0, 0.02, 300.0, 4000.0) is None
    )


def test_a_quiet_stretch_inside_a_box_is_measured_as_a_gap() -> None:
    rate = 16000
    rng = np.random.default_rng(3)
    floor = 0.001 * rng.standard_normal(int(1.2 * rate))
    one = floor.copy()
    plant(one, sweep(rate, 1.2, 800.0, 1600.0) * 0.3, rate, 0.0)
    assert _contour(one, rate)["gap_s"] < 0.05
    two = floor.copy()
    plant(two, tone(rate, 0.4, 900.0), rate, 0.0)
    plant(two, tone(rate, 0.4, 2000.0), rate, 0.8)
    assert 0.25 <= _contour(two, rate)["gap_s"] <= 0.45
