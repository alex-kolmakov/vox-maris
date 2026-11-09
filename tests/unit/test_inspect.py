"""A synthetic golden set: every verdict the tool can give, on a file built to earn it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hydrophone_listener.contracts import Verdict
from hydrophone_listener.limits import Limits
from hydrophone_listener.tools.inspect_recording import inspect_file
from tests.audio import noise, write


def codes(path: Path, limits: Limits) -> tuple[Verdict, set[str]]:
    report = inspect_file(path, limits)
    return report.verdict, {f.code for f in report.findings}


@pytest.mark.parametrize("rate", [5000, 16000, 22050, 44100, 48000, 96000, 192000])
def test_any_sensible_rate_is_analysable(tmp_path: Path, limits: Limits, rate: int) -> None:
    report = inspect_file(write(tmp_path / "a.wav", noise(31, rate), rate), limits)
    assert (report.verdict, report.findings) == (Verdict.ANALYSABLE, ())
    assert report.sample_rate == rate
    assert report.duration_s == pytest.approx(31, abs=0.01)
    assert report.rms_dbfs == pytest.approx(-26, abs=1)


def test_flac(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.flac", noise(31, 16000), 16000, subtype="PCM_24")
    assert codes(path, limits) == (Verdict.ANALYSABLE, set())


@pytest.mark.parametrize(
    "content", [b"", b"this is not audio" * 100, b"RIFF\xff\xff\xff\xffWAVEjunk" + b"\0" * 64]
)
def test_garbage_is_rejected_not_raised(tmp_path: Path, limits: Limits, content: bytes) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    assert codes(path, limits) == (Verdict.REJECTED, {"unreadable"})


def test_silent_rejected(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", np.zeros(16000 * 31), 16000)
    assert codes(path, limits) == (Verdict.REJECTED, {"all_silent"})


def test_too_short_rejected(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(5, 16000), 16000)
    assert codes(path, limits) == (Verdict.REJECTED, {"too_short"})


def test_too_long_rejected_without_decoding(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, 16000), 16000)
    assert codes(path, limits.model_copy(update={"max_duration_s": 10.0})) == (
        Verdict.REJECTED,
        {"too_long"},
    )


def test_rate_out_of_range_rejected(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, 800), 800)
    assert codes(path, limits) == (Verdict.REJECTED, {"bad_sample_rate"})


def test_unsupported_format_rejected(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.au", noise(31, 16000), 16000, format="AU", subtype="PCM_16")
    assert codes(path, limits) == (Verdict.REJECTED, {"unsupported_format"})


def test_too_many_channels_rejected(tmp_path: Path, limits: Limits) -> None:
    samples = np.column_stack([noise(31, 8000), noise(31, 8000, seed=1)])
    path = write(tmp_path / "a.wav", samples, 8000)
    verdict, found = codes(path, limits.model_copy(update={"max_channels": 1}))
    assert verdict is Verdict.REJECTED
    assert "bad_channel_count" in found


def test_stereo_is_noted(tmp_path: Path, limits: Limits) -> None:
    samples = np.column_stack([noise(31, 8000), noise(31, 8000, seed=1)])
    path = write(tmp_path / "a.wav", samples, 8000)
    assert codes(path, limits) == (Verdict.ANALYSABLE, {"multi_channel"})


def test_low_rate_is_difficult(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, 2000), 2000)
    assert codes(path, limits) == (Verdict.DIFFICULT, {"low_sample_rate"})


def test_lossy_is_difficult(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.ogg", noise(31, 16000), 16000, format="OGG", subtype="VORBIS")
    assert codes(path, limits) == (Verdict.DIFFICULT, {"lossy_format"})


def test_clipping_is_difficult(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", np.clip(noise(31, 16000, level=2.0), -1, 1), 16000)
    verdict, found = codes(path, limits)
    assert verdict is Verdict.DIFFICULT
    assert "heavy_clipping" in found


def test_clipping_below_full_scale_is_found(tmp_path: Path, limits: Limits) -> None:
    samples = np.clip(noise(31, 16000, level=0.8), -0.5, 0.5)
    verdict, found = codes(write(tmp_path / "a.wav", samples, 16000), limits)
    assert verdict is Verdict.DIFFICULT
    assert "heavy_clipping" in found


def test_a_loud_tone_is_not_clipping(tmp_path: Path, limits: Limits) -> None:
    samples = 0.8 * np.sin(2 * np.pi * 437.3 * np.arange(16000 * 31) / 16000)
    assert codes(write(tmp_path / "a.wav", samples, 16000), limits) == (Verdict.ANALYSABLE, set())


def test_faint_quantised_audio_is_not_clipping(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, 16000, level=0.0002), 16000, subtype="PCM_16")
    assert codes(path, limits) == (Verdict.ANALYSABLE, set())


def test_gaps_are_difficult(tmp_path: Path, limits: Limits) -> None:
    samples = noise(40, 16000)
    samples[16000 * 10 : 16000 * 30] = 0
    assert codes(write(tmp_path / "a.wav", samples, 16000), limits) == (
        Verdict.DIFFICULT,
        {"partial_silence"},
    )


def test_very_quiet_is_difficult(tmp_path: Path, limits: Limits) -> None:
    samples = noise(31, 16000, level=1e-6)
    path = write(tmp_path / "a.wav", samples, 16000, subtype="FLOAT")
    assert codes(path, limits) == (Verdict.DIFFICULT, {"very_quiet"})


def test_nan_samples_are_difficult(tmp_path: Path, limits: Limits) -> None:
    samples = noise(31, 16000)
    samples[::100] = np.nan
    path = write(tmp_path / "a.wav", samples, 16000, subtype="DOUBLE")
    verdict, found = codes(path, limits)
    assert verdict is Verdict.DIFFICULT
    assert "non_finite_samples" in found


def test_truncated_file_does_not_crash(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.flac", noise(60, 16000), 16000)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert codes(path, limits) == (Verdict.DIFFICULT, {"truncated"})
