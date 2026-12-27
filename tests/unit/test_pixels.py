"""Faults that are measured, on pictures and clips made here."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from voxmaris import pixels


def _still(path: Path, rows: list[tuple[int, float]]) -> Path:
    """A noisy picture from (height, brightness) bands, top to bottom; a flat one if negative."""
    rng = np.random.default_rng(0)
    bands = [
        np.full((h, 176), -v) if v < 0 else np.clip(rng.normal(v, 12, (h, 176)), 0, 255)
        for h, v in rows
    ]
    Image.fromarray(np.vstack(bands).astype(np.uint8)).resize((704, 1280)).save(path)
    return path


def test_daylight_is_a_fault_only_in_deep_water(tmp_path: Path) -> None:
    lit = _still(tmp_path / "a.png", [(80, 120), (80, 10), (160, 90)])
    assert pixels.still_faults(lit, 808.0) == ["daylight"] and not pixels.still_faults(lit, 20.0)


def test_a_seabed_that_fills_the_picture_is_not_daylight(tmp_path: Path) -> None:
    assert not pixels.still_faults(_still(tmp_path / "a.png", [(120, 60), (200, 120)]), 808.0)


def test_bars_are_a_fault_and_black_water_is_not(tmp_path: Path) -> None:
    assert pixels.still_faults(_still(tmp_path / "a.png", [(24, -230), (296, 80)]), 5.0)
    assert not pixels.still_faults(_still(tmp_path / "b.png", [(100, -1), (220, 25)]), 808.0)


def _clip(path: Path, source: str) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", source, "-pix_fmt", "yuv420p",
         str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_a_clip_that_does_not_move_is_static_and_a_brightening_one_drifts(tmp_path: Path) -> None:
    still = _clip(tmp_path / "a.mp4", "color=gray:s=176x320:d=1:r=24")
    assert pixels.clip_checks(still)["faults"] == ["static"]
    fade = _clip(tmp_path / "b.mp4", "color=white:s=176x320:d=1:r=24,fade=in:0:24")
    assert pixels.clip_checks(fade)["faults"] == ["static", "light_drift"]


@pytest.mark.parametrize(("pixels_a_frame", "faults"), [(0.5, []), (2, ["too_fast"])])
def test_pale_mud_sliding_past_is_not_static_and_may_be_too_fast(
    tmp_path: Path, pixels_a_frame: float, faults: list[str]
) -> None:
    rng = np.random.default_rng(0)
    small = Image.fromarray(np.clip(rng.normal(120, 12, (200, 60)), 0, 255).astype(np.uint8))
    small.resize((180, 600), Image.Resampling.BICUBIC).save(tmp_path / "mud.png")
    slide = _clip(tmp_path / "a.mp4", f"movie={tmp_path / 'mud.png'}:loop=0,setpts=N/24/TB,"
                  f"trim=duration=2,crop=176:320:0:'n*{pixels_a_frame}'")  # fmt: skip
    found = pixels.clip_checks(slide)
    assert found["faults"] == faults
    assert found["moved"] == pytest.approx(24 * pixels_a_frame, rel=0.25)
