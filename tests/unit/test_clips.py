"""Clips from accepted stills: what is asked for and what is rejected. The judge is a stand-in."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from voxmaris import clips, pixels
from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.agent.still_judge import Faults
from voxmaris.limits import Limits
from voxmaris.stills import open_run
from voxmaris.teaser_run import Model

REC = {"id": "mud", "place": "A <shore>", "depth_m": 10.0, "still": "run-r0/mud-0",
       "biome": "plain mud"}  # fmt: skip
FAULTS = [name for name in Faults.model_fields if name != "seen"]


def _found(*faults: str) -> Faults:
    return Faults(seen="mud", **{name: name in faults for name in FAULTS})


def test_a_clip_with_a_measured_fault_is_rejected_without_asking_the_judge(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = load_profile("tokenfactory-vision")
    _, writing = open_run(tmp_path, "c", Model(profile, lambda: build_model(profile)), limits)
    measured = {"faults": ["static"]}
    monkeypatch.setattr(pixels, "clip_checks", lambda clip: measured)
    monkeypatch.setattr(clips, "judge_clip", None)
    found = clips.check(tmp_path / "mud-0.mp4", REC, writing)
    assert found["judged"] and not found["passed"] and found["faults"] == ["static"]
    measured["faults"] = []
    monkeypatch.setattr(clips, "judge_clip", lambda *_: {"faults": ["animal"], "frames": {}})
    assert not clips.check(tmp_path / "mud-0.mp4", REC, writing)["passed"]


def test_a_new_try_starts_from_the_same_still_with_a_new_seed() -> None:
    first, second = (clips.plan([REC], n)[0] for n in (0, 1))
    assert first["image"] == second["image"] == "runs/run-r0/mud-0.png"
    assert first["seed"] != second["seed"]
    assert (first["frames"] - 1) % 4 == 0  # what Wan can make


def _judged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: set[int]) -> dict[str, Any]:
    clip = tmp_path / "c.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x36:d=4:r=24", str(clip)],
        check=True,
    )
    every: dict[bytes, int] = {}

    def split(path: Path, folder: Path) -> list[Path]:
        found = split_frames(path, folder)
        every.update({p.read_bytes(): n for n, p in enumerate(found)})
        return found

    split_frames = clips._frames
    monkeypatch.setattr(clips, "_frames", split)
    monkeypatch.setattr(
        clips, "judge_still",
        lambda image, *_: _found("equipment_or_people") if every[image] in bad else _found(),
    )  # fmt: skip
    monkeypatch.setattr(
        clips, "judge_frames",
        lambda images, *_: _found("equipment_or_people")
        if any(every[i] in bad for i in images) else _found(),
    )  # fmt: skip
    return clips.judge_clip(clip, {}, None)  # type: ignore[arg-type]


def test_an_intruder_only_in_the_last_two_frames_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _judged(tmp_path, monkeypatch, {94, 95})["faults"] == ["equipment_or_people"]


def test_a_fault_only_one_frame_shows_is_the_judges_mistake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _judged(tmp_path, monkeypatch, {40})
    assert not found["faults"] and found["frames"] == {"equipment_or_people": [40]}


def test_a_recording_without_an_accepted_still_is_refused() -> None:
    with pytest.raises(ValueError, match="accepted still"):
        clips.plan([{**REC, "still": ""}])
