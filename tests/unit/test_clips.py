"""Clips from accepted stills: made, checked, remade. Nebius, the bucket and the judge are
stand-ins."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from voxmaris import clips, nebius_run, pixels
from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.agent.still_judge import Faults
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings
from voxmaris.teaser_run import Model

REC = {"id": "mud", "place": "A <shore>", "depth_m": 10.0, "still": "run-r0/mud-0",
       "biome": "plain mud"}  # fmt: skip
FAULTS = [name for name in Faults.model_fields if name != "seen"]
FINE = {"faults": [], "moved": 30.0, "light_drift": 0.0, "shake": 0.1}


def _found(*faults: str) -> Faults:
    return Faults(seen="mud", **{name: name in faults for name in FAULTS})


class Cloud:
    def __init__(self) -> None:
        self.created = 0

    def __call__(self, args: list[str], timeout_s: float = 300.0) -> str:
        if "--dry-run" in args:
            return "ok"
        if args[3] == "create":
            assert any("workers/wan/batch.py" in a for a in args)
            self.created += 1
            return json.dumps({"id": "aijob-1"})
        return json.dumps({"status": {"state": "COMPLETED"}})

    def download_file(self, bucket: str, key: str, target: str) -> None:
        Path(target).write_text("{}")


def _run(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch, go: bool = True
) -> tuple[dict[str, Any], Cloud]:
    cloud = Cloud()
    monkeypatch.setattr(nebius_run, "_nebius", cloud)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: cloud)
    settings = NebiusSettings("p", "bucket-id", "b", "https://example.invalid", tmp_path, "subnet")
    profile = load_profile("tokenfactory-vision")
    model = Model(profile, lambda: build_model(profile))
    return clips.run([REC], tmp_path, "c", tmp_path, settings, model, limits,
                     redraws=1, go=go, watch_s=0.0), cloud  # fmt: skip


def test_a_clip_whose_camera_stands_still_is_made_again_with_a_new_seed(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def measure(clip: Path) -> dict[str, Any]:
        return {**FINE, "faults": ["static"] if clip.stem == "mud-0" else []}

    monkeypatch.setattr(pixels, "clip_checks", measure)
    monkeypatch.setattr(clips, "judge_clip", lambda *_: {"faults": [], "frames": {}})
    out, cloud = _run(tmp_path, limits, monkeypatch, go=False)
    assert out["checked"] and not cloud.created
    out, cloud = _run(tmp_path, limits, monkeypatch)
    assert cloud.created == 2 and out["accepted"] == {"mud": "c-r1/mud-1"} and not out["failed"]
    first, second = (
        json.loads((tmp_path / f"c/round-{n}/requests.json").read_text())[0] for n in (0, 1)
    )
    assert first["image"] == "runs/run-r0/mud-0.png" and first["seed"] != second["seed"]
    assert (first["frames"] - 1) % 4 == 0  # what Wan can make
    assert "A &lt;shore&gt;" in (tmp_path / "c/review.html").read_text()
    _, again = _run(tmp_path, limits, monkeypatch)
    assert not again.created


def test_a_clip_that_keeps_failing_is_reported_and_not_accepted(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pixels, "clip_checks", lambda clip: FINE)
    monkeypatch.setattr(clips, "judge_clip", lambda *_: {"faults": ["animal"], "frames": {}})
    out, cloud = _run(tmp_path, limits, monkeypatch)
    assert cloud.created == 2 and out["failed"] == ["mud"] and out["accepted"] == {}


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
