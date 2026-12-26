"""Clips from approved stills. Nebius and the bucket are stand-ins."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxmaris import clips, nebius_run
from voxmaris.nebius_run import NebiusSettings

REC = {"id": "kelp", "place": "A <shore>", "depth_m": 10.0, "still": "run-r0/kelp-0",
       "motion": "Kelp sways gently."}  # fmt: skip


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


def test_a_clip_starts_from_its_approved_still(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = Cloud()
    monkeypatch.setattr(nebius_run, "_nebius", cloud)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: cloud)
    settings = NebiusSettings("p", "bucket-id", "b", "https://example.invalid", tmp_path, "subnet")
    assert clips.run([REC], tmp_path, "c", tmp_path, settings, go=False)["checked"]
    assert cloud.created == 0
    for _ in range(2):  # the second run finds everything made
        assert clips.run([REC], tmp_path, "c", tmp_path, settings, go=True, watch_s=0.0)["clips"]
    assert cloud.created == 1
    request = json.loads((tmp_path / "c/requests.json").read_text())[0]
    assert request["image"] == "runs/run-r0/kelp-0.png" and "fish" in request["negative"]
    assert "A &lt;shore&gt;" in (tmp_path / "c/review.html").read_text()


def test_a_static_scene_is_not_told_to_move_and_can_share_a_seed() -> None:
    moving, still = clips.plan([REC, {**REC, "id": "b", "static": True, "seed_of": "kelp"}])
    assert "frozen" in moving["negative"] and "frozen" not in still["negative"]
    assert moving["seed"] == still["seed"] and moving["steps"] == 50


def test_a_recording_without_an_approved_still_is_refused() -> None:
    with pytest.raises(ValueError, match="approved still"):
        clips.plan([{**REC, "still": ""}])
