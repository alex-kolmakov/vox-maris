"""Background clips in one Nebius job: planning, the job's life, fetching, metrics. Nebius and the
bucket are stand-ins; nothing here reaches the cloud."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from voxmaris import nebius_run
from voxmaris.errors import BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings

RECORDINGS = [
    {"id": "deep-a", "place": "Deep A", "lat": 1.0, "lon": 2.0, "depth_m": 900.0},
    {"id": "deep-b", "place": "Deep B", "lat": 3.0, "lon": 4.0, "depth_m": 800.0},
    {"id": "reef", "place": "A reef", "lat": 5.0, "lon": 6.0, "depth_m": 12.0},
]


def _settings(tmp_path: Path) -> NebiusSettings:
    key = tmp_path / "key.txt"
    key.write_text("ID:SECRET")
    return NebiusSettings(
        profile="p", bucket_id="bucket-id", bucket_name="b", endpoint="https://example.invalid",
        key_file=key, subnet="subnet",
    )  # fmt: skip


class Nebius:
    """Answers the CLI calls: a dry run, a job created, then RUNNING and COMPLETED."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.states = ["QUEUED", "RUNNING", "COMPLETED"]

    def __call__(self, args: list[str], timeout_s: float = 300.0) -> str:
        self.calls.append(args)
        if "--dry-run" in args:
            return "ok"
        if args[3] == "create":
            return json.dumps({"id": "opvmapp-1", "resource_id": "aijob-1"})
        return json.dumps({"metadata": {"id": "aijob-1"}, "status": {"state": self.states.pop(0)}})


class Bucket:
    """Serves the job's report and a clip for every request."""

    def __init__(self, names: list[str], clip: Path) -> None:
        self.report = {"gpu": "H100", "device": "cuda", "model": "wan", "load_s": 50.0,
                       "total_s": 800.0, "clips": {n: {"generate_s": 75.0} for n in names}}  # fmt: skip
        self.clip = clip

    def download_file(self, bucket: str, key: str, target: str) -> None:
        if key.endswith("report.json"):
            Path(target).write_text(json.dumps(self.report))
        else:
            Path(target).write_bytes(self.clip.read_bytes())


def _clip(tmp_path: Path) -> Path:
    clip = tmp_path / "pattern.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x36:d=1:r=10",
         str(clip)],
        check=True,
    )  # fmt: skip
    return clip


def test_planned_and_checked_without_go_and_nothing_started(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    nebius = Nebius()
    monkeypatch.setattr(nebius_run, "_nebius", nebius)
    out = nebius_run.run(
        RECORDINGS, tmp_path / "runs", "hw", tmp_path, tmp_path / "cache", _settings(tmp_path),
        vertical=True, steps=25, model=None, limits=limits, go=False,
    )  # fmt: skip
    assert out["planned"] == 3
    assert all("--dry-run" in call for call in nebius.calls)
    requests = json.loads((tmp_path / "runs" / "hw" / "requests.json").read_text())
    assert {"name", "prompt", "seed"} <= set(requests[0]) and "model" not in requests[0]


def test_a_full_run_fetches_every_clip_and_reports_what_it_took(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    nebius = Nebius()
    monkeypatch.setattr(nebius_run, "_nebius", nebius)
    monkeypatch.setattr(nebius_run, "POLL_S", 0.0)
    names = [r["name"] for r in nebius_run.plan(RECORDINGS, True, 25, None)]
    bucket = Bucket(names, _clip(tmp_path))
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: bucket)
    settings = _settings(tmp_path)
    args: dict[str, Any] = {"vertical": True, "steps": 25, "model": None, "limits": limits}
    m = nebius_run.run(RECORDINGS, tmp_path / "runs", "hw", tmp_path, tmp_path / "cache",
                       settings, go=True, watch_s=0.0, **args)  # fmt: skip
    folder = tmp_path / "runs" / "hw"
    assert m["clips"] == 3 and m["generate_s"] == 225.0 and m["per_clip_s"] == 75.0
    assert m["usd_generation"] == round(225 * 4.5 / 3600, 3)
    assert all((tmp_path / "cache" / f"{n}.mp4").is_file() for n in names)
    assert not list((tmp_path / "cache").glob("*.part"))
    assert "Deep A" in (folder / "summary.md").read_text()
    assert (folder / "index.html").read_text().count("<video") == 3
    assert "SECRET" not in "".join(p.read_text() for p in folder.glob("*.json"))
    creates = [c for c in nebius.calls if c[3] == "create" and "--dry-run" not in c]
    assert len(creates) == 1
    # a second run starts nothing new and fetches nothing again
    again = nebius_run.run(RECORDINGS, tmp_path / "runs", "hw", tmp_path, tmp_path / "cache",
                           settings, go=True, watch_s=0.0, **args)  # fmt: skip
    assert again["clips"] == 3
    assert len([c for c in nebius.calls if c[3] == "create" and "--dry-run" not in c]) == 1


def test_a_failed_job_is_reported_and_not_fetched(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    nebius = Nebius()
    nebius.states = ["RUNNING", "FAILED"]
    monkeypatch.setattr(nebius_run, "_nebius", nebius)
    with pytest.raises(RuntimeError, match="ended FAILED"):
        nebius_run.run(
            RECORDINGS, tmp_path / "runs", "hw", tmp_path, tmp_path / "cache",
            _settings(tmp_path), vertical=True, steps=25, model=None, limits=limits, go=True,
            watch_s=0.0,
        )  # fmt: skip


def test_a_biome_with_an_instrument_or_too_like_another_is_sent_back() -> None:
    from voxmaris.agent.background_prompt import biome_issues  # noqa: PLC0415

    used = ["pale marine snow drifting over dark cold-water coral mounds on a steep slope"]
    assert biome_issues("a hydrophone on a tripod over rippled sand in green water", [])
    assert biome_issues("marine snow drifting over dark cold-water coral mounds on a slope", used)
    assert biome_issues("parrotfish and a brittle star over coral heads in clear blue water", [])
    named = "coral heads and sponges on pale rubble in clear blue tropical water"
    assert biome_issues(named, []) and not biome_issues(named, [], coral=True)
    assert biome_issues("a swaying kelp canopy in green water with sunlight flickering", used)
    assert not biome_issues("algae-covered boulders in hazy green water with soft daylight", used)


def _batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nebius: Nebius, **kw: Any) -> bool:
    monkeypatch.setattr(nebius_run, "_nebius", nebius)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: Bucket(["a"], _clip(tmp_path)))
    settings = replace(_settings(tmp_path), **kw)
    return nebius_run.batch("r", [{"name": "a"}], tmp_path / "r", tmp_path, settings, 0.0, True,
                            worker="wan", suffix=".mp4")  # fmt: skip


def _created(nebius: Nebius) -> int:
    return len([c for c in nebius.calls if c[3] == "create" and "--dry-run" not in c])


def test_a_job_that_lost_its_machine_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nebius = Nebius()
    nebius.states = ["RUNNING", "FAILED", "RUNNING", "COMPLETED"]
    assert _batch(tmp_path, monkeypatch, nebius) and _created(nebius) == 2
    assert (tmp_path / "r/a.mp4").is_file() and (tmp_path / "r/attempts/aijob-1").is_dir()


def test_a_job_stopped_by_hand_waits_for_the_next_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nebius = Nebius()
    nebius.states = ["CANCELLED", "COMPLETED"]
    with pytest.raises(RuntimeError, match="CANCELLED"):
        _batch(tmp_path, monkeypatch, nebius)
    assert _created(nebius) == 1
    assert _batch(tmp_path, monkeypatch, nebius) and _created(nebius) == 2


def test_a_job_over_the_ceiling_is_never_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(minutes: float) -> None:
        raise BudgetRefusedError(f"{minutes} minutes is too much")

    nebius = Nebius()
    with pytest.raises(BudgetRefusedError, match=r"240\.0 minutes"):
        _batch(tmp_path, monkeypatch, nebius, before_submit=refuse)
    assert _created(nebius) == 0
