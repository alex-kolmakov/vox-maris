"""One job's life: checked, submitted once, followed, fetched. Nebius and the bucket are stand-ins;
nothing here reaches the cloud."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from voxmaris import nebius_run
from voxmaris.errors import BudgetRefusedError
from voxmaris.nebius_run import NebiusSettings


class Nebius:
    """Answers the CLI calls: a dry run, a job created, then the states in turn. None is a lost
    connection."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.states: list[str | None] = ["QUEUED", "RUNNING", "COMPLETED"]

    def __call__(self, args: list[str], timeout_s: float = 300.0) -> str:
        self.calls.append(args)
        if "--dry-run" in args:
            return "ok"
        if args[3] == "create":
            return json.dumps({"id": "opvmapp-1", "resource_id": "aijob-1"})
        state = self.states.pop(0)
        if state is None:
            raise RuntimeError("no connection")
        return json.dumps({"metadata": {"id": "aijob-1"}, "status": {"state": state}})

    def created(self) -> int:
        return len([c for c in self.calls if c[3] == "create" and "--dry-run" not in c])


@pytest.fixture
def nebius(monkeypatch: pytest.MonkeyPatch) -> Nebius:
    nebius = Nebius()
    monkeypatch.setattr(nebius_run, "_nebius", nebius)
    return nebius


@pytest.fixture
def settings(tmp_path: Path) -> NebiusSettings:
    key = tmp_path / "key.txt"
    key.write_text("ID:SECRET")
    return NebiusSettings("p", "bucket-id", "b", "https://example.invalid", key, "subnet")


def test_a_check_starts_nothing(tmp_path: Path, settings: NebiusSettings, nebius: Nebius) -> None:
    nebius_run.check("r", tmp_path, tmp_path, settings, "speech")
    assert nebius.created() == 0
    assert any("workers/narrate.py" in arg for arg in nebius.calls[0])  # what the worker imports


def test_a_job_is_submitted_once_and_followed_through_a_lost_connection(
    tmp_path: Path, settings: NebiusSettings, nebius: Nebius
) -> None:
    nebius.states = ["RUNNING", None, "RUNNING", "COMPLETED"]
    job = nebius_run.submit("r", tmp_path, tmp_path, settings)
    assert job == "aijob-1" == nebius_run.submit("r", tmp_path, tmp_path, settings)
    assert nebius.created() == 1
    data = nebius_run.watch(job, tmp_path, settings, poll_s=0.0)
    assert nebius_run.state_of(data) == "COMPLETED"
    states = [json.loads(x)["state"] for x in (tmp_path / "states.jsonl").read_text().splitlines()]
    assert states == ["RUNNING", "COMPLETED"]
    assert "SECRET" not in "".join(p.read_text() for p in tmp_path.glob("*.json"))


def test_a_file_has_its_name_only_when_complete(
    tmp_path: Path, settings: NebiusSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bucket:
        def download_file(self, bucket: str, key: str, target: str) -> None:
            Path(target).write_text("half")
            if key.endswith("b.mp4"):
                raise ConnectionError

    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: Bucket())
    with pytest.raises(ConnectionError):
        nebius_run.fetch_files("r", ["a.mp4", "b.mp4"], tmp_path, settings)
    assert (tmp_path / "a.mp4").is_file() and not (tmp_path / "b.mp4").exists()


def test_a_job_over_the_ceiling_is_never_created(
    tmp_path: Path, settings: NebiusSettings, nebius: Nebius
) -> None:
    def refuse(minutes: float) -> None:
        raise BudgetRefusedError(f"{minutes} minutes is too much")

    with pytest.raises(BudgetRefusedError, match=r"240\.0 minutes"):
        nebius_run.submit("r", tmp_path, tmp_path, replace(settings, before_submit=refuse))
    assert nebius.created() == 0
