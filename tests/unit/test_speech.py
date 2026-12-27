"""Narration in one Nebius job. The cloud is a stand-in."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxmaris import nebius_run, speech
from voxmaris.nebius_run import NebiusSettings

SCRIPTS = {"reef": {"h_hook": "Listen.", "e_cta": "Tell us."}, "mud": {"h_hook": "Hush."}}


class Cloud:
    def __init__(self) -> None:
        self.created: list[list[str]] = []

    def __call__(self, args: list[str], timeout_s: float = 300.0) -> str:
        if "--dry-run" in args:
            return "ok"
        if args[3] == "create":
            self.created.append(args)
            return json.dumps({"id": "aijob-1"})
        return json.dumps({"status": {"state": "COMPLETED"}})

    def download_file(self, bucket: str, key: str, target: str) -> None:
        line = {"seconds": 1.0, "recall": 1.0, "regenerated": 0, "heard": "", "generate_s": 0.1}
        lines = {r["name"]: dict(line) for r in speech.plan(SCRIPTS, 2)}
        lines["mud.h_hook"]["recall"] = 0.2
        report = json.dumps({"lines": lines})
        Path(target).write_text(report if key.endswith(".json") else key)


def test_every_recording_gets_its_own_lines_and_a_bad_one_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = Cloud()
    monkeypatch.setattr(nebius_run, "_nebius", cloud)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: cloud)
    settings = NebiusSettings("p", "bucket-id", "b", "https://example.invalid", tmp_path, "subnet")
    args = (SCRIPTS, tmp_path / "v", "v", tmp_path, settings)
    assert speech.run(*args, regenerations=2, go=False)["checked"] and not cloud.created
    out = speech.run(*args, regenerations=2, go=True, watch_s=0.0)
    assert out["lines"] == 3 and out["not_heard"] == ["mud.h_hook"]
    assert any("workers/narrate.py" in a for a in cloud.created[0])
    report = json.loads((tmp_path / "v/reef/report.json").read_text())
    assert set(report) == {"h_hook", "e_cta"} and (tmp_path / "v/reef/e_cta.wav").is_file()
