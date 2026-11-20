"""Narration and the renderer, with a stand-in speech worker and a real ffmpeg."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.audio import noise, write
from voxmaris.contracts import Record, RunStatus
from voxmaris.errors import PermanentError
from voxmaris.limits import Limits
from voxmaris.runner import Isolation, ToolContext, ToolResult
from voxmaris.sources import model_runs, sustained_runs
from voxmaris.tools import render_video
from voxmaris.tools.narrate import Narrate, NarrateInput
from voxmaris.tools.render_video import check_video
from voxmaris.tools.whales import FindWhales, WhaleRuns, WhalesInput
from voxmaris.workflow import MediaConfig, ToolSet, run_recording

RATE = 8000
FAKE_WORKER = """
import json, sys, wave, pathlib
request = json.loads(pathlib.Path(sys.argv[1]).read_text())
out = pathlib.Path(request["out_dir"])
report = {}
for segment in request["texts"]:
    with wave.open(str(out / f"{segment}.wav"), "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(24000)
        import math
        handle.writeframes(b"".join(int(4000 * math.sin(i / 20)).to_bytes(2, "little", signed=True) for i in range(24000)))
    report[segment] = {"file": f"{segment}.wav", "seconds": 1.0, "recall": 0.96, "regenerated": 0}
(out / "report.json").write_text(json.dumps(report))
"""


@pytest.fixture
def worker(tmp_path: Path) -> Path:
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER)
    return path


def narrate_input(worker: Path, python: str = sys.executable) -> NarrateInput:
    return NarrateInput(
        texts={"a": "Hello."}, voice="bf_emma", regenerations=1, python=python, worker=str(worker)
    )


def context(tmp_path: Path, limits: Limits) -> ToolContext:
    return ToolContext(limits=limits, artifacts_dir=tmp_path)


def test_narrate_returns_references(tmp_path: Path, limits: Limits, worker: Path) -> None:
    output = Narrate().run(narrate_input(worker), context(tmp_path, limits)).output
    assert output.segments["a"].file == "narration/a.wav"
    assert (tmp_path / "narration/a.wav").exists()


def test_missing_environment_is_explained(tmp_path: Path, limits: Limits, worker: Path) -> None:
    with pytest.raises(PermanentError, match="setup-media"):
        Narrate().run(narrate_input(worker, "/nope/python"), context(tmp_path, limits))


def test_crashing_worker_is_permanent(tmp_path: Path, limits: Limits) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("raise SystemExit('boom')")
    with pytest.raises(PermanentError, match="boom"):
        Narrate().run(narrate_input(bad), context(tmp_path, limits))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_whole_video_is_made_and_passes_its_checks(
    tmp_path: Path, limits: Limits, worker: Path
) -> None:
    source = noise(180, RATE)
    write(tmp_path / "a.wav", source, RATE)
    media = MediaConfig(
        python=sys.executable, worker=str(worker), voice="bf_emma", title="Test",
        meta={"place": "a test tank", "depth_m": 30.0},
    )  # fmt: skip

    class NoWhales(FindWhales):
        isolation = Isolation.INLINE

        def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
            return ToolResult(WhaleRuns(runs={}))

    class InlineRender(render_video.RenderVideo):
        isolation = Isolation.INLINE

    summary = run_recording(
        Record(id="r1", source_path=str(tmp_path / "a.wav")),
        tmp_path / "runs",
        limits=limits.model_copy(update={"chunk_s": 60.0}),
        media=media,
        tools=ToolSet(render=InlineRender(), whales=NoWhales()),
    )
    assert summary.status is RunStatus.COMPLETED, summary.reason
    assert summary.video_error == ""
    assert summary.script_source == "template"
    assert summary.video_seconds > 5
    artifacts = tmp_path / "runs/r1/artifacts"
    assert (artifacts / "video.mp4").exists()
    assert json.loads((artifacts / "plan.json").read_text())["segments"][0]["id"] == "m_prelude"


def _video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    render_video._ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:d=3",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:d=3",
        "-shortest",
        str(path),
    )
    return path


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_wrong_duration_is_caught(tmp_path: Path) -> None:
    with pytest.raises(PermanentError, match="expected"):
        check_video(_video(tmp_path), 60.0, 1, "v.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_wrong_loudness_is_caught(tmp_path: Path) -> None:
    path = _video(tmp_path)
    measured: dict[str, Any] = render_video._loudness(path)
    assert float(measured["input_i"]) != -16.0
    with pytest.raises(PermanentError, match="LUFS"):
        check_video(path, 3.0, 1, "v.mp4")


def test_sustained_runs_ignore_brief_confidence() -> None:
    assert sustained_runs([0.95] * 6 + [0.1] * 3, 1.0, 0.9, 20.0) == []
    assert sustained_runs([0.1] * 2 + [0.95] * 25 + [0.1], 1.0, 0.9, 20.0) == [(2.0, 27.0)]
    assert sustained_runs([0.95] * 3, 5.0, 0.9, 10.0) == [(0.0, 15.0)]


def test_model_rules_come_from_the_registry() -> None:
    runs = model_runs({"humpback": [0.95] * 25, "multispecies:Bm": [0.95] * 1}, 3600.0)
    assert runs["humpback"] == [(0.0, 25.0)]
    assert runs["blue_whale"] == []


def test_fin_needs_several_pulses_an_hour() -> None:
    few = [0.95] + [0.1] * 719
    assert "fin_whale" not in model_runs({"multispecies:Bp": few}, 3600.0)
    many = ([0.95, 0.1] * 10) + [0.1] * 700
    assert len(model_runs({"multispecies:Bp": many}, 3600.0)["fin_whale"]) == 10


class _Editor:
    def __init__(self, stills: list[float]) -> None:
        self.stills = stills
        self.voice_seconds = 60.0
        self.words = 140


def test_the_editor_flags_long_stills_and_bad_chapters() -> None:
    warnings = render_video.review(_Editor([3.0, 22.0]), 120.0, [("a", 0.0), ("b", 5.0)])  # type: ignore[arg-type]
    assert any("still picture" in w for w in warnings)
    assert any("chapters" in w for w in warnings)
    good = [("a", 0.0), ("b", 40.0), ("c", 80.0)]
    assert render_video.review(_Editor([4.0]), 120.0, good) == []  # type: ignore[arg-type]


def test_a_spectrogram_is_drawn_from_no_more_columns_than_a_picture_can_show() -> None:
    power = np.arange(2 * 10, dtype=np.float64).reshape(2, 10)
    t = np.arange(10, dtype=np.float64)
    pooled, times = render_video._fewer_columns(power, t, 4)
    # every 3 columns averaged: 3 columns fit, the last one (which does not fill a step) is left
    assert pooled.shape == (2, 3) and pooled[0].tolist() == [1.0, 4.0, 7.0]
    assert times.tolist() == [1.0, 4.0, 7.0]
    same, _ = render_video._fewer_columns(power, t, 10)
    assert same is power  # already few enough: untouched
