"""Narration and the renderer, with a stand-in speech worker and a real ffmpeg."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.audio import noise, write
from voxmaris.contracts import Record, RunStatus
from voxmaris.errors import PermanentError
from voxmaris.limits import Limits
from voxmaris.runner import Isolation, ToolContext, ToolResult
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


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_without_a_video_the_sounds_are_still_planned(
    tmp_path: Path, limits: Limits, worker: Path
) -> None:
    """A recording with its teaser off still gets the plan and soundscape its page is built from,
    and nothing is written, voiced or rendered."""
    write(tmp_path / "a.wav", noise(180, RATE), RATE)
    media = MediaConfig(
        python=sys.executable, worker=str(worker), voice="bf_emma", title="Test",
        meta={"place": "a test tank", "depth_m": 30.0}, render=False,
    )  # fmt: skip

    class NoWhales(FindWhales):
        isolation = Isolation.INLINE

        def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
            return ToolResult(WhaleRuns(runs={}))

    summary = run_recording(
        Record(id="r1", source_path=str(tmp_path / "a.wav")),
        tmp_path / "runs",
        limits=limits.model_copy(update={"chunk_s": 60.0}),
        media=media,
        tools=ToolSet(whales=NoWhales()),
    )
    artifacts = tmp_path / "runs/r1/artifacts"
    assert summary.status is RunStatus.COMPLETED, summary.reason
    assert (artifacts / "plan.json").is_file() and (artifacts / "soundscape.json").is_file()
    assert summary.script_source == "" and not (artifacts / "video.mp4").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_failed_whale_model_is_reported_not_hidden(
    tmp_path: Path, limits: Limits, worker: Path
) -> None:
    write(tmp_path / "a.wav", noise(180, RATE), RATE)
    media = MediaConfig(
        python=sys.executable, worker=str(worker), voice="bf_emma", title="Test", render=False,
    )  # fmt: skip

    class KilledWhales(FindWhales):
        isolation = Isolation.INLINE

        def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
            raise PermanentError("whale scoring was killed, most likely out of memory")

    summary = run_recording(
        Record(id="r1", source_path=str(tmp_path / "a.wav")),
        tmp_path / "runs",
        limits=limits.model_copy(update={"chunk_s": 60.0}),
        media=media,
        tools=ToolSet(whales=KilledWhales()),
    )
    assert summary.status is RunStatus.COMPLETED
    assert any("out of memory" in w for w in summary.video_warnings)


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
