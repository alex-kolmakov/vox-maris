"""The AI dive: its prompt, the footage tool, the overlays, and the prelude built from it."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from tests.audio import noise, write
from tests.unit.test_video import FAKE_WORKER
from voxmaris.contracts import Record, RunStatus
from voxmaris.errors import PermanentError, TransientError
from voxmaris.limits import Limits
from voxmaris.runner import Isolation, ToolContext, ToolResult
from voxmaris.teaser import build_teaser
from voxmaris.tools import dive as dive_mod
from voxmaris.tools import overlays, render_video
from voxmaris.tools.dive import Dive, DiveInput, FileBackend, dive_prompt, find_breach
from voxmaris.tools.whales import FindWhales, WhaleRuns, WhalesInput
from voxmaris.videoprofile import load_video_profile
from voxmaris.workflow import MediaConfig, ToolSet, run_recording

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
META = {"place": "Smooth Ridge", "lat": 36.7, "lon": -122.2, "depth_m": 900.0}


def _footage(path: Path, seconds: int = 8) -> Path:
    """A clip that is quiet, bursts at the middle, and has an audio track the tool must drop."""
    burst = seconds // 2
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x203040:s=320x180:r=24:d={burst}",
            "-f", "lavfi", "-i", f"testsrc2=s=320x180:r=24:d={seconds - burst}",
            "-f", "lavfi", "-i", f"sine=f=440:d={seconds}",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a", "-shortest", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def _streams(path: Path) -> list[str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return out.split()


def test_the_prompt_follows_the_place_and_the_depth() -> None:
    deep = dive_prompt(META)
    shallow = dive_prompt({**META, "depth_m": 14.0})
    assert "Smooth Ridge" in deep and "36.70" in deep and "almost black" in deep
    assert "bright turquoise" in shallow and "almost black" not in shallow
    assert "splash" not in deep.replace("no splash", "")  # a calm crossing is asked for


def test_the_video_model_is_pinned_in_models_yaml() -> None:
    profile = load_video_profile("omni")
    assert profile.model.startswith("gemini-omni") and profile.watermark == "SynthID"
    with pytest.raises(ValueError, match="unknown video profile"):
        load_video_profile("nope")


@needs_ffmpeg
def test_the_surface_crossing_is_the_burst_in_the_middle(tmp_path: Path) -> None:
    assert find_breach(_footage(tmp_path / "f.mp4")) == pytest.approx(4.0, abs=0.5)


@needs_ffmpeg
def test_the_tool_keeps_no_audio_and_charges_for_hosted_footage(
    tmp_path: Path, limits: Limits
) -> None:
    class Inline(Dive):
        isolation = Isolation.INLINE

    class Fake:
        def generate(self, inp: DiveInput) -> bytes:
            return _footage(tmp_path / "made.mp4").read_bytes()

    inp = DiveInput(
        prompt="p",
        model="m",
        resolution="720p",
        seconds=8,
        usd_per_second=0.1,
        watermark="SynthID",
        tag="t",
    )
    ctx = ToolContext(limits=limits, artifacts_dir=tmp_path)
    paid: ToolResult[dive_mod.DiveOutput] = Inline(Fake()).run(inp, ctx)
    assert paid.cost_usd == pytest.approx(0.8)
    assert _streams(tmp_path / paid.output.reference) == ["video"]
    assert not (tmp_path / "dive/generated.mp4").exists()
    reused = Inline(FileBackend(str(tmp_path / "made.mp4"))).run(inp, ctx)
    assert reused.cost_usd == 0.0 and Dive().estimate_usd(inp) == pytest.approx(0.8)


def test_a_missing_footage_file_or_key_is_permanent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inp = DiveInput(
        prompt="p",
        model="m",
        resolution="720p",
        seconds=3,
        usd_per_second=0.1,
        watermark="w",
        tag="t",
    )
    with pytest.raises(PermanentError, match="cannot read"):
        FileBackend(str(tmp_path / "none.mp4")).generate(inp)
    monkeypatch.delenv(dive_mod.KEY_ENV, raising=False)
    monkeypatch.delenv(dive_mod.KEY_FILE_ENV, raising=False)
    with pytest.raises(PermanentError, match="no video key"):
        dive_mod.OmniBackend().generate(inp)
    keyfile = tmp_path / "k"
    keyfile.write_text("abc\n")
    monkeypatch.setenv(dive_mod.KEY_FILE_ENV, str(keyfile))
    assert dive_mod._key() == "abc"


def test_the_backend_is_chosen_by_the_provider_in_config() -> None:
    assert isinstance(
        dive_mod.backend_for(load_video_profile("omni").provider), dive_mod.OmniBackend
    )
    with pytest.raises(PermanentError, match="unknown video provider"):
        dive_mod.backend_for("wan")


@needs_ffmpeg
def test_the_default_still_costs_nothing_and_shows_the_prompt(
    tmp_path: Path, limits: Limits
) -> None:
    profile = load_video_profile("still")
    assert profile.usd_per_second == 0.0 and profile.provider == "still"
    inp = DiveInput(
        prompt="Orbit view of Earth, closing in on a calm sea. " * 12, model=profile.model,
        resolution=profile.resolution, seconds=4, usd_per_second=0.0, watermark=profile.watermark,
        tag=profile.tag,
    )  # fmt: skip

    class Inline(Dive):
        isolation = Isolation.INLINE

    tool = Inline(dive_mod.backend_for(profile.provider))
    out = tool.run(inp, ToolContext(limits=limits, artifacts_dir=tmp_path))
    assert out.cost_usd == 0.0 and out.output.tag == profile.tag
    assert _streams(tmp_path / out.output.reference) == ["video"]
    assert out.output.breach_s == pytest.approx(1.6, abs=0.2)  # a still crosses at a fixed share
    frame = overlays.prompt_still(inp.prompt)
    assert frame.getpixel((5, 5)) == (6, 12, 24) and frame.getbbox() is not None


def test_http_failures_are_classified() -> None:
    quota = "Rate limit exceeded (limit: 0 requests per day on Free Tier)"
    assert isinstance(dive_mod._http_error(429, quota), PermanentError)  # waiting will not help
    assert isinstance(dive_mod._http_error(429, "slow down"), TransientError)
    assert isinstance(dive_mod._http_error(503, "busy"), TransientError)
    assert isinstance(dive_mod._http_error(400, "blocked"), PermanentError)
    assert dive_mod._find_video({"steps": [{"type": "video", "data": "QQ=="}]}) == "QQ=="
    assert dive_mod._find_video({"steps": []}) is None


def test_overlays_draw_the_card_the_readout_and_the_tag() -> None:
    frame = Image.new("RGB", (1920, 1080), (10, 20, 40))
    zones = [(200.0, "the sunlit zone"), (1000.0, "the twilight zone")]
    card = overlays.place_card(frame, META, 1.0)
    assert card.getpixel((100, 900)) != (10, 20, 40, 255)
    assert overlays.place_card(frame, META, 0.0).getpixel((100, 900)) == (10, 20, 40, 255)
    readout = overlays.depth_readout(frame, 450.0, 900.0, zones, 1.0)
    assert readout.getpixel((1500, 400)) != (10, 20, 40, 255)
    assert overlays.disclosure_tag(frame, "AI-generated footage").getpixel((70, 60)) != (10, 20, 40)
    assert overlays.coordinates(-33.5, 151.2) == "33.50° S   151.20° E"


def test_with_a_dive_the_voice_only_says_where() -> None:
    kwargs: dict[str, Any] = {"sections": [], "clear": [], "percussive": [], "every": [], "runs": {},
              "passages": [], "names": [], "total_s": 600.0}  # fmt: skip
    meta = {**META, "date": "15 October 2022"}
    plain = build_teaser(**kwargs, meta=meta)["segments"][0]
    dived = build_teaser(**kwargs, meta=meta, dive=True)["segments"][0]
    assert "depth" in plain["facts"] and "depth" not in dived["facts"]
    assert dived["words"] < plain["words"] and dived["facts"]["place"] == "Smooth Ridge"


@needs_ffmpeg
def test_the_whole_video_opens_on_the_dive_with_no_fades(tmp_path: Path, limits: Limits) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(FAKE_WORKER)
    write(tmp_path / "a.wav", noise(180, 8000), 8000)
    footage = _footage(tmp_path / "dive_in.mp4", seconds=8)
    media = MediaConfig(
        python=sys.executable, worker=str(worker), voice="bf_emma", title="Test", meta=META,
        dive=load_video_profile("omni"),
    )  # fmt: skip

    class NoWhales(FindWhales):
        isolation = Isolation.INLINE

        def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
            return ToolResult(WhaleRuns(runs={}))

    class InlineRender(render_video.RenderVideo):
        isolation = Isolation.INLINE

    class InlineDive(Dive):
        isolation = Isolation.INLINE

    summary = run_recording(
        Record(id="r1", source_path=str(tmp_path / "a.wav")),
        tmp_path / "runs",
        limits=limits.model_copy(update={"chunk_s": 60.0}),
        media=media,
        tools=ToolSet(
            render=InlineRender(), whales=NoWhales(), dive=InlineDive(FileBackend(str(footage)))
        ),
    )
    assert summary.status is RunStatus.COMPLETED, summary.reason
    assert summary.video_error == ""
    assert not any("dive" in w for w in summary.video_warnings)
    artifacts = tmp_path / "runs/r1/artifacts"
    manifest = json.loads((artifacts / "run_manifest.json").read_text())
    assert manifest["dive"]["watermark"] == "SynthID"
    plan = json.loads((artifacts / "plan.json").read_text())
    assert "depth" not in plan["segments"][0]["facts"]
    first = Image.open(next((artifacts / "video").glob("m_prelude_0001.png")))
    assert first.getpixel((10, 500)) != (0, 0, 0)  # the footage opens at once, not from black


@needs_ffmpeg
def test_a_dive_that_cannot_be_made_falls_back_to_the_map_prelude(
    tmp_path: Path, limits: Limits
) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(FAKE_WORKER)
    write(tmp_path / "a.wav", noise(180, 8000), 8000)
    media = MediaConfig(
        python=sys.executable, worker=str(worker), voice="bf_emma", title="Test", meta=META,
        dive=load_video_profile("omni"),
    )  # fmt: skip

    class NoWhales(FindWhales):
        isolation = Isolation.INLINE

        def run(self, inp: WhalesInput, ctx: ToolContext) -> ToolResult[WhaleRuns]:
            return ToolResult(WhaleRuns(runs={}))

    class InlineRender(render_video.RenderVideo):
        isolation = Isolation.INLINE

    class InlineDive(Dive):
        isolation = Isolation.INLINE

    summary = run_recording(
        Record(id="r2", source_path=str(tmp_path / "a.wav")),
        tmp_path / "runs",
        limits=limits.model_copy(update={"chunk_s": 60.0}),
        media=media,
        tools=ToolSet(
            render=InlineRender(), whales=NoWhales(),
            dive=InlineDive(FileBackend(str(tmp_path / "missing.mp4"))),
        ),
    )  # fmt: skip
    assert summary.status is RunStatus.COMPLETED, summary.reason
    assert summary.video_error == "" and (tmp_path / "runs/r2/artifacts/video.mp4").exists()
    assert any("dive footage skipped" in w for w in summary.video_warnings)


def test_the_bed_carries_on_across_segments_without_a_restart() -> None:
    studio = object.__new__(render_video.Studio)
    studio.bed = np.arange(100.0)  # a recognisable ramp, 100 samples long
    studio.clock = 0.0
    first = studio._bed(60 / render_video.AUDIO_RATE)
    studio.clock = 60 / render_video.AUDIO_RATE
    second = studio._bed(60 / render_video.AUDIO_RATE)
    assert first[-1] == 59.0 and second[0] == 60.0  # the next segment starts where this ended
    assert second[-1] == 19.0  # and wraps around the loop, not back to zero at the seam
