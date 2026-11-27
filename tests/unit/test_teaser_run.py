"""The teaser stage end to end, with stand-in speech, video and render workers, and a scripted
language model for the background prompt."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import RequestUsage

from tests.audio import noise, write
from tests.unit.test_agent import PROFILE, Script
from tests.unit.test_video import FAKE_WORKER
from voxmaris import cli, teaser_run
from voxmaris.agent.background_prompt import TEMPLATES, write_background_prompt
from voxmaris.agent.writer import Writing
from voxmaris.budget import Budget
from voxmaris.contracts import SpanKind
from voxmaris.limits import Limits
from voxmaris.runner import ToolResult
from voxmaris.sections import Section
from voxmaris.store import RunStore
from voxmaris.teaser import build_teaser
from voxmaris.tools.background_clip import make_background, request_for
from voxmaris.tools.render_video import VideoReport
from voxmaris.trace import Tracer

RATE = 8000
FAKE_WAN = """
import json, subprocess, sys, pathlib
requests = json.loads(pathlib.Path(sys.argv[1]).read_text())
out = pathlib.Path(sys.argv[2])
for r in requests:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=s=160x88:d=1:r=10", str(out / (r["name"] + ".mp4"))], check=True)
(out / "report.json").write_text(json.dumps({"clips": {r["name"]: {"generate_s": 1.0}
                                                        for r in requests}}))
"""
GOOD = TEMPLATES["deep"]
BAD = GOOD.replace("in black water", "in black water over a hydrophone")


def _answer(prompt: str, style: str = "deep") -> ModelResponse:
    chosen = {"style": style, "water": "dark midwater of the bay", "uncertain": "",
              "prompt": prompt}  # fmt: skip
    return ModelResponse(
        parts=[ToolCallPart("final_result", chosen)],
        usage=RequestUsage(input_tokens=100, output_tokens=50),
    )


def test_background_prompt_with_an_instrument_is_sent_back(
    store: RunStore, tracer: Tracer, budget: Budget, limits: Limits
) -> None:
    script = Script(_answer(BAD), _answer(GOOD, "blue"), _answer(GOOD))
    writing = Writing(script.model, PROFILE, store, tracer, budget, limits)
    with tracer.span(SpanKind.RUN, "test"):
        written = write_background_prompt({"depth_m": 900.0, "place": "Smooth Ridge"}, writing)
    assert written.prompt == GOOD
    assert len(script.seen) == 3  # the instrument and the wrong style were both sent back


def _finished(tmp_path: Path) -> Path:
    """A finished analysis run: a recording, its plan, its sounds and its soundscape."""
    run = tmp_path / "finished"
    (run / "artifacts").mkdir(parents=True)
    x = noise(600.0, RATE, level=0.01)
    t = np.arange(RATE) / RATE
    clear = []
    for k, at in enumerate(range(20, 560, 25)):
        hz = (300.0, 1200.0, 2500.0)[k % 3]
        x[int(at * RATE) : int(at * RATE) + RATE] += 0.3 * np.sin(2 * np.pi * hz * t)
        clear.append(
            {"t0": float(at), "t1": at + 1.0, "f_lo": hz * 0.8, "f_hi": hz * 1.2, "peak_db": 40.0}
        )
    source = write(tmp_path / "rec.wav", x, RATE)
    meta = {"place": "Test Bay", "lat": 36.7, "lon": -122.2, "depth_m": 900.0}
    plan = build_teaser(
        [Section(1, 0.0, 600.0, 100.0)], clear, [], clear, {}, [], [[]], 600.0, meta
    )
    (run / "artifacts" / "plan.json").write_text(json.dumps(plan))
    (run / "artifacts" / "sounds.json").write_text(json.dumps({"clear": clear, "percussive": []}))
    scape = {"edges": [10.0, 100.0, 1000.0], "times": [0.0, 300.0], "db": [[1.0, 2.0], [2.0, 1.0]]}
    (run / "artifacts" / "soundscape.json").write_text(json.dumps(scape))
    (run / "record.json").write_text(json.dumps({"source_path": str(source)}))
    return run


class _Render:
    """Stands in for the renderer: writes a short video and reports on it."""

    name, version = "render_video", "test"

    def run(self, inp: Any, ctx: Any) -> ToolResult[VideoReport]:
        out = ctx.artifacts_dir / "video.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=64x36:d=1",
             str(out)],
            check=True,
        )  # fmt: skip
        return ToolResult(
            VideoReport(
                reference="video.mp4", duration_s=48.0, expected_s=48.0, loudness_lufs=-16.0,
                true_peak_db=-1.5, width=1920, height=1080, segments=6,
            )
        )  # fmt: skip


@pytest.fixture
def settings(tmp_path: Path) -> teaser_run.TeaserSettings:
    speech, wan = tmp_path / "speech.py", tmp_path / "wan.py"
    speech.write_text(FAKE_WORKER)
    wan.write_text(FAKE_WAN)
    return teaser_run.TeaserSettings(
        voice="bf_emma", speed=0.82, page_url="https://example.org/r/test", title="Test",
        media_python=sys.executable, narrate_worker=str(speech), wan_python=sys.executable,
        wan_worker=str(wan), backgrounds=tmp_path / "backgrounds",
    )  # fmt: skip


def test_the_stage_makes_a_checked_teaser_with_a_manifest(
    tmp_path: Path, settings: teaser_run.TeaserSettings, limits: Limits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    monkeypatch.setattr(teaser_run, "RenderVideo", _Render)
    checks = teaser_run.make_teaser(
        _finished(tmp_path), tmp_path / "runs", "teaser-1", settings, None, limits, {"commit": "x"}
    )
    art = tmp_path / "runs" / "teaser-1" / "artifacts"
    plan = json.loads((art / "plan.json").read_text())
    manifest = json.loads((art / "manifest.json").read_text())
    assert [s["kind"] for s in plan["segments"]][:2] == ["hook", "where"]
    assert plan["page_url"] == "https://example.org/r/test"
    assert checks["script_source"] == "template"
    assert checks["background_prompt_issues"] == []
    assert checks["background_moves"]
    assert checks["passed"], checks
    assert manifest["background"]["made_now"] is True
    assert manifest["background"]["prompt_source"] == "template"
    assert manifest["voice"] == {"engine": "kokoro", "voice": "bf_emma", "speed": 0.82}


def test_a_background_is_made_once_per_request(tmp_path: Path, settings: Any) -> None:
    request = request_for(GOOD, "nothing", steps=2)
    first = make_background(request, tmp_path / "bg", settings.wan_python, settings.wan_worker)
    again = make_background(request, tmp_path / "bg", settings.wan_python, settings.wan_worker)
    assert first.made_now and not again.made_now
    assert first.path == again.path
    other = make_background(
        request_for(GOOD, "nothing", steps=3), tmp_path / "bg", settings.wan_python,
        settings.wan_worker,
    )  # fmt: skip
    assert other.path != first.path


def test_the_command_runs_the_stage(
    tmp_path: Path, settings: teaser_run.TeaserSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(teaser_run, "RenderVideo", _Render)
    monkeypatch.setattr(cli, "WORKERS", Path(settings.narrate_worker).parent)
    monkeypatch.setattr(cli, "backgrounds_dir", lambda: tmp_path / "backgrounds")
    (tmp_path / "narrate.py").write_text(FAKE_WORKER)
    (tmp_path / "wan").mkdir()
    (tmp_path / "wan" / "batch.py").write_text(FAKE_WAN)
    code = cli.main([
        "teaser", str(_finished(tmp_path)), "--id", "t", "--runs-dir", str(tmp_path / "runs"),
        "--agent", "none", "--allow-dirty", "--media-python", sys.executable,
        "--wan-python", sys.executable,
    ])  # fmt: skip
    assert code == 0
    assert (tmp_path / "runs" / "t" / "artifacts" / "checks.json").is_file()


def test_a_saved_script_is_used_word_for_word(
    tmp_path: Path, settings: teaser_run.TeaserSettings, limits: Limits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    monkeypatch.setattr(teaser_run, "RenderVideo", _Render)
    finished = _finished(tmp_path)
    teaser_run.make_teaser(finished, tmp_path / "runs", "a", settings, None, limits, {})
    saved = tmp_path / "runs" / "a" / "artifacts" / "script.json"
    script = json.loads(saved.read_text())
    script["e_cta"] = "Listen to them all, and tell us what you hear."
    saved.write_text(json.dumps(script))
    again = replace(settings, script_from=saved)
    checks = teaser_run.make_teaser(finished, tmp_path / "runs", "b", again, None, limits, {})
    assert checks["script_source"] == "reused"
    used = json.loads((tmp_path / "runs" / "b" / "artifacts" / "script.json").read_text())
    assert used == script
    saved.write_text(json.dumps({"e_cta": "Only one line."}))
    with pytest.raises(ValueError, match="the plan needs"):
        teaser_run.make_teaser(finished, tmp_path / "runs", "c", again, None, limits, {})


def test_a_clip_per_recording_and_a_page_to_compare_them(
    tmp_path: Path, settings: teaser_run.TeaserSettings, limits: Limits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    from voxmaris.backgrounds_report import PAGE, make_backgrounds  # noqa: PLC0415

    monkeypatch.setattr(teaser_run, "MIN_MOTION", 0.0)  # the stand-in clip is a test pattern
    first = _finished(tmp_path)
    second = tmp_path / "second"
    shutil.copytree(first, second)
    plan = json.loads((second / "artifacts" / "plan.json").read_text())
    plan["meta"]["depth_m"] = 14.0
    (second / "artifacts" / "plan.json").write_text(json.dumps(plan))
    rows = make_backgrounds(
        [first, second], tmp_path / "runs", "clips", settings, None, limits, {"commit": "x"}
    )
    report = tmp_path / "runs" / "clips" / "report"
    assert [r["run"] for r in rows] == ["finished", "second"]
    assert "ROV" in rows[0]["prompt"] and "sun rays" in rows[1]["prompt"]
    assert all((report / r["clip"]).is_file() for r in rows)
    page = (report / PAGE).read_text()
    assert "Test Bay" in page and page.count("<video") == 2
