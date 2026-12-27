"""The production floor and the agent on it. Nebius, the bucket and the judge are stand-ins."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.exceptions import ModelTimeoutError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from voxmaris import clips, nebius_run, pixels, production, stills
from voxmaris.agent.producer import produce
from voxmaris.agent.profiles import load_profile
from voxmaris.agent.still_judge import JUDGE_VERSION, Faults, judge_still
from voxmaris.contracts import SpanKind
from voxmaris.errors import AgentStoppedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings
from voxmaris.production import Floor, NotAllowedError
from voxmaris.stills import open_run
from voxmaris.teaser_run import Model
from voxmaris.trace import check_trace, read_events

RECS = [{"id": i, "place": i, "depth_m": 900.0, "biome": "mud"} for i in ("a", "b", "c")]
SCRIPTS = {i: {"h_hook": "Listen."} for i in ("a", "b", "c")}


class Cloud:
    """Every job ends as told, and every file asked for is there."""

    def __init__(self) -> None:
        self.ends: list[str] = []
        self.created = 0
        self.uploaded: list[str] = []

    def __call__(self, args: list[str], timeout_s: float = 300.0) -> str:
        if "--dry-run" in args:
            return "ok"
        if args[3] == "create":
            self.created += 1
            return json.dumps({"id": f"aijob-{self.created}"})
        return json.dumps({"status": {"state": self.ends.pop(0) if self.ends else "COMPLETED"}})

    def download_file(self, bucket: str, key: str, target: str) -> None:
        line = {"seconds": 1.0, "recall": 1.0, "regenerated": 0}
        lines = {f"{i}.h_hook": line for i in SCRIPTS}
        Path(target).write_text(json.dumps({"lines": lines}) if key.endswith(".json") else key)

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        self.uploaded.append(key)


class Judge:
    """Accepts everything but what is named in `bad`; does not answer about `silent`."""

    def __init__(self) -> None:
        self.bad: set[str] = set()
        self.silent: set[str] = set()

    def __call__(self, path: Path, rec: dict[str, Any], writing: object) -> dict[str, Any]:
        bad = path.stem in self.bad or rec["id"] in self.bad
        judged = rec["id"] not in self.silent
        return {"judge": JUDGE_VERSION, "judged": judged, "passed": judged and not bad,
                "faults": ["animal"] if bad else [], "seen": ""}  # fmt: skip


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> Cloud:
    cloud = Cloud()
    monkeypatch.setattr(nebius_run, "_nebius", cloud)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: cloud)
    return cloud


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> Judge:
    judge = Judge()
    monkeypatch.setattr(stills, "verdict", judge)
    monkeypatch.setattr(clips, "check", judge)
    monkeypatch.setattr(stills, "ASK_AGAIN_S", (0.0,))
    return judge


def _floor(tmp_path: Path, limits: Limits, model: FunctionModel | None = None) -> Floor:
    chosen = model or FunctionModel(_steady)
    _, writing = open_run(tmp_path, "p", Model(load_profile("local"), lambda: chosen), limits)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    floor = Floor(
        folder=tmp_path / "p", run_id="p", repo=tmp_path,
        settings=NebiusSettings("p", "id", "b", "https://example.invalid", tmp_path, "subnet"),
        writing=writing, scripts=SCRIPTS,
        make_teaser=lambda rec, clip, spoken: (
            {"passed": clip.is_file() and spoken.is_dir(), "script_issues": []}, video),
        poll_s=0.0,
    )  # fmt: skip
    floor.open(RECS[:2], RECS[2:])
    return floor


def _job(floor: Floor, stage: str, recordings: list[str]) -> dict[str, Any]:
    floor.submit(stage, recordings)
    floor.wait()
    return floor.collect()


def _steady(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # noqa: PLR0911
    """A sensible agent: read the last answer, do the next thing."""
    last = messages[-1].parts[-1]
    seen: Any = last.content if isinstance(last, ToolReturnPart) else None
    name = last.tool_name if isinstance(last, ToolReturnPart) else ""

    def call(tool: str, **args: Any) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool, args)])

    if name == "submit_job":
        return call("wait_for_job")
    if name == "wait_for_job":
        return call("collect_job")
    if name != "overview" or not isinstance(seen, dict):
        return call("overview")
    needs = seen["needs"]
    if "swap" in needs and seen["spares"]:
        return call("swap_recording", recording=needs["swap"][0], spare=seen["spares"][0],
                    reason="no tries left")  # fmt: skip
    for stage in ("still", "clip", "speech"):
        if stage in needs:
            return call("submit_job", stage=stage, recordings=needs[stage])
    if "teaser" in needs:
        return call("assemble_teasers", recordings=needs["teaser"])
    return call(info.output_tools[0].name, summary="all done")


def test_the_agent_carries_every_recording_to_a_teaser_and_swaps_the_hopeless_one(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    judge.bad = {"b", "a-0"}
    floor = _floor(tmp_path, limits)
    with floor.writing.tracer.span(SpanKind.RUN, "production"):
        report = produce(floor, floor.writing, NotAllowedError)
    assert check_trace(floor.writing.tracer.path) == []
    assert report.summary == "all done"
    assert floor.overview()["finished"] == ["a", "c"] and floor.finished()
    assert cloud.uploaded == ["runs/p/teasers/a.mp4", "runs/p/teasers/c.mp4"]
    assert floor.state["recordings"]["b"]["tries"]["still"] == production.TRIES["still"]
    assert floor.state["recordings"]["a"]["still"] == "p-still-0/a-1"  # a-0 was rejected


def test_the_judge_an_agent_itself_answers_inside_the_agents_tool(
    tmp_path: Path, limits: Limits, cloud: Cloud, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both are real agents here; only the model is a stand-in."""
    clean = {name: False for name, field in Faults.model_fields.items() if field.annotation is bool}

    def both(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools:
            return _steady(messages, info)
        return ModelResponse(parts=[TextPart(json.dumps({**clean, "seen": "mud"}))])

    monkeypatch.setattr(pixels, "still_faults", lambda path, depth: [])
    monkeypatch.setattr(pixels, "clip_checks", lambda clip: {"faults": []})
    monkeypatch.setattr(stills, "_jpeg", lambda path: b"jpeg")
    monkeypatch.setattr(clips, "_frames", lambda clip, folder: [clip] * 97)
    monkeypatch.setattr(stills, "ASK_AGAIN_S", ())
    floor = _floor(tmp_path, limits, FunctionModel(both))
    with floor.writing.tracer.span(SpanKind.RUN, "production"):
        produce(floor, floor.writing, NotAllowedError)
    assert floor.overview()["finished"] == ["a", "b"]
    path = floor.writing.tracer.path
    assert check_trace(path) == []
    events = {e.event_id: e for e in read_events(path)}
    judged = {e.name for e in events.values() if e.name.startswith("judge ")}
    assert judged == {"judge a-0", "judge a-1", "judge b-0", "judge b-1"}


def test_a_silent_judge_is_asked_twice_and_not_the_same_way(tmp_path: Path, limits: Limits) -> None:
    asked: list[Any] = []

    def silent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        asked.append((info.model_settings or {}).get("temperature"))
        raise ModelTimeoutError("judge", "no answer")

    floor = _floor(tmp_path, limits, FunctionModel(silent))
    with pytest.raises(AgentStoppedError):
        judge_still(b"jpeg", "image/jpeg", stills.brief_for(RECS[0]), floor.writing)
    assert len(asked) == 2 and asked[0] != asked[1]


def test_an_agent_that_stops_early_is_sent_back(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    said = 0

    def lazy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal said
        said += 1
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"summary": f"done {said}"})]
        )

    floor = _floor(tmp_path, limits, FunctionModel(lazy))
    with pytest.raises(AgentStoppedError):
        produce(floor, floor.writing, NotAllowedError)
    assert said > 1 and cloud.created == 0


def test_a_killed_run_carries_on_with_the_job_it_had(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    _floor(tmp_path, limits).submit("still", ["a", "b"])
    again = _floor(tmp_path, limits)
    assert again.overview()["open_job"]["job_id"] == "aijob-1"
    again.wait()
    assert again.collect()["accepted"] == ["a", "b"] and cloud.created == 1


@pytest.mark.parametrize("answered", [True, False])
def test_killed_while_submitting(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge, answered: bool
) -> None:
    floor = _floor(tmp_path, limits)
    floor.submit("still", ["a", "b"])
    saved = json.loads(floor.path.read_text())
    saved["jobs"][0]["job_id"] = ""
    for i in ("a", "b"):
        saved["recordings"][i]["tries"]["still"] = 0
    floor.path.write_text(json.dumps(saved))
    if not answered:
        (floor.folder / "still-0/job.json").unlink()
    again = _floor(tmp_path, limits)
    assert (again.overview()["open_job"] is not None) == answered
    assert again.state["recordings"]["a"]["tries"]["still"] == int(answered)


def test_a_second_run_reuses_stills_and_narration(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    first = _floor(tmp_path / "one", limits)
    for stage in ("still", "speech"):
        _job(first, stage, ["a", "b"])
    again = _floor(tmp_path / "two", limits)
    for _ in range(2):  # resuming changes nothing
        again.reuse(first.folder)
    assert again.overview()["needs"] == {"clip": ["a", "b"]}
    assert _job(again, "clip", ["a", "b"])["accepted"] == ["a", "b"]
    assert again.assemble(["a"]) == {"a": "published"}


def test_a_lost_job_costs_no_try_and_is_submitted_again(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    floor = _floor(tmp_path, limits)
    cloud.ends = ["FAILED"]
    assert _job(floor, "still", ["a"])["job"] == "FAILED"
    assert floor.state["recordings"]["a"]["tries"]["still"] == 0
    assert _job(floor, "still", ["a"])["accepted"] == ["a"]


def test_no_answer_from_the_judge_is_never_a_pass(
    tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge
) -> None:
    floor = _floor(tmp_path, limits)
    judge.silent = {"a"}
    assert _job(floor, "still", ["a", "b"])["not_checked_yet"] == ["a"]
    for _ in range(production.MAX_ASKED - 1):
        last = floor.collect()
    assert last["not_checked_yet"] == [] and last["accepted"] == ["b"]


def test_what_the_floor_refuses(tmp_path: Path, limits: Limits, cloud: Cloud, judge: Judge) -> None:
    floor = _floor(tmp_path, limits)
    steps: tuple[Callable[[], Any], ...] = (
        lambda: floor.submit("clip", ["a"]),  # no still yet
        lambda: floor.submit("still", ["c"]),  # a spare, not in the run
        lambda: floor.swap("a", "c", "do not like it"),
        lambda: floor.assemble(["a"]),
        floor.collect,
    )
    for step in steps:
        with pytest.raises(NotAllowedError):
            step()
    floor.submit("still", ["a"])
    with pytest.raises(NotAllowedError, match="a job is open"):
        floor.submit("speech", ["a"])
    assert cloud.created == 1
