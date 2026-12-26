"""First-frame pictures: planning, rejecting, redrawing, comparing with a person. The cloud and
the judge are stand-ins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from voxmaris import nebius_run, stills
from voxmaris.agent.background_prompt import Biome
from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.agent.still_judge import Faults
from voxmaris.errors import AgentStoppedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings
from voxmaris.prompts import load
from voxmaris.teaser_run import Model

RECORDS = [
    {"id": "deep-a", "place": "Deep A", "depth_m": 900.0, "biome": "Black water over coral"},
    {"id": "reef", "place": "A <reef>", "depth_m": 12.0, "biome": "Clear water over coral heads"},
]
CLEAN = dict.fromkeys(
    ["wrong_habitat", "wrong_light", "above_water", "wrong_view", "writing", "equipment_or_people",
     "not_a_photo", "animal", "coral", "malformed", "dark_edge_object"], False,
)  # fmt: skip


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
        if key.endswith(".json"):
            Path(target).write_text("{}")
        else:
            Image.new("RGB", (8, 8), "navy").save(target, "PNG")


def _run(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch, judge: Any, go: bool = True
) -> tuple[dict[str, Any], Cloud]:
    cloud = Cloud()
    monkeypatch.setattr(nebius_run, "_nebius", cloud)
    monkeypatch.setattr(nebius_run, "_bucket", lambda settings: cloud)
    monkeypatch.setattr(stills, "judge_still", judge)
    settings = NebiusSettings("p", "bucket-id", "b", "https://example.invalid", tmp_path, "subnet")
    profile = load_profile("tokenfactory-vision")
    model = Model(profile, lambda: build_model(profile))
    out = stills.run(RECORDS, tmp_path / "runs", "s", tmp_path, settings, model, limits,
                     per=2, redraws=1, go=go, watch_s=0.0)  # fmt: skip
    return out, cloud


def test_nothing_starts_without_go(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, cloud = _run(tmp_path, limits, monkeypatch, None, go=False)
    assert out["planned"] == 4 and not cloud.created


def test_a_rejected_recording_is_redrawn_with_new_seeds_and_the_other_is_not(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def judge(image: bytes, kind: str, brief: dict[str, str], writing: Any) -> Faults:
        bad = "Black" in brief["scene"]
        return Faults(seen="water", **{**CLEAN, "writing": bad})

    out, cloud = _run(tmp_path, limits, monkeypatch, judge)
    assert len(cloud.created) == 2
    assert any("workers/stills/batch.py" in a for a in cloud.created[0])
    assert out["accepted"] == {"deep-a": [], "reef": ["reef-0", "reef-1"]}
    assert out["without_a_still"] == ["deep-a"]
    again = json.loads((tmp_path / "runs/s/round-1/requests.json").read_text())
    first = json.loads((tmp_path / "runs/s/round-0/requests.json").read_text())
    assert [r["name"] for r in again] == ["deep-a-2", "deep-a-3"]
    assert not {r["seed"] for r in again} & {r["seed"] for r in first}
    page = (tmp_path / "runs/s/review.html").read_text()
    assert page.count("<figure ") == 6 and "A &lt;reef&gt;" in page
    _, second = _run(tmp_path, limits, monkeypatch, None)  # all kept: no job, no judge call
    assert not second.created


def test_a_picture_that_cannot_be_judged_is_rejected(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def judge(*_: Any) -> Faults:
        raise AgentStoppedError("no answer")

    monkeypatch.setattr(stills, "ASK_AGAIN_S", (0.0,))
    out, cloud = _run(tmp_path, limits, monkeypatch, judge)
    assert out["passed"] == 0 and len(out["not_judged"]) == 4
    assert len(cloud.created) == 1  # and no new pictures are paid for


def test_agreement_names_what_the_judge_got_wrong() -> None:
    verdicts = {n: {"judged": True, "passed": p} for n, p in
                {"a": True, "b": True, "c": False, "d": False}.items()}  # fmt: skip
    found = stills.agreement({"a": "PASS", "b": "FAIL", "c": "PASS", "d": "FAIL"}, verdicts)
    assert found["agreement"] == 0.5 and found["human_pass_rate"] == 0.5
    assert found["judge_let_through"] == ["b"] and found["judge_wrongly_rejected"] == ["c"]


def test_a_hosted_model_needs_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="NEBIUS_API_KEY"):
        build_model(load_profile("tokenfactory-vision"))


def test_the_agent_decides_on_coral_and_a_scene_that_disagrees_is_replaced(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(rec: dict[str, Any], used: list[str], writing: Any) -> Biome:
        coral = rec["id"] == "bank"
        scene = "Coral heads on a pale bank" if coral else "Another scene of plain mud"
        return Biome(coral=coral, coral_why="known", biome=scene, why="", uncertain="")

    monkeypatch.setattr(stills, "write_biome", write)
    profile = load_profile("tokenfactory-vision")
    model = Model(profile, lambda: build_model(profile))
    plain = "Flat bare soft grey mud with a few small stones"
    records = [{"id": i, "place": i, "depth_m": 20.0, "biome": plain} for i in ("bank", "mud")]
    bank, mud = stills.write_scenes(records, tmp_path, "s", model, limits)
    assert bank["biome"] == "Coral heads on a pale bank" and mud["biome"] == plain
    assert "coral" not in stills.negative_for(bank) and "coral" in stills.negative_for(mud)


def test_one_unanswered_recording_does_not_stop_redraws_for_the_others(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def judge(image: bytes, kind: str, brief: dict[str, str], writing: Any) -> Faults:
        if "Black" in brief["scene"]:
            raise AgentStoppedError("overloaded")
        return Faults(seen="water", **{**CLEAN, "animal": True})

    monkeypatch.setattr(stills, "ASK_AGAIN_S", (0.0,))
    _, cloud = _run(tmp_path, limits, monkeypatch, judge)
    again = json.loads((tmp_path / "runs/s/round-1/requests.json").read_text())
    assert len(cloud.created) == 2 and [r["name"] for r in again] == ["reef-2", "reef-3"]


def test_a_comparison_draws_every_look_once_and_does_not_reveal_which() -> None:
    records = [{**RECORDS[0], "id": f"site-{n}"} for n in range(8)]
    rows = stills.plan_comparison(records)
    looks = set(load("stills")["looks"])
    first = {r["look"] for r in rows if r["name"].endswith("-0")}
    for rec in records:
        assert {r["look"] for r in rows if r["name"].rsplit("-", 1)[0] == rec["id"]} == looks
    assert len(rows) == 8 * len(looks) and len(first) > 1


def test_daylight_and_the_surface_stop_at_fifty_metres_and_in_murky_water() -> None:
    def surface(**rec: Any) -> bool:
        rec = {"id": "a", "biome": "mud", **rec}
        banned = "light from above" in stills.negative_for(rec)
        assert banned == ("must not" in stills.brief_for(rec)["surface"])
        return not banned

    assert surface(depth_m=5.0) and surface(depth_m=50.0)
    assert not surface(depth_m=54.9) and not surface(depth_m=47.3, dim=True)


def test_no_look_or_light_names_what_must_stay_out() -> None:
    for depth in (5.0, 40.0, 100.0, 800.0):
        for look in load("stills")["looks"]:
            rec = {"id": "a", "biome": "plain grey mud", "depth_m": depth}
            prompt = stills.request_for(rec, look, 0)["prompt"].lower()
            for word in ("lamp", "vehicle", "rov", "video", "frame", "river", "surface", "{"):
                assert word not in prompt
