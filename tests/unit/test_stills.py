"""First-frame pictures: what is asked for and what is rejected. The judge is a stand-in."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from voxmaris import pixels, stills
from voxmaris.agent.background_prompt import Biome, biome_issues
from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.agent.still_judge import Faults
from voxmaris.errors import AgentStoppedError
from voxmaris.limits import Limits
from voxmaris.teaser_run import Model

CLEAN = dict.fromkeys(
    ["wrong_habitat", "wrong_light", "above_water", "wrong_view", "writing", "equipment_or_people",
     "not_a_photo", "animal", "coral", "malformed", "dark_edge_object"], False,
)  # fmt: skip


REC = {"id": "reef", "place": "A reef", "depth_m": 12.0, "biome": "Clear water over sand"}


def _judged(tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch, judge: Any) -> Any:
    profile = load_profile("tokenfactory-vision")
    _, writing = stills.open_run(
        tmp_path, "s", Model(profile, lambda: build_model(profile)), limits
    )
    picture = tmp_path / "reef-0.png"
    Image.effect_noise((64, 64), 60).convert("RGB").save(picture)
    monkeypatch.setattr(stills, "judge_still", judge)
    monkeypatch.setattr(stills, "ASK_AGAIN_S", (0.0,))
    monkeypatch.setattr(pixels, "still_faults", lambda *_: [])
    return stills.judge_all({"reef-0": picture}, [REC], tmp_path / "verdicts.json", writing)


def test_any_fault_rejects_and_an_answer_is_never_asked_for_twice(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    def judge(*_: Any) -> Faults:
        return Faults(seen="water", **{**CLEAN, "writing": True})

    found = _judged(tmp_path, limits, monkeypatch, judge)["reef-0"]
    assert found["judged"] and not found["passed"] and found["faults"] == ["writing"]
    assert _judged(tmp_path, limits, monkeypatch, None)["reef-0"] == found


def test_a_picture_the_judge_is_silent_about_never_passes(
    tmp_path: Path, limits: Limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def judge(*_: Any) -> Faults:
        asked.append(1)
        raise AgentStoppedError("no answer")

    found = _judged(tmp_path, limits, monkeypatch, judge)["reef-0"]
    assert not found["judged"] and not found["passed"] and len(asked) == 2


def test_every_try_has_new_seeds() -> None:
    rows = [r for n in range(3) for r in stills.plan([REC], 2, n)]
    assert [r["name"] for r in rows] == [f"reef-{n}" for n in range(6)]
    assert len({r["seed"] for r in rows}) == 6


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


def test_daylight_and_the_surface_stop_at_fifty_metres_and_in_murky_water() -> None:
    def surface(**rec: Any) -> bool:
        rec = {"id": "a", "biome": "mud", **rec}
        banned = "light from above" in stills.negative_for(rec)
        assert banned == ("must not" in stills.brief_for(rec)["surface"])
        return not banned

    assert surface(depth_m=5.0) and surface(depth_m=50.0)
    assert not surface(depth_m=54.9) and not surface(depth_m=47.3, dim=True)


def test_no_prompt_or_light_names_what_must_stay_out() -> None:
    for depth in (5.0, 40.0, 100.0, 800.0):
        rec = {"id": "a", "biome": "plain grey mud", "depth_m": depth}
        prompt = stills.request_for(rec, 0)["prompt"].lower()
        for word in ("lamp", "vehicle", "rov", "video", "frame", "river", "surface", "{"):
            assert word not in prompt


def test_a_biome_with_an_instrument_or_too_like_another_is_sent_back() -> None:
    used = ["pale marine snow drifting over dark cold-water coral mounds on a steep slope"]
    assert biome_issues("a hydrophone on a tripod over rippled sand in green water", [])
    assert biome_issues("marine snow drifting over dark cold-water coral mounds on a slope", used)
    assert biome_issues("parrotfish and a brittle star over coral heads in clear blue water", [])
    named = "coral heads and sponges on pale rubble in clear blue tropical water"
    assert biome_issues(named, []) and not biome_issues(named, [], coral=True)
    assert biome_issues("a swaying kelp canopy in green water with sunlight flickering", used)
    assert not biome_issues("algae-covered boulders in hazy green water with soft daylight", used)
