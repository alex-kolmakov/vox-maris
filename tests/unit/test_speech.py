"""Narration made in one job, given back to each recording."""

from __future__ import annotations

import json
from pathlib import Path

from voxmaris import speech

SCRIPTS = {"reef": {"h_hook": "Listen.", "e_cta": "Tell us."}, "mud": {"h_hook": "Hush."}}


def test_every_recording_gets_its_own_lines_and_a_bad_one_is_named(tmp_path: Path) -> None:
    names = [r["name"] for r in speech.plan(SCRIPTS, 2)]
    lines = {n: {"seconds": 1.0, "recall": 1.0, "regenerated": 0, "heard": ""} for n in names}
    lines["mud.h_hook"]["recall"] = 0.2
    (tmp_path / "report.json").write_text(json.dumps({"lines": lines}))
    for name in names:
        (tmp_path / f"{name}.wav").write_text(name)
    assert speech.unpack(SCRIPTS, tmp_path) == ["mud.h_hook"]
    assert set(json.loads((tmp_path / "reef/report.json").read_text())) == {"h_hook", "e_cta"}
    assert (tmp_path / "reef/e_cta.wav").read_text() == "reef.e_cta"
