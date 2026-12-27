"""A small production, as files on disk, and what the report makes of it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voxmaris import production_report


def _run(tmp_path: Path) -> Path:
    def row(name: str, teaser: str, **more: object) -> dict[str, object]:
        return {"rec": {"id": name, "place": f"<{name}>"}, "active": True, "teaser": teaser,
                "tries": {"still": 1}, "rejected": [], **more}  # fmt: skip

    lost = {"name": "still-0", "stage": "still", "job_id": "j0", "state": "lost"}
    done = {"name": "still-1", "stage": "still", "job_id": "j1", "state": "done"}
    state = {
        "recordings": {"a": row("a", "s3://b/a.mp4"),
                       "b": row("b", "", active=False, retired="too short"),
                       "c": row("c", "failed"), "spare": row("spare", "", active=False)},
        "jobs": [lost, done],
        "log": [{"at": 0.0, "did": "opened", "detail": {}},
                {"at": 3570.0, "did": "collected", "detail": {}},
                {"at": 3600.0, "did": "assembled", "detail": {"a": "published"}}],
    }  # fmt: skip
    folder = tmp_path / "p"
    (folder / "still-1").mkdir(parents=True)
    (folder / "production.json").write_text(json.dumps(state))
    made = {"a-0": {"generate_s": 30.0}, "a-1": {"generate_s": 30.0}, "b-0": {"generate_s": 60.0}}
    report = {"stills": made, "gpu": "H100", "total_s": 180.0}
    (folder / "still-1/report.json").write_text(json.dumps(report))
    states = [{"at": 0.0, "state": "QUEUED"}, {"at": 100.0, "state": "RUNNING"},
              {"at": 400.0, "state": "COMPLETED"}]  # fmt: skip
    (folder / "still-1/states.jsonl").write_text("\n".join(map(json.dumps, states)))
    spans = [("j", None, "step", "judge a-0", 10.0, 0.0), ("k", "j", "llm", "m", 10.0, 0.02),
             ("l", None, "llm", "m", 1.0, 0.03)]  # fmt: skip
    events = []
    for key, parent, kind, name, seconds, usd in spans:
        same = {"event_id": key, "parent_id": parent, "kind": kind, "name": name,
                "session_id": "s"}  # fmt: skip
        events += [{**same, "phase": "start", "ts": 500.0},
                   {**same, "phase": "end", "ts": 500.0 + seconds, "cost_usd": usd}]  # fmt: skip
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    return folder


def test_every_dollar_is_someones_and_the_trace_says_why(tmp_path: Path) -> None:
    found = production_report.write(_run(tmp_path), {"j0": 0.30, "j1": 0.40})
    metrics = found["metrics"]
    assert metrics["published"] == 1 and metrics["asked"] == 2
    assert metrics["usd"] == pytest.approx(0.75) == pytest.approx(metrics["usd_per_teaser"])
    assert sum(t["usd"] for t in found["teasers"]) == pytest.approx(metrics["usd"])
    a = next(t for t in found["teasers"] if t["id"] == "a")
    assert [(s["kind"], s["seconds"]) for s in a["steps"]] == [
        ("gpu", 60.0), ("judge", 10.0), ("assemble", 30.0)
    ]  # fmt: skip
    assert a["steps"][0]["usd"] == pytest.approx(0.20)  # half of the job's work was about it
    assert found["slo_met"]["published_share"] is False
    page = (tmp_path / "p/report/dashboard.html").read_text()
    assert "&lt;a&gt;" in page and "<a>" not in page and "@@" not in page
