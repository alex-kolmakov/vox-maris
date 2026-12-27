"""The spending ceilings. Nebius is a stand-in."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from voxmaris.errors import BudgetRefusedError
from voxmaris.spend import HOSTED, SPOT_H100, Spend

NOW = datetime.now(UTC)


def _at(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _call(args: list[str]) -> dict[str, Any]:
    if args[:3] == ["ai", "job", "list"]:
        return {"items": [
            {"metadata": {"id": "a", "name": "done", "created_at": _at(10)},
             "status": {"state": "COMPLETED", "finished_at": _at(8)}},
            {"metadata": {"id": "b", "name": "now", "created_at": _at(1)},
             "status": {"state": "RUNNING"}},
        ]}  # fmt: skip
    if "list-series" in args:
        points = [{"timestamp": _at(h), "value": "1.0"} for h in range(24, -1, -1)]
        return {"items": [{"points": points}]}
    return {"items": [{"sku_id": SPOT_H100, "price": {"value": "1.0"}}]}


def _spend(tmp_path: Path, **limits: float) -> Spend:
    (tmp_path / "spend-limits.json").write_text(
        json.dumps({"gpu": 15, "token_factory": 15, "total": 15, **limits})
    )
    run = tmp_path / "runs" / "stills-1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "budget.jsonl").write_text(
        json.dumps({"op": "commit", "resource": "llm_usd", "amount": 0.5}) + "\n"
    )
    return Spend(tmp_path, "p", _call)


def test_finished_and_running_jobs_and_model_calls_are_counted(tmp_path: Path) -> None:
    found = _spend(tmp_path).check(60)
    assert found["gpu"] == pytest.approx(3.0, abs=0.02) and found["token_factory"] == 0.5
    assert found["left"] == pytest.approx(10.5, abs=0.02)
    assert set(json.loads((tmp_path / "spend.json").read_text())) == {"a"}  # b is not over yet


def test_a_hosted_run_is_counted_whatever_it_is_called(tmp_path: Path) -> None:
    spend = _spend(tmp_path)
    row = json.dumps({"op": "commit", "resource": "llm_usd", "amount": 0.25}) + "\n"
    for name in ("my-run", "on-this-computer"):
        (tmp_path / "runs" / name).mkdir()
        (tmp_path / "runs" / name / "budget.jsonl").write_text(row)
    (tmp_path / "runs" / "my-run" / HOSTED).write_text("a model")
    assert spend.models() == 0.75


def test_a_job_that_could_cross_a_ceiling_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BudgetRefusedError, match="gpu"):
        _spend(tmp_path, gpu=3.5).check(60)
    with pytest.raises(BudgetRefusedError, match="total"):
        _spend(tmp_path, total=4).check(60)


def test_without_ceilings_nothing_may_start(tmp_path: Path) -> None:
    with pytest.raises(BudgetRefusedError, match="ceilings"):
        Spend(tmp_path, "p", _call).check(1)
