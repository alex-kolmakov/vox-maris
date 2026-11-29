from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit import doubles
from tests.unit.doubles import Echo, In, Paid, Scripted
from voxmaris.budget import Budget
from voxmaris.contracts import Resource
from voxmaris.errors import (
    AttemptsExhaustedError,
    BudgetRefusedError,
    PermanentError,
    TransientError,
)
from voxmaris.limits import Limits
from voxmaris.runner import ToolRunner
from voxmaris.store import RunStore
from voxmaris.trace import Tracer

GPU = Resource.GPU_USD


def test_second_identical_call_does_not_run(runner: ToolRunner) -> None:
    tool = Echo()
    assert runner.call(tool, In(value=5)).value == 5
    assert runner.call(tool, {"value": 5}).value == 5
    assert tool.runs == 1
    assert (runner.executed_calls, runner.cached_calls) == (1, 1)


def test_attempt_cap(runner: ToolRunner, limits: Limits, store: RunStore) -> None:
    tool = Scripted(*[TransientError("x") for _ in range(10)])
    with pytest.raises(AttemptsExhaustedError):
        runner.call(tool, In())
    assert tool.runs == limits.tool_max_attempts
    assert store.ledger_all() == []


def test_run_retry_budget_is_shared(store: RunStore, tracer: Tracer, limits: Limits) -> None:
    budget = Budget({Resource.RETRIES: 1})
    runner = ToolRunner(store, tracer, budget, limits, sleep=lambda _s: None)
    runner.call(Scripted(TransientError("x")), In(value=1))
    with pytest.raises(BudgetRefusedError):
        runner.call(Scripted(TransientError("x")), In(value=2))


def test_permanent_is_dead_lettered_and_not_rerun(runner: ToolRunner, store: RunStore) -> None:
    tool = Scripted(PermanentError("corrupt"))
    for _ in range(2):
        with pytest.raises(PermanentError, match="corrupt"):
            runner.call(tool, In())
    assert tool.runs == 1
    assert [e.status for e in store.ledger_all()] == ["failed"]


def test_refused_before_spending(runner: ToolRunner, store: RunStore) -> None:
    tool = Paid(estimate=99.0)
    with pytest.raises(BudgetRefusedError):
        runner.call(tool, In())
    assert tool.runs == 0
    assert store.ledger_all() == []


def test_segfault_is_contained_and_permanent(runner: ToolRunner, store: RunStore) -> None:
    with pytest.raises(PermanentError, match="crashed"):
        runner.call(doubles.ChildSegfaults(), In())
    assert [e.status for e in store.ledger_all()] == ["failed"]


def test_tmp_path_is_only_inside_the_run(tmp_path: Path, store: RunStore) -> None:
    assert store.root.is_relative_to(tmp_path)
