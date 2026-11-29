from __future__ import annotations

import pytest

from voxmaris.budget import Budget
from voxmaris.contracts import BudgetEntry, Resource
from voxmaris.errors import BudgetRefusedError, RunStopError

GPU = Resource.GPU_USD


def make(cap: float = 1.0) -> tuple[Budget, list[BudgetEntry]]:
    journal: list[BudgetEntry] = []
    return Budget({GPU: cap}, sink=journal.append), journal


def test_held_money_counts_against_the_cap() -> None:
    budget, _ = make()
    budget.reserve(GPU, 0.8)
    with pytest.raises(BudgetRefusedError):
        budget.reserve(GPU, 0.3)


def test_refusal_stops_the_run_and_names_the_spend() -> None:
    budget, _ = make()
    with pytest.raises(RunStopError, match=r"cap 1"):
        budget.reserve(GPU, 2.0, "label")


def test_double_settle_is_an_error() -> None:
    budget, _ = make()
    rid = budget.reserve(GPU, 0.1)
    budget.commit(rid)
    with pytest.raises(ValueError, match="unknown"):
        budget.release(rid)


def test_overrun_is_recorded_and_blocks_later_spend() -> None:
    budget, _ = make()
    budget.commit(budget.reserve(GPU, 0.5), 1.5)
    assert budget.spent(GPU) == 1.5
    with pytest.raises(BudgetRefusedError):
        budget.reserve(GPU, 0.01)


def test_replay_restores_spend() -> None:
    budget, journal = make()
    budget.commit(budget.reserve(GPU, 0.5), 0.2)
    budget.release(budget.reserve(GPU, 0.5))
    assert Budget({GPU: 1.0}, replay=journal).spent(GPU) == pytest.approx(0.2)


def test_orphaned_reservation_counts_as_spent_once() -> None:
    budget, journal = make()
    budget.reserve(GPU, 0.6)
    second: list[BudgetEntry] = []
    resumed = Budget({GPU: 1.0}, replay=journal, sink=second.append)
    assert resumed.spent(GPU) == pytest.approx(0.6)
    assert [row.op for row in second] == ["orphan"]
    third = Budget({GPU: 1.0}, replay=[*journal, *second])
    assert third.spent(GPU) == pytest.approx(0.6)
