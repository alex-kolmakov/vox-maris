from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from voxmaris.contracts import FailureClass, Record, Resource
from voxmaris.errors import (
    AttemptsExhaustedError,
    BudgetRefusedError,
    FixableError,
    PermanentError,
    RunStopError,
    TransientError,
    UnexpectedToolError,
)
from voxmaris.limits import Limits


def test_default_limits_load() -> None:
    assert Limits.load().version == 1


def test_limits_reject_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "l.yaml"
    path.write_text("version: 1\nsurprise: 1\n")
    with pytest.raises(ValueError, match="surprise"):
        Limits.load(path)


def test_resource_names_are_stable() -> None:
    assert {r.value for r in Resource} == {"llm_usd", "gpu_usd", "retries"}


@pytest.mark.parametrize("bad", ["../x", "", ".hidden", "a/b"])
def test_record_rejects_unsafe_ids(bad: str) -> None:
    with pytest.raises(ValidationError):
        Record(id=bad, source_path="/a.wav")


def test_failure_classes() -> None:
    assert TransientError("x").failure_class is FailureClass.TRANSIENT
    assert FixableError("x").failure_class is FailureClass.FIXABLE
    assert PermanentError("x").failure_class is FailureClass.PERMANENT


def test_only_item_failures_are_ledgered() -> None:
    assert PermanentError.record_in_ledger
    assert not UnexpectedToolError.record_in_ledger
    assert not AttemptsExhaustedError.record_in_ledger
    assert not RunStopError.record_in_ledger
    assert not BudgetRefusedError.record_in_ledger


def test_error_carries_cost() -> None:
    error = TransientError("x", cost_usd=0.1, cost_unknown=True)
    assert (error.cost_usd, error.cost_unknown) == (0.1, True)
