"""The failure taxonomy. How a failure is classified decides what the runner does with it."""

from __future__ import annotations

from typing import ClassVar

from voxmaris.contracts import FailureClass


class ToolError(Exception):
    failure_class: ClassVar[FailureClass]
    record_in_ledger: ClassVar[bool] = False

    def __init__(
        self, message: str, *, cost_usd: float | None = None, cost_unknown: bool = False
    ) -> None:
        super().__init__(message)
        self.cost_usd = cost_usd
        self.cost_unknown = cost_unknown


class TransientError(ToolError):
    """Worth retrying unchanged: network, timeout, preemption."""

    failure_class = FailureClass.TRANSIENT


class FixableError(ToolError):
    """The caller must change something: invalid arguments, failed check."""

    failure_class = FailureClass.FIXABLE


class PermanentError(ToolError):
    """This item can never succeed. Recorded in the ledger so a resume does not retry it."""

    failure_class = FailureClass.PERMANENT
    record_in_ledger = True


class UnexpectedToolError(PermanentError):
    """A bug rather than a property of the input, so a fixed build may run it again."""

    record_in_ledger = False


class AttemptsExhaustedError(PermanentError):
    """One item used up its retries. Costs that item only, and a resume may try it again."""

    record_in_ledger = False


class AgentStoppedError(PermanentError):
    """The agent could not reach a decision within its limits. The run falls back without it."""

    record_in_ledger = False


class RunStopError(PermanentError):
    """The whole run must stop. Never ledgered: the item itself did not fail."""

    record_in_ledger = False


class BudgetRefusedError(RunStopError):
    pass


class DeadlineExceededError(RunStopError):
    pass
