"""Execute tools with idempotency, retries, timeouts, budget and tracing.

Every model-visible or workflow action passes through ToolRunner.call, so no caller can skip
a limit.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import random
import signal
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from voxmaris.budget import Budget
from voxmaris.contracts import LedgerEntry, Resource, SpanKind
from voxmaris.errors import (
    AttemptsExhaustedError,
    DeadlineExceededError,
    FixableError,
    PermanentError,
    ToolError,
    TransientError,
    UnexpectedToolError,
)
from voxmaris.limits import Limits
from voxmaris.store import RunStore
from voxmaris.trace import Span, Tracer


class Isolation(StrEnum):
    PROCESS = "process"  # Timeout enforced; survives crashes. The default.
    INLINE = "inline"  # In the caller's process, with no timeout. Only for trivial pure tools.


@dataclass(frozen=True)
class ToolContext:
    limits: Limits
    artifacts_dir: Path


@dataclass(frozen=True)
class ToolResult[O: BaseModel]:
    output: O
    cost_usd: float = 0.0
    gpu_seconds: float = 0.0


class Tool[I: BaseModel, O: BaseModel](ABC):
    name: str
    version: str
    input_model: type[I]
    output_model: type[O]
    timeout_s: float = 60.0
    isolation: Isolation = Isolation.PROCESS
    cost_resource: Resource | None = None

    def estimate_usd(self, inp: I) -> float:
        """Worst-case cost of one attempt, reserved before it starts."""
        return 0.0

    @abstractmethod
    def run(self, inp: I, ctx: ToolContext) -> ToolResult[O]: ...


def idempotency_key(tool_name: str, tool_version: str, inp: BaseModel) -> str:
    """The ledger key: the same tool, version and input always map to the same key."""
    canonical = json.dumps(
        {"tool": tool_name, "version": tool_version, "input": inp.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:40]


def _child_main(  # pragma: no cover  (runs in the spawned process)
    tool: Tool[Any, Any], inp: BaseModel, ctx: ToolContext, conn: Connection
) -> None:
    try:
        result = tool.run(inp, ctx)
        conn.send(
            (
                "ok",
                result.output.model_dump(mode="json", warnings=False),
                result.cost_usd,
                result.gpu_seconds,
            )
        )
    except ToolError as exc:
        conn.send(("error", type(exc).__name__, str(exc), exc.cost_usd))
    except Exception as exc:  # noqa: BLE001  (anything else is reported as a bug)
        conn.send(("unexpected", type(exc).__name__, str(exc)))
    finally:
        conn.close()


_CHILD_ERRORS: dict[str, type[ToolError]] = {
    cls.__name__: cls for cls in (TransientError, FixableError, PermanentError)
}


def _crash_error(tool_name: str, exit_code: int | None) -> ToolError:
    if exit_code == -signal.SIGKILL:
        return TransientError(
            f"{tool_name} was killed (out of memory or preempted)", cost_unknown=True
        )
    return PermanentError(f"{tool_name} crashed with exit code {exit_code}", cost_unknown=True)


def _run_in_process(tool: Tool[Any, Any], inp: BaseModel, ctx: ToolContext) -> tuple[Any, ...]:
    spawn = mp.get_context("spawn")
    receiver, sender = spawn.Pipe(duplex=False)
    process = spawn.Process(target=_child_main, args=(tool, inp, ctx, sender), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(tool.timeout_s):
            process.kill()
            raise TransientError(
                f"{tool.name} timed out after {tool.timeout_s:g}s", cost_unknown=True
            )
        try:
            message: tuple[Any, ...] = receiver.recv()
        except EOFError:
            process.join(5)
            raise _crash_error(tool.name, process.exitcode) from None
        return message
    finally:
        process.join(2)
        if process.is_alive():
            process.kill()
            process.join()
        receiver.close()


def _run_inline(tool: Tool[Any, Any], inp: BaseModel, ctx: ToolContext) -> tuple[Any, ...]:
    result = tool.run(inp, ctx)
    return (
        "ok",
        result.output.model_dump(mode="json", warnings=False),
        result.cost_usd,
        result.gpu_seconds,
    )


class ToolRunner:
    def __init__(
        self,
        store: RunStore,
        tracer: Tracer,
        budget: Budget,
        limits: Limits,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._store = store
        self._tracer = tracer
        self._budget = budget
        self._limits = limits
        self._sleep = sleep
        self._monotonic = monotonic
        self._rng = rng or random.Random()  # noqa: S311  (jitter, not security)
        self._deadline = monotonic() + limits.run_wall_s
        self._ctx = ToolContext(limits=limits, artifacts_dir=store.artifacts_dir)
        self.executed_calls = 0
        self.cached_calls = 0

    def call[I: BaseModel, O: BaseModel](
        self, tool: Tool[I, O], raw_input: I | dict[str, Any]
    ) -> O:
        """Run a tool once, or return the recorded result of an earlier identical call."""
        with self._tracer.span(SpanKind.TOOL, tool.name, tool_version=tool.version) as span:
            inp = self._validate_input(tool, raw_input)
            key = idempotency_key(tool.name, tool.version, inp)
            span.set(idempotency_key=key)
            recorded = self._store.ledger_get(key)
            if recorded is not None:
                span.set(cached=True)
                self.cached_calls += 1
                if recorded.status == "failed":
                    raise PermanentError(recorded.error or "failed earlier")
                return tool.output_model.model_validate(recorded.output)
            span.set(cached=False)
            self.executed_calls += 1
            try:
                result = self._attempts(tool, inp, key)
            except PermanentError as exc:
                if exc.record_in_ledger:
                    self._store.ledger_put(
                        LedgerEntry(
                            key=key,
                            tool=tool.name,
                            tool_version=tool.version,
                            status="failed",
                            error=str(exc),
                        )
                    )
                raise
            self._store.ledger_put(
                LedgerEntry(
                    key=key,
                    tool=tool.name,
                    tool_version=tool.version,
                    status="done",
                    output=result.output.model_dump(mode="json"),
                    cost_usd=result.cost_usd,
                )
            )
            return result.output

    @staticmethod
    def _validate_input[I: BaseModel, O: BaseModel](
        tool: Tool[I, O], raw_input: I | dict[str, Any]
    ) -> I:
        try:
            return tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            # Field paths and messages only: input values may be attacker-controlled text.
            details = exc.errors(include_input=False, include_url=False, include_context=False)
            raise FixableError(f"invalid arguments for {tool.name}: {details}") from None

    def _reserve(self, tool: Tool[Any, Any], inp: BaseModel, key: str) -> str | None:
        if tool.cost_resource is None:
            return None
        amount = tool.estimate_usd(inp)
        if amount <= 0:
            return None
        return self._budget.reserve(tool.cost_resource, amount, f"{tool.name}:{key}")

    def _settle_failure(self, reservation: str | None, exc: ToolError) -> float | None:
        if reservation is None:
            return exc.cost_usd
        if exc.cost_usd is not None:
            return self._budget.commit(reservation, exc.cost_usd)
        if exc.cost_unknown:
            return self._budget.commit(reservation)
        self._budget.release(reservation)
        return None

    def _execute[I: BaseModel, O: BaseModel](
        self, tool: Tool[I, O], inp: I, span: Span, reservation: str | None
    ) -> ToolResult[O]:
        try:
            runner = _run_in_process if tool.isolation is Isolation.PROCESS else _run_inline
            message = runner(tool, inp, self._ctx)
            if message[0] == "error":
                raise _CHILD_ERRORS.get(message[1], PermanentError)(message[2], cost_usd=message[3])
            if message[0] == "unexpected":
                raise UnexpectedToolError(f"{message[1]}: {message[2]}", cost_unknown=True)
            output = tool.output_model.model_validate(message[1])
        except ToolError as exc:
            span.set(cost_usd=self._settle_failure(reservation, exc))
            raise
        except ValidationError as exc:
            error = UnexpectedToolError(f"{tool.name} returned invalid output", cost_unknown=True)
            span.set(cost_usd=self._settle_failure(reservation, error))
            raise error from exc
        except Exception as exc:
            error = UnexpectedToolError(f"{type(exc).__name__}: {exc}", cost_unknown=True)
            span.set(cost_usd=self._settle_failure(reservation, error))
            raise error from exc
        cost = message[2]
        if reservation is not None:
            self._budget.commit(reservation, cost)
        span.set(cost_usd=cost, gpu_seconds=message[3])
        return ToolResult(output=output, cost_usd=cost, gpu_seconds=message[3])

    def _attempts[I: BaseModel, O: BaseModel](
        self, tool: Tool[I, O], inp: I, key: str
    ) -> ToolResult[O]:
        attempt = 0
        while True:
            attempt += 1
            if self._monotonic() >= self._deadline:
                raise DeadlineExceededError(f"run wall limit reached before {tool.name}")
            reservation = self._reserve(tool, inp, key)
            try:
                with self._tracer.span(
                    SpanKind.ATTEMPT, tool.name, attempt=attempt, idempotency_key=key
                ) as span:
                    return self._execute(tool, inp, span, reservation)
            except TransientError as exc:
                self._before_retry(tool, attempt, exc)

    def _before_retry(self, tool: Tool[Any, Any], attempt: int, exc: TransientError) -> None:
        if attempt >= self._limits.tool_max_attempts:
            raise AttemptsExhaustedError(f"{tool.name} failed {attempt} times: {exc}") from exc
        self._budget.commit(self._budget.reserve(Resource.RETRIES, 1, tool.name))
        ceiling = min(self._limits.backoff_base_s * 2 ** (attempt - 1), self._limits.backoff_cap_s)
        self._sleep(self._rng.uniform(ceiling / 2, ceiling))
