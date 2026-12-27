"""Wrap a model so every request is counted, priced, traced and stopped when it should be."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any

from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelOverloadedError,
    ModelRateLimitError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from voxmaris.agent.profiles import ModelProfile
from voxmaris.budget import Budget
from voxmaris.contracts import Resource, SpanKind
from voxmaris.errors import AgentStoppedError
from voxmaris.limits import Limits
from voxmaris.trace import Span, Tracer

_TRANSIENT = (
    ModelConnectionError,
    ModelTimeoutError,
    ModelOverloadedError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)
_CHARS_PER_TOKEN = 3


def _signature(response: ModelResponse) -> str:
    """Identify what the model decided, so a repeat can be recognised."""
    parts: list[Any] = []
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            parts.append([part.tool_name, part.args])
        else:
            parts.append(getattr(part, "content", None))
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class GuardedModel(WrapperModel):
    """Hard stops: turn cap, spend cap, and the same answer twice in a row."""

    def __init__(
        self,
        wrapped: Model,
        profile: ModelProfile,
        budget: Budget,
        tracer: Tracer,
        limits: Limits,
        *,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        super().__init__(wrapped)
        self._pinned = profile
        self._budget = budget
        self._tracer = tracer
        self._limits = limits
        self._sleep = sleep
        self._previous: str | None = None
        self.turns = 0

    def _estimate(self, messages: list[ModelMessage]) -> float:
        tokens = sum(len(str(message)) for message in messages) / _CHARS_PER_TOKEN
        return (
            tokens * self._pinned.usd_per_1k_input
            + self._pinned.max_tokens * self._pinned.usd_per_1k_output
        ) / 1000

    def _charge(self, response: ModelResponse) -> float:
        usage = response.usage
        return (
            usage.input_tokens * self._pinned.usd_per_1k_input
            + usage.output_tokens * self._pinned.usd_per_1k_output
        ) / 1000

    async def _attempt(
        self,
        messages: list[ModelMessage],
        settings: ModelSettings | None,
        parameters: ModelRequestParameters,
        span: Span,
    ) -> ModelResponse:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await super().request(messages, settings, parameters)
            except _TRANSIENT as exc:
                silent = isinstance(exc, ModelTimeoutError)
                most = self._limits.timeout_attempts if silent else self._limits.tool_max_attempts
                if attempt >= most:
                    raise AgentStoppedError(f"model unreachable: {type(exc).__name__}") from exc
                self._budget.commit(self._budget.reserve(Resource.RETRIES, 1, "llm"))
                span.set(attempt=attempt)
                await self._sleep(
                    min(
                        self._limits.backoff_base_s * 2 ** (attempt - 1), self._limits.backoff_cap_s
                    )
                )
            except ModelContextWindowExceededError as exc:
                raise AgentStoppedError("prompt exceeds the model's context") from exc
            except ModelAPIError as exc:
                raise AgentStoppedError(f"model error: {type(exc).__name__}") from exc

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Reserve the cost, call the model; stop at the turn cap, a cut-off answer or a repeat."""
        self.turns += 1
        if self.turns > self._limits.agent_turns:
            raise AgentStoppedError(f"turn limit of {self._limits.agent_turns} reached")
        hold = self._budget.reserve(Resource.LLM_USD, self._estimate(messages), "llm")
        with self._tracer.span(SpanKind.LLM, self._pinned.model) as span:
            try:
                response = await self._attempt(
                    messages, model_settings, model_request_parameters, span
                )
            except BaseException:
                self._budget.release(hold)
                raise
            cost = self._charge(response)
            self._budget.commit(hold, cost)
            span.set(
                cost_usd=cost,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
        if response.finish_reason == "length" and not any(
            isinstance(part, ToolCallPart) for part in response.parts
        ):
            raise AgentStoppedError("the model ran out of tokens before deciding")
        signature = _signature(response)
        if signature == self._previous:
            raise AgentStoppedError("the model repeated itself, so it was stopped")
        self._previous = signature
        return response
