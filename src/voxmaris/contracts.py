"""Data shapes shared by every layer. This module imports nothing from the package."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SAFE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
SafeId = Annotated[str, StringConstraints(pattern=SAFE_ID_PATTERN)]


class Strict(BaseModel):
    """Base for persisted models: unknown fields are errors and values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FailureClass(StrEnum):
    TRANSIENT = "transient"
    FIXABLE = "fixable"
    PERMANENT = "permanent"


class SpanKind(StrEnum):
    RUN = "run"
    STEP = "step"
    TOOL = "tool"
    ATTEMPT = "attempt"
    LLM = "llm"


LEAF_KINDS = frozenset({SpanKind.ATTEMPT, SpanKind.LLM})


class Resource(StrEnum):
    LLM_USD = "llm_usd"
    GPU_USD = "gpu_usd"
    RETRIES = "retries"


class Record(Strict):
    """One unit of work: a recording to analyse."""

    id: SafeId
    source_path: str = Field(min_length=1, max_length=4096)


class SourceRef(Strict):
    """A fingerprinted source file. Downstream idempotency keys depend on the hash."""

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class Event(Strict):
    """One line of events.jsonl. A span writes a start line and, if it survives, an end line.

    Only leaf spans (attempt, llm) may carry cost, so summing a trace cannot double count.
    """

    schema_version: Literal[1] = 1
    run_id: str
    record_id: str
    session_id: str
    event_id: str
    parent_id: str | None = None
    kind: SpanKind
    name: str
    phase: Literal["start", "end"]
    ts: float
    status: Literal["ok", "error"] | None = None
    attempt: int | None = None
    idempotency_key: str | None = None
    tool_version: str | None = None
    error_class: str | None = None
    error: str | None = None
    cached: bool | None = None
    cost_usd: float | None = Field(default=None, ge=0)
    gpu_seconds: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class LedgerEntry(Strict):
    """Final outcome of a tool call. status 'failed' is the dead-letter list."""

    key: str
    tool: str
    tool_version: str
    status: Literal["done", "failed"]
    output: dict[str, Any] | None = None
    error: str | None = None
    cost_usd: float = Field(default=0.0, ge=0)


class BudgetEntry(Strict):
    """One row of the append-only budget journal."""

    op: Literal["reserve", "commit", "release", "orphan"]
    resource: Resource
    reservation_id: str
    amount: float = Field(ge=0)
    label: str = ""


class Verdict(StrEnum):
    ANALYSABLE = "analysable"
    DIFFICULT = "difficult"
    REJECTED = "rejected"


class Finding(Strict):
    code: str
    detail: str
    severity: Literal["info", "difficult", "reject"]


class RunStatus(StrEnum):
    COMPLETED = "completed"
    REJECTED = "rejected"
    NEEDS_TRIAGE = "needs_triage"
    FAILED = "failed"
    STOPPED = "stopped"


class RunSummary(Strict):
    record_id: str
    status: RunStatus
    reason: str = ""
    findings: tuple[Finding, ...] = ()
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_dead: int = 0
    executed_calls: int = 0
    cached_calls: int = 0
    llm_usd: float = 0.0
    gpu_usd: float = 0.0
    retries: int = 0
    sessions: int = 1
    session_wall_s: float = 0.0
    artifacts: tuple[str, ...] = ()
    triage_action: str = ""
    triage_reason: str = ""
    chunks_excluded: int = 0
    sounds_clear: int = 0
    sounds_percussive: int = 0
    sounds_truncated: int = 0
    funnel: dict[str, int] = Field(default_factory=dict)
    sections: int = 0
    video: str = ""
    video_seconds: float = 0.0
    video_error: str = ""
    script_source: str = ""
    script_open_issues: tuple[str, ...] = ()
    narration_lowest_recall: float | None = None
    claims: tuple[str, ...] = ()
    claims_dropped: tuple[str, ...] = ()
    video_warnings: tuple[str, ...] = ()
