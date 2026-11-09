from __future__ import annotations

from pathlib import Path

import pytest

from voxmaris.budget import Budget
from voxmaris.contracts import Resource
from voxmaris.limits import Limits
from voxmaris.runner import ToolRunner
from voxmaris.store import RunStore
from voxmaris.trace import Tracer


@pytest.fixture
def limits() -> Limits:
    return Limits.load().model_copy(update={"backoff_base_s": 0.0, "backoff_cap_s": 0.0})


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs", "rec-1")


@pytest.fixture
def tracer(store: RunStore) -> Tracer:
    return Tracer(store.events_path, run_id="rec-1", record_id="rec-1", session_id="s1")


@pytest.fixture
def budget(store: RunStore, limits: Limits) -> Budget:
    return Budget(
        {
            Resource.LLM_USD: 0.5,
            Resource.GPU_USD: limits.gpu_usd,
            Resource.RETRIES: limits.run_retries,
        },
        replay=store.budget_entries(),
        sink=store.budget_append,
    )


@pytest.fixture
def runner(store: RunStore, tracer: Tracer, budget: Budget, limits: Limits) -> ToolRunner:
    return ToolRunner(store, tracer, budget, limits, sleep=lambda _s: None)
