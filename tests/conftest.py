from __future__ import annotations

from pathlib import Path

import pytest

from hydrophone_listener.limits import Limits
from hydrophone_listener.store import RunStore


@pytest.fixture
def limits() -> Limits:
    return Limits.load().model_copy(update={"backoff_base_s": 0.0, "backoff_cap_s": 0.0})


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs", "rec-1")
