from __future__ import annotations

import pytest

from hydrophone_listener.limits import Limits


@pytest.fixture
def limits() -> Limits:
    return Limits.load().model_copy(update={"backoff_base_s": 0.0, "backoff_cap_s": 0.0})
