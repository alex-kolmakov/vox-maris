"""The real proof: SIGKILL a running process and resume it from a new one."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from hydrophone_listener.contracts import SpanKind
from hydrophone_listener.limits import Limits
from hydrophone_listener.store import RunStore
from hydrophone_listener.trace import check_trace, read_events
from tests.audio import noise, write

KILL_AFTER = 4


@pytest.mark.slow
def test_sigkill_then_resume(tmp_path: Path) -> None:
    rate = 8000
    source = write(tmp_path / "a.wav", noise(40, rate), rate)
    limits = Limits.load().model_copy(update={"chunk_s": 2.0})
    limits_path = tmp_path / "limits.yaml"
    limits_path.write_text(yaml.safe_dump(limits.model_dump()))
    runs = tmp_path / "runs"
    command = [
        sys.executable, "-m", "hydrophone_listener", "run", str(source),
        "--id", "killme", "--runs-dir", str(runs), "--limits", str(limits_path),
    ]  # fmt: skip

    process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.DEVNULL)
    ledger = runs / "killme" / "ledger"
    deadline = time.monotonic() + 120
    while len(list(ledger.glob("*.json"))) < KILL_AFTER:
        assert process.poll() is None, "run ended before it could be killed"
        assert time.monotonic() < deadline, "run made no progress"
        time.sleep(0.02)
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()

    store = RunStore(runs, "killme")
    finished = {entry.key for entry in store.ledger_all()}
    assert len(finished) >= KILL_AFTER
    assert not store.summary_path.exists()

    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)

    assert check_trace(store.events_path) == []
    events = read_events(store.events_path)
    sessions = list(dict.fromkeys(event.session_id for event in events))
    assert len(sessions) == 2
    rerun = {
        event.idempotency_key
        for event in events
        if event.session_id == sessions[1] and event.kind is SpanKind.ATTEMPT
    }
    assert not rerun & finished
    assert len(store.ledger_all()) == 2 + 20
