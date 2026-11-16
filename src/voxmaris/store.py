"""The run folder: one directory per record, every write atomic or fsync-appended."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from pydantic import BaseModel

from voxmaris.contracts import (
    SAFE_ID_PATTERN,
    BudgetEntry,
    LedgerEntry,
    Record,
    RunSummary,
)


class StoreConflictError(Exception):
    """The run folder already belongs to a different record."""


def _check_name(name: str) -> str:
    if re.fullmatch(SAFE_ID_PATTERN, name) is None:
        raise ValueError(f"unsafe name in run folder: {name!r}")
    return name


def atomic_write(path: Path, data: bytes) -> None:
    """Write so readers see the old file or the whole new one, even across a crash."""
    tmp = path.with_name(f".tmp-{uuid.uuid4().hex}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def append_line(path: Path, line: str) -> None:
    """Append one line and fsync, so a crash loses at most a torn final line."""
    with path.open("ab") as handle:
        handle.write(line.encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def repair_torn_tail(path: Path) -> None:
    """Drop a partial last line left by a kill, so appends start on a clean line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        atomic_write(path, data[: data.rfind(b"\n") + 1])


class RunStore:
    def __init__(self, runs_root: Path, record_id: str) -> None:
        self.root = runs_root / _check_name(record_id)
        self.ledger_dir = self.root / "ledger"
        self.artifacts_dir = self.root / "artifacts"
        self.events_path = self.root / "events.jsonl"
        self.budget_path = self.root / "budget.jsonl"
        self.record_path = self.root / "record.json"
        self.summary_path = self.root / "summary.json"
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        repair_torn_tail(self.events_path)
        repair_torn_tail(self.budget_path)

    @staticmethod
    def _dump(model: BaseModel) -> bytes:
        return model.model_dump_json(indent=2).encode()

    def save_record(self, record: Record) -> None:
        """Bind this folder to one record. Resuming with a different one is an error."""
        if self.record_path.exists():
            existing = Record.model_validate_json(self.record_path.read_bytes())
            if existing != record:
                raise StoreConflictError(f"{self.root} holds a different record")
            return
        atomic_write(self.record_path, self._dump(record))

    def ledger_get(self, key: str) -> LedgerEntry | None:
        """The recorded result of a finished tool call, or None if it has not run."""
        path = self.ledger_dir / f"{_check_name(key)}.json"
        if not path.exists():
            return None
        return LedgerEntry.model_validate_json(path.read_bytes())

    def ledger_put(self, entry: LedgerEntry) -> None:
        """Record a finished tool call atomically."""
        atomic_write(self.ledger_dir / f"{_check_name(entry.key)}.json", self._dump(entry))

    def ledger_all(self) -> list[LedgerEntry]:
        return [
            LedgerEntry.model_validate_json(path.read_bytes())
            for path in sorted(self.ledger_dir.glob("*.json"))
        ]

    def budget_append(self, entry: BudgetEntry) -> None:
        append_line(self.budget_path, entry.model_dump_json())

    def budget_entries(self) -> list[BudgetEntry]:
        """Every budget entry written so far, in order, for a resumed run to replay."""
        if not self.budget_path.exists():
            return []
        return [
            BudgetEntry.model_validate_json(line)
            for line in self.budget_path.read_text().splitlines()
        ]

    def write_artifact(self, name: str, data: bytes) -> str:
        """Store bytes under artifacts/ and return the reference, relative to the run folder."""
        atomic_write(self.artifacts_dir / _check_name(name), data)
        return f"artifacts/{name}"

    def write_summary(self, summary: RunSummary) -> None:
        atomic_write(self.summary_path, self._dump(summary))
