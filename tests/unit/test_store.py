from __future__ import annotations

from pathlib import Path

import pytest

from hydrophone_listener.contracts import BudgetEntry, LedgerEntry, Record, Resource
from hydrophone_listener.store import RunStore, StoreConflictError, append_line, repair_torn_tail


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", ".hidden", "x" * 200, "a b"])
def test_rejects_unsafe_record_ids(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        RunStore(tmp_path, bad)


@pytest.mark.parametrize("bad", ["../x", "a/b", ".env"])
def test_rejects_unsafe_artifact_names(store: RunStore, bad: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        store.write_artifact(bad, b"x")


def test_artifact_returns_reference(store: RunStore) -> None:
    assert store.write_artifact("a.json", b"{}") == "artifacts/a.json"
    assert (store.root / "artifacts/a.json").read_bytes() == b"{}"


def test_record_binding(store: RunStore) -> None:
    record = Record(id="rec-1", source_path="/a.wav")
    store.save_record(record)
    store.save_record(record)
    with pytest.raises(StoreConflictError):
        store.save_record(Record(id="rec-1", source_path="/b.wav"))


def test_ledger_round_trip(store: RunStore) -> None:
    entry = LedgerEntry(key="k1", tool="t", tool_version="1", status="done", output={"a": 1})
    assert store.ledger_get("k1") is None
    store.ledger_put(entry)
    assert store.ledger_get("k1") == entry
    assert store.ledger_all() == [entry]


def test_no_temp_files_left(store: RunStore) -> None:
    store.write_artifact("a.json", b"{}")
    assert not list(store.root.rglob(".tmp-*"))


def test_repairs_torn_tail(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a":1}\n{"b":')
    repair_torn_tail(path)
    assert path.read_bytes() == b'{"a":1}\n'
    append_line(path, '{"c":3}')
    assert path.read_text().splitlines() == ['{"a":1}', '{"c":3}']


def test_repair_leaves_clean_and_missing_files(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    repair_torn_tail(path)
    assert not path.exists()
    path.write_bytes(b"line\n")
    repair_torn_tail(path)
    assert path.read_bytes() == b"line\n"


def test_torn_budget_row_is_dropped_on_open(tmp_path: Path) -> None:
    store = RunStore(tmp_path, "r")
    entry = BudgetEntry(op="reserve", resource=Resource.GPU_USD, reservation_id="a", amount=1)
    store.budget_append(entry)
    with store.budget_path.open("ab") as handle:
        handle.write(b'{"op":"comm')
    assert RunStore(tmp_path, "r").budget_entries() == [entry]
