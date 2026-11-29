from __future__ import annotations

from pathlib import Path

import pytest

from voxmaris.store import RunStore, append_line, repair_torn_tail


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", ".hidden", "x" * 200, "a b"])
def test_rejects_unsafe_record_ids(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        RunStore(tmp_path, bad)


@pytest.mark.parametrize("bad", ["../x", "a/b", ".env"])
def test_rejects_unsafe_artifact_names(store: RunStore, bad: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        store.write_artifact(bad, b"x")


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
