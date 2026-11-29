from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from voxmaris.contracts import Record
from voxmaris.limits import Limits


def test_limits_reject_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "l.yaml"
    path.write_text("version: 1\nsurprise: 1\n")
    with pytest.raises(ValueError, match="surprise"):
        Limits.load(path)


@pytest.mark.parametrize("bad", ["../x", "", ".hidden", "a/b"])
def test_record_rejects_unsafe_ids(bad: str) -> None:
    with pytest.raises(ValidationError):
        Record(id=bad, source_path="/a.wav")
