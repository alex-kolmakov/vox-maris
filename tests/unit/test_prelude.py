"""The prelude: frames from metadata, and a map that must match its pinned checksum."""

from __future__ import annotations

from pathlib import Path

import pytest

from voxmaris.errors import PermanentError
from voxmaris.tools import prelude


def test_a_map_that_does_not_match_its_checksum_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_MAP_DIR", str(tmp_path))
    (tmp_path / "NE1_50M_SR_W.zip").write_bytes(b"not the pinned map")
    prelude.world.cache_clear()
    with pytest.raises(PermanentError, match="checksum"):
        prelude.world()
    prelude.world.cache_clear()
