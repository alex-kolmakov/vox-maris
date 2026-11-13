"""The prelude: frames from metadata, and a map that must match its pinned checksum."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from voxmaris.errors import PermanentError
from voxmaris.tools import prelude

ZONES = [{"bottom_m": 200.0, "name": "the sunlit zone"}, {"bottom_m": 1000.0, "name": "the twilight zone"}]  # fmt: skip


@pytest.fixture
def small_world(monkeypatch: pytest.MonkeyPatch) -> None:
    land = np.zeros((90, 180, 3), np.uint8)
    land[:, 90:] = (200, 180, 120)  # east of Greenwich is land, west is sea
    monkeypatch.setattr(prelude, "world", lambda: land)


@pytest.mark.usefixtures("small_world")
def test_a_located_deep_recording_flies_in_then_sinks(tmp_path: Path) -> None:
    meta = {"place": "Somewhere", "lat": 10.0, "lon": 20.0, "depth_m": 900.0}
    paths = prelude.frames(meta, ZONES, 2.0, 5, (96, 54), tmp_path, "m")
    assert len(paths) == 10 and all(p.is_file() for p in paths)
    first, last = (np.asarray(Image.open(p)) for p in (paths[0], paths[-1]))
    assert tuple(first[0, 0]) == prelude.SPACE  # the globe starts out in space
    assert last[-1].mean() < last[30].mean() + 1  # the last frame is the water column


@pytest.mark.usefixtures("small_world")
def test_position_or_depth_alone_still_make_a_prelude(tmp_path: Path) -> None:
    assert (
        len(prelude.frames({"lat": 0.0, "lon": 0.0}, ZONES, 1.0, 4, (96, 54), tmp_path, "a")) == 4
    )
    assert len(prelude.frames({"depth_m": 14.0}, ZONES, 1.0, 4, (96, 54), tmp_path, "b")) == 4


def test_a_map_that_does_not_match_its_checksum_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXMARIS_MAP_DIR", str(tmp_path))
    (tmp_path / "NE1_50M_SR_W.zip").write_bytes(b"not the pinned map")
    prelude.world.cache_clear()
    with pytest.raises(PermanentError, match="checksum"):
        prelude.world()
    prelude.world.cache_clear()
