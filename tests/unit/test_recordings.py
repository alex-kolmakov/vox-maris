"""A record's audio, made again from its originals. The archive is a folder here."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from voxmaris import recordings
from voxmaris.errors import PermanentError

RATE = 8000


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Two originals of 2 s, and a record made from the first 3 s of them joined."""
    for n in (1, 2):
        sf.write(tmp_path / f"{n}.flac", np.full(2 * RATE, n / 10), RATE)
    monkeypatch.setattr(
        recordings, "_download",
        lambda url, into: Path(shutil.copyfile(tmp_path / url.rsplit("/", 1)[-1], into)),
    )  # fmt: skip
    return {"id": "a", "originals": ["https://x/1.flac", "https://x/2.flac"], "seconds": 3}


def test_originals_are_joined_in_order_and_cut(tmp_path: Path, archive: dict[str, Any]) -> None:
    made = recordings.fetch(archive, tmp_path / "out")
    audio, _ = sf.read(made)
    assert len(audio) == 3 * RATE
    assert audio[0] == pytest.approx(0.1, abs=1e-3) and audio[-1] == pytest.approx(0.2, abs=1e-3)
    again = {**archive, "audio_md5": recordings.audio_md5(made)}
    assert recordings.fetch(again, tmp_path / "other").is_file()


def test_audio_that_differs_from_the_record_is_refused(
    tmp_path: Path, archive: dict[str, Any]
) -> None:
    with pytest.raises(PermanentError, match="not the one"):
        recordings.fetch({**archive, "audio_md5": "0"}, tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())


def test_a_record_without_originals_says_where_to_look(tmp_path: Path) -> None:
    with pytest.raises(PermanentError, match=r"doi\.org"):
        recordings.fetch({"id": "a", "source": "https://doi.org/x"}, tmp_path)
