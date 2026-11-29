"""A synthetic golden set: every verdict the tool can give, on a file built to earn it."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.audio import noise, write
from voxmaris.contracts import Verdict
from voxmaris.limits import Limits
from voxmaris.tools.inspect_recording import inspect_file


def codes(path: Path, limits: Limits) -> tuple[Verdict, set[str]]:
    report = inspect_file(path, limits)
    return report.verdict, {f.code for f in report.findings}


@pytest.mark.parametrize(
    "content", [b"", b"this is not audio" * 100, b"RIFF\xff\xff\xff\xffWAVEjunk" + b"\0" * 64]
)
def test_garbage_is_rejected_not_raised(tmp_path: Path, limits: Limits, content: bytes) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    assert codes(path, limits) == (Verdict.REJECTED, {"unreadable"})


def test_too_long_rejected_without_decoding(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.wav", noise(31, 16000), 16000)
    assert codes(path, limits.model_copy(update={"max_duration_s": 10.0})) == (
        Verdict.REJECTED,
        {"too_long"},
    )


def test_truncated_file_does_not_crash(tmp_path: Path, limits: Limits) -> None:
    path = write(tmp_path / "a.flac", noise(60, 16000), 16000)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert codes(path, limits) == (Verdict.DIFFICULT, {"truncated"})
