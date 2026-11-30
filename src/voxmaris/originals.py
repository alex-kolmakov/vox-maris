"""Where a moment of a recording is in the original files it was made from.

The audio that is analysed is not always one original file: long archives come as many files,
and several may be joined into one upload. To check a sound independently, a listener needs
the original file and the time in it, not a time in the joined audio. So every recording keeps
its originals in order: each one's name, a link where it can be fetched, where it starts in
the analysed audio, where that piece starts inside the original, and the clock time the
original begins at (UTC), read from its name when the archive puts it there.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

# Archive names carry the start of the file: AMAR509.20190101T001141Z, ..._20221001_002958,
# FRAM_F5-17_SV1088_20170420-000739, MARS-20221015T030000Z.
_STAMP = re.compile(r"(?<!\d)(\d{8})[T_-]?(\d{6})(?!\d)")


def stamp_of(name: str) -> str:
    """The UTC start a file's name gives, as ISO text, or "" when it gives none."""
    for day, clock in _STAMP.findall(name):
        try:
            return datetime.strptime(day + clock, "%Y%m%d%H%M%S").replace(tzinfo=UTC).isoformat()
        except ValueError:
            continue
    return ""


def original(
    name: str, url: str = "", start_s: float = 0.0, file_offset_s: float = 0.0
) -> dict[str, Any]:
    """One original: `start_s` is where it begins in the analysed audio, `file_offset_s` where
    that piece begins inside the original file."""
    return {
        "name": name, "url": url, "start_s": float(start_s),
        "file_offset_s": float(file_offset_s), "starts_at": stamp_of(name),
    }  # fmt: skip


def joined(pieces: list[tuple[str, str, float]]) -> list[dict[str, Any]]:
    """Originals joined end to end, each whole: (name, url, duration in seconds) in order."""
    out, at = [], 0.0
    for name, url, duration in pieces:
        out.append(original(name, url, at))
        at += duration
    return out


def clean(raw: Any) -> list[dict[str, Any]]:
    """Originals as stored: in order of where they start, with their clock time worked out."""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("name", "")).strip():
            continue
        made = original(
            str(item["name"]).strip(), str(item.get("url", "")),
            float(item.get("start_s", 0)), float(item.get("file_offset_s", 0)),
        )  # fmt: skip
        if item.get("starts_at"):
            made["starts_at"] = str(item["starts_at"])
        out.append(made)
    return sorted(out, key=lambda s: s["start_s"])


def locate(originals: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    """The original holding second `t` of the analysed audio, the time in that file, and the
    clock time (UTC) when its file's start time is known."""
    holding = [s for s in originals if s["start_s"] <= t + 1e-6]
    if not holding:
        return None
    s = holding[-1]
    offset = t - s["start_s"] + s["file_offset_s"]
    at = ""
    if s["starts_at"]:
        at = (datetime.fromisoformat(s["starts_at"]) + timedelta(seconds=offset)).isoformat()
    return {"file": s["name"], "url": s["url"], "offset_s": round(offset, 3), "at": at}
