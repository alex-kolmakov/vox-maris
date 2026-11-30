"""Where a listener's marks are kept: a Postgres table, so nothing has to be exported to be safe.

A mark says what one person made of one sound. It is keyed by the sound's own box (start, end and
pitch band), not by its number on the page, so marks survive a rebuilt page. Each mark carries the
box and the measured pitch it was made against, so the table reads on its own, as an annotation
table does in bioacoustics software (a Raven selection table has the same columns).

`MemoryMarks` has the same shape and keeps marks in the process: for tests, and for running the
page without a database.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row

from voxmaris import originals

STATES = ("done", "skip", "noise")  # identified, come back to it, not a sound
CERTAINTIES = ("", "sure", "probable", "guess")
FLAGS = ("", "cuts", "several")  # the box cuts the sound short, or holds more than one
ANNOTATOR_MAX = 40
DEFAULT_ANNOTATOR = "me"

SCHEMA = """
CREATE TABLE IF NOT EXISTS marks (
  run text NOT NULL,
  annotator text NOT NULL,
  sound_key text NOT NULL,
  state text NOT NULL CHECK (state IN ('done', 'skip', 'noise')),
  label text NOT NULL DEFAULT '',
  certainty text NOT NULL DEFAULT '',
  flag text NOT NULL DEFAULT '',
  note text NOT NULL DEFAULT '',
  begin_s double precision NOT NULL,
  end_s double precision NOT NULL,
  low_hz double precision NOT NULL,
  high_hz double precision NOT NULL,
  freq_50 double precision,
  sound_group text NOT NULL DEFAULT '',
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run, annotator, sound_key)
)
"""

_FIELDS = ("state", "label", "certainty", "flag", "note")
_BOX = ("begin_s", "end_s", "low_hz", "high_hz", "freq_50", "sound_group")
_UPSERT = f"""
INSERT INTO marks (run, annotator, sound_key, {", ".join(_FIELDS + _BOX)}, updated_at)
VALUES (%s, %s, %s, {", ".join(["%s"] * len(_FIELDS + _BOX))}, now())
ON CONFLICT (run, annotator, sound_key) DO UPDATE SET
  {", ".join(f"{c} = EXCLUDED.{c}" for c in _FIELDS + _BOX)}, updated_at = now()
"""  # noqa: S608  (column names are the constants above; every value is a parameter)


def sound_key(t0: float, t1: float, f_lo: float, f_hi: float) -> str:
    """A sound's identity: where and when its box is, stable however the page is numbered."""
    return f"{t0:.2f}_{t1:.2f}_{round(f_lo)}_{round(f_hi)}"


def annotator_name(raw: Any) -> str:
    """Who is marking: a short name; anything else falls back to the default."""
    name = re.sub(r"\s+", " ", str(raw or "")).strip()[:ANNOTATOR_MAX]
    return name or DEFAULT_ANNOTATOR


def clean_mark(raw: dict[str, Any]) -> dict[str, str]:
    """A mark as stored: known values only. Raises ValueError for one that cannot be kept."""
    state = str(raw.get("state", ""))
    certainty, flag = str(raw.get("certainty", "")), str(raw.get("flag", ""))
    if state not in STATES or certainty not in CERTAINTIES or flag not in FLAGS:
        raise ValueError("unknown state, certainty or flag")
    label, note = str(raw.get("label", "")).strip()[:80], str(raw.get("note", "")).strip()[:2000]
    if state == "done" and not label:
        raise ValueError("an identified sound needs a label")
    if state == "done" and label == "Other" and not note:
        raise ValueError("Other needs a short description")
    return {"state": state, "label": label, "certainty": certainty, "flag": flag, "note": note}


class MarkStore(Protocol):
    def load(self, run: str, annotator: str) -> dict[str, dict[str, Any]]:
        """This person's marks for a run, by sound key."""

    def save(
        self, run: str, annotator: str, key: str, mark: dict[str, str], sound: dict[str, Any]
    ) -> None: ...

    def remove(self, run: str, annotator: str, key: str) -> None: ...

    def table(self, run: str, annotator: str) -> list[dict[str, Any]]:
        """Every mark with its box, in time order: what an export needs."""

    def answered(self) -> dict[str, int]:
        """How many sounds of each run someone has answered (identified, or not a sound)."""


class MemoryMarks:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}

    def load(self, run: str, annotator: str) -> dict[str, dict[str, Any]]:
        return {k[2]: dict(v) for k, v in self.rows.items() if k[:2] == (run, annotator)}

    def save(
        self, run: str, annotator: str, key: str, mark: dict[str, str], sound: dict[str, Any]
    ) -> None:
        stamp = datetime.now(UTC).isoformat()
        self.rows[(run, annotator, key)] = {**mark, **sound, "updated_at": stamp}

    def remove(self, run: str, annotator: str, key: str) -> None:
        self.rows.pop((run, annotator, key), None)

    def table(self, run: str, annotator: str) -> list[dict[str, Any]]:
        rows = [v for k, v in self.rows.items() if k[:2] == (run, annotator)]
        return sorted(rows, key=lambda r: r["begin_s"])

    def answered(self) -> dict[str, int]:
        sounds = {(k[0], k[2]) for k, v in self.rows.items() if v["state"] != "skip"}
        return dict(Counter(run for run, _ in sounds))


class PostgresMarks:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def load(self, run: str, annotator: str) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM marks WHERE run = %s AND annotator = %s", (run, annotator)
            ).fetchall()
        return {r["sound_key"]: {c: r[c] for c in _FIELDS} for r in rows}

    def save(
        self, run: str, annotator: str, key: str, mark: dict[str, str], sound: dict[str, Any]
    ) -> None:
        values = [mark[c] for c in _FIELDS] + [sound.get(c) for c in _BOX]
        with self._connect() as conn:
            conn.execute(_UPSERT, (run, annotator, key, *values))

    def remove(self, run: str, annotator: str, key: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM marks WHERE run = %s AND annotator = %s AND sound_key = %s",
                (run, annotator, key),
            )

    def table(self, run: str, annotator: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM marks WHERE run = %s AND annotator = %s ORDER BY begin_s",
                (run, annotator),
            ).fetchall()

    def answered(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run, count(DISTINCT sound_key) AS n FROM marks "
                "WHERE state <> 'skip' GROUP BY run"
            ).fetchall()
        return {r["run"]: int(r["n"]) for r in rows}


def selection_table(
    rows: list[dict[str, Any]], found_in: list[dict[str, Any]] | None = None
) -> str:
    """The marks as a Raven-style selection table: tab separated, one selection per line. With
    the recording's original files, each selection also says which file it begins in, where in
    that file, and the clock time (UTC), so it can be checked against the originals."""
    head = [
        "Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)",
        "High Freq (Hz)", "Center Freq (Hz)", "Annotation", "Certainty", "Box", "Comments",
    ]  # fmt: skip
    if found_in:
        head += ["Begin File", "File Offset (s)", "Begin Date", "Begin Clock Time", "Begin Path"]
    lines = ["\t".join(head)]
    for number, row in enumerate(rows, start=1):
        what = (
            row["label"]
            if row["state"] == "done"
            else {"noise": "Not a sound"}.get(row["state"], "Not sure")
        )
        centre = "" if row["freq_50"] is None else f"{row['freq_50']:.1f}"
        cells = [number, "Spectrogram 1", 1, f"{row['begin_s']:.3f}", f"{row['end_s']:.3f}",
                 f"{row['low_hz']:.1f}", f"{row['high_hz']:.1f}", centre, what, row["certainty"],
                 {"cuts": "cuts the sound", "several": "several sounds"}.get(row["flag"], ""),
                 re.sub(r"\s+", " ", row["note"])]  # fmt: skip
        where = originals.locate(found_in, row["begin_s"]) if found_in else None
        if found_in:
            at = where["at"] if where else ""
            cells += [where["file"], f"{where['offset_s']:.3f}"] if where else ["", ""]
            cells += (
                [at[:10], at[11:19] + (at[19:23] if at[19:20] == "." else "")] if at else ["", ""]
            )
            cells += [where["url"] if where else ""]
        lines.append("\t".join(str(c) for c in cells))
    return "\n".join(lines) + "\n"
