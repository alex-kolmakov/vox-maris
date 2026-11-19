"""The recordings in the library: what each one is, where its file is, and how far its analysis
has got. Kept in Postgres next to the marks; `MemoryCatalogue` has the same shape, for tests."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row

# uploading/downloading: the file is arriving; waiting: kept for later; queued and analysing:
# in the pipeline; ready: can be listened to; failed: `error` says why, and it can be retried
STATUSES = ("uploading", "downloading", "waiting", "queued", "analysing", "ready", "failed")
BUSY = ("uploading", "downloading", "queued", "analysing")

# What a person says about a recording when adding it (all optional but the place).
DESCRIBED = ("place", "station", "habitat", "recorded_on", "lat", "lon", "depth_m", "note")
NUMBERS = ("lat", "lon", "depth_m")
FIELDS = (
    "id", *DESCRIBED, "source_url", "file_name", "file_path", "size_bytes", "duration_s",
    "sample_rate", "status", "stage", "progress", "error", "make_video", "sounds", "video",
    "named", "groups", "created_at", "updated_at",
)  # fmt: skip
_JSON = ("named", "groups")

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
  id text PRIMARY KEY,
  place text NOT NULL DEFAULT '',
  station text NOT NULL DEFAULT '',
  habitat text NOT NULL DEFAULT '',
  recorded_on text NOT NULL DEFAULT '',
  lat double precision,
  lon double precision,
  depth_m double precision,
  note text NOT NULL DEFAULT '',
  source_url text NOT NULL DEFAULT '',
  file_name text NOT NULL DEFAULT '',
  file_path text NOT NULL DEFAULT '',
  size_bytes bigint,
  duration_s double precision,
  sample_rate integer,
  status text NOT NULL CHECK (status IN
    ('uploading', 'downloading', 'waiting', 'queued', 'analysing', 'ready', 'failed')),
  stage text NOT NULL DEFAULT '',
  progress double precision NOT NULL DEFAULT 0,
  error text NOT NULL DEFAULT '',
  make_video boolean NOT NULL DEFAULT true,
  sounds integer,
  video boolean NOT NULL DEFAULT false,
  named jsonb NOT NULL DEFAULT '[]',
  groups jsonb NOT NULL DEFAULT '[]',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
)
"""


def blank(rec_id: str, **values: Any) -> dict[str, Any]:
    """A recording with every field set: the defaults, then `values`."""
    now = datetime.now(UTC)
    row: dict[str, Any] = dict.fromkeys(FIELDS, "")
    row.update(
        id=rec_id, lat=None, lon=None, depth_m=None, size_bytes=None, duration_s=None,
        sample_rate=None, status="waiting", progress=0.0, make_video=True, sounds=None,
        video=False, named=[], groups=[], created_at=now, updated_at=now,
    )  # fmt: skip
    unknown = set(values) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    row.update(values)
    return row


class Catalogue(Protocol):
    def all(self) -> list[dict[str, Any]]: ...

    def get(self, rec_id: str) -> dict[str, Any] | None: ...

    def add(self, row: dict[str, Any]) -> None: ...

    def update(self, rec_id: str, **values: Any) -> None: ...

    def remove(self, rec_id: str) -> None: ...

    def marked(self) -> dict[str, int]:
        """How many sounds of each recording have been identified, by anyone."""
        ...


class MemoryCatalogue:
    def __init__(self, marks: dict[str, int] | None = None) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.marks = marks or {}
        self.lock = threading.Lock()

    def all(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in sorted(self.rows.values(), key=lambda r: r["created_at"])]

    def get(self, rec_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.rows.get(rec_id)
            return dict(row) if row else None

    def add(self, row: dict[str, Any]) -> None:
        with self.lock:
            if row["id"] in self.rows:
                raise KeyError(row["id"])
            self.rows[row["id"]] = dict(row)

    def update(self, rec_id: str, **values: Any) -> None:
        with self.lock:
            if rec_id in self.rows:
                self.rows[rec_id].update(values, updated_at=datetime.now(UTC))

    def remove(self, rec_id: str) -> None:
        with self.lock:
            self.rows.pop(rec_id, None)

    def marked(self) -> dict[str, int]:
        return dict(self.marks)


class PostgresCatalogue:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM recordings ORDER BY created_at").fetchall()

    def get(self, rec_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM recordings WHERE id = %s", (rec_id,)).fetchone()

    def add(self, row: dict[str, Any]) -> None:
        values = [json.dumps(row[f]) if f in _JSON else row[f] for f in FIELDS]
        with self._connect() as conn:
            try:
                conn.execute(
                    f"INSERT INTO recordings ({', '.join(FIELDS)}) "  # noqa: S608
                    f"VALUES ({', '.join(['%s'] * len(FIELDS))})",
                    values,
                )
            except psycopg.errors.UniqueViolation as err:
                raise KeyError(row["id"]) from err

    def update(self, rec_id: str, **values: Any) -> None:
        if not values:
            return
        unknown = set(values) - set(FIELDS)
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        sets = ", ".join(f"{name} = %s" for name in values)  # names checked against FIELDS
        params = [json.dumps(v) if k in _JSON else v for k, v in values.items()]
        with self._connect() as conn:
            conn.execute(
                f"UPDATE recordings SET {sets}, updated_at = now() WHERE id = %s",  # noqa: S608
                (*params, rec_id),
            )

    def remove(self, rec_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM recordings WHERE id = %s", (rec_id,))

    def marked(self) -> dict[str, int]:
        with self._connect() as conn:
            exists = conn.execute("SELECT to_regclass('marks') AS t").fetchone()
            if not exists or exists["t"] is None:
                return {}
            rows = conn.execute(
                "SELECT run, count(DISTINCT sound_key) AS n FROM marks "
                "WHERE state IN ('done', 'noise') GROUP BY run"
            ).fetchall()
        return {r["run"]: int(r["n"]) for r in rows}
