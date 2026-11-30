"""The library's table: what each recording is, where its file is, and how far it has got."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, Engine, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from voxmaris.app.migrate import upgrade


def _now() -> datetime:
    return datetime.now(UTC)


class Status(StrEnum):
    UPLOADING = "uploading"  # the file is arriving from the browser
    DOWNLOADING = "downloading"  # the file is arriving from a link
    WAITING = "waiting"  # kept for later
    QUEUED = "queued"
    ANALYSING = "analysing"
    READY = "ready"  # can be listened to
    FAILED = "failed"  # `error` says why; it can be tried again


BUSY = (Status.UPLOADING, Status.DOWNLOADING, Status.QUEUED, Status.ANALYSING)


class Base(DeclarativeBase):
    pass


class Recording(Base):
    __tablename__ = "recordings"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    # what a person says about it
    place: Mapped[str] = mapped_column(String(200), default="")
    station: Mapped[str] = mapped_column(String(120), default="")
    habitat: Mapped[str] = mapped_column(String(80), default="")
    recorded_on: Mapped[str] = mapped_column(String(40), default="")
    lat: Mapped[float | None]
    lon: Mapped[float | None]
    depth_m: Mapped[float | None]
    note: Mapped[str] = mapped_column(Text, default="")
    # the file
    source_url: Mapped[str] = mapped_column(Text, default="")
    file_name: Mapped[str] = mapped_column(String(200), default="")
    file_path: Mapped[str] = mapped_column(Text, default="")  # a job's working copy
    object_key: Mapped[str] = mapped_column(Text, default="")  # the recording in the bucket
    # the original files the audio was made from, in order (see voxmaris.originals)
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    duration_s: Mapped[float | None]
    sample_rate: Mapped[int | None]
    # how far it has got
    status: Mapped[Status] = mapped_column(String(20), default=Status.WAITING)
    stage: Mapped[str] = mapped_column(String(120), default="")
    progress: Mapped[float] = mapped_column(default=0.0)
    error: Mapped[str] = mapped_column(Text, default="")
    analyse_on_arrival: Mapped[bool] = mapped_column(default=True)
    make_video: Mapped[bool] = mapped_column(default=True)
    # what the analysis found
    sounds: Mapped[int | None]
    video: Mapped[bool] = mapped_column(default=False)
    video_error: Mapped[str] = mapped_column(Text, default="")
    named: Mapped[list[str]] = mapped_column(JSON, default=list)
    groups: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )


COLUMNS = tuple(c.name for c in Recording.__table__.columns)


def connect(url: str) -> sessionmaker[Session]:
    """Sessions on the database at `url`, brought up to date with the migrations first."""
    upgrade(url)
    engine: Engine = create_engine(url, pool_pre_ping=True)
    return sessionmaker(engine, expire_on_commit=False)


@contextmanager
def changing(sessions: sessionmaker[Session], rec_id: str) -> Iterator[Recording | None]:
    """One recording, saved when the block ends; None if it has been removed."""
    with sessions.begin() as session:
        yield session.get(Recording, rec_id)


def update(sessions: sessionmaker[Session], rec_id: str, **values: Any) -> bool:
    """Set fields of one recording; False if it has been removed."""
    unknown = set(values) - set(COLUMNS)
    if unknown:
        raise ValueError(f"no such fields: {sorted(unknown)}")
    with changing(sessions, rec_id) as rec:
        if rec is None:
            return False
        for name, value in values.items():
            setattr(rec, name, value)
        return True
