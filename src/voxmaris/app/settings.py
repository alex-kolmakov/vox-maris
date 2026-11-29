"""Everything the app and its jobs are configured by, read from the environment.

The web app and the jobs read the same settings, so a job can run anywhere that can reach the
database, the bucket and the files: a Celery worker on this machine today, a serverless job later.
The bucket's keys come only from the environment (VOXMARIS_S3_KEY, VOXMARIS_S3_SECRET).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from voxmaris.app.storage import Bucket
from voxmaris.paths import data_root, maps_dir, runs_dir
from voxmaris.tools.listen_page import DEFAULT_DSN

GB = 1_000_000_000


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    database: str  # a Postgres address, postgresql://...
    broker: str  # where Celery takes jobs from
    files: Path  # jobs' working copies: recordings, covers and listening pages, by recording
    runs: Path  # `voxmaris run` folders
    maps: Path  # where the Natural Earth relief is
    bucket: Bucket  # where everything the library keeps is published (see storage)
    host: str = "127.0.0.1"  # the address people open the library at
    bind: str = ""  # the address the server listens on, if not `host` (0.0.0.0 in a container)
    port: int = 8780
    max_bytes: int = 10 * GB  # the largest recording an upload or a link may bring in
    private_links: bool = False  # let links reach this machine and its network (tests only)
    hosts: tuple[str, ...] = field(default=())  # other names the app may be reached by
    teaser_agent: str = "none"  # the model profile that writes teaser scripts; none: templates

    @property
    def sqlalchemy_url(self) -> str:
        scheme, _, rest = self.database.partition("://")
        return (
            f"postgresql+psycopg://{rest}"
            if scheme in ("postgres", "postgresql")
            else self.database
        )

    @property
    def allowed_hosts(self) -> list[str]:
        return sorted({self.host, "127.0.0.1", "localhost", *self.hosts})


def load() -> Settings:
    data = data_root()
    return Settings(
        database=os.environ.get("VOXMARIS_MARKS_DSN", DEFAULT_DSN),
        broker=os.environ.get("VOXMARIS_BROKER", "redis://127.0.0.1:6379/0"),
        files=Path(os.environ.get("VOXMARIS_LIBRARY", data / "library")),
        runs=runs_dir(),
        maps=maps_dir(),
        bucket=Bucket(
            endpoint=os.environ.get("VOXMARIS_S3_ENDPOINT", "http://127.0.0.1:8333"),
            public=os.environ.get("VOXMARIS_S3_PUBLIC", ""),
            name=os.environ.get("VOXMARIS_S3_BUCKET", "voxmaris"),
            key=os.environ.get("VOXMARIS_S3_KEY", ""),
            secret=os.environ.get("VOXMARIS_S3_SECRET", ""),
            region=os.environ.get("VOXMARIS_S3_REGION", "us-east-1"),
        ),
        host=os.environ.get("VOXMARIS_HOST", "127.0.0.1"),
        bind=os.environ.get("VOXMARIS_BIND", ""),
        port=int(os.environ.get("VOXMARIS_PORT", "8780")),
        max_bytes=int(float(os.environ.get("VOXMARIS_MAX_GB", "10")) * GB),
        private_links=_flag("VOXMARIS_PRIVATE_LINKS"),
        hosts=tuple(h for h in os.environ.get("VOXMARIS_HOSTS", "").split(",") if h),
        teaser_agent=os.environ.get("VOXMARIS_TEASER_AGENT", "none"),
    )
