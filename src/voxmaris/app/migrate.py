"""The database's shape, kept by Alembic migrations (in `migrations/versions`).

The web app and every job bring the database up to date when they start, so nobody runs a
migration by hand. To change the shape: edit `db.Recording`, then

  make migration MSG="what changed"     (or: python -m voxmaris.app.migrate new "what changed")

and read the new file in `migrations/versions` before committing it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, create_engine, inspect

HERE = Path(__file__).parent / "migrations"
FIRST = "0001"  # the shape the library had before it had migrations


def _config(connection: Connection | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", str(HERE))
    config.attributes["connection"] = connection
    return config


def upgrade(url: str) -> None:
    """Bring the database at `url` up to the newest shape. A library made before there were
    migrations (its table is there, Alembic's is not) is taken as the first shape."""
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            tables = inspect(connection).get_table_names()
            config = _config(connection)
            if "recordings" in tables and "alembic_version" not in tables:
                command.stamp(config, FIRST)
            command.upgrade(config, "head")
    finally:
        engine.dispose()


def new(url: str, message: str) -> None:
    """Write a migration from the difference between the database at `url` and `db.Recording`."""
    upgrade(url)
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            command.revision(
                _config(connection), message=message, autogenerate=True, rev_id=_next_number()
            )
    finally:
        engine.dispose()


def _next_number() -> str:
    """Revisions are numbered in order: 0001, 0002, ..."""
    taken = [int(p.name[:4]) for p in (HERE / "versions").glob("[0-9][0-9][0-9][0-9]_*.py")]
    return f"{max(taken, default=0) + 1:04d}"


def main(argv: list[str]) -> int:
    from voxmaris.app import settings  # noqa: PLC0415  (only the command line needs it)

    if len(argv) != 2 or argv[0] != "new":
        sys.stderr.write('usage: python -m voxmaris.app.migrate new "what changed"\n')
        return 2
    new(settings.load().sqlalchemy_url, argv[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
