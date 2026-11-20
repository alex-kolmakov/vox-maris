"""`python -m voxmaris.app`: start the library's web app (`make app`). The jobs run in the worker
(`make worker`); both read the same settings (see `settings`)."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import uvicorn
from botocore.exceptions import BotoCoreError, ClientError
from kombu.exceptions import OperationalError as QueueError
from sqlalchemy import update
from sqlalchemy.exc import OperationalError as DatabaseError

from voxmaris.app import settings
from voxmaris.app.db import Recording, Status, connect
from voxmaris.app.dispatch import CeleryDispatch
from voxmaris.app.storage import Storage
from voxmaris.app.web import create_app
from voxmaris.tools.marks import PostgresMarks

NOT_RUNNING = """\
The library cannot reach its {what}:
  {reason}
Start the database, the job queue and the bucket with:
  docker compose up -d
(Docker Desktop must be running.) Then start the library again.
"""
UPLOAD_GIVEN_UP = timedelta(minutes=15)  # an upload with no news for this long has stopped


def main() -> int:
    found = settings.load()
    try:
        sessions = connect(found.sqlalchemy_url)
        marks = PostgresMarks(found.database)
    except DatabaseError as err:
        sys.stderr.write(NOT_RUNNING.format(what="database", reason=str(err).splitlines()[0]))
        return 1
    dispatch = CeleryDispatch(found.broker)
    try:
        dispatch.celery.connection_for_write().ensure_connection(max_retries=1)
    except QueueError as err:
        sys.stderr.write(NOT_RUNNING.format(what="job queue", reason=str(err)))
        return 1
    storage = Storage(found.bucket)
    try:
        storage.ensure()
    except (BotoCoreError, ClientError) as err:
        sys.stderr.write(NOT_RUNNING.format(what="bucket", reason=str(err)))
        return 1
    found.files.mkdir(parents=True, exist_ok=True)
    with sessions.begin() as db:
        db.execute(
            update(Recording)
            .where(Recording.status == Status.UPLOADING)
            .where(Recording.object_key == "")  # the file never reached the bucket
            .where(Recording.updated_at < datetime.now(UTC) - UPLOAD_GIVEN_UP)
            .values(status=Status.FAILED, stage="",
                    error="The upload was interrupted. Remove this and add it again.")
        )  # fmt: skip
    dispatch("setup")  # the map, and the runs already there when the library is empty
    app = create_app(found, sessions, dispatch, marks, storage)
    sys.stdout.write(f"Vox Maris library: http://{found.host}:{found.port}/\n")
    sys.stdout.flush()
    uvicorn.run(app, host=found.bind or found.host, port=found.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
