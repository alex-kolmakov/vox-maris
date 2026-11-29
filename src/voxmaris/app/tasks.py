"""The Celery workers: `make worker` (or `celery -A voxmaris.app.tasks worker -Q <queue>`).

Each task only hands its arguments to the job of the same name in `jobs`; all the work, and all
the state, live there and in the database. Each job waits in its own queue (see
`dispatch.QUEUES`), so a long analysis holds up neither a download nor a clip someone is
waiting to hear. A job whose worker process dies is tried again a few times, then the
recording it was for is marked failed (see `lost`).
"""

from __future__ import annotations

from functools import cache
from typing import Any

from celery.signals import task_failure

from voxmaris.app import settings
from voxmaris.app.db import Status, connect, update
from voxmaris.app.dispatch import TRIES_AFTER_LOSS, CeleryDispatch, Job, make_celery
from voxmaris.app.jobs import JOBS, Context
from voxmaris.app.storage import Storage


@cache
def context() -> Context:
    found = settings.load()
    sessions, storage = connect(found.sqlalchemy_url), Storage(found.bucket)
    return Context(sessions, found, CeleryDispatch(found.broker), storage)


def run(job: Job, *args: str) -> None:
    JOBS[job](context(), *args)


app = make_celery(settings.load().broker)


@app.task(name="voxmaris.fetch")
def fetch(rec_id: str) -> None:
    run("fetch", rec_id)


@app.task(name="voxmaris.analyse")
def analyse(rec_id: str) -> None:
    run("analyse", rec_id)


@app.task(name="voxmaris.page")
def page(rec_id: str) -> None:
    run("page", rec_id)


@app.task(name="voxmaris.clips")
def clips(rec_id: str, start: str) -> None:
    run("clips", rec_id, start)


@app.task(name="voxmaris.teaser")
def teaser(rec_id: str) -> None:
    run("teaser", rec_id)


@app.task(name="voxmaris.setup")
def setup(scope: str = "") -> None:
    run("setup", scope)


GAVE_UP = (
    "The job stopped the worker it ran in, {tries} times (most likely it needed more memory "
    "than the worker has). Try again, or give Docker more memory."
)


@task_failure.connect
def lost(sender: Any = None, args: Any = None, exception: Any = None, **_: Any) -> None:
    """A job that failed for good: the recording it was for says so. A clip that could not be
    rendered is left alone; the page asks for it again."""
    name = str(getattr(sender, "name", ""))
    if name not in ("voxmaris.fetch", "voxmaris.analyse", "voxmaris.page") or not args:
        return
    why = (
        GAVE_UP.format(tries=TRIES_AFTER_LOSS + 1)
        if type(exception).__name__ == "WorkerLostError"
        else f"Something went wrong: {exception}"
    )
    update(context().sessions, str(args[0]), status=Status.FAILED, stage="", error=why)
