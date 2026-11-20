"""The Celery workers: `make worker` (or `celery -A voxmaris.app.tasks worker -Q <queue>`).

Each task only hands its arguments to the job of the same name in `jobs`; all the work, and all
the state, live there and in the database. Each job waits in its own queue (see
`dispatch.QUEUES`), so a long analysis holds up neither a download nor a clip someone is
waiting to hear.
"""

from __future__ import annotations

from functools import cache

from voxmaris.app import settings
from voxmaris.app.db import connect
from voxmaris.app.dispatch import CeleryDispatch, Job, make_celery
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


@app.task(name="voxmaris.setup")
def setup(scope: str = "") -> None:
    run("setup", scope)
