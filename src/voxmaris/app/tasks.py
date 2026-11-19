"""The Celery worker: `make worker` (or `celery -A voxmaris.app.tasks worker -Q fetch,analyse`).

Each task only hands its recording id to the job of the same name in `jobs`; all the work, and
all the state, live there and in the database. Downloads and analyses have their own queues, so
a long analysis does not hold up a download.
"""

from __future__ import annotations

from functools import cache

from voxmaris.app import settings
from voxmaris.app.db import connect
from voxmaris.app.dispatch import CeleryDispatch, Job, make_celery
from voxmaris.app.jobs import JOBS, Context


@cache
def context() -> Context:
    found = settings.load()
    return Context(connect(found.sqlalchemy_url), found, CeleryDispatch(found.broker))


def run(job: Job, rec_id: str) -> None:
    JOBS[job](context(), rec_id)


app = make_celery(settings.load().broker)


@app.task(name="voxmaris.fetch")
def fetch(rec_id: str) -> None:
    run("fetch", rec_id)


@app.task(name="voxmaris.analyse")
def analyse(rec_id: str) -> None:
    run("analyse", rec_id)
