"""How a job gets run. The web app only ever says `dispatch("analyse", rec_id)`.

A job is a plain function of a recording id (see `jobs.JOBS`): it reads the recording from the
database, does its work on the files, and writes the result back. So the same job runs:

  in a Celery worker      `CeleryDispatch` (today, on this machine)
  as a one-off process    `python -m voxmaris.app.job analyse <id>` (what a serverless job runs)
  in this process         `InlineDispatch` (tests)

Moving to serverless jobs means one more class here that starts that command in the cloud.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Literal, Protocol

from celery import Celery

Job = Literal["fetch", "analyse"]
JOB_NAMES: tuple[Job, ...] = ("fetch", "analyse")


HOUR = 3600


def make_celery(broker: str) -> Celery:
    celery = Celery("voxmaris", broker=broker)
    celery.conf.update(
        task_acks_late=True,  # a job whose worker dies is run again (jobs are safe to repeat)
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,  # take one job at a time; analyses are long
        # an analysis can take hours; until then the broker must not hand it to another worker
        broker_transport_options={"visibility_timeout": 24 * HOUR},
        broker_connection_retry_on_startup=True,
        task_ignore_result=True,  # results are in the database
    )
    return celery


class Dispatch(Protocol):
    def __call__(self, job: Job, rec_id: str) -> None: ...


class CeleryDispatch:
    """Queue the job for the Celery worker (`make worker`)."""

    def __init__(self, broker: str) -> None:
        self.celery = make_celery(broker)

    def __call__(self, job: Job, rec_id: str) -> None:
        self.celery.send_task(f"voxmaris.{job}", args=[rec_id], queue=job)


class InlineDispatch:
    """Run the job right here, in a thread, as soon as it is dispatched (for tests)."""

    def __init__(self, run: Callable[[Job, str], None]) -> None:
        self.run = run
        self.threads: list[threading.Thread] = []

    def __call__(self, job: Job, rec_id: str) -> None:
        thread = threading.Thread(target=self.run, args=(job, rec_id), daemon=True)
        self.threads.append(thread)
        thread.start()
