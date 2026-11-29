"""How a job gets run. The web app only ever says, for example, `dispatch("analyse", rec_id)`.

A job is a plain function (see `jobs.JOBS`) of a few text arguments, usually a recording id: it
reads what it needs from the database and the files, does the work, and writes the result back.
So the same job runs:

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

Job = Literal["fetch", "analyse", "page", "clips", "setup", "teaser"]
# Which queue each job waits in: a clip someone is waiting for never waits behind an analysis.
QUEUES: dict[Job, str] = {
    "fetch": "fetch", "analyse": "analyse", "page": "render", "clips": "render", "setup": "render",
    "teaser": "analyse",  # needs the voice and Whisper, which only the analysis image has
}  # fmt: skip
HOUR = 3600
TRIES_AFTER_LOSS = 2  # a job whose worker process dies is run this many more times, then fails
RETRY_AFTER_S = 10  # and is run again this soon (Celery's own default is three minutes)


def make_celery(broker: str) -> Celery:
    celery = Celery("voxmaris", broker=broker)
    celery.conf.update(
        task_acks_late=True,  # a job whose worker dies is run again (jobs are safe to repeat)
        # ...but only a few times: a job that kills its worker (out of memory, most often)
        # would otherwise be handed back and kill it again, without end
        task_retry_on_worker_lost=True,
        task_annotations={
            "*": {"max_retries": TRIES_AFTER_LOSS, "default_retry_delay": RETRY_AFTER_S}
        },
        worker_prefetch_multiplier=1,  # take one job at a time; analyses are long
        # an analysis can take hours; until then the broker must not hand it to another worker
        broker_transport_options={"visibility_timeout": 24 * HOUR},
        broker_connection_retry_on_startup=True,
        task_ignore_result=True,  # results are in the database
    )
    return celery


class Dispatch(Protocol):
    def __call__(self, job: Job, *args: str) -> None: ...


class CeleryDispatch:
    """Queue the job for the Celery workers (`make worker`)."""

    def __init__(self, broker: str) -> None:
        self.celery = make_celery(broker)

    def __call__(self, job: Job, *args: str) -> None:
        self.celery.send_task(f"voxmaris.{job}", args=list(args), queue=QUEUES[job])


class InlineDispatch:
    """Run the job right here, in a thread, as soon as it is dispatched (for tests)."""

    def __init__(self, run: Callable[..., None]) -> None:
        self.run = run
        self.threads: list[threading.Thread] = []

    def __call__(self, job: Job, *args: str) -> None:
        thread = threading.Thread(target=self.run, args=(job, *args), daemon=True)
        self.threads.append(thread)
        thread.start()

    def join(self) -> None:
        for thread in list(self.threads):
            thread.join(timeout=60)
