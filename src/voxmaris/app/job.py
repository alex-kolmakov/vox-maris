"""Run one job once, in this process: `python -m voxmaris.app.job analyse <recording id>`
(or `clips <id> <sound>`, `page <id>`, `setup [all]`, `fetch <id>`).

This is what a serverless job (a cloud container started per recording) runs. A job it queues
in turn (a download that should be analysed) is run straight after, in the same process.
"""

from __future__ import annotations

import sys

from voxmaris.app import settings
from voxmaris.app.db import connect
from voxmaris.app.dispatch import QUEUES, Job
from voxmaris.app.jobs import JOBS, Context
from voxmaris.app.storage import Storage


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in QUEUES:
        sys.stderr.write(f"usage: python -m voxmaris.app.job {{{','.join(QUEUES)}}} [args]\n")
        return 2
    found = settings.load()
    pending: list[tuple[Job, tuple[str, ...]]] = [(argv[0], tuple(argv[1:]))]
    ctx = Context(
        connect(found.sqlalchemy_url), found, lambda job, *a: pending.append((job, a)),
        Storage(found.bucket),
    )  # fmt: skip
    while pending:
        job, args = pending.pop(0)
        JOBS[job](ctx, *args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
