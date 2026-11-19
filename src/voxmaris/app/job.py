"""Run one job once, in this process: `python -m voxmaris.app.job analyse <recording id>`.

This is what a serverless job (a cloud container started per recording) runs. A job it queues
in turn (a download that should be analysed) is run straight after, in the same process.
"""

from __future__ import annotations

import sys

from voxmaris.app import settings
from voxmaris.app.db import connect
from voxmaris.app.dispatch import JOB_NAMES, Job
from voxmaris.app.jobs import JOBS, Context


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in JOB_NAMES:
        sys.stderr.write(f"usage: python -m voxmaris.app.job {{{','.join(JOB_NAMES)}}} <id>\n")
        return 2
    found = settings.load()
    pending: list[tuple[Job, str]] = [(argv[0], argv[1])]
    ctx = Context(connect(found.sqlalchemy_url), found, lambda job, rec: pending.append((job, rec)))
    while pending:
        job, rec_id = pending.pop(0)
        JOBS[job](ctx, rec_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
