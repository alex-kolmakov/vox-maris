"""`python -m voxmaris.app`: start the library on this machine.

usage: python -m voxmaris.app [--host H] [--port N] [--dsn D] [--import-runs]
The host defaults to 127.0.0.1 (this machine only); give this machine's own address, such as its
Tailscale one, to open the library from your other devices.
"""

from __future__ import annotations

import argparse
import os
import sys

import psycopg

from voxmaris.app import media
from voxmaris.app.catalogue import PostgresCatalogue
from voxmaris.app.jobs import Jobs, import_runs
from voxmaris.app.server import Pages, make_app_server
from voxmaris.paths import data_root, maps_dir, runs_dir
from voxmaris.tools.listen_page import DEFAULT_DSN
from voxmaris.tools.marks import PostgresMarks

NO_DATABASE = """\
The library keeps everything in its local database, and it cannot be reached:
  {reason}
Start it with:
  docker compose up -d marks-db
(Docker Desktop must be running.) Then start the library again.
"""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m voxmaris.app")
    parser.add_argument("--host", default=os.environ.get("VOXMARIS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("VOXMARIS_PORT", "8780")))
    parser.add_argument("--dsn", default=os.environ.get("VOXMARIS_MARKS_DSN", DEFAULT_DSN))
    parser.add_argument(
        "--import-runs", action="store_true",
        help="add finished runs from the runs folder (done by itself when the library is empty)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    try:
        catalogue, marks = PostgresCatalogue(args.dsn), PostgresMarks(args.dsn)
    except psycopg.Error as err:
        sys.stderr.write(NO_DATABASE.format(reason=str(err).splitlines()[0]))
        return 1
    files, runs = data_root() / "library", runs_dir()
    files.mkdir(parents=True, exist_ok=True)
    if args.import_runs or not catalogue.all():
        added = import_runs(catalogue, runs, files)
        if added:
            sys.stdout.write(f"added {len(added)} finished runs: {', '.join(added)}\n")
    media.relief(maps_dir(), files / "relief.jpg")
    pages = Pages(runs, files)
    jobs = Jobs(catalogue, files, runs, open_page=pages.open)
    jobs.start()
    server = make_app_server(catalogue, marks, jobs, pages, args.host, args.port)
    sys.stdout.write(f"Vox Maris library: http://{args.host}:{server.server_address[1]}/\n")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
