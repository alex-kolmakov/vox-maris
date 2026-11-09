"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from hydrophone_listener.contracts import Record, RunStatus
from hydrophone_listener.limits import Limits
from hydrophone_listener.workflow import run_recording

_FAILED = {RunStatus.FAILED, RunStatus.STOPPED}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hydrophone-listener")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run or resume one recording")
    run.add_argument("source", type=Path)
    run.add_argument("--id", required=True, help="record id; re-using it resumes the run")
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument("--limits", type=Path, default=None)
    args = parser.parse_args(argv)
    record = Record(id=args.id, source_path=str(args.source))
    summary = run_recording(record, args.runs_dir, limits=Limits.load(args.limits))
    sys.stdout.write(summary.model_dump_json(indent=2) + "\n")
    return 1 if summary.status in _FAILED else 0
