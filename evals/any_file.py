"""Run the pipeline on one file from each recording in a manifest, and report what happened.

usage: uv run python evals/any_file.py <manifest.csv> <runs-dir> <profile-or-none>
(local_path in the manifest is relative to the manifest folder; try $VOXMARIS_DATA/recordings/held-out)
Run from the repository root, never from inside the data directory.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from voxmaris.agent.profiles import build_model, load_profile
from voxmaris.contracts import Record
from voxmaris.limits import Limits
from voxmaris.trace import check_trace
from voxmaris.workflow import AgentConfig, run_recording


def pick(rows: list[dict[str, str]]) -> dict[str, str]:
    def seconds(row: dict[str, str]) -> float:
        try:
            return float(row["duration_s"])
        except ValueError:
            return 0.0

    return max(rows, key=lambda row: (seconds(row), int(row["size_bytes"] or 0)))


def one(job: tuple[dict[str, str], str, str]) -> dict[str, Any]:
    row, runs, profile_name = job
    agent = None
    if profile_name != "none":
        profile = load_profile(profile_name)
        agent = AgentConfig(profile=profile, make_model=lambda: build_model(profile))
    began = time.monotonic()
    record = Record(id=row["id"], source_path=row["local_path"])
    try:
        summary = run_recording(record, Path(runs), limits=Limits.load(), agent=agent)
    except Exception as exc:  # noqa: BLE001  (a crash here is the finding)
        return {"id": row["id"], "status": "CRASH", "reason": f"{type(exc).__name__}: {exc}"}
    problems = check_trace(Path(runs) / row["id"] / "events.jsonl")
    return {
        "id": row["id"],
        "format": row["format"],
        "rate": row["sample_rate_hz"],
        "seconds": row["duration_s"],
        "status": summary.status.value,
        "reason": summary.reason[:110],
        "findings": [f.code for f in summary.findings],
        "triage": summary.triage_action,
        "triage_reason": summary.triage_reason,
        "excluded": summary.chunks_excluded,
        "chunks": summary.chunks_total,
        "dead": summary.chunks_dead,
        "clear": summary.sounds_clear,
        "percussive": summary.sounds_percussive,
        "funnel": summary.funnel,
        "retries": summary.retries,
        "wall_s": round(time.monotonic() - began, 1),
        "trace_ok": problems == [],
    }


def main() -> int:
    manifest, runs, profile = sys.argv[1:4]
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with Path(manifest).open(newline="") as handle:
        for row in csv.DictReader(handle):
            row["local_path"] = str(Path(manifest).resolve().parent / row["local_path"])
            groups[row["id"]].append(row)
    jobs = [(pick(rows), runs, profile) for rows in groups.values()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, jobs))
    Path(runs, "any_file.json").write_text(json.dumps(results, indent=1))
    for r in results:
        print(
            json.dumps(
                {
                    k: r.get(k)
                    for k in (
                        "id",
                        "format",
                        "rate",
                        "status",
                        "reason",
                        "triage",
                        "chunks",
                        "clear",
                        "percussive",
                        "wall_s",
                        "trace_ok",
                    )
                }
            )
        )
    return 1 if any(r["status"] == "CRASH" or not r.get("trace_ok", False) for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
