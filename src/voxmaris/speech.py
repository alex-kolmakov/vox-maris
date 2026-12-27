"""Narration for many recordings in one Nebius job: Kokoro speaks every line of every script and
Whisper listens back (workers/speech/batch.py).

A recording's lines land in `<run>/<recording>/`, with the report the teaser reads, so a teaser
can use them exactly like lines spoken on this computer.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from voxmaris import nebius_run
from voxmaris.nebius_run import NebiusSettings
from voxmaris.teaser_run import MIN_RECALL, VOICE_SPEED

JOB_TIMEOUT = "30m"
VOICE = "bf_emma"


def plan(scripts: dict[str, dict[str, str]], regenerations: int) -> list[dict[str, Any]]:
    """One request per line. `scripts` is recording -> segment -> words."""
    return [
        {"name": f"{recording}.{segment}", "text": text, "voice": VOICE, "speed": VOICE_SPEED,
         "regenerations": regenerations}
        for recording, script in scripts.items()
        for segment, text in script.items()
    ]  # fmt: skip


def run(
    scripts: dict[str, dict[str, str]], folder: Path, run_id: str, repo: Path,
    settings: NebiusSettings, *, regenerations: int, go: bool,
    watch_s: float = nebius_run.POLL_S,
) -> dict[str, Any]:  # fmt: skip
    """Speak every line. Without `go` the job is only checked."""
    requests = plan(scripts, regenerations)
    settings = replace(settings, timeout=JOB_TIMEOUT)
    if not nebius_run.batch(
        run_id, requests, folder, repo, settings, watch_s, go, worker="speech", suffix=".wav"
    ):
        return {"planned": len(requests), "checked": True, "folder": str(folder)}
    unheard = unpack(scripts, folder)
    return {"lines": len(requests), "not_heard": unheard, "folder": str(folder)}


def unpack(scripts: dict[str, dict[str, str]], folder: Path) -> list[str]:
    """Each recording's lines into a folder of its own; returns the lines heard badly."""
    lines = json.loads((folder / "report.json").read_text())["lines"]
    unheard = []
    for recording, script in scripts.items():
        mine = folder / recording
        mine.mkdir(exist_ok=True)
        rows = {}
        for segment in script:
            line = lines[f"{recording}.{segment}"]
            shutil.copyfile(folder / f"{recording}.{segment}.wav", mine / f"{segment}.wav")
            kept = {k: line[k] for k in ("seconds", "recall", "regenerated")}
            rows[segment] = {"file": f"{segment}.wav", **kept}
            if line["recall"] < MIN_RECALL:
                unheard.append(f"{recording}.{segment}")
        (mine / "report.json").write_text(json.dumps(rows, indent=1))
    return unheard
