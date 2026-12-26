"""Short clips that start from approved stills: one Nebius job, then a page to judge them.

A record names its approved still by its place in the bucket (`still`) and says what moves
(`motion`). The still already fixes the scene, so the prompt is only about motion. Optional:
`static` for a scene where nothing moves, `steps`, and `seed_of`, another record's id, to compare
two clips that differ in one thing.
"""

from __future__ import annotations

import html
from base64 import b64encode
from dataclasses import replace
from pathlib import Path
from typing import Any

from voxmaris import nebius_run
from voxmaris.agent.background_prompt import negative_biome
from voxmaris.nebius_run import NebiusSettings, seed_for
from voxmaris.stills import HEIGHT, PAGE, WIDTH, fill_page
from voxmaris.tools.background_clip import MODEL, request_for

STEPS = 50  # what the authors of Wan recommend for this model; 25 gave shaky clips
JOB_TIMEOUT = "40m"
ASKS_FOR_MOTION = ", still image, frozen"  # banning these makes the model move something


def plan(recordings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One request per recording that has an approved still and a motion."""
    rows = []
    for rec in recordings:
        if not rec.get("still") or not rec.get("motion"):
            raise ValueError(f"{rec['id']}: needs an approved still and a motion")
        negative = negative_biome(True)
        if rec.get("static"):
            negative = negative.replace(ASKS_FOR_MOTION, "")
        seed = seed_for(rec.get("seed_of", rec["id"]))
        steps = rec.get("steps", STEPS)
        request = request_for(rec["motion"], negative, steps, seed=seed, vertical=True)
        size = (request["width"], request["height"])
        if size != (WIDTH, HEIGHT) or request["model"] != MODEL:
            raise ValueError(f"the clip's size {size} is not the still's")
        rows.append({
            "name": rec["id"], "image": f"runs/{rec['still']}.png",
            **{k: v for k, v in request.items() if k != "model"},
        })  # fmt: skip
    return rows


def run(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, repo: Path,
    settings: NebiusSettings, *, go: bool, watch_s: float = nebius_run.POLL_S,
) -> dict[str, Any]:  # fmt: skip
    """Make the clips and the page. Without `go` the job is only checked."""
    folder = runs_root / run_id
    settings = replace(settings, timeout=JOB_TIMEOUT)
    requests = plan(recordings)
    if not nebius_run.batch(
        run_id, requests, folder, repo, settings, watch_s, go, worker="wan", suffix=".mp4"
    ):
        return {"planned": len(requests), "checked": True, "folder": str(folder)}
    page = folder / "review.html"
    page.write_text(review_page(run_id, recordings, folder))
    return {"clips": len(requests), "page": str(page)}


def review_page(run_id: str, recordings: list[dict[str, Any]], folder: Path) -> str:
    """One file with every clip in it."""
    e = html.escape
    body = "".join(
        f"<section><h2>{e(rec['place'])}, {e(str(rec['depth_m']))} m</h2><p>{e(rec['motion'])}</p>"
        f'<div class=row><figure data-name="{e(rec["id"])}"><video controls loop muted autoplay '
        f'playsinline style="width:100%" src="data:video/mp4;base64,'
        f'{b64encode((folder / (rec["id"] + ".mp4")).read_bytes()).decode()}"></video>'
        f"<figcaption>{e(rec['id'])}</figcaption>"
        '<div><button data-v="PASS">Pass</button><button data-v="FAIL">Fail</button></div>'
        "</figure></div></section>"
        for rec in recordings
    )
    return fill_page(PAGE, run_id, body).replace(
        "Pass or fail each picture. The judge's answers appear when all are done.",
        "Pass or fail each clip.",
    )
