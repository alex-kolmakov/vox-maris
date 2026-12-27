"""Still pictures for the videos' first frames: what to draw, and which ones to reject.

scenes   the agent writes what lies on each recording's seabed, and whether coral belongs there
plan     a few candidates per recording, each with its own seed (drawn by workers/stills/batch.py)
judge    faults that can be measured are (pixels.py), then a vision model lists the others; any
         fault rejects the picture. One that could not be judged is asked about again later and
         never passes
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from pathlib import Path
from typing import Any

from PIL import Image

from voxmaris import pixels
from voxmaris.agent.background_prompt import biome_issues, style_for, write_biome
from voxmaris.agent.still_judge import JUDGE_VERSION, judge_still
from voxmaris.agent.writer import Writing
from voxmaris.contracts import Record, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import seed_for
from voxmaris.prompts import fill, fingerprint, load
from voxmaris.spend import HOSTED
from voxmaris.store import RunStore
from voxmaris.teaser_run import Model
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

WIDTH, HEIGHT = 704, 1280  # the clip's own size, so the video model uses the whole picture
JUDGES = 4  # pictures or clips judged at the same time
ASK_AGAIN_S = (20.0, 60.0)  # the hosted judge is sometimes overloaded for a moment
SURFACE_M = 50.0  # the owner's rule: deeper than this, no water surface and no daylight from it


def _surface_allowed(rec: dict[str, Any]) -> bool:
    """Murky water (`dim`) hides the surface at any depth."""
    return float(rec["depth_m"]) <= SURFACE_M and not rec.get("dim")


def _style(rec: dict[str, Any]) -> str:
    """The kind of water; a record can say `dim` for murky water that the depth alone would call
    blue and clear."""
    return "dim" if rec.get("dim") else style_for(rec)


def _allowed(allowed: bool) -> str:
    return "allowed" if allowed else "not_allowed"


def brief_for(rec: dict[str, Any]) -> dict[str, str]:
    """What the picture should show, for the prompt and for the judge."""
    judge = load("judge")
    return {
        "scene": rec["biome"].strip().rstrip("."),
        "light": load("stills")["light"][_style(rec)],
        "surface": judge["surface"][_allowed(_surface_allowed(rec))],
        "coral": judge["coral"][_allowed(bool(rec.get("coral")))],
    }


def write_scenes(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, model: Model, limits: Limits
) -> list[dict[str, Any]]:
    """The agent decides for each recording whether coral or sponges belong there, with its
    reason. It also writes the scene, unless the one already there agrees with that."""
    _, writing = open_run(runs_root, run_id, model, limits)
    rows: list[dict[str, Any]] = []
    for rec in recordings:
        written = write_biome(rec, [r["biome"] for r in rows], writing)
        kept = rec.get("biome", "")
        if not kept or biome_issues(kept, [], written.coral):
            kept = written.biome
        rows.append({**rec, "biome": kept, "coral": written.coral,
                     "coral_why": written.coral_why, "uncertain": written.uncertain})  # fmt: skip
    return rows


def negative_for(rec: dict[str, Any]) -> str:
    words = load("stills")["negative"]
    parts = [] if rec.get("coral") else [words["no_coral"]]
    parts += [] if _surface_allowed(rec) else [words["no_surface"]]
    return ", ".join([*parts, words["always"]])


def request_for(rec: dict[str, Any], number: int) -> dict[str, Any]:
    """Candidate `number` of a recording: the same number always has the same seed."""
    how, brief = load("stills"), brief_for(rec)
    return {
        "name": f"{rec['id']}-{number}", "model": how["model"],
        "prompts": fingerprint("stills"),
        "prompt": fill(how["prompt"], scene=brief["scene"], light=brief["light"]),
        "negative": negative_for(rec), "width": WIDTH, "height": HEIGHT,
        "steps": how["steps"], "guidance": how["guidance"], "seed": seed_for(rec["id"]) + number,
    }  # fmt: skip


def plan(recordings: list[dict[str, Any]], per: int, round_number: int) -> list[dict[str, Any]]:
    """`per` candidates for each recording, with seeds no earlier round used."""
    numbers = range(round_number * per, (round_number + 1) * per)
    return [request_for(rec, n) for rec in recordings for n in numbers]


def _jpeg(path: Path) -> bytes:
    out = io.BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()


def verdict(path: Path, rec: dict[str, Any], writing: Writing) -> dict[str, Any]:
    measured = pixels.still_faults(path, float(rec["depth_m"]))
    if measured:
        return {"judged": True, "passed": False, "faults": measured, "warnings": [],
                "seen": "measured, not asked"}  # fmt: skip
    try:
        with writing.tracer.span(SpanKind.STEP, f"judge {path.stem}"):
            found = judge_still(_jpeg(path), "image/jpeg", brief_for(rec), writing)
    except (AgentStoppedError, BudgetRefusedError) as exc:
        return {"judged": False, "passed": False, "faults": ["not judged"], "seen": str(exc)}
    return {"judged": True, "passed": not found.names(), "faults": found.names(),
            "warnings": found.warnings(), "seen": found.seen}  # fmt: skip


def side_by_side[T](ask: Callable[[str], T], names: Iterable[str]) -> Iterator[tuple[str, T]]:
    """`ask` about every name, JUDGES at a time; answers come as they are ready."""
    with ThreadPoolExecutor(JUDGES) as pool:
        asked = {pool.submit(copy_context().run, ask, name): name for name in names}
        for answer in as_completed(asked):
            yield asked[answer], answer.result()


def judge_all(
    pictures: dict[str, Path], recordings: list[dict[str, Any]], verdicts_path: Path,
    writing: Writing, *, one_is_enough: bool = False,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """A verdict for each picture, asked for again after a pause when the judge did not answer. With
    `one_is_enough` it is not asked again about a recording that already has an accepted one."""
    by_id = {rec["id"]: rec for rec in recordings}
    judge = {"judge": JUDGE_VERSION, "model": writing.profile.model}
    kept = json.loads(verdicts_path.read_text()) if verdicts_path.is_file() else {}

    def current(name: str) -> bool:
        row = kept.get(name, {})
        return bool(row.get("judged")) and all(row.get(k) == v for k, v in judge.items())

    for wait in (0.0, *ASK_AGAIN_S):
        missing = [name for name in pictures if not current(name)]
        if one_is_enough and wait:
            settled = {n.rsplit("-", 1)[0] for n in pictures if current(n) and kept[n]["passed"]}
            missing = [name for name in missing if name.rsplit("-", 1)[0] not in settled]
        if not missing:
            break
        time.sleep(wait)
        for name, found in side_by_side(
            lambda name: verdict(pictures[name], by_id[name.rsplit("-", 1)[0]], writing), missing
        ):
            kept[name] = judge | found
            verdicts_path.write_text(json.dumps(kept, indent=1))
    return {name: kept[name] for name in pictures}


def open_run(
    runs_root: Path, run_id: str, model: Model, limits: Limits
) -> tuple[RunStore, Writing]:
    store = RunStore(runs_root, run_id)
    store.save_record(Record(id=run_id, source_path=str(runs_root)))
    (store.root / HOSTED).write_text(model.profile.model)
    tracer = Tracer(store.events_path, run_id=run_id, record_id=run_id)
    limits = limits.model_copy(
        update={
            "llm_usd": limits.judge_usd,
            "run_retries": limits.judge_retries,
            "timeout_attempts": limits.judge_timeout_attempts,
        }
    )
    budget = _new_budget(limits, store)
    return store, Writing(model.make, model.profile, store, tracer, budget, limits)
