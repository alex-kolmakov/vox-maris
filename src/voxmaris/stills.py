"""Still pictures for the videos' first frames: draw several per recording, reject the bad ones.

  draw     one Nebius job draws a few candidates per recording (workers/stills/batch.py)
  judge    faults that can be measured are (pixels.py), then a vision model lists the others; any
           fault rejects the picture. One that could not be judged is asked about again later and
           never passes; it is not redrawn, but the other recordings go on
  redraw   recordings left with no accepted picture get new candidates, a bounded number of times
  review   a page where a person passes or fails each picture without seeing the judge's answer
  agree    how often the judge and the person agreed

`compare` draws every look in prompts/stills.yaml once per recording, in a shuffled order that the
review page does not reveal, to choose a look by a person's labels.

Every step is kept in the run folder and skipped when already done.
"""

from __future__ import annotations

import html
import io
import json
import random
import time
from base64 import b64encode
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from voxmaris import nebius_run, pixels
from voxmaris.agent.background_prompt import biome_issues, style_for, write_biome
from voxmaris.agent.still_judge import JUDGE_VERSION, judge_still
from voxmaris.agent.writer import Writing
from voxmaris.contracts import Record, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings, seed_for
from voxmaris.prompts import fill, fingerprint, load
from voxmaris.store import RunStore
from voxmaris.teaser_run import Model
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

WIDTH, HEIGHT = 704, 1280  # the clip's own size, so the video model uses the whole picture
JOB_TIMEOUT = "30m"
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


def request_for(rec: dict[str, Any], look: str, number: int) -> dict[str, Any]:
    """Candidate `number` of a recording: the same number always has the same seed."""
    how, brief = load("stills")["looks"][look], brief_for(rec)
    return {
        "name": f"{rec['id']}-{number}", "look": look, "model": how["model"],
        "prompts": fingerprint("stills"),
        "prompt": fill(how["prompt"], scene=brief["scene"], light=brief["light"]),
        "negative": negative_for(rec), "width": WIDTH, "height": HEIGHT,
        "steps": how["steps"], "guidance": how["guidance"], "seed": seed_for(rec["id"]) + number,
    }  # fmt: skip


def plan(
    recordings: list[dict[str, Any]], per: int, round_number: int, look: str = ""
) -> list[dict[str, Any]]:
    """`per` candidates for each recording, with seeds no earlier round used."""
    look = look or load("stills")["default_look"]
    numbers = range(round_number * per, (round_number + 1) * per)
    return [request_for(rec, look, n) for rec in recordings for n in numbers]


def plan_comparison(recordings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every look once per recording, shuffled so that a picture's number says nothing."""
    rows = []
    for rec in recordings:
        looks = sorted(load("stills")["looks"])
        random.Random(seed_for(rec["id"])).shuffle(looks)  # noqa: S311  (order, not security)
        rows += [request_for(rec, look, n) for n, look in enumerate(looks)]
    return rows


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


def run(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, repo: Path,
    settings: NebiusSettings, model: Model, limits: Limits, *,
    per: int, redraws: int, go: bool, watch_s: float = nebius_run.POLL_S,
    look: str = "", compare: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Draw, judge and redraw; or draw every look once. Without `go` the first job is only
    checked."""
    store, writing = open_run(runs_root, run_id, model, limits)
    settings = replace(settings, timeout=JOB_TIMEOUT)
    pictures: dict[str, Path] = {}
    verdicts: dict[str, dict[str, Any]] = {}
    waiting = recordings
    for round_number in range(1 if compare else redraws + 1):
        folder = store.root / f"round-{round_number}"
        requests = plan_comparison(waiting) if compare else plan(waiting, per, round_number, look)
        if not nebius_run.batch(
            f"{run_id}-r{round_number}", requests, folder, repo, settings, watch_s, go,
            worker="stills", suffix=".png",
        ):  # fmt: skip
            return {"planned": len(requests), "checked": True, "folder": str(folder)}
        drawn = {r["name"]: folder / f"{r['name']}.png" for r in requests}
        pictures |= drawn
        verdicts |= judge_all(drawn, recordings, store.root / "verdicts.json", writing)
        waiting = [rec for rec in waiting if _all_rejected(rec["id"], verdicts)]
        if not waiting:
            break
    page = store.root / "review.html"
    page.write_text(review_page(run_id, recordings, pictures, verdicts))
    accepted = {rec["id"]: _accepted(rec["id"], verdicts) for rec in recordings}
    result = {
        "accepted": accepted, "without_a_still": [i for i, names in accepted.items() if not names],
        "not_judged": [n for n, v in verdicts.items() if not v["judged"]],
        "stills": len(verdicts), "passed": sum(v["passed"] for v in verdicts.values()),
        "page": str(page),
    }  # fmt: skip
    (store.root / "stills.json").write_text(json.dumps(result, indent=1))
    return result


def _all_rejected(recording: str, verdicts: dict[str, dict[str, Any]]) -> bool:
    """Only then are new pictures worth paying for: a missing answer may still be a pass."""
    mine = [v for n, v in verdicts.items() if n.rsplit("-", 1)[0] == recording]
    return all(v["judged"] and not v["passed"] for v in mine)


def _accepted(recording: str, verdicts: dict[str, dict[str, Any]]) -> list[str]:
    return [n for n, v in verdicts.items() if n.rsplit("-", 1)[0] == recording and v["passed"]]


def agreement(labels: dict[str, str], verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The judge against a person's PASS/FAIL labels, on the pictures both have answered for."""
    both = [n for n in labels if n in verdicts and verdicts[n]["judged"]]

    def names(test: Callable[[bool, bool], bool]) -> list[str]:
        return [n for n in both if test(labels[n] == "PASS", verdicts[n]["passed"])]

    agreed = names(lambda person, judge: person == judge)
    return {
        "compared": len(both),
        "human_pass_rate": round(sum(labels[n] == "PASS" for n in both) / max(len(both), 1), 3),
        "agreement": round(len(agreed) / max(len(both), 1), 3),
        "judge_let_through": names(lambda person, judge: judge and not person),
        "judge_wrongly_rejected": names(lambda person, judge: person and not judge),
    }


def review_page(
    run_id: str, recordings: list[dict[str, Any]], pictures: dict[str, Path],
    verdicts: dict[str, dict[str, Any]],
) -> str:  # fmt: skip
    """One file with every picture in it. The judge's answers show only once all are labelled."""
    e = html.escape
    parts = []
    for rec in recordings:
        cards = "".join(
            f'<figure data-name="{e(n)}"><img src="data:image/jpeg;base64,'
            f'{b64encode(_jpeg(p)).decode()}" alt="{e(n)}"><figcaption>{e(n)}</figcaption>'
            '<div><button data-v="PASS">Pass</button><button data-v="FAIL">Fail</button></div>'
            f'<p class="judge" hidden>Judge: {"PASS" if verdicts[n]["passed"] else "REJECT"} '
            f"{e(', '.join(verdicts[n]['faults']).replace('_', ' '))}<br>"
            f"<small>{e(verdicts[n]['seen'])}</small></p></figure>"
            for n, p in pictures.items()
            if n.rsplit("-", 1)[0] == rec["id"]
        )
        parts.append(
            f"<section><h2>{e(rec['place'])}, {e(str(rec['depth_m']))} m</h2>"
            f"<p>{e(rec['biome'])}</p><div class=row>{cards}</div></section>"
        )
    return fill_page(PAGE, run_id, "".join(parts))


def fill_page(page: str, run_id: str, body: str) -> str:
    return (
        page.replace("@@RUN_JSON@@", json.dumps(run_id).replace("<", "\\u003c"))
        .replace("@@RUN@@", html.escape(run_id))
        .replace("@@BODY@@", body)
    )


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Stills @@RUN@@</title>
<style>
body{margin:0;background:#0b1620;color:#e6eff6;font:15px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:16px 16px 90px}section>p{color:#9db2c4}
.row{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px}
figure{margin:0;padding:10px;background:#13212e;border-radius:8px;border:2px solid transparent}
figure.PASS{border-color:#4cc38a}figure.FAIL{border-color:#e5677a}img{width:100%;border-radius:4px}
button{font:inherit;padding:6px 14px;margin:6px 6px 0 0;cursor:pointer}
footer{position:fixed;inset:auto 0 0 0;padding:12px 16px;background:#13212e}
</style></head><body><main><h1>Stills: @@RUN@@</h1>
<p>Pass or fail each picture. The judge's answers appear when all are done.</p>
@@BODY@@</main><footer><span id="count"></span> <button id="save">Save labels.json</button></footer>
<script>
const key='labels:'+@@RUN_JSON@@, figures=[...document.querySelectorAll('figure')];
let labels={};try{labels=JSON.parse(localStorage.getItem(key))||{}}catch(e){}
function show(){let done=0;for(const f of figures){const v=labels[f.dataset.name];
f.className=v||'';if(v)done++}
document.getElementById('count').textContent=done+' of '+figures.length+' labelled';
for(const p of document.querySelectorAll('.judge'))p.hidden=done<figures.length}
for(const f of figures)for(const b of f.querySelectorAll('button'))b.onclick=()=>{
labels[f.dataset.name]=b.dataset.v;try{localStorage.setItem(key,JSON.stringify(labels))}catch(e){}
show()};
document.getElementById('save').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(labels,null,1)],{type:'application/json'}));
a.download='labels.json';a.click()};show();
</script></body></html>
"""
