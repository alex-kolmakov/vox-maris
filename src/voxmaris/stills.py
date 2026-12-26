"""Still pictures for the videos' first frames: draw several per recording, reject the bad ones.

  draw     one Nebius job draws a few candidates per recording with Sana (workers/sana/batch.py)
  judge    a vision model lists each picture's faults; any fault rejects it, and a picture that
           could not be judged is rejected too, but is judged again next time, never redrawn
  redraw   recordings left with no accepted picture get new candidates, a bounded number of times
  review   a page where a person passes or fails each picture without seeing the judge's answer
  agree    how often the judge and the person agreed

Every step is kept in the run folder and skipped when already done.
"""

from __future__ import annotations

import html
import io
import json
from base64 import b64encode
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from voxmaris import nebius_run
from voxmaris.agent.background_prompt import biome_issues, style_for, write_biome
from voxmaris.agent.still_judge import JUDGE_VERSION, judge_still
from voxmaris.agent.writer import Writing
from voxmaris.contracts import Record
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.nebius_run import NebiusSettings, seed_for
from voxmaris.store import RunStore
from voxmaris.teaser_run import Model
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

WIDTH, HEIGHT = 704, 1280  # the clip's own size, so the video model uses the whole picture
STEPS, GUIDANCE = 20, 4.5
JOB_TIMEOUT = "30m"
LIGHT = {
    "deep": "close to the seabed, lit only by the camera's flash, pitch-black water behind",
    "blue": "dim natural blue light from far above, darker below",
    "shallow": "soft natural daylight from above",
    "dim": "dim, even green twilight with no visible source, fading to dark green",
    "ice": "dark water under sea ice that glows faintly from above",
}
# What must stay out goes here only: naming it in the prompt tends to draw it.
NEGATIVE = (
    "fish, animal, creature, starfish, sea urchin, anemone, sea cucumber, worm, crab, jellyfish, "
    "text, letters, numbers, signature, watermark, logo, border, frame, painting, drawing, "
    "illustration, cartoon, CGI, 3D render, oversaturated, neon, people, diver, hydrophone, "
    "microphone, instrument, equipment, cable, vehicle, submarine, boat, sky, deformed, blurry"
)


# At depth no daylight is left, and Sana likes to add it.
NEGATIVE_DEEP = (
    "sunlight, sun rays, sunbeams, light from above, water surface, ripples, caustics, bubbles, "
    "blue water, " + NEGATIVE
)


SURFACE = {
    "deep": "must not be visible",
    "dim": "must not be visible",
    "blue": "if visible at all, must look far away",
}


def _style(rec: dict[str, Any]) -> str:
    """The kind of water; a record can say `dim` for murky water that the depth alone would call
    blue and clear."""
    return "dim" if rec.get("dim") else style_for(rec)


def brief_for(rec: dict[str, Any]) -> dict[str, str]:
    """What the picture should show, for the prompt and for the judge."""
    style = _style(rec)
    return {
        "scene": rec["biome"].strip().rstrip("."), "light": LIGHT[style],
        "surface": SURFACE.get(style, "may be visible"),
        "coral": "allowed" if rec.get("coral") else "not allowed",
    }  # fmt: skip


def write_scenes(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, model: Model, limits: Limits
) -> list[dict[str, Any]]:
    """The agent decides for each recording whether coral or sponges belong there, with its
    reason. It also writes the scene, unless the one already there agrees with that."""
    store = RunStore(runs_root, run_id)
    store.save_record(Record(id=run_id, source_path=str(runs_root)))
    tracer = Tracer(store.events_path, run_id=run_id, record_id=run_id)
    writing = Writing(model.make, model.profile, store, tracer, _new_budget(limits, store), limits)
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
    negative = NEGATIVE_DEEP if _style(rec) in {"deep", "dim"} else NEGATIVE
    return negative if rec.get("coral") else f"coral, sponge, reef, {negative}"


def prompt_for(rec: dict[str, Any]) -> str:
    brief = brief_for(rec)
    return (
        "Realistic underwater photograph, documentary seascape photography, natural colours. "
        f"{brief['scene']}. Light: {brief['light']}."
    )


def plan(recordings: list[dict[str, Any]], per: int, round_number: int) -> list[dict[str, Any]]:
    """`per` candidates for each recording, with seeds no earlier round used."""
    return [
        {
            "name": f"{rec['id']}-{n}", "prompt": prompt_for(rec),
            "negative": negative_for(rec),
            "width": WIDTH, "height": HEIGHT, "steps": STEPS, "guidance": GUIDANCE,
            "seed": seed_for(rec["id"]) + n,
        }
        for rec in recordings
        for n in range(round_number * per, (round_number + 1) * per)
    ]  # fmt: skip


def _jpeg(path: Path) -> bytes:
    out = io.BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()


def _draw(
    run_id: str, requests: list[dict[str, Any]], folder: Path, repo: Path,
    settings: NebiusSettings, watch_s: float, go: bool,
) -> bool:  # fmt: skip
    """The job for one round and its pictures. False if it was only checked."""
    folder.mkdir(parents=True, exist_ok=True)
    asked = folder / "requests.json"
    if not asked.is_file():  # what the pictures were made from is never rewritten
        asked.write_text(json.dumps(requests, indent=1))
    wanted = [r["name"] for r in requests]
    if all((folder / f"{name}.png").is_file() for name in wanted):
        return True
    if not (folder / "job.json").is_file():
        nebius_run.check(run_id, folder, repo, settings, worker="sana")
    if not go:
        return False
    job_id = nebius_run.submit(run_id, folder, repo, settings, worker="sana")
    final = folder / "job_final.json"
    data = (
        json.loads(final.read_text())
        if final.is_file()
        else nebius_run.watch(job_id, folder, settings, watch_s)
    )
    state = str(nebius_run._find(data, ("state", "phase")) or "").upper()
    if state not in {"COMPLETED", "SUCCEEDED"}:
        raise RuntimeError(f"job {job_id} ended {state}; see {final} and `nebius ai job logs`")
    s3 = nebius_run._bucket(settings)
    for name in [*(f"{n}.png" for n in wanted), "report.json"]:
        partial = folder / f"{name}.part"
        s3.download_file(settings.bucket_name, f"runs/{run_id}/{name}", str(partial))
        partial.replace(folder / name)
    return True


def judge_all(
    pictures: dict[str, Path], briefs: dict[str, dict[str, str]], verdicts_path: Path,
    writing: Writing,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """A verdict for each picture. One that could not be judged is rejected, and asked again on
    the next run."""
    kept = json.loads(verdicts_path.read_text()) if verdicts_path.is_file() else {}
    verdicts: dict[str, dict[str, Any]] = {}
    for name, path in pictures.items():
        if (
            name in kept
            and kept[name]["judged"]
            and all(
                kept[name].get(k) == v
                for k, v in {"judge": JUDGE_VERSION, "model": writing.profile.model}.items()
            )
        ):
            verdicts[name] = kept[name]
            continue
        row: dict[str, Any] = {"judge": JUDGE_VERSION, "model": writing.profile.model}
        try:
            found = judge_still(_jpeg(path), "image/jpeg", briefs[name], writing)
            row |= {"judged": True, "passed": not found.names(), "faults": found.names(),
                    "warnings": found.warnings(),
                    "seen": found.seen}  # fmt: skip
        except (AgentStoppedError, BudgetRefusedError) as exc:
            row |= {"judged": False, "passed": False, "faults": ["not judged"], "seen": str(exc)}
        verdicts[name] = row
        verdicts_path.write_text(json.dumps({**kept, **verdicts}, indent=1))
    return verdicts


def run(
    recordings: list[dict[str, Any]], runs_root: Path, run_id: str, repo: Path,
    settings: NebiusSettings, model: Model, limits: Limits, *,
    per: int, redraws: int, go: bool, watch_s: float = nebius_run.POLL_S,
) -> dict[str, Any]:  # fmt: skip
    """Draw, judge and redraw. Without `go` the first job is only checked."""
    store = RunStore(runs_root, run_id)
    store.save_record(Record(id=run_id, source_path=str(runs_root)))
    tracer = Tracer(store.events_path, run_id=run_id, record_id=run_id)
    writing = Writing(model.make, model.profile, store, tracer, _new_budget(limits, store), limits)
    settings = replace(settings, timeout=JOB_TIMEOUT)
    pictures: dict[str, Path] = {}
    briefs: dict[str, dict[str, str]] = {}
    verdicts: dict[str, dict[str, Any]] = {}
    waiting = recordings
    for round_number in range(redraws + 1):
        folder = store.root / f"round-{round_number}"
        requests = plan(waiting, per, round_number)
        if not _draw(f"{run_id}-r{round_number}", requests, folder, repo, settings, watch_s, go):
            return {"planned": len(requests), "checked": True, "folder": str(folder)}
        by_id = {rec["id"]: rec for rec in waiting}
        for request in requests:
            name = request["name"]
            pictures[name] = folder / f"{name}.png"
            briefs[name] = brief_for(by_id[name.rsplit("-", 1)[0]])
        verdicts = judge_all(pictures, briefs, store.root / "verdicts.json", writing)
        waiting = [rec for rec in waiting if not _accepted(rec["id"], verdicts)]
        if not waiting or not all(v["judged"] for v in verdicts.values()):
            break  # a judge that did not answer is no reason to pay for new pictures
    page = store.root / "review.html"
    page.write_text(review_page(run_id, recordings, pictures, verdicts))
    result = {
        "accepted": {rec["id"]: _accepted(rec["id"], verdicts) for rec in recordings},
        "without_a_still": [rec["id"] for rec in waiting],
        "not_judged": [n for n, v in verdicts.items() if not v["judged"]],
        "stills": len(verdicts), "passed": sum(v["passed"] for v in verdicts.values()),
        "page": str(page),
    }  # fmt: skip
    (store.root / "stills.json").write_text(json.dumps(result, indent=1))
    return result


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
    return (
        _PAGE.replace("@@RUN_JSON@@", json.dumps(run_id).replace("<", "\\u003c"))
        .replace("@@RUN@@", e(run_id))
        .replace("@@BODY@@", "".join(parts))
    )


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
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
