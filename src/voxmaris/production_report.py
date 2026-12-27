"""What a production run cost and how long it took, for each teaser and as a whole.

Everything is read from what the run left behind: production.json, each job's states and report,
and events.jsonl. A trace is the list of steps behind one recording, each with its time and its
dollars, so it answers why this teaser cost this much and took this long.

  GPU dollars    a job's cost, divided by how long the GPU worked on each recording. Start-up and
                 model loading are divided the same way
  judge dollars  the calls made about that recording's own pictures and clips
  agent dollars  the producer's own decisions, divided equally
"""

from __future__ import annotations

import html
import json
import statistics
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

LISTS = {"still": "stills", "clip": "clips", "speech": "lines"}
KINDS = {"gpu": "Making it on the GPU", "judge": "Checking it", "assemble": "Assembling it"}


def slo() -> dict[str, float]:
    found: dict[str, float] = yaml.safe_load((files("voxmaris") / "slo.yaml").read_text())
    return found


def _owner(name: str, stage: str) -> str:
    """The recording that a file is about: reef-0 or reef.h_hook is about reef."""
    return name.split(".", maxsplit=1)[0] if stage == "speech" else name.rsplit("-", 1)[0]


def _events(path: Path) -> list[dict[str, Any]]:
    """Closed spans, with the time each began."""
    began: dict[str, float] = {}
    spans = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["phase"] == "start":
            began[event["event_id"]] = event["ts"]
        else:
            spans.append({**event, "start": began[event["event_id"]]})
    return spans


def _p95(values: list[float]) -> float:
    return (
        statistics.quantiles(values, n=20, method="inclusive")[-1]
        if len(values) > 1
        else sum(values)
    )


def _job(folder: Path, job: dict[str, Any], cost: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """The job's own line, and each recording's part of it."""
    report = json.loads((folder / job["name"] / "report.json").read_text())
    states = [
        json.loads(x) for x in (folder / job["name"] / "states.jsonl").read_text().splitlines()
    ]
    ran = next((s["at"] for s in states if s["state"] == "RUNNING"), states[0]["at"])
    worked: dict[str, float] = {}
    for name, item in report[LISTS[job["stage"]]].items():
        owner = _owner(name, job["stage"])
        worked[owner] = worked.get(owner, 0.0) + item["generate_s"]
    total = sum(worked.values())
    parts = {
        i: {"kind": "gpu", "name": f"{job['stage']} ({job['job_id']})", "start": ran,
            "seconds": s, "usd": cost * s / total}
        for i, s in worked.items()
    }  # fmt: skip
    line = {
        "name": job["name"], "job_id": job["job_id"], "gpu": report["gpu"], "usd": cost,
        "waited_s": ran - states[0]["at"], "other_s": report["total_s"] - total, "worked_s": total,
        "files": len(report[LISTS[job["stage"]]]),
    }  # fmt: skip
    return line, parts


def measure(folder: Path, job_costs: dict[str, float]) -> dict[str, Any]:
    """The run in numbers. `job_costs` is dollars by job id (see spend.Spend.jobs)."""
    state = json.loads((folder / "production.json").read_text())
    rows = state["recordings"]
    used = [i for i, r in rows.items() if r["active"] or r.get("retired")]
    traces: dict[str, list[dict[str, Any]]] = {i: [] for i in used}
    jobs, lost = [], 0.0
    for job in state["jobs"]:
        cost = job_costs.get(job["job_id"], 0.0)
        if job["state"] == "lost":
            lost += cost
            continue
        if job["state"] != "done":
            continue
        line, parts = _job(folder, job, cost)
        jobs.append(line)
        for i, part in parts.items():
            traces[i].append(part)

    spans = _events(folder / "events.jsonl")
    calls = [s for s in spans if s["kind"] == "llm"]
    judged = {s["event_id"]: s for s in spans if s["name"].startswith("judge ")}
    about = dict.fromkeys(judged, 0.0)
    for call in calls:
        if call.get("parent_id") in about:
            about[call["parent_id"]] += call.get("cost_usd", 0.0)
    for key, span in judged.items():
        owner = _owner(span["name"].removeprefix("judge "), "")
        traces[owner].append({
            "kind": "judge", "name": span["name"], "start": span["start"],
            "seconds": span["ts"] - span["start"], "usd": about[key],
        })  # fmt: skip
    for before, entry in zip(state["log"], state["log"][1:], strict=False):
        if entry["did"] == "assembled":
            traces[next(iter(entry["detail"]))].append({
                "kind": "assemble", "name": "assemble", "start": before["at"],
                "seconds": entry["at"] - before["at"], "usd": 0.0,
            })  # fmt: skip

    model_usd = sum(c.get("cost_usd", 0.0) for c in calls)
    agent_usd = model_usd - sum(about.values())
    gpu_usd = lost + sum(j["usd"] for j in jobs)
    teasers = []
    for i in used:
        steps = sorted(traces[i], key=lambda s: float(s["start"]))
        row = rows[i]
        published = row["teaser"].startswith("s3://")
        teasers.append({
            "id": i, "place": row["rec"]["place"], "published": published,
            "why_not": "" if published else row.get("retired") or "not finished",
            "tries": row["tries"], "rejected": row["rejected"],
            "minutes": sum(s["seconds"] for s in steps) / 60,
            "usd": sum(s["usd"] for s in steps) + (agent_usd + lost) / len(used),
            "steps": steps, "video": row["teaser"] if published else "",
        })  # fmt: skip
    done = [t for t in teasers if t["published"]]
    asked = sum(r["active"] for r in rows.values())
    found = {
        "asked": asked, "published": len(done), "published_share": len(done) / asked,
        "p95_minutes": _p95([t["minutes"] for t in done]),
        "median_minutes": statistics.median([t["minutes"] for t in done] or [0.0]),
        "usd_per_teaser": (gpu_usd + model_usd) / max(len(done), 1),
        "usd": gpu_usd + model_usd, "gpu_usd": gpu_usd, "judge_usd": sum(about.values()),
        "agent_usd": agent_usd,
        "agent_decisions": sum(c.get("parent_id") not in about for c in calls),
        "hours": (state["log"][-1]["at"] - state["log"][0]["at"]) / 3600,
        "sessions": len({s["session_id"] for s in spans}),
        "rejected": sum(len(r["rejected"]) for r in rows.values()),
    }  # fmt: skip
    goals = slo()
    checks = {
        "published_share": found["published_share"] >= goals["published_share"],
        "p95_minutes": bool(done) and found["p95_minutes"] <= goals["p95_minutes"],
        "usd_per_teaser": bool(done) and found["usd_per_teaser"] <= goals["usd_per_teaser"],
    }
    return {"run": folder.name, "reused_from": state.get("reused_from", ""),
            "metrics": found, "slo": goals, "slo_met": checks,
            "jobs": jobs, "teasers": teasers}  # fmt: skip


def _tile(label: str, value: str, goal: str = "", met: bool | None = None) -> str:
    mark = (
        ""
        if met is None
        else f'<p class="{"good" if met else "bad"}">{"✓ met" if met else "✗ missed"}: {goal}</p>'
    )
    return f"<div class=tile><p>{label}</p><b>{value}</b>{mark}</div>"


def _bars(teasers: list[dict[str, Any]], field: str, show: str) -> str:
    """One stacked bar per recording; `field` of every step, in the order of KINDS."""
    top = max((sum(s[field] for s in t["steps"]) for t in teasers), default=0.0) or 1.0
    scale = 60 if field == "seconds" else 1
    rows = []
    for t in teasers:
        parts = "".join(
            f'<i class={k} tabindex=0 style="width:{100 * size / top:.2f}%" '
            f'data-tip="{html.escape(t["place"])} · {label}: {show.format(size / scale)}"></i>'
            for k, label in KINDS.items()
            if (size := sum(s[field] for s in t["steps"] if s["kind"] == k)) > 0
        )
        total = sum(s[field] for s in t["steps"]) / scale
        rows.append(
            f"<div class=bar><span>{html.escape(t['place'])}</span><div>{parts}"
            f"<em>{show.format(total)}</em></div></div>"
        )
    return "".join(rows)


def dashboard(found: dict[str, Any]) -> str:
    e, m, goals, met = html.escape, found["metrics"], found["slo"], found["slo_met"]
    tiles = "".join([
        _tile("Teasers published", f"{m['published']} of {m['asked']}",
              f"at least {goals['published_share']:.0%}", met["published_share"]),
        _tile("95% took at most", f"{m['p95_minutes']:.1f} min",
              f"at most {goals['p95_minutes']} min", met["p95_minutes"]),
        _tile("Cost per published teaser", f"${m['usd_per_teaser']:.2f}",
              f"at most ${goals['usd_per_teaser']:.2f}", met["usd_per_teaser"]),
        _tile("Whole run", f"${m['usd']:.2f} · {m['hours']:.1f} h"),
        _tile("Rejected and made again", str(m["rejected"])),
        _tile("Decisions by the agent", str(m["agent_decisions"])),
    ])  # fmt: skip
    reused = f"Stills and narration were taken from {found['reused_from']}; cost and time here "
    reused += "leave them out."
    legend = "".join(f"<span><i class={k}></i>{v}</span>" for k, v in KINDS.items())
    jobs = "".join(
        f"<tr><td>{e(j['name'])}<td>{e(j['job_id'])}<td>{j['files']}<td>{j['waited_s'] / 60:.1f}"
        f"<td>{j['other_s'] / 60:.1f}<td>{j['worked_s'] / 60:.1f}<td>${j['usd']:.3f}"
        for j in found["jobs"]
    )
    traces = "".join(
        f"<details><summary>{e(t['place'])}: {e(t['why_not'] or 'published')}, "
        f"${t['usd']:.3f}, {t['minutes']:.1f} min</summary>"
        "<table><tr><th>Step<th>Seconds<th>Dollars"
        + "".join(
            f"<tr><td>{e(s['name'])}<td>{s['seconds']:.0f}<td>${s['usd']:.4f}" for s in t["steps"]
        )
        + "</table>"
        + "".join(f"<p>Rejected {e(r['name'])}: {e(', '.join(r['faults']).replace('_', ' '))}</p>"
                  for r in t["rejected"])
        + "</details>"
        for t in found["teasers"]
    )  # fmt: skip
    return (
        PAGE.replace("@@RUN@@", e(found["run"]))
        .replace("@@REUSED@@", f"<p>{e(reused)}</p>" if found["reused_from"] else "")
        .replace("@@TILES@@", tiles)
        .replace("@@LEGEND@@", legend)
        .replace("@@COST@@", _bars(found["teasers"], "usd", "${:.3f}"))
        .replace("@@TIME@@", _bars(found["teasers"], "seconds", "{:.1f} min"))
        .replace("@@JOBS@@", jobs)
        .replace("@@TRACES@@", traces)
    )


def write(folder: Path, job_costs: dict[str, float]) -> dict[str, Any]:
    """metrics.json and dashboard.html in the run's report folder."""
    found = measure(folder, job_costs)
    into = folder / "report"
    into.mkdir(exist_ok=True)
    (into / "metrics.json").write_text(json.dumps(found, indent=1))
    (into / "dashboard.html").write_text(dashboard(found))
    return found


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Production @@RUN@@</title>
<style>
:root{color-scheme:light;--page:#f6f6f4;--card:#fff;--ink:#191919;--soft:#666;--line:#e4e4e0;
--gpu:#257de0;--judge:#f47230;--assemble:#00b894;--good:#0a7a28;--bad:#b3261e}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;
--soft:#9c9c9c;--line:#333;--gpu:#338ced;--judge:#e76624;--assemble:#00a888;--good:#4cc36a;
--bad:#ff8a80}}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:20px 16px 60px}h1{font-size:22px}h2{font-size:17px}
section,.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 16px}
section{margin:14px 0;overflow-x:auto}p{margin:4px 0;color:var(--soft)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.tile b{font-size:24px;font-weight:600}.tile .good{color:var(--good)}.tile .bad{color:var(--bad)}
.legend span{margin-right:18px;color:var(--soft)}.legend i{display:inline-block;width:10px;
height:10px;border-radius:2px;margin-right:6px}
.bar{display:grid;grid-template-columns:minmax(110px,220px) 1fr;gap:12px;align-items:center;
margin:7px 0}.bar span{font-size:13px}.bar div{display:flex;gap:2px;align-items:center;
padding-right:70px}.bar i{height:16px;flex:none;box-sizing:border-box}
.bar i:last-of-type{border-radius:0 4px 4px 0}.bar em{font-style:normal;font-size:13px;
color:var(--soft);margin-left:6px;white-space:nowrap}
i.gpu{background:var(--gpu)}i.judge{background:var(--judge)}i.assemble{background:var(--assemble)}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--line)}
details{padding:7px 0;border-bottom:1px solid var(--line)}summary{cursor:pointer}
#tip{position:fixed;display:none;background:var(--ink);color:var(--card);padding:5px 9px;
border-radius:6px;font-size:13px;pointer-events:none;max-width:260px}
</style></head><body><main><h1>Production run @@RUN@@</h1>@@REUSED@@<div class=tiles>@@TILES@@</div>
<section><h2>Cost of each recording, rejected tries included</h2><div class=legend>@@LEGEND@@</div>
@@COST@@</section>
<section><h2>Time worked on each recording</h2><p>Waiting for a machine and loading models is in the
jobs table.</p><div class=legend>@@LEGEND@@</div>@@TIME@@</section>
<section><h2>GPU jobs</h2><table><tr><th>Job<th>Nebius id<th>Files<th>Waited, min
<th>Loading and saving, min<th>Worked, min<th>Cost</tr>@@JOBS@@</table></section>
<section><h2>Trace of each recording</h2><p>Open one to see every step, its time and its cost.</p>
@@TRACES@@</section></main><div id=tip role=status></div><script>
const tip=document.getElementById('tip');
function show(t,x,y){tip.textContent=t.dataset.tip;tip.style.display='block';
tip.style.left=Math.min(x+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(y+14)+'px'}
for(const t of document.querySelectorAll('.bar i')){
t.onpointermove=e=>show(t,e.clientX,e.clientY);
t.onfocus=()=>{const r=t.getBoundingClientRect();show(t,r.left,r.bottom)};
t.onpointerleave=t.onblur=()=>tip.style.display='none'}
</script></body></html>
"""
