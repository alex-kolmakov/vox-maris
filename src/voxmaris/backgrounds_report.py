"""One background clip per recording, and a page to compare them.

For each finished run: the language model writes the prompt from the place and depth (real
footage of that water: ROV lights at depth, natural blue in between, a diver's camera in the
shallows), Wan 2.2 makes the clip once per prompt, and the motion check decides whether it is
kept. The page is rewritten after each clip, so it fills in while the rest are still being made.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from voxmaris.agent.writer import Writing
from voxmaris.contracts import Record
from voxmaris.limits import Limits
from voxmaris.store import RunStore
from voxmaris.teaser_run import (
    MIN_MOTION,
    Model,
    TeaserSettings,
    background_backdrop,
    motion,
    render_backdrop,
)
from voxmaris.trace import Tracer
from voxmaris.workflow import _new_budget

PAGE = "index.html"


def _meta(finished: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((finished / "artifacts" / "plan.json").read_text())["meta"]
    return meta


def make_backgrounds(
    finished: list[Path], runs_root: Path, out_id: str, settings: TeaserSettings,
    model: Model | None, limits: Limits, manifest: dict[str, Any],
) -> list[dict[str, Any]]:  # fmt: skip
    """A clip for each finished run, copied next to a report page in runs_root/out_id."""
    store = RunStore(runs_root, out_id)
    store.save_record(Record(id=out_id, source_path=str(finished[0])))
    tracer = Tracer(store.events_path, run_id=out_id, record_id=out_id)
    budget = _new_budget(limits, store)
    writing = Writing(model.make, model.profile, store, tracer, budget, limits) if model else None
    folder = store.root / "report"
    folder.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    for run in finished:
        meta = _meta(run)
        vertical = settings.shape == "vertical"
        backdrop, clip = render_backdrop(
            background_backdrop(meta, writing, vertical), meta, settings
        )
        shown = folder / f"{run.name}.mp4"
        shutil.copyfile(clip.path, shown)
        moving = motion(Path(clip.path))
        rows.append({
            "run": run.name, "meta": meta, "prompt": backdrop.prompt, "source": backdrop.source,
            "notes": backdrop.notes, "clip": shown.name, "request_sha256": clip.request_sha256,
            "generate_s": clip.generate_s, "made_now": clip.made_now,
            "motion": round(moving, 4), "moves": moving >= MIN_MOTION,
            "size": [clip.request.get("width"), clip.request.get("height")],
        })  # fmt: skip
        (folder / "report.json").write_text(
            json.dumps({"manifest": manifest, "clips": rows}, indent=1)
        )
        (folder / PAGE).write_text(page(rows, len(finished)))
    return rows


def _card(row: dict[str, Any]) -> str:
    meta, notes = row["meta"], row["notes"]
    e = html.escape
    depth = f"{float(meta.get('depth_m', 0)):,.0f} m"
    taken = f"{row['generate_s'] / 60:.0f} min on the Mac" if row["generate_s"] else "reused"
    verdict = "moves" if row["moves"] else "near-still"
    fallback = (
        "<p class=warn>The model's clip was near-still, so the fixed prompt for the depth was "
        "used instead.</p>"
        if row["source"].startswith("template, moved")
        else ""
    )
    knew = (
        f"<p><b>The water's colour, from the model:</b> {e(notes['colour'])}. "
        f"{e(notes.get('why', ''))}</p>"
        if notes.get("colour")
        else ""
    )
    unsure = f"<p><b>Unsure of:</b> {e(notes['uncertain'])}</p>" if notes.get("uncertain") else ""
    return f"""<article>
<video src="{e(row["clip"])}" autoplay loop muted playsinline></video>
<div class=text>
<h2>{e(str(meta.get("place", row["run"])))}</h2>
<p class=meta>{depth} · {e(notes.get("style", row["source"]))} footage · {e(str(meta.get("date", "")))}</p>
{knew}{unsure}{fallback}
<p class=prompt>{e(row["prompt"])}</p>
<p class=meta>motion {row["motion"]} ({verdict}) · {taken} · {row["size"][0]}&times;{row["size"][1]} · prompt from {e(row["source"])}</p>
</div></article>"""  # noqa: E501


def page(rows: list[dict[str, Any]], expected: int) -> str:
    """The report: each recording's clip beside how it was made."""
    left = expected - len(rows)
    pending = f"<p class=meta>{left} more being made; this page fills in as each is done.</p>"
    cards = "\n".join(_card(row) for row in rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark light"><title>Background clips</title>
<style>
:root{{--bg:#06101a;--panel:#0e1c2a;--ink:#e6eff6;--ink2:#93abbf;--line:#21394f;--accent:#3fd8c8;--warn:#ffcf6b}}
@media (prefers-color-scheme:light){{:root{{--bg:#edf3f4;--panel:#fff;--ink:#0b2132;--ink2:#46606f;--line:#c4d3d9;--accent:#006b7d;--warn:#8a5a00}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px 16px 64px}}
h1{{font:600 28px/1.2 Georgia,serif;margin:8px 0 4px}}
article{{display:grid;grid-template-columns:minmax(0,240px) 1fr;gap:20px;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin:16px 0}}
video{{width:100%;border-radius:8px;background:#000;display:block}}
h2{{font:600 20px Georgia,serif;margin:0 0 4px}}
p{{margin:0 0 8px;color:var(--ink2)}} b{{color:var(--ink)}}
.meta{{font:12px ui-monospace,monospace;color:var(--ink2)}}
.prompt{{border-left:3px solid var(--accent);padding-left:10px;color:var(--ink)}}
.warn{{color:var(--warn)}}
@media (max-width:640px){{article{{grid-template-columns:1fr}}video{{max-width:280px;margin:0 auto}}}}
</style></head><body><main>
<h1>Background clips, one per recording</h1>
<p>ROV footage of the water at each recording's depth, from the approved deep-sea prompt: the vehicle's own lights in black water at depth, natural blue light in between, sun rays in the shallows, where the local model adds the colour it knows the water there to have. Wan 2.2 TI2V-5B made each clip on the Mac; nothing else is in the water.</p>
{pending if left else ""}
{cards}
</main></body></html>
"""  # noqa: E501
