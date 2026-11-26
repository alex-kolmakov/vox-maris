"""A teaser in the new shape, from a finished run, without running the pipeline again.

  hook     a cold open under water: the busiest seconds, drawn as they play, then one line
  place    the water gives way to the globe, which closes in on the site; then the water opens
           out from it again
  sounds   the total, said once; then one sentence in parts, each part followed by its sound
  cta      the page

Counts per kind of sound are not said or shown: the sounds themselves stand in for them. The
background clip runs, as an endless journey forward, under everything after the map.

usage: python scripts/teaser_v2.py <finished run> <new run> <background.mp4> <script.json>
                                  [overrides.json]
script.json: {"h_hook", "m_prelude", "i_found", "r1_row", "r2_row", "r3_row", "e_cta"} -> line
overrides.json (optional): {"plan": {key: value}, "segments": {id: {key: value}},
                            "speed": Kokoro speaking speed}
Copies what the video needs from the finished run into <new run>/artifacts, narrates the script
with Kokoro (the default voice) and renders <new run>/artifacts/video.mp4.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from voxmaris.contracts import SourceRef
from voxmaris.limits import Limits
from voxmaris.runner import ToolContext
from voxmaris.tools.narrate import Narrate, NarrateInput
from voxmaris.tools.render_video import RenderInput, RenderVideo

REPO = Path(__file__).resolve().parents[1]
COPIED = ("soundscape.json", "sounds.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def new_plan(plan: dict, background: Path) -> dict:
    by_id = {s["id"]: s for s in plan["segments"]}
    hook = {
        "id": "h_hook", "kind": "hook", "words": 14, "clip": by_id["i_intro"]["clip"],
        "facts": {},
    }  # fmt: skip
    after = ["i_found", "r1_row", "r2_row", "r3_row", "e_cta"]
    return {
        **plan,
        "segments": [hook, by_id["m_prelude"], *(by_id[i] for i in after if i in by_id)],
        "chapters": [
            {"title": "Under water", "segment": "h_hook"},
            {"title": "Where", "segment": "m_prelude"},
            {"title": "What was found", "segment": "i_found"},
        ],
        "show_counts": False,
        "background": str(background),
    }


def overridden(plan: dict, overrides: dict) -> dict:
    """The plan with the overrides' plan keys replaced and their segments' keys replaced."""
    changes = overrides.get("segments", {})
    segments = [{**s, **changes.get(s["id"], {})} for s in plan["segments"]]
    return {**plan, **overrides.get("plan", {}), "segments": segments}


def main(argv: list[str]) -> int:
    finished, made, background, script_path = (Path(a) for a in argv[:4])
    overrides = json.loads(Path(argv[4]).read_text()) if len(argv) > 4 else {}
    art = made / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        shutil.copyfile(finished / "artifacts" / name, art / name)
    plan = new_plan(json.loads((finished / "artifacts" / "plan.json").read_text()), background)
    plan = overridden(plan, overrides)
    script = json.loads(script_path.read_text())
    missing = [s["id"] for s in plan["segments"] if s["id"] not in script]
    if missing:
        sys.stderr.write(f"the script has no line for: {', '.join(missing)}\n")
        return 2
    (art / "plan.json").write_text(json.dumps(plan, indent=1))
    (art / "script.json").write_text(json.dumps(script, indent=1))
    source = Path(json.loads((finished / "record.json").read_text())["source_path"])
    ctx = ToolContext(limits=Limits.load(None), artifacts_dir=art)
    narrated = Narrate().run(
        NarrateInput(
            texts=script, voice="bf_emma", regenerations=2, speed=overrides.get("speed", 0.0),
            python=str(REPO / "workers/.venv/bin/python"), worker=str(REPO / "workers/narrate.py"),
        ),
        ctx,
    ).output  # fmt: skip
    report = RenderVideo().run(
        RenderInput(
            source=SourceRef(path=str(source), sha256=sha256(source),
                             size_bytes=source.stat().st_size),
            title=str(plan.get("meta", {}).get("place", made.name)), plan="plan.json",
            script="script.json", soundscape="soundscape.json", narration=narrated,
        ),
        ctx,
    ).output  # fmt: skip
    print(report.model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
