"""Short clips that start from accepted stills: the request for each, then the checks.

A record names its accepted still by its place in the bucket (`still`). The still already fixes
the scene, so the prompt (prompts/clips.yaml) is only about motion and the same for every clip.

Nobody has to watch a clip to catch an intruder. First the measured faults (pixels.py): a clip in
which the camera stands still is where a hand, a man and a fish appeared. Then the judge of stills
looks at frames from the whole clip, closely at the last second, because intruders come late. A
rejected clip is made again with a new seed (production.py). No picture is ever repaired.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from voxmaris import pixels
from voxmaris.agent.still_judge import JUDGE_VERSION, judge_frames, judge_still
from voxmaris.agent.writer import Writing
from voxmaris.contracts import SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.nebius_run import seed_for
from voxmaris.prompts import fingerprint, load
from voxmaris.stills import HEIGHT, WIDTH, brief_for
from voxmaris.tools.background_clip import FPS, GUIDANCE

EVERY = 8  # frames between looks, over the whole clip
LATE, EVERY_LATE = 24, 2  # and in the last second
TOGETHER = 6  # frames in one question, after the clip's first frame
CONFIRM = 2  # frames that must show a fault when looked at alone
CLIP_FAULTS = frozenset(
    {"equipment_or_people", "animal", "above_water", "wrong_light", "writing", "dark_edge_object"}
)  # the still was already checked for the rest


def plan(recordings: list[dict[str, Any]], round_number: int = 0) -> list[dict[str, Any]]:
    """One request per recording that has an accepted still, with a new seed each round."""
    how = load("clips")
    rows = []
    for rec in recordings:
        if not rec.get("still"):
            raise ValueError(f"{rec['id']}: needs an accepted still")
        rows.append({
            "name": f"{rec['id']}-{round_number}", "image": f"runs/{rec['still']}.png",
            "prompts": fingerprint("clips"), "prompt": how["motion"],
            "negative": " ".join(how["negative"].split()), "width": WIDTH, "height": HEIGHT,
            "frames": how["frames"], "steps": how["steps"], "guidance": GUIDANCE, "fps": FPS,
            "seed": seed_for(rec["id"]) + round_number,
        })  # fmt: skip
    return rows


def looks(count: int) -> list[int]:
    """Which of a clip's frames the judge sees: some of all, more of the last second, the last."""
    late = max(count - LATE, 0)
    return sorted({*range(0, count, EVERY), *range(late, count, EVERY_LATE), count - 1})


def _frames(clip: Path, folder: Path) -> list[Path]:
    subprocess.run(  # noqa: S603  (fixed argument list, no shell)
        ["ffmpeg", "-v", "error", "-i", str(clip), "-q:v", "3", f"{folder}/%04d.jpg"],  # noqa: S607
        check=True, timeout=120,
    )  # fmt: skip
    return sorted(folder.glob("*.jpg"))


def judge_clip(clip: Path, brief: dict[str, str], writing: Writing) -> dict[str, Any]:
    """The faults in a clip. The judge first sees several frames at once; where it finds a fault
    it looks at each of those frames alone, and CONFIRM of them must show it. Raises
    AgentStoppedError if it does not answer."""
    seen: dict[str, set[int]] = {}
    with tempfile.TemporaryDirectory() as folder:
        every = [path.read_bytes() for path in _frames(clip, Path(folder))]
    chosen = looks(len(every))[1:]
    flagged: list[int] = []
    for start in range(0, len(chosen), TOGETHER):
        part = chosen[start : start + TOGETHER]
        found = judge_frames([every[0], *(every[at] for at in part)], brief, writing)
        if CLIP_FAULTS.intersection(found.names()):
            flagged += part
    for at in flagged:
        for fault in judge_still(every[at], "image/jpeg", brief, writing).names():
            if fault in CLIP_FAULTS:
                seen.setdefault(fault, set()).add(at)
        if any(len(hits) >= CONFIRM for hits in seen.values()):
            break  # one confirmed fault is enough to make the clip again
    faults = sorted(fault for fault, hits in seen.items() if len(hits) >= CONFIRM)
    return {"faults": faults, "flagged": flagged,
            "frames": {f: sorted(hits) for f, hits in seen.items()}}  # fmt: skip


def check(clip: Path, rec: dict[str, Any], writing: Writing) -> dict[str, Any]:
    """Measure first; ask the judge only about a clip with no measured fault."""
    measured = pixels.clip_checks(clip)
    row = {"judge": JUDGE_VERSION, "model": writing.profile.model, "measured": measured}
    if measured["faults"]:
        return {**row, "judged": True, "passed": False, "faults": measured["faults"], "frames": {}}
    try:
        with writing.tracer.span(SpanKind.STEP, f"judge {clip.stem}"):
            found = judge_clip(clip, brief_for(rec), writing)
    except (AgentStoppedError, BudgetRefusedError) as exc:
        return {**row, "judged": False, "passed": False, "faults": ["not judged"],
                "frames": {}, "seen": str(exc)}  # fmt: skip
    return {**row, "judged": True, "passed": not found["faults"], **found}
