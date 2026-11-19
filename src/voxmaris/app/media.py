"""What the library shows of a finished run: a cover picture of the whole recording, the counts
and groups of its sounds, and the relief map the recordings are pinned on."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from voxmaris.tools.listen_page import build_catalogue

NEEDED = ("plan.json", "soundscape.json", "sounds.json")  # what a listening page is built from
# The map: Natural Earth shaded relief of the whole world, without the polar caps.
MAP = {"west": -180.0, "east": 180.0, "north": 85.0, "south": -60.0}
# What an analysis finds, as opposed to what a person says about a recording.
FOUND = ("sounds", "named", "groups", "video", "video_error")
_RELIEF = "NE1_50M_SR_W.npy"


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def listenable(run_dir: Path) -> bool:
    return all((run_dir / "artifacts" / name).is_file() for name in NEEDED)


def cover(soundscape: dict[str, Any], path: Path) -> None:
    """The whole recording as one strip, brighter where it is louder than usual for that pitch."""
    db = np.asarray(soundscape["db"], float).T
    db = db - np.median(db, axis=1, keepdims=True)
    figure = plt.figure(figsize=(6.4, 2.4), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=-3, vmax=14,
              interpolation="bilinear")  # fmt: skip
    ax.set_axis_off()
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=100, format="png")
    plt.close(figure)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(buffer).convert("RGB").save(path, "JPEG", quality=84)


def summarise(run_dir: Path) -> dict[str, Any]:
    """The library's fields for a finished run: sounds found, their groups, named sources, the
    video, and the place and date the run was told."""
    art = run_dir / "artifacts"
    plan, summary = read_json(art / "plan.json"), read_json(run_dir / "summary.json")
    groups, _ = build_catalogue(plan, read_json(art / "sounds.json"))
    meta = plan.get("meta") or {}
    found = int(summary.get("sounds_clear", 0)) + int(summary.get("sounds_percussive", 0))
    out: dict[str, Any] = {
        "sounds": found or sum(g["total"] for g in groups),
        "named": [r["screen"] for r in plan.get("rows", []) if r.get("label")],
        "groups": [{"title": g["title"], "total": g["total"]} for g in groups],
        "video": (art / "video.mp4").is_file(),
    }
    for ours, theirs in (("place", "place"), ("recorded_on", "date"), ("note", "note")):
        if meta.get(theirs):
            out[ours] = str(meta[theirs])
    for name in ("lat", "lon", "depth_m"):
        if meta.get(name) is not None:
            out[name] = float(meta[name])
    return out


def relief(maps: Path, path: Path) -> bool:
    """Write the map picture once, from the Natural Earth relief the videos use; False when that
    is not in the data folder (the library then shows no map)."""
    if path.is_file():
        return True
    source = maps / _RELIEF
    if not source.is_file():
        return False
    world = np.load(source, mmap_mode="r")
    per = world.shape[1] / 360
    rows = slice(int((90 - MAP["north"]) * per), int((90 - MAP["south"]) * per), 4)
    cols = slice(int((MAP["west"] + 180) * per), int((MAP["east"] + 180) * per), 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(world[rows, cols])).save(path, "JPEG", quality=80)
    return True
