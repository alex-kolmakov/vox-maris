"""Collect real data from vox-maris runs into a static prototype folder: data.js, covers,
overviews, one best clip per group, and a relief map. Run with the vox-maris venv python."""

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image

from voxmaris.tools import listen_page

DATA = Path.home() / "Projects/vox-maris-data"
RUNS = DATA / "runs"
OUT = Path(sys.argv[1])
ASSETS = OUT / "assets"

# audio id -> the run whose page is the detail page, plus the station and habitat it was made at
RECORDINGS = {
    "nrs01-20160421": ("ice-still", "NOAA NRS01", "Polar, under sea ice"),
    "mars-20221015": ("monterey-still", "MBARI MARS", "Deep slope"),
    "hi01-20190215": ("maui-still", "SanctSound HI01", "Humpback sanctuary"),
    "fk01-20190404": ("reef-still", "SanctSound FK01", "Coral reef"),
    "gr01-20190520": ("grays-still", "SanctSound GR01", "Live-bottom reef"),
    "ci01-20190421": ("santarosa-still", "SanctSound CI01", "Kelp and rocky reef"),
    "fram-f5-20170215": ("t3-fram", "AWI Fram F5", "Polar, open water"),
}


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def cover(soundscape: dict, path: Path) -> None:
    db = np.asarray(soundscape["db"], float).T
    db = db - np.median(db, axis=1, keepdims=True)
    fig = plt.figure(figsize=(6.4, 2.4), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(
        db, origin="lower", aspect="auto", cmap="magma", vmin=-3, vmax=14, interpolation="bilinear"
    )
    ax.set_axis_off()
    fig.savefig(path.with_suffix(".png"), dpi=100)
    plt.close(fig)
    Image.open(path.with_suffix(".png")).convert("RGB").save(path, "JPEG", quality=84)
    path.with_suffix(".png").unlink()


def relief(path: Path) -> dict:
    """Shaded relief from -180..30 E, 0..85 N (where the recordings are), as a JPEG."""
    world = np.load(DATA / "maps/NE1_50M_SR_W.npy", mmap_mode="r")
    per = world.shape[1] / 360
    west, east, north, south = -180.0, 30.0, 85.0, 5.0
    rows = slice(int((90 - north) * per), int((90 - south) * per), 4)
    cols = slice(int((west + 180) * per), int((east + 180) * per), 4)
    Image.fromarray(np.ascontiguousarray(world[rows, cols])).save(path, "JPEG", quality=80)
    return {"west": west, "east": east, "north": north, "south": south}


def runs_of(source_name: str) -> list[dict]:
    """Every run made from a recording file with this name: the analysis history."""
    found = []
    for run in sorted(RUNS.iterdir()):
        record, summary = read(run / "record.json"), read(run / "summary.json")
        if Path(str(record.get("source_path", ""))).name != source_name or not summary:
            continue
        found.append(
            {
                "id": run.name,
                "status": summary.get("status", ""),
                "when": os_mtime(run / "summary.json"),
                "minutes": round(summary.get("session_wall_s", 0) / 60, 1),
                "usd": round(summary.get("llm_usd", 0) + summary.get("gpu_usd", 0), 3),
                "video": bool(summary.get("video")),
            }
        )
    return sorted(found, key=lambda r: -r["when"])


def os_mtime(path: Path) -> float:
    return path.stat().st_mtime


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = {"map": relief(ASSETS / "relief.jpg"), "recordings": []}
    for audio_id, (run_id, station, habitat) in RECORDINGS.items():
        run = RUNS / run_id
        art = run / "artifacts"
        plan, summary = read(art / "plan.json"), read(run / "summary.json")
        soundscape, sounds = read(art / "soundscape.json"), read(art / "sounds.json")
        source = Path(read(run / "record.json")["source_path"])
        here = ASSETS / audio_id
        here.mkdir(exist_ok=True)
        cover(soundscape, here / "cover.jpg")
        meta = plan.get("meta", {})
        named = [r["screen"] for r in plan.get("rows", []) if r.get("label")]
        groups, items = listen_page.build_catalogue(plan, sounds)
        entry = {
            "id": audio_id,
            "run": run_id,
            "station": station,
            "habitat": habitat,
            "place": meta.get("place", audio_id),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "depth_m": meta.get("depth_m"),
            "date": meta.get("date", ""),
            "note": meta.get("note", ""),
            "file": source.name,
            "format": source.suffix.lstrip(".").upper(),
            "hours": round(soundscape["times"][-1] / 3600, 2) if soundscape.get("times") else None,
            "sounds": summary.get("sounds_clear", 0) + summary.get("sounds_percussive", 0),
            "clear": summary.get("sounds_clear", 0),
            "bursts": summary.get("sounds_percussive", 0),
            "capped": bool(plan.get("capped")),
            "named": named,
            "groups": [
                {"title": g["title"], "hint": g["hint"], "total": g["total"]} for g in groups
            ],
            "runs": runs_of(source.name),
            "video": (art / "video.mp4").is_file(),
            "title": read(art / "youtube.json").get("title", ""),
            "status": "ready" if source.is_file() else "missing",
        }
        if source.is_file():
            info = sf.info(str(source))
            entry["hours"] = round(info.duration / 3600, 2)
            entry["rate"] = info.samplerate
            entry["mb"] = round(source.stat().st_size / 1e6)
            _, reader, groups, items = listen_page._prepare(run)
            fig = plt.figure(figsize=(12.0, 4.2), dpi=100)
            reader._map(fig.add_axes((0.07, 0.17, 0.91, 0.76)), ())
            listen_page._png_to_jpg(fig, here / "overview.jpg")
            plt.close(fig)
            clips = listen_page.Clips(reader, items, here)
            for n, g in enumerate(entry["groups"]):
                first = next(i for i in items if i[1] == n)
                clips.ensure(first[0])
                g["best"] = {
                    "id": first[0],
                    "t0": round(first[2], 1),
                    "len": round(first[3] - first[2], 1),
                    "hz": round(first[7]) if first[7] else None,
                }
            if entry["video"] and not (here / "video.mp4").exists():
                os.link(art / "video.mp4", here / "video.mp4")
        out["recordings"].append(entry)
        sys.stdout.write(f"{audio_id} {entry['status']} {len(entry['groups'])} groups\n")
    (OUT / "data.js").write_text("window.SEED = " + json.dumps(out, indent=1) + ";\n")


main()
