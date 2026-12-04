"""The listening page a video points to: every sound found in a recording, best first and grouped
by type, to identify one by one. Identifying (or skipping) a sound brings in the next best one of
its group, so there is always something worth listening to until none is left. Marks and notes stay
in a local Postgres when one is running (docker compose up -d marks-db), else in the browser.

Two ways to open it, from the same files:
  build  a self-contained folder with the best sounds of each group rendered (to share or archive)
  serve  a local server that renders each sound's picture and clip when the page asks for it, so
         the queue holds the whole recording and the page can say when nothing is left

usage: python -m voxmaris.tools.listen_page build <run_dir> <out_dir> [--per-group N]
       python -m voxmaris.tools.listen_page serve <run_dir> <out_dir> [--port N]
Reads a finished run's artifacts (plan, soundscape, sounds) and the recording it names.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from bisect import bisect_left, insort
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psycopg
import soundfile as sf
from matplotlib.patches import Rectangle
from PIL import Image

from voxmaris import originals
from voxmaris.errors import PermanentError
from voxmaris.tools import render_video
from voxmaris.tools.marks import (
    MarkStore,
    PostgresMarks,
    annotator_name,
    clean_mark,
    selection_table,
    sound_key,
)

PER_GROUP = 40  # rendered ahead for each group in a shared folder
FIRST_DECK = 6  # rendered at server start for each group, so the first screen is quick
MIN_APART_S = 5.0  # near-repeats of one call wait until the distinct ones have been shown
LOW_BELOW_HZ = 250.0  # a sound's centre pitch decides which pitch group it is in
HIGH_FROM_HZ = 2000.0
PAGE = "index.html"
SOUNDS = "sounds.json"  # beside the page: what each sound's mark is stored against
DEFAULT_DSN = "postgresql://voxmaris:voxmaris@127.0.0.1:5433/voxmaris"  # pragma: allowlist secret
_CLIP = re.compile(r"^/clips/(\d+)\.(jpg|m4a)$")
SHARED = re.compile(r"^/s/(\d+)/?$")  # one sound's own link, beside the page
_PITCH = {
    "low": ("Low calls and rumbles", "Short bursts, low pitch"),
    "mid": ("Mid-pitch calls", "Short bursts, mid pitch"),
    "high": ("High whistles and chirps", "Short bursts, high pitch"),
}


class _Reader(render_video.Studio):
    """The video's own spectrogram and clip-audio code, pointed at a finished run. It skips the
    video setup (frames folder, narration) that a page has no use for."""

    def __init__(self, source: str, plan: dict[str, Any], soundscape: dict[str, Any]) -> None:
        self.inp = SimpleNamespace(source=SimpleNamespace(path=source))  # type: ignore[assignment]
        self.plan, self.sections = plan, plan["sections"]
        self.pad = render_video.CLIP_VIEW_PAD_S
        with sf.SoundFile(source) as handle:
            self.rate, self.frames = int(handle.samplerate), len(handle)
        self.total = self.frames / self.rate
        self.top = self.rate / 2 * 0.95
        edges = np.asarray(soundscape["edges"], float)
        db = np.asarray(soundscape["db"], float).T
        self.map_freqs = np.sqrt(edges[:-1] * edges[1:])
        self.map_times = np.asarray(soundscape["times"], float) / 3600
        self.map_db = db - np.median(db, axis=1, keepdims=True)
        plt.rcParams.update(
            {
                "figure.facecolor": render_video.BACKGROUND,
                "axes.facecolor": render_video.BACKGROUND,
                "text.color": render_video.TEXT,
                "axes.labelcolor": "#b8c4d2",
                "xtick.color": "#8fa1b5",
                "ytick.color": "#8fa1b5",
                "axes.edgecolor": "#33445a",
                "font.size": 11,
            }
        )


def _centre_hz(clip: dict[str, Any]) -> float:
    """Where a sound sits in pitch: the median of its measured energy (after Cortopassi 2006).
    The box edges only say where the detector looked: a call that rises to a box's top edge, or a
    box spanning the whole band, would put the sound in the wrong group."""
    measured = (clip.get("measures") or {}).get("freq_50")
    if measured:
        return float(measured)
    return float(np.sqrt(max(clip["f_lo"], 1.0) * max(clip["f_hi"], 1.0)))


def _pitch(clip: dict[str, Any]) -> str:
    centre = _centre_hz(clip)
    return "low" if centre < LOW_BELOW_HZ else "mid" if centre < HIGH_FROM_HZ else "high"


def continuous_s(row: dict[str, Any]) -> float:
    """How long a call sounds without a break: the span holding 90% of its energy, less the
    longest quiet gap inside it (two calls merged into one box are not one long call)."""
    length = (row.get("measures") or {}).get("duration_90") or row["t1"] - row["t0"]
    gap = (row.get("contour") or {}).get("gap_s") or 0.0
    return max(0.0, float(length) - float(gap))


def best_first(rows: list[dict[str, Any]], longest: bool = False) -> list[dict[str, Any]]:
    """Strongest first (or, for calls, the longest continuous first, the loudest of equals first),
    but a second detection within MIN_APART_S of one already chosen waits until every distinct
    moment has had its turn."""
    if longest:
        ranked = sorted(rows, key=lambda r: (-round(continuous_s(r), 1), -r.get("peak_db", 0.0)))
    else:
        ranked = sorted(rows, key=lambda r: -r.get("peak_db", 0.0))
    chosen: list[float] = []  # start times kept in the first pass, sorted
    first: list[dict[str, Any]] = []
    later: list[dict[str, Any]] = []
    for row in ranked:
        at = bisect_left(chosen, row["t0"])
        near = any(
            abs(chosen[i] - row["t0"]) < MIN_APART_S for i in (at - 1, at) if 0 <= i < len(chosen)
        )
        if near:
            later.append(row)
        else:
            insort(chosen, row["t0"])
            first.append(row)
    return first + later


def build_catalogue(
    plan: dict[str, Any], sounds: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[list[Any]]]:
    """Groups (what the detector named, then pitch groups of clear sounds and of short bursts) and
    every sound in them as [id, group, t0, t1, f_lo, f_hi, freq_5, freq_50, freq_95] (the last
    three are the measured pitch, null when it was not measured), in the order shown. A sound's
    id is its place in time order, so its number (and its link) stays the same when the order
    the page shows sounds in changes."""
    groups: list[dict[str, Any]] = []
    items: list[list[Any]] = []
    taken: set[tuple[float, float]] = set()

    def add(key: str, title: str, hint: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        groups.append({"key": key, "title": title, "hint": hint, "total": len(rows)})
        for row in rows:
            m = row.get("measures") or {}
            items.append(
                [len(items) + 1, len(groups) - 1, row["t0"], row["t1"], row["f_lo"], row["f_hi"],
                 m.get("freq_5"), m.get("freq_50"), m.get("freq_95")]
            )  # fmt: skip

    by_row = {s["row"]: s for s in plan["segments"] if s["kind"] == "row"}
    for number, row in enumerate(plan["rows"]):
        examples = by_row.get(number, {}).get("examples", []) if row.get("label") else []
        if examples:
            taken |= {(e["t0"], e["f_lo"]) for e in examples}
            add(f"rec{number}", row["screen"], f"{row['detail']}; examples the video played",
                list(examples))  # fmt: skip
    for kind, rows in (("clear", sounds.get("clear", [])), ("burst", sounds.get("percussive", []))):
        for pitch, titles in _PITCH.items():
            rows_here = [
                r for r in rows if _pitch(r) == pitch and (r["t0"], r["f_lo"]) not in taken
            ]
            title = titles[0 if kind == "clear" else 1]
            hint = "clear, tonal sounds" if kind == "clear" else "quick clicks, cracks and thumps"
            add(f"{kind}-{pitch}", title, hint, best_first(rows_here, longest=kind == "clear"))
    by_time = sorted(range(len(items)), key=lambda k: (items[k][2], items[k][4], items[k][1]))
    for number, k in enumerate(by_time, start=1):
        items[k][0] = number
    return groups, items


def _png_to_jpg(figure: Any, path: Path) -> None:
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=100, format="png")
    Image.open(buffer).convert("RGB").save(path, "JPEG", quality=82)


def _m4a(audio: np.ndarray, path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise PermanentError("ffmpeg is not installed")
    with tempfile.TemporaryDirectory() as scratch:
        wave = Path(scratch) / "clip.wav"
        sf.write(wave, np.clip(audio, -1, 1).astype(np.float32), render_video.AUDIO_RATE)
        subprocess.run(  # noqa: S603
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(wave), "-c:a", "aac", "-b:a", "64k",
             str(path)],
            check=True, capture_output=True, text=True,
        )  # fmt: skip


def _draw_box(ax: Any, reader: _Reader, clip: dict[str, float]) -> None:
    """The detector's selection as a dashed box, as a bioacoustics annotation tool draws it, so
    it is plain what is being identified and what the box leaves out."""
    speed = render_video.SPEED_UP if clip["f_hi"] < render_video.LOW_SOUND_HZ else 1
    start = max(0.0, clip["t0"] - render_video.CLIP_VIEW_PAD_S * speed)
    top = min(clip["f_hi"], reader.top)
    ax.add_patch(
        Rectangle((clip["t0"] - start, clip["f_lo"]), clip["t1"] - clip["t0"], top - clip["f_lo"],
                  fill=False, ls="--", lw=1.2, ec=render_video.ACCENT, clip_on=True)
    )  # fmt: skip


class Clips:
    """Renders one sound's spectrogram and audio, once; safe to call from several threads."""

    def __init__(self, reader: _Reader, items: list[list[Any]], out_dir: Path) -> None:
        self.reader, self.by_id, self.out = reader, {i[0]: i for i in items}, out_dir / "clips"
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def ensure(self, sound_id: int) -> None:
        item = self.by_id.get(sound_id)
        if item is None:
            raise PermanentError(f"no sound {sound_id}")
        picture, sound = self.out / f"{sound_id}.jpg", self.out / f"{sound_id}.m4a"
        with self.lock:
            if picture.is_file() and sound.is_file():
                return
            clip = {"t0": item[2], "t1": item[3], "f_lo": item[4], "f_hi": item[5]}
            figure = plt.figure(figsize=(6.0, 2.6), dpi=100)
            ax = figure.add_axes((0.09, 0.2, 0.88, 0.72))
            self.reader._picture(ax, clip)
            _draw_box(ax, self.reader, clip)
            _png_to_jpg(figure, picture)
            plt.close(figure)
            _m4a(self.reader._clip_audio(clip), sound)


def _first_of_each(groups: list[dict[str, Any]], items: list[list[Any]], n: int) -> list[int]:
    seen = [0] * len(groups)
    out = []
    for item in items:
        if seen[item[1]] < n:
            seen[item[1]] += 1
            out.append(item[0])
    return out


def _prepare(
    run_dir: Path,
) -> tuple[dict[str, Any], _Reader, list[dict[str, Any]], list[list[Any]]]:
    art = run_dir / "artifacts"
    plan = json.loads((art / "plan.json").read_text())
    soundscape = json.loads((art / "soundscape.json").read_text())
    sounds = json.loads((art / "sounds.json").read_text())
    source = json.loads((run_dir / "record.json").read_text())["source_path"]
    groups, items = build_catalogue(plan, sounds)
    return plan, _Reader(source, plan, soundscape), groups, items


def originals_of_run(run_dir: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    """The original files of a run analysed outside the library: those its meta lists, else
    the one file it was given."""
    listed = originals.clean(plan.get("meta", {}).get("sources"))
    if listed:
        return listed
    source = json.loads((run_dir / "record.json").read_text())["source_path"]
    return [originals.original(Path(source).name)]


def _write_page(
    run_dir: Path, out_dir: Path, plan: dict[str, Any], reader: _Reader,
    groups: list[dict[str, Any]], shown: list[list[Any]], home: str = "",
    found_in: list[dict[str, Any]] | None = None,
) -> None:  # fmt: skip
    """The page, its data and its overview picture; `shown` are the sounds the page can offer.
    `home` is the address of the library the page belongs to, if any; the top bar leads back."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(12.0, 4.2), dpi=100)
    reader._map(figure.add_axes((0.09, 0.2, 0.88, 0.72)), ())
    figure.savefig(out_dir / "overview.png", dpi=100)
    plt.close(figure)
    meta = plan.get("meta", {})
    total = sum(g["total"] for g in groups)
    data = {
        "run": run_dir.name, "groups": groups, "sounds": shown, "total": total,
        "capped": bool(plan.get("capped")), "low_hz": render_video.LOW_SOUND_HZ,
        "speed_up": render_video.SPEED_UP, "partial": len(shown) < total,
        "originals": found_in if found_in is not None else originals_of_run(run_dir, plan),
        # served by the library app: answers always go to its database, never only to a browser
        "library": bool(home),
    }  # fmt: skip
    text = json.dumps(data).replace("<", "\\u003c")
    (out_dir / "data.js").write_text(f"const DATA = {text};\n")
    rules = resources.files("voxmaris").joinpath("listen_page.js").read_text()
    (out_dir / "game.js").write_text(rules)
    video = run_dir / "artifacts" / "video.mp4"
    if video.is_file():
        shutil.copy(video, out_dir / "video.mp4")
    title = html.escape(str(meta.get("place") or run_dir.name))
    facts = " · ".join(html.escape(str(meta[k])) for k in ("date",) if k in meta) + (
        f" · {meta['depth_m']:,.0f} m deep" if "depth_m" in meta else ""
    )
    page = resources.files("voxmaris").joinpath("listen_page.html").read_text()
    found = f"{'at least ' if plan.get('capped') else ''}{total:,}"
    crumb = f'<a class="crumb" href="{html.escape(home)}">Library</a>' if home else ""
    has_video = video.is_file()
    fields = {
        "title": title, "facts": facts, "found": found, "home": html.escape(home or "#"),
        "crumb": crumb, "video": _video_block(run_dir) if has_video else "",
        "post": _post_text(run_dir) if has_video else "",
    }  # fmt: skip
    for name, value in fields.items():
        page = page.replace("{{" + name + "}}", value)
    (out_dir / PAGE).write_text(page)


def shared_page(page: str, sound: int, base: str) -> str:
    """The listening page opened on one sound, for its own link: the page's files are read from
    `base` (its folder), and a link preview shows the sound's spectrogram and asks about it."""
    found = re.search(r"<title>(.*?): listen</title>", page)
    place = found.group(1) if found else "a hydrophone recording"
    base = html.escape(base, quote=True)
    tags = (
        f'<base href="{base}">'
        f'<meta property="og:title" content="What do you think this sound is?">'
        f'<meta property="og:description" content="Recorded under water: {place}. '
        'Listen, and say what you hear.">'
        f'<meta property="og:image" content="{base}clips/{sound}.jpg">'
        '<meta name="twitter:card" content="summary_large_image">'
    )
    return page.replace("<head>", "<head>" + tags, 1)


def _video_block(run_dir: Path) -> str:
    """The teaser beside the recording's name, with a button to save it."""
    name = html.escape(f"{run_dir.name}-teaser.mp4")
    return (
        '<figure class="teaser" style="margin:0"><video controls preload="metadata" playsinline '
        'src="video.mp4"></video>'
        f'<a class="btn small" href="video.mp4?download=1" download="{name}">'
        "Download the teaser</a>"
        "</figure>"
    )


def _post_text(run_dir: Path) -> str:
    """The title and description written for posting the teaser, if there are any."""
    try:
        post = json.loads((run_dir / "artifacts" / "youtube.json").read_text())
    except (OSError, ValueError):
        return ""
    if not (isinstance(post, dict) and post.get("title")):
        return ""
    text = f"{post['title']}\n\n{post.get('description', '')}".strip()
    return (
        '<p style="margin-top:16px;font-size:14px">Text for posting the teaser</p>'
        f'<textarea readonly aria-label="Title and description">{html.escape(text)}</textarea>'
    )


def build_page(run_dir: Path, out_dir: Path, per_group: int = PER_GROUP) -> Path:
    """A self-contained folder: the best `per_group` sounds of each group, rendered."""
    plan, reader, groups, items = _prepare(run_dir)
    clips = Clips(reader, items, out_dir)
    wanted = set(_first_of_each(groups, items, per_group))
    shown = [i for i in items if i[0] in wanted]
    for done, item in enumerate(shown, start=1):
        clips.ensure(item[0])
        if done % 50 == 0:
            sys.stderr.write(f"  {done} of {len(shown)} clips\n")
    _write_page(run_dir, out_dir, plan, reader, groups, shown)
    return out_dir / PAGE


class _Handler(SimpleHTTPRequestHandler):
    clips: Clips
    store: MarkStore | None
    run: str
    sounds: dict[int, dict[str, Any]]  # what a mark is stored against, by sound number

    def _reply(self, status: int, body: bytes = b"", kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any] | None:
        try:
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(min(size, 20_000)) or b"{}")
        except (ValueError, TypeError):
            return None
        return body if isinstance(body, dict) else None

    def _api(self, method: str) -> bool:
        """Serve /api/... (the marks); False when the path is not one of these."""
        path, _, query = self.path.partition("?")
        if not path.startswith("/api/"):
            return False
        who = annotator_name(parse_qs(query).get("annotator", [""])[0])
        body: dict[str, Any] = {}
        if method == "PUT":
            sent = self._body()
            if sent is None:
                self._reply(400)
                return True
            body, who = sent, annotator_name(sent.get("annotator", who))
        if self.store is None:
            self._reply(404)
        elif method == "GET":
            self._read(self.store, path, who)
        else:
            self._write(self.store, method, path, who, body)
        return True

    def _read(self, store: MarkStore, path: str, who: str) -> None:
        if path == "/api/marks":
            keys = {v["key"]: str(i) for i, v in self.sounds.items()}
            marks = {keys[k]: m for k, m in store.load(self.run, who).items() if k in keys}
            self._reply(200, json.dumps({"marks": marks}).encode())
        elif path == "/api/selections.txt":
            text = selection_table(store.table(self.run, who)).encode()
            self._reply(200, text, "text/tab-separated-values; charset=utf-8")
        else:
            self._reply(404)

    def _write(
        self, store: MarkStore, method: str, path: str, who: str, body: dict[str, Any]
    ) -> None:
        found = re.match(r"^/api/marks/(\d+)$", path)
        if not found or int(found.group(1)) not in self.sounds:
            self._reply(404)
            return
        sound = self.sounds[int(found.group(1))]
        if method == "DELETE":
            store.remove(self.run, who, sound["key"])
            self._reply(204)
            return
        try:
            mark = clean_mark(body)
        except ValueError as err:
            self._reply(400, json.dumps({"error": str(err)}).encode())
            return
        store.save(self.run, who, sound["key"], mark, sound)
        self._reply(204)

    def do_GET(self) -> None:
        if self._api("GET"):
            return
        shared = SHARED.match(self.path.split("?")[0])
        if shared:
            page = (Path(self.directory) / PAGE).read_text()
            self._reply(
                200,
                shared_page(page, int(shared.group(1)), "/").encode(),
                "text/html; charset=utf-8",
            )
            return
        found = _CLIP.match(self.path.split("?")[0])
        if found:
            try:
                self.clips.ensure(int(found.group(1)))
            except PermanentError:
                self.send_error(404)
                return
        super().do_GET()

    def do_PUT(self) -> None:
        if not self._api("PUT"):
            self._reply(405)

    def do_DELETE(self) -> None:
        if not self._api("DELETE"):
            self._reply(405)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _marked(items: list[list[Any]], groups: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """What each sound is stored against: its key, box, measured pitch and group."""
    return {
        i[0]: {
            "key": sound_key(i[2], i[3], i[4], i[5]), "begin_s": i[2], "end_s": i[3],
            "low_hz": i[4], "high_hz": i[5], "freq_50": i[7], "sound_group": groups[i[1]]["title"],
        }
        for i in items
    }  # fmt: skip


def prepare_live(
    run_dir: Path, out_dir: Path, home: str = "", found_in: list[dict[str, Any]] | None = None
) -> tuple[Clips, dict[int, dict[str, Any]]]:
    """Write the page offering every sound and render the first few of each group. Returns the
    clips (which render the rest when asked) and what each sound's mark is stored against,
    which is also written beside the page (see `read_sounds`)."""
    plan, reader, groups, items = _prepare(run_dir)
    clips = Clips(reader, items, out_dir)
    for sound_id in _first_of_each(groups, items, FIRST_DECK):
        clips.ensure(sound_id)
    _write_page(run_dir, out_dir, plan, reader, groups, items, home, found_in)
    sounds = _marked(items, groups)
    (out_dir / SOUNDS).write_text(json.dumps(sounds))
    return clips, sounds


def read_sounds(text: str) -> dict[int, dict[str, Any]]:
    """What each sound of a written page is stored against, by its number on the page, from the
    text of its sounds file."""
    return {int(n): s for n, s in json.loads(text).items()}


def render_ahead(run_dir: Path, out_dir: Path, start: int, count: int = PER_GROUP) -> int:
    """Render up to `count` sounds of `start`'s group that are not rendered yet, from `start`
    on in the order the page offers them. Returns how many were rendered."""
    _, reader, _, items = _prepare(run_dir)
    clips = Clips(reader, items, out_dir)
    first = clips.by_id.get(start)
    if first is None:
        raise PermanentError(f"no sound {start}")
    group = [i[0] for i in items if i[1] == first[1]]
    todo = [n for n in group[group.index(start) :] if not (clips.out / f"{n}.m4a").is_file()]
    for sound_id in todo[:count]:
        clips.ensure(sound_id)
    return len(todo[:count])


def make_server(
    run_dir: Path, out_dir: Path, port: int = 8765, store: MarkStore | None = None
) -> ThreadingHTTPServer:
    """A local server for one run's page that renders the rest of the clips when the page asks,
    and keeps marks in `store` (without one, the page keeps them in the browser). Nothing leaves
    this machine."""
    clips, sounds = prepare_live(run_dir, out_dir)
    handler = type(
        "Handler", (_Handler,),
        {"clips": clips, "store": store, "run": run_dir.name, "sounds": sounds},
    )  # fmt: skip
    return ThreadingHTTPServer(("127.0.0.1", port), partial(handler, directory=str(out_dir)))


def open_store(dsn: str | None) -> MarkStore | None:
    """The database for marks, or None (with the reason on stderr) if it cannot be reached."""
    if dsn == "off":
        return None
    try:
        return PostgresMarks(dsn or os.environ.get("VOXMARIS_MARKS_DSN", DEFAULT_DSN))
    except psycopg.Error as err:
        sys.stderr.write(
            f"no marks database ({str(err).splitlines()[0]}); marks stay in the browser. "
            "Start it with: docker compose up -d marks-db\n"
        )
        return None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m voxmaris.tools.listen_page")
    parser.add_argument("mode", choices=["build", "serve"])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--per-group", type=int, default=PER_GROUP)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dsn", help="Postgres address for marks, or 'off' (default: local)")
    args = parser.parse_args(argv)
    if args.mode == "build":
        sys.stdout.write(f"{build_page(args.run_dir, args.out_dir, args.per_group)}\n")
        return 0
    server = make_server(args.run_dir, args.out_dir, args.port, open_store(args.dsn))
    sys.stdout.write(f"http://127.0.0.1:{server.server_address[1]}/{PAGE}  (Ctrl+C to stop)\n")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
