"""Getting a recording in and analysed, in the background.

A file arrives by upload or from a link. It is checked (soundfile must read it), and then waits or
joins the queue. One recording is analysed at a time, by the same `voxmaris run` command a person
would type, in its own process; its event log says how far it has got. When it finishes, the
library takes the counts, a cover picture and the listening page from the run folder.
"""

from __future__ import annotations

import json
import math
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol

import soundfile as sf

from voxmaris.app import media
from voxmaris.app.catalogue import Catalogue, blank
from voxmaris.limits import Limits

AUDIO = (".wav", ".flac")
BLOCK = 1 << 20
MAX_NAME = 120
# The run's steps, in order, as the library names them; `None` is the chunk-by-chunk search.
STAGES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("admit", "fingerprint", "inspect"), "Checking the file"),
    (("measure_chunks",), "Finding sounds"),
    (("sections", "whales", "deliberate"), "Recognising what made them"),
    (("write_script", "dive_prompt", "dive", "narrate"), "Writing and narrating the teaser"),
    (("render",), "Rendering the teaser video"),
)
PAGE_STAGE = "Preparing the listening page"
# Where each stage starts on the progress bar, with and without a video.
_STARTS = {True: (0.0, 0.04, 0.7, 0.78, 0.9), False: (0.0, 0.04, 0.9, 0.97, 0.97)}


class Readable(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


Command = Callable[[dict[str, Any], Path, Path], list[str]]
OpenPage = Callable[[str], object]


def safe_name(raw: str, fallback: str = "recording.wav") -> str:
    """A file name that is only a name: no folders, no odd characters, not too long."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw.replace("\\", "/")).name).strip("._")
    return (name or fallback)[-MAX_NAME:]


def new_id(name: str, taken: Iterable[str]) -> str:
    """An audio id from a file name: lower case, dashes, unique in the library."""
    base = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "recording"
    used = set(taken)
    rec_id, n = base, 2
    while rec_id in used:
        rec_id, n = f"{base}-{n}", n + 1
    return rec_id


def progress_from_events(events: Path, chunks_total: int, video: bool) -> tuple[str, float] | None:
    """The stage a run is in and how far along it is, from the latest session of its event log;
    None before the log exists."""
    try:
        lines = events.read_text().splitlines()
    except OSError:
        return None
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    starts = [r for r in rows if r.get("kind") == "run" and r.get("phase") == "start"]
    if not starts:
        return None
    session = starts[-1].get("session_id")
    rows = [r for r in rows if r.get("session_id") == session]
    started = {r.get("name") for r in rows if r.get("kind") == "step" and r.get("phase") == "start"}
    at = max((i for i, (steps, _) in enumerate(STAGES) if started & set(steps)), default=0)
    if not video:
        at = min(at, 2)
    begins = _STARTS[video]
    done = sum(
        1 for r in rows
        if r.get("kind") == "tool" and r.get("name") == "find_sounds" and r.get("phase") == "end"
    )  # fmt: skip
    share = begins[at]
    if at == 1 and chunks_total:
        share += (begins[2] - begins[1]) * min(1.0, done / chunks_total)
    stage = STAGES[at][1]
    if at == 1 and chunks_total:
        stage = f"{stage}: part {min(done + 1, chunks_total)} of {chunks_total}"
    return stage, round(share, 3)


def run_command(rec: dict[str, Any], meta: Path, runs: Path) -> list[str]:
    """The `voxmaris run` command for a recording, as a person would type it."""
    cmd = [sys.executable, "-m", "voxmaris", "run", rec["file_path"], "--id", rec["id"],
           "--runs-dir", str(runs), "--meta", str(meta),
           "--title", rec["place"] or rec["id"]]  # fmt: skip
    return [*cmd, "--video"] if rec["make_video"] else cmd


def _failure(code: int, run_dir: Path, log: Path) -> str:
    """Why a run did not finish, in words a person can act on."""
    summary = media.read_json(run_dir / "summary.json")
    status, reason = summary.get("status", ""), summary.get("reason", "")
    if status == "rejected":
        return f"The file cannot be analysed: {reason or 'it failed the checks'}."
    if status == "needs_triage":
        return f"The recording is difficult ({reason}); it needs a closer look before analysis."
    try:
        tail = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()][-6:]
    except OSError:
        tail = []
    if code == 2 and any("commit your changes" in ln for ln in tail):
        return "The teaser video needs the code committed first (it records which version made it)."
    return "The analysis stopped" + (f": {tail[-1][:300]}" if tail else f" (exit code {code}).")


class Jobs:
    """Arrivals, the analysis queue, and its one worker."""

    def __init__(
        self, catalogue: Catalogue, files: Path, runs: Path, *,
        command: Command = run_command, open_page: OpenPage | None = None, poll_s: float = 2.0,
    ) -> None:  # fmt: skip
        self.catalogue, self.files, self.runs = catalogue, files, runs
        self.command, self.open_page, self.poll_s = command, open_page, poll_s
        self.queue: queue.Queue[str] = queue.Queue()
        self.chunk_s = Limits.load(None).chunk_s
        self.worker: threading.Thread | None = None
        self.after_upload: dict[str, bool] = {}  # analyse once the upload is in, by id

    def start(self) -> None:
        """Pick up where the last session left off, then start the worker."""
        for rec in self.catalogue.all():
            if rec["status"] == "uploading":
                self._fail(rec["id"], "The upload was interrupted. Remove this and add it again.")
            elif rec["status"] == "downloading":
                self.fetch(rec["id"], analyse=True)
            elif rec["status"] in ("queued", "analysing"):
                self.catalogue.update(rec["id"], status="queued", stage="Waiting its turn")
                self.queue.put(rec["id"])
        self.worker = threading.Thread(target=self._work, name="analysis", daemon=True)
        self.worker.start()

    def folder(self, rec_id: str) -> Path:
        return self.files / rec_id

    def _fail(self, rec_id: str, why: str, **values: Any) -> None:
        self.catalogue.update(rec_id, status="failed", stage="", error=why, **values)

    # ---- arrivals ----
    def receive(self, rec_id: str, stream: Readable, length: int, analyse: bool) -> None:
        """An uploaded file, `length` bytes long, read from `stream`."""
        rec = self.catalogue.get(rec_id)
        if rec is None:
            raise KeyError(rec_id)
        target = self.folder(rec_id) / rec["file_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        got, last = 0, 0.0
        with partial.open("wb") as out:
            while got < length:
                block = stream.read(min(BLOCK, length - got))
                if not block:
                    break
                out.write(block)
                got += len(block)
                if time.monotonic() - last > 1:
                    last = time.monotonic()
                    self.catalogue.update(rec_id, progress=round(got / length, 3))
        if got < length:
            partial.unlink(missing_ok=True)
            self._fail(rec_id, "The upload was cut short. Remove this and try again.")
            return
        partial.replace(target)
        self._arrived(rec_id, target, analyse)

    def fetch(self, rec_id: str, analyse: bool) -> None:
        """Download the recording's link in the background."""
        self.catalogue.update(rec_id, status="downloading", stage="Downloading", progress=0.0,
                              error="")  # fmt: skip
        threading.Thread(target=self._download, args=(rec_id, analyse), daemon=True).start()

    def _download(self, rec_id: str, analyse: bool) -> None:
        rec = self.catalogue.get(rec_id)
        if rec is None:
            return
        folder = self.folder(rec_id)
        folder.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(rec["source_url"], headers={"User-Agent": "vox-maris"})  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:  # noqa: S310
                name = _reply_name(reply.headers.get("Content-Disposition", ""), reply.url)
                total = int(reply.headers.get("Content-Length") or 0)
                target = folder / name
                partial = target.with_name(name + ".part")
                got, last = 0, 0.0
                with partial.open("wb") as out:
                    while block := reply.read(BLOCK):
                        out.write(block)
                        got += len(block)
                        if time.monotonic() - last > 1:
                            last = time.monotonic()
                            share = round(got / total, 3) if total else 0.0
                            note = f"Downloading: {got / 1e6:,.0f} MB"
                            self.catalogue.update(rec_id, progress=share, stage=note)
        except (OSError, ValueError) as err:
            self._fail(rec_id, f"The download failed: {err}")
            return
        partial.replace(target)
        self.catalogue.update(rec_id, file_name=name)
        self._arrived(rec_id, target, analyse)

    def _arrived(self, rec_id: str, path: Path, analyse: bool) -> None:
        try:
            info = sf.info(str(path))
        except (RuntimeError, sf.LibsndfileError):
            unreadable = "This is not a WAV or FLAC recording that can be read."
            self._fail(rec_id, unreadable, file_path=str(path))
            return
        self.catalogue.update(
            rec_id, file_path=str(path), size_bytes=path.stat().st_size,
            duration_s=float(info.duration), sample_rate=int(info.samplerate), progress=0.0,
            stage="", error="", status="waiting",
        )  # fmt: skip
        if analyse:
            self.enqueue(rec_id)

    def enqueue(self, rec_id: str) -> None:
        self.catalogue.update(rec_id, status="queued", stage="Waiting its turn", progress=0.0,
                              error="")  # fmt: skip
        self.queue.put(rec_id)

    # ---- the analysis ----
    def _work(self) -> None:
        while True:
            rec_id = self.queue.get()
            try:
                self.analyse(rec_id)
            except Exception as err:  # noqa: BLE001  (one recording must not stop the queue)
                self._fail(rec_id, f"Something went wrong: {err}")

    def analyse(self, rec_id: str) -> None:
        rec = self.catalogue.get(rec_id)
        if rec is None or rec["status"] != "queued":
            return  # removed, or kept for later, since it was queued
        folder, run_dir = self.folder(rec_id), self.runs / rec_id
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "meta.json"
        meta.write_text(json.dumps({
            "place": rec["place"], "lat": rec["lat"], "lon": rec["lon"],
            "depth_m": rec["depth_m"], "date": rec["recorded_on"], "note": rec["note"],
        }))  # fmt: skip
        self.catalogue.update(rec_id, status="analysing", stage=STAGES[0][1], progress=0.01)
        chunks = math.ceil((rec["duration_s"] or 0) / self.chunk_s)
        log = folder / "run.log"
        with log.open("wb") as out:
            process = subprocess.Popen(  # noqa: S603
                self.command(rec, meta, self.runs), stdout=out, stderr=subprocess.STDOUT
            )
            while process.poll() is None:
                time.sleep(self.poll_s)
                seen = progress_from_events(run_dir / "events.jsonl", chunks, rec["make_video"])
                if seen and self.catalogue.get(rec_id) is not None:
                    self.catalogue.update(rec_id, stage=seen[0], progress=seen[1])
        summary = media.read_json(run_dir / "summary.json")
        if process.returncode != 0 or summary.get("status") != "completed":
            self._fail(rec_id, _failure(process.returncode, run_dir, log))
            return
        self.finish(rec_id, run_dir)

    def finish(self, rec_id: str, run_dir: Path) -> None:
        """Take what the library shows from a finished run, and get its listening page ready."""
        self.catalogue.update(rec_id, stage=PAGE_STAGE, progress=0.98)
        found = media.summarise(run_dir)
        soundscape = media.read_json(run_dir / "artifacts" / "soundscape.json")
        if soundscape:
            media.cover(soundscape, self.folder(rec_id) / "cover.jpg")
        rec = self.catalogue.get(rec_id) or {}
        # what the person typed wins over what the run was told
        kept = {k: v for k, v in found.items() if not rec.get(k) or k not in rec}
        if self.open_page is not None:
            self.open_page(rec_id)
        self.catalogue.update(rec_id, **kept, status="ready", stage="", progress=1.0, error="")


def _reply_name(disposition: str, url: str) -> str:
    found = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", disposition)
    raw = urllib.parse.unquote(found.group(1) if found else urllib.parse.urlparse(url).path)
    name = safe_name(raw)
    return name if name.lower().endswith(AUDIO) else name + ".wav"


def import_runs(catalogue: Catalogue, runs: Path, files: Path) -> list[str]:
    """Add the finished runs already in the runs folder, one per recording file (the newest run
    of it, preferring one with a video). Returns the ids added."""
    best: dict[str, Path] = {}
    if not runs.is_dir():
        return []
    for run in runs.iterdir():
        source = Path(str(media.read_json(run / "record.json").get("source_path", "")))
        if not (run.is_dir() and source.is_file() and media.listenable(run)):
            continue
        if media.read_json(run / "summary.json").get("status") != "completed":
            continue
        rank = ((run / "artifacts" / "video.mp4").is_file(), (run / "summary.json").stat().st_mtime)
        held = best.get(str(source))
        if held is None or rank > (
            (held / "artifacts" / "video.mp4").is_file(),
            (held / "summary.json").stat().st_mtime,
        ):
            best[str(source)] = run
    have = {r["id"] for r in catalogue.all()} | {r["file_path"] for r in catalogue.all()}
    added = []
    for path, run in sorted(best.items(), key=lambda kv: kv[1].name):
        if run.name in have or path in have:
            continue
        source = Path(path)
        info = sf.info(path)
        found = media.summarise(run)
        catalogue.add(blank(
            run.name, file_name=source.name, file_path=path, size_bytes=source.stat().st_size,
            duration_s=float(info.duration),
            sample_rate=int(info.samplerate), status="ready", progress=1.0,
            make_video=found["video"], **found,
        ))  # fmt: skip
        soundscape = media.read_json(run / "artifacts" / "soundscape.json")
        if soundscape:
            media.cover(soundscape, files / run.name / "cover.jpg")
        added.append(run.name)
    return added
