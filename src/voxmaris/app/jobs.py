"""The background work, as plain functions of a recording id (see `dispatch` for what runs them).

fetch    download the recording's link, check it, and queue the analysis if asked to
analyse  run `voxmaris run` on it, keep its progress up to date, and take the results in

Each job reads what it needs from the database and the files, so it can run in any process
that can reach them. Running a job twice is safe: the pipeline resumes from its own ledger.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import soundfile as sf
from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.orm import Session, sessionmaker

from voxmaris import originals
from voxmaris.app import media
from voxmaris.app.db import Recording, Status, update
from voxmaris.app.dispatch import Dispatch, Job
from voxmaris.app.settings import Settings
from voxmaris.app.storage import Storage
from voxmaris.limits import Limits
from voxmaris.paths import backgrounds_dir
from voxmaris.teaser_run import find_background
from voxmaris.tools.listen_page import SOUNDS, prepare_live, render_ahead

AUDIO = (".wav", ".flac")
BLOCK = 1 << 20
MAX_NAME = 120
PROGRESS_EVERY_S = 1.0


@dataclass(frozen=True)
class Stage:
    steps: tuple[str, ...]  # the run's step names (its event log) that belong to this stage
    label: str
    starts: float  # where the stage starts on the progress bar, with a teaser video
    starts_without_video: float


STAGES = (
    Stage(("admit", "fingerprint", "inspect"), "Checking the file", 0.0, 0.0),
    Stage(("measure_chunks",), "Finding sounds", 0.04, 0.04),
    Stage(("sections", "whales", "deliberate"), "Recognising what made them", 0.7, 0.9),
    Stage(("write_script", "dive_prompt", "dive", "narrate"),
          "Writing and narrating the teaser", 0.78, 0.97),
    Stage(("render",), "Rendering the teaser video", 0.9, 0.97),
)  # fmt: skip
SEARCH = 1  # the stage that goes chunk by chunk
LAST_WITHOUT_VIDEO = 2
PAGE_STAGE = "Preparing the listening page"
AHEAD = ".wanted-"  # a note beside a page's clips in the bucket: these clips are being rendered
AHEAD_FOR_S = 120.0  # after this long without the clips, ask again
# What a run leaves in the bucket besides its page: enough to see what it cost, how long it
# took and why, and to make it again.
RUN_RECORDS = (
    "summary.json", "run_manifest.json", "record.json", "events.jsonl", "artifacts/script.json",
    "artifacts/youtube.json", "artifacts/decision.json", "artifacts/facts.json",
    "artifacts/selections.txt", "artifacts/thumbnail.png",
)  # fmt: skip


@dataclass(frozen=True)
class Context:
    sessions: sessionmaker[Session]
    settings: Settings
    dispatch: Dispatch
    storage: Storage


def recording_key(rec_id: str, name: str) -> str:
    return f"recordings/{rec_id}/{name}"


def page_prefix(rec_id: str) -> str:
    return f"library/{rec_id}/page/"


def cover_key(rec_id: str) -> str:
    return f"library/{rec_id}/cover.jpg"


RELIEF_KEY = "library/relief.jpg"


class TooLarge(Exception):
    pass


class UnsafeLink(ValueError):
    pass


# ---- names ----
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


def _reply_name(disposition: str, url: str) -> str:
    found = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", disposition)
    raw = urllib.parse.unquote(found.group(1) if found else urllib.parse.urlparse(url).path)
    name = safe_name(raw)
    return name if name.lower().endswith(AUDIO) else name + ".wav"


# ---- bringing a file in ----
def check_link(url: str, private_ok: bool = False) -> None:
    """Refuse a link that is not http(s), or that leads to this machine or its own network."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeLink("the link must start with http:// or https://")
    if private_ok:
        return
    try:
        found = socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)
    except OSError as err:
        raise UnsafeLink(f"{parts.hostname} cannot be found") from err
    for *_, address in found:
        if not ipaddress.ip_address(address[0]).is_global:
            raise UnsafeLink("links to this machine or its local network are not allowed")


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, private_ok: bool) -> None:
        self.private_ok = private_ok

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> urllib.request.Request | None:  # fmt: skip
        check_link(newurl, self.private_ok)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def save_stream(
    blocks: Iterable[bytes], target: Path, limit: int, on_progress: Callable[[int], None]
) -> int:
    """Write `blocks` to `target` (whole, or not at all), telling `on_progress` the bytes so far
    about once a second. Raises TooLarge past `limit` bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    got, last = 0, 0.0
    try:
        with partial.open("wb") as out:
            for block in blocks:
                got += len(block)
                if got > limit:
                    raise TooLarge(f"larger than {limit / 1e9:,.0f} GB")
                out.write(block)
                if time.monotonic() - last > PROGRESS_EVERY_S:
                    last = time.monotonic()
                    on_progress(got)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return got


def _read_blocks(reply: IO[bytes]) -> Iterator[bytes]:
    while block := reply.read(BLOCK):
        yield block


def arrived(ctx: Context, rec_id: str, path: Path) -> None:
    """A file is in: check it can be read, then let it wait or queue its analysis."""
    try:
        info = sf.info(str(path))
    except (RuntimeError, sf.LibsndfileError):
        _fail(ctx, rec_id, "This is not a WAV or FLAC recording that can be read.")
        return
    found = update(
        ctx.sessions, rec_id, file_path=str(path), file_name=path.name,
        size_bytes=path.stat().st_size, duration_s=float(info.duration),
        sample_rate=int(info.samplerate), status=Status.WAITING, stage="", progress=0.0, error="",
    )  # fmt: skip
    if not found:  # removed while the file was arriving
        path.unlink(missing_ok=True)
        return
    with ctx.sessions() as session:
        rec = session.get(Recording, rec_id)
        if rec is not None and rec.analyse_on_arrival:
            queue(ctx, rec_id)


def queue(ctx: Context, rec_id: str) -> None:
    update(ctx.sessions, rec_id, status=Status.QUEUED, stage="Waiting its turn", progress=0.0,
           error="")  # fmt: skip
    ctx.dispatch("analyse", rec_id)


def _fail(ctx: Context, rec_id: str, why: str) -> None:
    update(ctx.sessions, rec_id, status=Status.FAILED, stage="", error=why)


def fetch(ctx: Context, rec_id: str) -> None:
    """Bring a recording's file in: download its link and keep it in the bucket, or take an
    upload from the bucket. Then check it (see `arrived`)."""
    with ctx.sessions() as session:
        rec = session.get(Recording, rec_id)
        if rec is None:
            return
        url, key, name = rec.source_url, rec.object_key, rec.file_name
    try:
        if url:
            target = _download(ctx, rec_id, url)
            if target is None:
                return
            key = recording_key(rec_id, target.name)
            ctx.storage.put_file(target, key)
        elif key:
            target = ctx.settings.files / rec_id / name
            ctx.storage.get_file(key, target)
        else:
            return
    except (BotoCoreError, ClientError) as err:
        _fail(ctx, rec_id, f"The recording could not be kept in the bucket: {err}")
        return
    update(ctx.sessions, rec_id, object_key=key)
    arrived(ctx, rec_id, target)


def _download(ctx: Context, rec_id: str, url: str) -> Path | None:
    """The link's file, in the recording's working folder; None if it could not be had."""
    folder = ctx.settings.files / rec_id
    opener = urllib.request.build_opener(_CheckedRedirects(ctx.settings.private_links))
    request = urllib.request.Request(url, headers={"User-Agent": "vox-maris"})  # noqa: S310
    try:
        check_link(url, ctx.settings.private_links)
        with opener.open(request, timeout=60) as reply:
            total = int(reply.headers.get("Content-Length") or 0)
            if total > ctx.settings.max_bytes:
                raise TooLarge(f"larger than {ctx.settings.max_bytes / 1e9:,.0f} GB")
            target = folder / _reply_name(reply.headers.get("Content-Disposition", ""), reply.url)

            def progress(got: int) -> None:
                share = round(got / total, 3) if total else 0.0
                update(
                    ctx.sessions, rec_id, progress=share, stage=f"Downloading: {got / 1e6:,.0f} MB"
                )

            save_stream(_read_blocks(reply), target, ctx.settings.max_bytes, progress)
    except (OSError, ValueError, TooLarge) as err:
        _fail(ctx, rec_id, f"The download failed: {err}")
        return None
    return target


# ---- the analysis ----
def progress_from_events(events: Path, chunks_total: int, video: bool) -> tuple[str, float] | None:
    """The stage a run is in and how far along it is, from the latest session of its event log;
    None before the log has a session."""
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
    rows = [r for r in rows if r.get("session_id") == starts[-1].get("session_id")]
    begun = {r.get("name") for r in rows if r.get("kind") == "step" and r.get("phase") == "start"}
    at = max((i for i, s in enumerate(STAGES) if begun & set(s.steps)), default=0)
    if not video:
        at = min(at, LAST_WITHOUT_VIDEO)
    start = STAGES[at].starts if video else STAGES[at].starts_without_video
    if at != SEARCH or not chunks_total:
        return STAGES[at].label, start
    done = sum(1 for r in rows if (r.get("kind"), r.get("name"), r.get("phase"))
               == ("tool", "find_sounds", "end"))  # fmt: skip
    nxt = STAGES[SEARCH + 1]
    width = (nxt.starts if video else nxt.starts_without_video) - start
    share = start + width * min(1.0, done / chunks_total)
    part = min(done + 1, chunks_total)
    return f"{STAGES[at].label}: part {part} of {chunks_total}", round(share, 3)


def run_command(rec: Recording, meta: Path, runs: Path) -> list[str]:
    """The `voxmaris run` command for a recording, as a person would type it."""
    cmd = [sys.executable, "-m", "voxmaris", "run", rec.file_path, f"--id={rec.id}",
           f"--runs-dir={runs}", f"--meta={meta}", f"--title={rec.place or rec.id}"]  # fmt: skip
    # without a teaser the sounds are still named and planned: the page and a later teaser need it
    return [*cmd, "--video"] if rec.make_video else [*cmd, "--plan-only"]


def failure(code: int, run_dir: Path, log: Path) -> str:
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


def video_problem(summary: dict[str, Any]) -> str:
    """The first and last line of a failed teaser's error: what failed, and the cause."""
    lines = [ln.strip() for ln in str(summary.get("video_error") or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[0] if len(lines) == 1 else f"{lines[0]} ({lines[-1][:200]})"


Command = Callable[[Recording, Path, Path], list[str]]


def analyse(ctx: Context, rec_id: str, command: Command = run_command, poll_s: float = 2.0) -> None:
    with ctx.sessions() as session:
        rec = session.get(Recording, rec_id)
        if rec is None or rec.status not in (Status.QUEUED, Status.ANALYSING):
            return  # removed, or kept for later, since it was queued
        session.expunge(rec)
    folder, run_dir = ctx.settings.files / rec_id, ctx.settings.runs / rec_id
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(rec.file_path) if rec.file_path else folder / rec.file_name
    if not source.is_file() and rec.object_key:  # this worker has no copy of it yet
        ctx.storage.get_file(rec.object_key, source)
        rec.file_path = str(source)
        update(ctx.sessions, rec_id, file_path=rec.file_path)
    meta = folder / "meta.json"
    meta.write_text(json.dumps({
        "place": rec.place, "lat": rec.lat, "lon": rec.lon, "depth_m": rec.depth_m,
        "date": rec.recorded_on, "note": rec.note,
    }))  # fmt: skip
    update(ctx.sessions, rec_id, status=Status.ANALYSING, stage=STAGES[0].label, progress=0.01)
    chunks = math.ceil((rec.duration_s or 0) / Limits.load(None).chunk_s)
    log = folder / "run.log"
    with log.open("wb") as out:
        process = subprocess.Popen(  # noqa: S603  (a list of arguments, no shell)
            command(rec, meta, ctx.settings.runs), stdout=out, stderr=subprocess.STDOUT
        )
        while process.poll() is None:
            time.sleep(poll_s)
            seen = progress_from_events(run_dir / "events.jsonl", chunks, rec.make_video)
            if seen:
                update(ctx.sessions, rec_id, stage=seen[0], progress=seen[1])
    summary = media.read_json(run_dir / "summary.json")
    if process.returncode != 0 or summary.get("status") != "completed":
        _fail(ctx, rec_id, failure(process.returncode, run_dir, log))
        return
    page(ctx, rec_id)
    if rec.make_video:
        ctx.dispatch("teaser", rec_id)


def originals_of(rec: Recording) -> list[dict[str, Any]]:
    """The original files a recording was made from; without a list, its own file is the one."""
    listed = originals.clean(rec.sources)
    if listed:
        return listed
    name = rec.file_name or Path(urllib.parse.urlparse(rec.source_url).path).name or rec.id
    return [originals.original(name, rec.source_url)]


def page(ctx: Context, rec_id: str) -> None:
    """Take what the library shows from a finished run, write its listening page with the first
    clips of each group, and open it to listeners."""
    run_dir, folder = ctx.settings.runs / rec_id, ctx.settings.files / rec_id
    if not update(ctx.sessions, rec_id, stage=PAGE_STAGE, progress=0.98):
        return
    taken = media.summarise(run_dir)
    taken["video_error"] = video_problem(media.read_json(run_dir / "summary.json"))
    soundscape = media.read_json(run_dir / "artifacts" / "soundscape.json")
    if soundscape:
        media.cover(soundscape, folder / "cover.jpg")
    with ctx.sessions() as session:
        rec = session.get(Recording, rec_id)
        found_in = originals_of(rec) if rec else []
    prepare_live(run_dir, folder / "page", home="/", found_in=found_in)
    publish_page(ctx.storage, folder, rec_id)
    ctx.storage.publish(run_dir, f"runs/{rec_id}/", only=_run_records(run_dir))
    with ctx.sessions.begin() as session:
        rec = session.get(Recording, rec_id)
        if rec is None:
            return
        for name, value in taken.items():
            # the counts come from the run; what a person typed is kept over what the run says
            if name in media.FOUND or not getattr(rec, name):
                setattr(rec, name, value)
        rec.status, rec.stage, rec.progress, rec.error = Status.READY, "", 1.0, ""


TEASER_STAGE = "Making the vertical teaser"
KILLED = (-9, 137)  # what a process killed by the system (for memory, most often) exits with
OUT_OF_MEMORY = (
    "The teaser was stopped by the system, most likely for running out of memory: give Docker "
    "more memory (Docker Desktop, Settings, Resources), then ask for the teaser again."
)
TEASER_RUN = "{}-teaser"  # the teaser's own run folder, beside the recording's
LANDSCAPE = "video-landscape.mp4"  # the analysis's own video, kept when the teaser replaces it
NO_BACKGROUND = (
    "No background clip for this place or depth yet: make one with `voxmaris nebius` "
    "(or `voxmaris backgrounds` on the Mac), then ask for the teaser again."
)


def teaser_command(rec: Recording, clip: Path, settings: Settings) -> list[str]:
    """The `voxmaris teaser` command for a recording, as a person would type it."""
    return [sys.executable, "-m", "voxmaris", "teaser", str(settings.runs / rec.id),
            f"--id={TEASER_RUN.format(rec.id)}", f"--runs-dir={settings.runs}",
            "--format=vertical", f"--background={clip}", f"--agent={settings.teaser_agent}",
            f"--title={rec.place or rec.id}",
            f"--page-url={settings.host}:{settings.port}/r/{rec.id}"]  # fmt: skip


TeaserCommand = Callable[[Recording, Path, Settings], list[str]]


def teaser(
    ctx: Context, rec_id: str, command: TeaserCommand = teaser_command,
    backgrounds: Path | None = None,
) -> None:  # fmt: skip
    """The vertical teaser on a background clip already made for the recording (never a new
    one), made the recording's video, its page published again."""
    with ctx.sessions() as session:
        rec = session.get(Recording, rec_id)
        if rec is None or rec.status != Status.READY:
            return  # removed, or not analysed yet
        session.expunge(rec)
    run_dir, folder = ctx.settings.runs / rec_id, ctx.settings.files / rec_id
    if not (run_dir / "artifacts" / "plan.json").is_file():
        return  # analysed without a video: nothing to make a teaser from
    meta = {k: v for k, v in (("place", rec.place), ("lat", rec.lat), ("lon", rec.lon),
                              ("depth_m", rec.depth_m)) if v not in (None, "")}  # fmt: skip
    clip = find_background(meta, backgrounds or backgrounds_dir(), vertical=True)
    if clip is None:
        update(ctx.sessions, rec_id, video_error=NO_BACKGROUND)
        return
    update(ctx.sessions, rec_id, stage=TEASER_STAGE, progress=0.99)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "teaser.log"
    with log.open("wb") as out:
        done = subprocess.run(  # noqa: S603  (a list of arguments, no shell)
            command(rec, clip, ctx.settings), stdout=out, stderr=subprocess.STDOUT, check=False
        )
    made = ctx.settings.runs / TEASER_RUN.format(rec_id) / "artifacts" / "video.mp4"
    if not made.is_file():
        tail = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()][-1:]
        why = "The teaser could not be made" + (f": {tail[0][:300]}" if tail else ".")
        if done.returncode in KILLED:
            why = OUT_OF_MEMORY
        update(ctx.sessions, rec_id, stage="", progress=1.0, video_error=why)
        return
    video = run_dir / "artifacts" / "video.mp4"
    if video.is_file() and not (run_dir / "artifacts" / LANDSCAPE).is_file():
        video.replace(run_dir / "artifacts" / LANDSCAPE)
    shutil.copyfile(made, video)
    page(ctx, rec_id)  # the page shows the new video
    update(ctx.sessions, rec_id, video=True, video_error="")


def publish_page(storage: Storage, folder: Path, rec_id: str) -> None:
    """A recording's listening page, with every clip rendered so far, and its cover."""
    storage.publish(folder / "page", page_prefix(rec_id))
    if (folder / "cover.jpg").is_file():
        storage.put_file(folder / "cover.jpg", cover_key(rec_id))


def _run_records(run_dir: Path) -> list[Path]:
    narration = run_dir / "artifacts" / "narration"
    return [run_dir / name for name in RUN_RECORDS] + sorted(narration.glob("*"))


def clips(ctx: Context, rec_id: str, start: str) -> None:
    """Render the next clips of a group, from sound `start` on, ahead of the listener, and put
    them in the bucket (with `start`'s own, in case it was rendered here but never put there)."""
    out = ctx.settings.files / rec_id / "page"
    rendered = out / "clips"
    try:
        before = set(rendered.glob("*"))
        render_ahead(ctx.settings.runs / rec_id, out, int(start))
        asked = {rendered / f"{start}.jpg", rendered / f"{start}.m4a"}
        ctx.storage.publish(
            out, page_prefix(rec_id), only=(set(rendered.glob("*")) - before) | asked
        )
    finally:
        ctx.storage.delete(f"{page_prefix(rec_id)}clips/{AHEAD}{start}")


def want_clips(storage: Storage, rec_id: str, start: int) -> bool:
    """Note that the clips from `start` on are wanted; False if that was noted only moments ago
    (they are being rendered), so a page asking again does not queue the same work twice."""
    note = f"{page_prefix(rec_id)}clips/{AHEAD}{start}"
    noted = storage.modified(note)
    if noted is not None and (datetime.now(UTC) - noted).total_seconds() < AHEAD_FOR_S:
        return False
    storage.write(note, b"")
    return True


def setup(ctx: Context, scope: str = "") -> None:
    """Make the map, put pages made before there was a bucket in it, and bring in the runs
    already in the runs folder: when the library is empty, or always with scope "all" (runs it
    already has are left out)."""
    relief = ctx.settings.files / "relief.jpg"
    if media.relief(ctx.settings.maps, relief) and not ctx.storage.exists(RELIEF_KEY):
        ctx.storage.put_file(relief, RELIEF_KEY)
    with ctx.sessions() as session:
        ready = [r.id for r in session.query(Recording).filter_by(status=Status.READY)]
        empty = session.query(Recording).first() is None
    for rec_id in ready:
        folder = ctx.settings.files / rec_id
        written = (folder / "page" / SOUNDS).is_file()
        if written and not ctx.storage.exists(page_prefix(rec_id) + SOUNDS):
            publish_page(ctx.storage, folder, rec_id)
    if empty or scope == "all":
        for rec_id in import_runs(ctx.sessions, ctx.settings.runs):
            ctx.dispatch("page", rec_id)


JOBS: dict[Job, Callable[..., None]] = {
    "fetch": fetch, "analyse": analyse, "page": page, "clips": clips, "setup": setup,
    "teaser": teaser,
}  # fmt: skip


def import_runs(sessions: sessionmaker[Session], runs: Path) -> list[str]:
    """Add the finished runs already in the runs folder, one per recording file (the newest run
    of it, preferring one with a video), to have their pages made. Returns the ids added."""
    best: dict[Path, Path] = {}
    for run in sorted(runs.iterdir()) if runs.is_dir() else []:
        source = Path(str(media.read_json(run / "record.json").get("source_path", "")))
        finished = media.read_json(run / "summary.json").get("status") == "completed"
        if not (finished and source.is_file() and media.listenable(run)):
            continue
        if source not in best or _rank(run) > _rank(best[source]):
            best[source] = run
    added = []
    with sessions.begin() as session:
        have = {(r.id, r.file_path) for r in session.query(Recording)}
        ids, paths = {i for i, _ in have}, {p for _, p in have}
        for source, run in sorted(best.items(), key=lambda kv: kv[1].name):
            if run.name in ids or str(source) in paths:
                continue
            info = sf.info(str(source))
            session.add(Recording(
                id=run.name, file_name=source.name, file_path=str(source),
                size_bytes=source.stat().st_size, duration_s=float(info.duration),
                sample_rate=int(info.samplerate), status=Status.QUEUED, stage=PAGE_STAGE,
                make_video=(run / "artifacts" / "video.mp4").is_file(),
            ))  # fmt: skip
            added.append(run.name)
    return added


def _rank(run: Path) -> tuple[bool, float]:
    return (run / "artifacts" / "video.mp4").is_file(), (run / "summary.json").stat().st_mtime
