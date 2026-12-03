"""The web app. It answers the browser and hands every slow job to `dispatch`.

/                                  the library page
/api/recordings                    GET the library; POST to add a recording (a link, or a file)
/api/recordings/{id}               GET one; DELETE it
/api/recordings/{id}/file          PUT the bytes of an upload
/api/recordings/{id}/analyse       POST to analyse it now, or again after a failure
/media/relief.jpg, /media/{id}/cover.jpg
/r/{id}/                           its listening page: files, clips, and api/marks for its marks
"""

from __future__ import annotations

import contextlib
import shutil
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import anyio
import anyio.from_thread
import anyio.lowlevel
from anyio.lowlevel import EventLoopToken
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from voxmaris import originals
from voxmaris.app import media
from voxmaris.app.db import BUSY, COLUMNS, Recording, Status, update
from voxmaris.app.dispatch import Dispatch
from voxmaris.app.jobs import (
    PAGE_STAGE,
    RELIEF_KEY,
    TEASER_RUN,
    Context,
    UnsafeLink,
    check_link,
    cover_key,
    new_id,
    originals_of,
    page_prefix,
    queue,
    recording_key,
    safe_name,
    want_clips,
)
from voxmaris.app.settings import Settings
from voxmaris.app.storage import Storage
from voxmaris.tools.listen_page import SOUNDS, read_sounds, shared_page
from voxmaris.tools.marks import MarkStore, annotator_name, clean_mark, selection_table

PAGE_FILES = {"index.html", "data.js", "game.js"}  # small: read from the bucket and served here
PAGE_MEDIA = {"overview.png", "video.mp4"}  # large: the browser gets a signed link
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
Sounds = dict[int, dict[str, Any]]  # a page's sounds by number: what a mark is stored against


class Pages:
    """Each published listening page's sounds (what a mark is stored against, by number), read
    once from the bucket, and whether the map is there. Nothing here opens a recording."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage
        self.sounds: dict[str, Sounds] = {}
        self.has_map = False
        self.guard = threading.Lock()

    def open(self, rec_id: str) -> Sounds | None:
        """The page's sounds; None when its page is not in the bucket yet."""
        with self.guard:
            if rec_id not in self.sounds:
                text = self.storage.read(page_prefix(rec_id) + SOUNDS)
                if text is None:
                    return None
                self.sounds[rec_id] = read_sounds(text.decode())
            return self.sounds[rec_id]

    def map_is_there(self) -> bool:
        if not self.has_map:
            self.has_map = self.storage.exists(RELIEF_KEY)
        return self.has_map

    def forget(self, rec_id: str) -> None:
        with self.guard:
            self.sounds.pop(rec_id, None)


@dataclass(frozen=True)
class Services:
    """What the routes work with; one per app."""

    settings: Settings
    sessions: sessionmaker[Session]
    dispatch: Dispatch
    marks: MarkStore
    storage: Storage
    pages: Pages

    @property
    def jobs(self) -> Context:
        return Context(self.sessions, self.settings, self.dispatch, self.storage)


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def _session(request: Request) -> Iterator[Session]:
    with _services(request).sessions() as session:
        yield session


App = Annotated[Services, Depends(_services)]
Db = Annotated[Session, Depends(_session)]
RecId = Annotated[str, PathParam(pattern=r"^[a-z0-9][a-z0-9._-]{0,79}$")]


class Original(BaseModel):
    """One original file: where it starts in the uploaded audio, and where that piece starts in
    it. Its clock time is read from its name, unless `starts_at` (ISO, UTC) says."""

    name: str = Field(min_length=1, max_length=300)
    url: str = Field("", max_length=2000)
    start_s: float = Field(0.0, ge=0)
    file_offset_s: float = Field(0.0, ge=0)
    starts_at: str = Field("", max_length=40)


class NewRecording(BaseModel):
    """What the add dialog sends: what a person says about it, and where the file comes from."""

    model_config = ConfigDict(str_strip_whitespace=True)

    place: str = Field(min_length=1, max_length=200)
    station: str = Field("", max_length=120)
    habitat: str = Field("", max_length=80)
    recorded_on: str = Field("", max_length=40)
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)
    depth_m: float | None = Field(None, ge=0, le=12_000)
    note: str = Field("", max_length=2000)
    source_url: str = Field("", max_length=2000)  # a link, or else
    file_name: str = Field("", max_length=200)  # the name of the file the browser will upload
    # the original files the audio was made from, in order, when it is not one file as it came
    sources: list[Original] = Field(default_factory=list, max_length=2000)
    analyse: bool = True
    make_video: bool = True


def public(rec: Recording, marked: int = 0) -> dict[str, Any]:
    """A recording as the browser sees it: no paths on this machine."""
    out: dict[str, Any] = {c: getattr(rec, c) for c in COLUMNS if c != "file_path"}
    out["created_at"], out["updated_at"] = rec.created_at.timestamp(), rec.updated_at.timestamp()
    out["marked"] = marked
    return out


def _found(db: Session, rec_id: str) -> Recording:
    rec = db.get(Recording, rec_id)
    if rec is None:
        raise HTTPException(404, "no such recording")
    return rec


# ---- the library ----
library = APIRouter()


@library.get("/", response_class=HTMLResponse)
def library_page() -> str:
    return resources.files("voxmaris.app").joinpath("library.html").read_text()


@library.get("/media/relief.jpg")
def relief(app: App) -> RedirectResponse:
    return _to_bucket(app, RELIEF_KEY)


@library.get("/media/{rec_id}/cover.jpg")
def cover(rec_id: RecId, app: App) -> RedirectResponse:
    return _to_bucket(app, cover_key(rec_id))


def _to_bucket(app: Services, key: str, save_as: str = "") -> RedirectResponse:
    """Send the browser to a signed link for the object: media never passes through here."""
    return RedirectResponse(app.storage.link(key, save_as), 307)


@library.get("/api/recordings")
def recordings(app: App, db: Db) -> dict[str, Any]:
    answered = app.marks.answered()
    rows = db.query(Recording).order_by(Recording.created_at)
    has_map = app.pages.map_is_there()
    return {
        "recordings": [public(r, answered.get(r.id, 0)) for r in rows],
        "map": media.MAP if has_map else None,
    }


@library.post("/api/recordings", status_code=201)
def add(new: NewRecording, app: App, db: Db) -> dict[str, Any]:
    described = new.model_dump(exclude={"source_url", "file_name", "analyse", "sources"})
    described["sources"] = originals.clean([s.model_dump() for s in new.sources])
    taken = [i for (i,) in db.query(Recording.id)]
    if new.source_url:
        try:
            check_link(new.source_url, app.settings.private_links)
        except UnsafeLink as err:
            raise HTTPException(400, str(err)) from err
        rec_id = new_id(Path(urlparse(new.source_url).path).name or new.place, taken)
        arriving = {"source_url": new.source_url, "status": Status.DOWNLOADING,
                    "stage": "Downloading"}  # fmt: skip
    else:
        name = safe_name(new.file_name, "")
        if not name.lower().endswith((".wav", ".flac")):
            raise HTTPException(400, "choose a WAV or FLAC file")
        rec_id = new_id(name, taken)
        arriving = {"file_name": name, "status": Status.UPLOADING, "stage": "Uploading"}
    rec = Recording(id=rec_id, **described, **arriving, analyse_on_arrival=new.analyse)
    db.add(rec)
    db.commit()
    if new.source_url:
        app.dispatch("fetch", rec_id)
    return public(rec)


@library.get("/api/recordings/{rec_id}")
def one(rec_id: RecId, app: App, db: Db) -> dict[str, Any]:
    return public(_found(db, rec_id), app.marks.answered().get(rec_id, 0))


@library.put("/api/recordings/{rec_id}/file")
async def upload(rec_id: RecId, request: Request, app: App) -> dict[str, Any]:
    with app.sessions() as db:
        rec = _found(db, rec_id)
        if rec.status != Status.UPLOADING or rec.object_key:
            raise HTTPException(409, "this recording is not waiting for a file")
        key = recording_key(rec_id, rec.file_name)
    try:
        length = int(request.headers["content-length"])
    except (KeyError, ValueError) as err:
        raise HTTPException(411, "say how long the file is") from err
    if length > app.settings.max_bytes:
        update(app.sessions, rec_id, status=Status.FAILED, error="The file is too large.")
        raise HTTPException(413, f"the largest file is {app.settings.max_bytes / 1e9:,.0f} GB")

    def progress(got: int) -> None:
        update(app.sessions, rec_id, progress=round(got / max(length, 1), 3))

    blocks = _exactly(_blocks(request.stream(), anyio.lowlevel.current_token()), length)
    try:
        await anyio.to_thread.run_sync(app.storage.put_stream, blocks, key, progress)
    except (ClientDisconnect, CutShort, BotoCoreError, ClientError) as err:
        await anyio.to_thread.run_sync(_forget_object, app.storage, key)
        update(app.sessions, rec_id, status=Status.FAILED, stage="",
               error="The upload was cut short. Remove this and try again.")  # fmt: skip
        raise HTTPException(400, "the upload was cut short") from err
    # the fetch job takes it from the bucket, checks it, and queues its analysis if asked to
    update(app.sessions, rec_id, object_key=key, stage="Checking the file", progress=1.0)
    app.dispatch("fetch", rec_id)
    with app.sessions() as db:
        return public(_found(db, rec_id))


class CutShort(Exception):
    pass


def _exactly(blocks: Iterator[bytes], length: int) -> Iterator[bytes]:
    """The blocks, as long as together they are exactly `length` bytes long."""
    got = 0
    for block in blocks:
        got += len(block)
        if got > length:
            raise CutShort("more than the length the browser gave")
        yield block
    if got != length:
        raise CutShort(f"{got} of {length} bytes")


def _forget_object(storage: Storage, key: str) -> None:
    with contextlib.suppress(BotoCoreError, ClientError):
        storage.delete(key)


@library.post("/api/recordings/{rec_id}/analyse", status_code=202)
def analyse_now(rec_id: RecId, app: App, db: Db) -> dict[str, Any]:
    rec = _found(db, rec_id)
    if rec.status in BUSY or rec.status == Status.READY:
        raise HTTPException(409, "it is already analysed or on its way")
    if rec.object_key or (rec.file_path and Path(rec.file_path).is_file()):
        queue(app.jobs, rec_id)
    elif rec.source_url:
        update(app.sessions, rec_id, status=Status.DOWNLOADING, stage="Downloading",
               progress=0.0, error="", analyse_on_arrival=True)  # fmt: skip
        app.dispatch("fetch", rec_id)
    else:
        raise HTTPException(409, "the file is missing; remove this and add it again")
    db.expire_all()
    return public(_found(db, rec_id))


@library.delete("/api/recordings/{rec_id}", status_code=204)
def remove(rec_id: RecId, app: App, db: Db) -> Response:
    """Forget a recording, what the app made for it, and its copies in the bucket. A file the
    app did not bring in (an imported run's recording) stays where it is, and so do the marks."""
    rec = _found(db, rec_id)
    if rec.status == Status.ANALYSING:
        raise HTTPException(409, "it is being analysed; wait for it to finish")
    mine = app.settings.files / rec_id
    brought = bool(rec.object_key) or Path(rec.file_path or "/").is_relative_to(mine)
    for prefix in (f"library/{rec_id}/", f"runs/{rec_id}/", f"recordings/{rec_id}/"):
        app.storage.remove(prefix)
    if brought:
        shutil.rmtree(app.settings.runs / rec_id, ignore_errors=True)
    shutil.rmtree(app.settings.runs / TEASER_RUN.format(rec_id), ignore_errors=True)
    db.delete(rec)
    db.commit()
    app.pages.forget(rec_id)
    shutil.rmtree(mine, ignore_errors=True)
    return Response(status_code=204)


def _blocks(stream: AsyncIterator[bytes], loop: EventLoopToken) -> Iterator[bytes]:
    """The request body, block by block, for code running in another thread (the bucket's
    upload reads from threads of its own): each block is fetched on the request's event loop."""

    async def following() -> bytes:
        return await anext(stream)

    while True:
        try:
            yield anyio.from_thread.run(following, token=loop)
        except StopAsyncIteration:
            return


# ---- a recording's listening page ----
page = APIRouter(prefix="/r/{rec_id}")


def _opened(rec_id: RecId, app: App, db: Db) -> Sounds:
    """The recording's page; 404 until it is ready. A ready recording whose page is missing
    (made before pages were written by a job) has it made, and is ready again after."""
    if _found(db, rec_id).status != Status.READY:
        raise HTTPException(404, "it is not ready to listen to yet")
    sounds = app.pages.open(rec_id)
    if sounds is None:
        update(app.sessions, rec_id, status=Status.QUEUED, stage=PAGE_STAGE)
        app.dispatch("page", rec_id)
        raise HTTPException(404, "its listening page is being made; try again in a minute")
    return sounds


Page = Annotated[Sounds, Depends(_opened)]


@library.get("/r/{rec_id}")
def to_page(rec_id: RecId) -> RedirectResponse:
    return RedirectResponse(f"/r/{rec_id}/", 301)


@page.get("/")
def page_index(rec_id: RecId, app: App, _: Page) -> Response:
    return _from_bucket(app, rec_id, "index.html")


@page.get("/s/{sound}")
def shared(rec_id: RecId, sound: int, request: Request, app: App, sounds: Page) -> Response:
    """One sound's own link: the page opened on it, to ask someone what it is. Its picture is
    asked for now, so it is there for the link preview and the person opening it."""
    _sound(sounds, sound)
    if not app.storage.exists(f"{page_prefix(rec_id)}clips/{sound}.jpg") and want_clips(
        app.storage, rec_id, sound
    ):
        app.dispatch("clips", rec_id, str(sound))
    data = app.storage.read(page_prefix(rec_id) + "index.html")
    if data is None:
        raise HTTPException(404, "not found")
    base = f"{str(request.base_url).rstrip('/')}/r/{rec_id}/"
    return HTMLResponse(shared_page(data.decode(), sound, base))


@page.get("/clips/{sound}.{kind}", response_model=None)
def clip(rec_id: RecId, sound: int, kind: str, app: App, sounds: Page) -> Response:
    """A rendered clip; one not rendered yet is asked of the clips job (with the rest of its
    group after it), and the page tries again shortly."""
    if kind not in ("jpg", "m4a") or sound not in sounds:
        raise HTTPException(404, "no such clip")
    key = f"{page_prefix(rec_id)}clips/{sound}.{kind}"
    if app.storage.exists(key):
        return _to_bucket(app, key)
    if want_clips(app.storage, rec_id, sound):
        app.dispatch("clips", rec_id, str(sound))
    return Response(status_code=503, headers={"Retry-After": "2"})


@page.get("/api/marks")
def page_marks(rec_id: RecId, app: App, sounds: Page, annotator: str = "") -> dict[str, Any]:
    number = {v["key"]: str(n) for n, v in sounds.items()}
    saved = app.marks.load(rec_id, annotator_name(annotator))
    return {"marks": {number[k]: m for k, m in saved.items() if k in number}}


def _sound(sounds: Sounds, sound: int) -> dict[str, Any]:
    if sound not in sounds:
        raise HTTPException(404, "no such sound")
    return sounds[sound]


@page.put("/api/marks/{sound}", status_code=204)
def mark(
    rec_id: RecId, sound: int, app: App, sounds: Page, body: Annotated[dict[str, Any], Body()]
) -> Response:
    box = _sound(sounds, sound)
    try:
        cleaned = clean_mark(body)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    app.marks.save(rec_id, annotator_name(body.get("annotator", "")), box["key"], cleaned, box)
    return Response(status_code=204)


@page.delete("/api/marks/{sound}", status_code=204)
def unmark(rec_id: RecId, sound: int, app: App, sounds: Page, annotator: str = "") -> Response:
    app.marks.remove(rec_id, annotator_name(annotator), _sound(sounds, sound)["key"])
    return Response(status_code=204)


@page.get("/api/selections.txt")
def selections(rec_id: RecId, app: App, _: Page, annotator: str = "") -> Response:
    with app.sessions() as db:
        rec = db.get(Recording, rec_id)
        found_in = originals_of(rec) if rec else []
    text = selection_table(app.marks.table(rec_id, annotator_name(annotator)), found_in)
    return Response(text, media_type="text/tab-separated-values; charset=utf-8")


@page.get("/{name}", response_model=None)
def page_file(rec_id: RecId, name: str, app: App, _: Page, download: bool = False) -> Response:
    """The page's own small files come from here (the page reads its API from this address);
    its picture and video from the bucket."""
    if name in PAGE_MEDIA:
        save_as = f"{rec_id}-teaser.mp4" if download and name == "video.mp4" else ""
        return _to_bucket(app, page_prefix(rec_id) + name, save_as)
    if name not in PAGE_FILES:
        raise HTTPException(404, "not found")
    return _from_bucket(app, rec_id, name)


def _from_bucket(app: Services, rec_id: str, name: str) -> Response:
    data = app.storage.read(page_prefix(rec_id) + name)
    if data is None:
        raise HTTPException(404, "not found")
    kind = "text/html; charset=utf-8" if name.endswith(".html") else "text/javascript"
    return Response(data, media_type=kind)


# ---- the app ----
async def _same_origin(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Only take changes from pages this app served: no other site can add or remove
    recordings from your browser."""
    origin = request.headers.get("origin")
    if (
        request.method not in SAFE_METHODS
        and origin
        and urlparse(origin).netloc != request.headers.get("host")
    ):
        return JSONResponse({"error": "changes must come from the library page"}, 403)
    return await call_next(request)


async def _invalid(_: Request, err: Exception) -> JSONResponse:
    assert isinstance(err, RequestValidationError)  # noqa: S101  (registered for it only)
    first = err.errors()[0]
    where = ".".join(str(p) for p in first.get("loc", ())[1:])
    return JSONResponse({"error": f"{where}: {first.get('msg', 'not valid')}"}, 400)


async def _problem(_: Request, err: Exception) -> JSONResponse:
    assert isinstance(err, HTTPException)  # noqa: S101  (registered for it only)
    return JSONResponse({"error": err.detail}, err.status_code)


def create_app(
    settings: Settings, sessions: sessionmaker[Session], dispatch: Dispatch, marks: MarkStore,
    storage: Storage,
) -> FastAPI:  # fmt: skip
    app = FastAPI(title="Vox Maris library", docs_url="/api/docs", redoc_url=None)
    app.state.services = Services(settings, sessions, dispatch, marks, storage, Pages(storage))
    # Only answer to this machine's own names: no DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.middleware("http")(_same_origin)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(HTTPException, _problem)
    app.include_router(library)
    app.include_router(page)
    return app
