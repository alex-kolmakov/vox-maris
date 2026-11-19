"""The app's local web server.

/                      the library (one page; it reads the API below)
/api/recordings        GET the library; POST to add a recording (a link, or a file to upload)
/api/recordings/<id>   GET one; DELETE it
/api/recordings/<id>/file     PUT the uploaded file's bytes
/api/recordings/<id>/analyse  POST to analyse it now (or again, after a failure)
/media/...             the map and each recording's cover picture
/r/<id>/               the recording's listening page, its clips and its marks (api/marks...)
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from datetime import datetime
from functools import partial
from http.server import ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from voxmaris.app import media
from voxmaris.app.catalogue import BUSY, DESCRIBED, NUMBERS, Catalogue, blank
from voxmaris.app.jobs import Jobs, new_id, safe_name
from voxmaris.errors import PermanentError
from voxmaris.tools.listen_page import Clips, _Handler, prepare_live
from voxmaris.tools.marks import MarkStore

_ID = r"([a-z0-9][a-z0-9._-]{0,80})"
_PAGE = re.compile(rf"^/r/{_ID}(/.*)?$")
_ONE = re.compile(rf"^/api/recordings/{_ID}(/file|/analyse)?$")
_COVER = re.compile(rf"^/media/{_ID}/cover\.jpg$")
MAX_TEXT = {"place": 200, "station": 120, "habitat": 80, "recorded_on": 40, "note": 2000}


class Pages:
    """Each ready recording's listening page, written the first time it is opened."""

    def __init__(self, runs: Path, files: Path) -> None:
        self.runs, self.files = runs, files
        self.ready: dict[str, tuple[Clips, dict[int, dict[str, Any]]]] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.guard = threading.Lock()

    def folder(self, rec_id: str) -> Path:
        return self.files / rec_id / "page"

    def open(self, rec_id: str) -> tuple[Clips, dict[int, dict[str, Any]]]:
        with self.guard:
            lock = self.locks.setdefault(rec_id, threading.Lock())
        with lock:
            if rec_id not in self.ready:
                self.ready[rec_id] = prepare_live(self.runs / rec_id, self.folder(rec_id), "/")
            return self.ready[rec_id]

    def forget(self, rec_id: str) -> None:
        with self.guard:
            self.ready.pop(rec_id, None)


def public(rec: dict[str, Any], marked: int = 0) -> dict[str, Any]:
    """A recording as the page sees it: no paths on this machine."""
    out = {k: v for k, v in rec.items() if k not in ("file_path",)}
    for key in ("created_at", "updated_at"):
        if isinstance(out.get(key), datetime):
            out[key] = out[key].timestamp()
    out["marked"] = marked
    return out


def described(body: dict[str, Any]) -> dict[str, Any]:
    """The fields a person may set, cleaned: text trimmed and capped, numbers as numbers."""
    out: dict[str, Any] = {}
    for key in DESCRIBED:
        value = body.get(key)
        if key in NUMBERS:
            try:
                out[key] = None if value in (None, "") else float(value)
            except (TypeError, ValueError) as err:
                raise ValueError(f"{key} must be a number") from err
        else:
            out[key] = str(value or "").strip()[: MAX_TEXT[key]]
    if out["lat"] is not None and not -90 <= out["lat"] <= 90:
        raise ValueError("latitude must be between -90 and 90")
    if out["lon"] is not None and not -180 <= out["lon"] <= 180:
        raise ValueError("longitude must be between -180 and 180")
    if not out["place"]:
        raise ValueError("say where it was recorded")
    return out


class _AppHandler(_Handler):
    catalogue: Catalogue
    jobs: Jobs
    pages: Pages
    files: Path

    def _json(self, status: int, body: Any) -> None:
        self._reply(status, json.dumps(body, default=str).encode())

    def _problem(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    # ---- the listening pages under /r/<id>/ ----
    def _page(self) -> bool | None:
        """Point a request under /r/<id>/ at that recording's page. None: not such a request;
        True: answered here; False: rewritten for the listening page to serve."""
        path, sep, query = self.path.partition("?")
        found = _PAGE.match(path)
        if found is None:
            return None
        rec = self.catalogue.get(found.group(1))
        if rec is None or rec["status"] != "ready":
            self.send_error(404, "No such recording, or it is not ready to listen to yet")
            return True
        if found.group(2) is None:
            self.send_response(301)
            self.send_header("Location", f"{path}/{sep}{query}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        try:
            self.clips, self.sounds = self.pages.open(rec["id"])
        except (PermanentError, OSError, ValueError, KeyError) as err:
            self.send_error(500, f"The listening page could not be made: {err}")
            return True
        self.run, self.directory = rec["id"], str(self.pages.folder(rec["id"]))
        self.path = found.group(2) + sep + query
        return False

    # ---- the library ----
    def _library(self, method: str) -> bool:
        path = self.path.partition("?")[0]
        if method == "GET" and path in ("/", "/index.html"):
            page = resources.files("voxmaris.app").joinpath("library.html").read_bytes()
            self._reply(200, page, "text/html; charset=utf-8")
            return True
        if method == "GET" and path == "/media/relief.jpg":
            return self._file(self.files / "relief.jpg", "image/jpeg")
        cover = _COVER.match(path)
        if method == "GET" and cover:
            return self._file(self.files / cover.group(1) / "cover.jpg", "image/jpeg")
        if path == "/api/recordings":
            if method == "GET":
                self._list()
            elif method == "POST":
                self._add()
            else:
                self._problem(405, "not allowed")
            return True
        one = _ONE.match(path)
        if one is None:
            return False
        self._one(method, one.group(1), one.group(2) or "")
        return True

    def _file(self, path: Path, kind: str) -> bool:
        if not path.is_file():
            self.send_error(404)
            return True
        self._reply(200, path.read_bytes(), kind)
        return True

    def _list(self) -> None:
        marked = self.catalogue.marked()
        rows = [public(r, marked.get(r["id"], 0)) for r in self.catalogue.all()]
        has_map = (self.files / "relief.jpg").is_file()
        self._json(200, {"recordings": rows, "map": media.MAP if has_map else None})

    def _add(self) -> None:
        body = self._body()
        if body is None:
            self._problem(400, "send JSON")
            return
        try:
            fields = described(body)
        except ValueError as err:
            self._problem(400, str(err))
            return
        link = str(body.get("source_url") or "").strip()
        analyse, video = bool(body.get("analyse", True)), bool(body.get("make_video", True))
        taken = [r["id"] for r in self.catalogue.all()]
        if link:
            if urlparse(link).scheme not in ("http", "https") or not urlparse(link).netloc:
                self._problem(400, "the link must start with http:// or https://")
                return
            rec_id = new_id(Path(urlparse(link).path).name or fields["place"], taken)
            self.catalogue.add(blank(rec_id, **fields, source_url=link, make_video=video,
                                     status="downloading", stage="Downloading"))  # fmt: skip
            self.jobs.fetch(rec_id, analyse)
        else:
            name = safe_name(str(body.get("file_name") or ""), "")
            if not name.lower().endswith((".wav", ".flac")):
                self._problem(400, "choose a WAV or FLAC file")
                return
            rec_id = new_id(name, taken)
            self.catalogue.add(blank(rec_id, **fields, file_name=name, make_video=video,
                                     status="uploading", stage="Uploading"))  # fmt: skip
            self.jobs.after_upload[rec_id] = analyse
        self._json(201, public(self.catalogue.get(rec_id) or {}))

    def _one(self, method: str, rec_id: str, action: str) -> None:
        rec = self.catalogue.get(rec_id)
        if rec is None:
            self._problem(404, "no such recording")
        elif action == "" and method == "GET":
            self._json(200, public(rec, self.catalogue.marked().get(rec_id, 0)))
        elif action == "" and method == "DELETE":
            self._remove(rec)
        elif action == "/file" and method == "PUT":
            self._upload(rec)
        elif action == "/analyse" and method == "POST":
            self._analyse(rec)
        else:
            self._problem(405, "not allowed")

    def _upload(self, rec: dict[str, Any]) -> None:
        if rec["status"] != "uploading":
            self._problem(409, "this recording is not waiting for a file")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._problem(411, "say how long the file is")
            return
        analyse = self.jobs.after_upload.pop(rec["id"], True)
        self.jobs.receive(rec["id"], self.rfile, length, analyse)
        self._json(200, public(self.catalogue.get(rec["id"]) or rec))

    def _analyse(self, rec: dict[str, Any]) -> None:
        if rec["status"] in BUSY or rec["status"] == "ready":
            self._problem(409, "it is already analysed or on its way")
            return
        if rec["file_path"] and Path(rec["file_path"]).is_file():
            self.jobs.enqueue(rec["id"])
        elif rec["source_url"]:
            self.jobs.fetch(rec["id"], analyse=True)
        else:
            self._problem(409, "the file is missing; remove this and add it again")
            return
        self._json(202, public(self.catalogue.get(rec["id"]) or rec))

    def _remove(self, rec: dict[str, Any]) -> None:
        """Forget a recording and the files the app made for it. A file the app did not bring in
        (an imported run's recording) stays where it is, and so do the marks."""
        if rec["status"] == "analysing":
            self._problem(409, "it is being analysed; wait for it to finish")
            return
        self.catalogue.remove(rec["id"])
        self.pages.forget(rec["id"])
        mine = self.files / rec["id"]
        if rec["file_path"] and Path(rec["file_path"]).is_relative_to(mine):
            shutil.rmtree(self.jobs.runs / rec["id"], ignore_errors=True)
        shutil.rmtree(mine, ignore_errors=True)
        self._reply(204)

    # ---- methods ----
    def do_GET(self) -> None:
        routed = self._page()
        if routed is False:
            super().do_GET()
        elif routed is None and not self._library("GET"):
            self.send_error(404)

    def do_POST(self) -> None:
        if not self._library("POST"):
            self._problem(404, "not found")

    def do_PUT(self) -> None:
        routed = self._page()
        if routed is False:
            super().do_PUT()
        elif routed is None and not self._library("PUT"):
            self._problem(404, "not found")

    def do_DELETE(self) -> None:
        routed = self._page()
        if routed is False:
            super().do_DELETE()
        elif routed is None and not self._library("DELETE"):
            self._problem(404, "not found")


def make_app_server(
    catalogue: Catalogue, marks: MarkStore | None, jobs: Jobs, pages: Pages,
    host: str = "127.0.0.1", port: int = 8780,
) -> ThreadingHTTPServer:  # fmt: skip
    handler = type(
        "AppHandler", (_AppHandler,),
        {"catalogue": catalogue, "store": marks, "jobs": jobs, "pages": pages,
         "files": jobs.files, "run": "", "sounds": {}},
    )  # fmt: skip
    return ThreadingHTTPServer((host, port), partial(handler, directory=str(jobs.files)))
